"""Focused checks for guide reference framing (`prepare_reference_painting`) and per-view 3D head registration."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from puppet_studio.orbit_guide import prepare_reference_painting
from puppet_studio.orbit_vdtm import FACE_CELLS, generate_vdtm_face, register_cutout_head, solve_head_view_shift


def test_prepare_reference_painting_matches_guide_depth_bounds(tmp_path: Path):
    # Painting sits tightly inside a portrait 832x1216 transparent frame
    src = Image.new("RGBA", (832, 1216), (0, 0, 0, 0))
    arr = np.zeros((1216, 832, 4), dtype=np.uint8)
    arr[80:1140, 260:572, :3] = (180, 120, 90)
    arr[80:1140, 260:572, 3] = 255
    src_path = tmp_path / "source.png"
    Image.fromarray(arr, "RGBA").save(src_path)

    # Guide depth/000.png puts the 3D figure at y = 104..1014 (23 px lower crown than blind fill_frac=0.85!)
    size = 1088
    depth = np.zeros((size, size), dtype=np.uint8)
    depth[104:1014, 390:710] = 180
    depth_path = tmp_path / "000.png"
    Image.fromarray(depth, "L").save(depth_path)

    out_path = tmp_path / "ref_front.png"
    prepare_reference_painting(src_path, out_path, size=size, backdrop=(0, 255, 0), match_depth=depth_path)
    out = np.asarray(Image.open(out_path).convert("RGB"))
    fg = np.abs(out.astype(int) - np.array([0, 255, 0])).max(axis=2) > 20
    ys, xs = np.nonzero(fg)
    # Exact crown and sole alignment with depth/000.png (within 1 px rounding)
    assert abs(int(ys.min()) - 104) <= 1
    assert abs(int(ys.max()) - 1013) <= 1
    assert abs(0.5 * (int(xs.min()) + int(xs.max())) - 0.5 * (390 + 710)) <= 2.0


def test_register_cutout_head_recovers_shift_and_preserves_shoulders():
    # Synthetic 256x256 part map & 512x512 RGBA cutout where the painted head is 12 px too high and 4 px left
    P = 256
    H = 512
    vp = np.full((P, P), -1, dtype=np.int16)
    # 3D proxy head circle centered at (128, 56), radius 22
    yy, xx = np.mgrid[0:P, 0:P]
    head_3d = (xx - 128) ** 2 + (yy - 56) ** 2 <= 22 ** 2
    # 3D proxy torso/shoulders below y=76
    body_3d = (yy >= 76) & (yy <= 220) & (np.abs(xx - 128) <= 46)
    vp[body_3d] = 1
    vp[head_3d] = 0

    # Painted cutout at 512x512: body matches exactly, head shifted UP by 12 px and LEFT by 4 px
    yy_h, xx_h = np.mgrid[0:H, 0:H]
    body_2d = (yy_h >= 152) & (yy_h <= 440) & (np.abs(xx_h - 256) <= 92)
    head_2d = (xx_h - (256 - 4)) ** 2 + (yy_h - (112 - 12)) ** 2 <= 44 ** 2
    neck_2d = (yy_h >= 136) & (yy_h <= 165) & (np.abs(xx_h - 256) <= 18)

    rgba = np.zeros((H, H, 4), dtype=np.uint8)
    rgba[body_2d] = (200, 190, 170, 255)
    rgba[neck_2d] = (185, 130, 105, 255)
    rgba[head_2d] = (210, 150, 120, 255)
    # Paint a distinct eye dot at the center of the shifted painted head
    rgba[100 - 2 : 100 + 3, 252 - 2 : 252 + 3] = (30, 40, 90, 255)
    im = Image.fromarray(rgba, "RGBA")

    shift = solve_head_view_shift(im, vp, head_part=0, search_res=256)
    assert shift["applied"] == 1.0
    assert abs(shift["dy"] - 12.0) <= 2.5
    assert abs(shift["dx"] - 4.0) <= 2.5
    assert shift["iou_after"] > shift["iou_before"] + 0.08

    warped, _ = register_cutout_head(im, vp, head_part=0, precomputed_shift=shift)
    w_arr = np.asarray(warped)
    # Eye dot should now sit cleanly near the 3D head center (256, 112)
    eye_patch = w_arr[112 - 4 : 112 + 5, 256 - 4 : 256 + 5, :3]
    assert int(eye_patch[..., 0].min()) < 80
    # Lower chest / torso pixels must be 100% bit-exact untouched
    assert np.array_equal(w_arr[260:420, 180:330], rgba[260:420, 180:330])


def test_generate_vdtm_face_rebuild_128px_uses_cached_styled_cells(tmp_path: Path):
    import json

    vdir = tmp_path / "orbit" / "vdtm"
    cells_dir = vdir / "face_cells"
    styled_dir = cells_dir / "styled"
    styled_dir.mkdir(parents=True)
    # Minimal placeholder proxy.glb + face_raw_ortho.png + face_calib.json
    (vdir / "proxy.glb").write_bytes(b"glTF")
    raw_head = np.full((512, 512, 3), (170, 128, 102), dtype=np.uint8)
    Image.fromarray(raw_head, "RGB").save(vdir / "face_raw_ortho.png")
    (vdir / "face_calib.json").write_text(
        json.dumps({"center": [0.0, 1.6, 0.0], "ortho_scale": 0.31, "raw_center": [0.0, 1.6, 0.0], "raw_ortho_scale": 0.31})
    )

    # Create synthetic raw 512x512 Qwen cells (distinct blink eye diff + talk_ah mouth diff)
    # and distinct cached styled cells (slightly warmer tint) to verify cached styled reuse.
    base_raw = np.full((512, 512, 3), (175, 130, 100), dtype=np.uint8)
    base_styled = np.full((512, 512, 3), (155, 118, 92), dtype=np.uint8)
    for idx, (cname, _, _) in enumerate(FACE_CELLS):
        r_arr = base_raw.copy()
        s_arr = base_styled.copy()
        if cname == "blink":
            r_arr[180:210, 180:330] = (90, 60, 45)
        elif cname in ("talk_ah", "talk_oh", "talk_ee"):
            r_arr[285:325, 215:295] = (45, 25, 25)
            s_arr[285:325, 215:295] = (40, 20, 20)
        Image.fromarray(r_arr, "RGB").save(cells_dir / f"{idx:02d}_{cname}.png")
        Image.fromarray(s_arr, "RGB").save(styled_dir / f"{idx:02d}_{cname}.png")

    rep = generate_vdtm_face(tmp_path, rebuild_atlas=True, auto_register=False)
    assert rep["atlas_size"] == [512, 256]
    assert rep["style_pass"]["applied"] is True
    assert rep["style_pass"]["source"] == "cached"
    assert rep["harmonization"]["blur_sigma_px"] == 0.0
    atlas = Image.open(vdir / "face_atlas.png")
    assert atlas.size == (512, 256)

    # Disabling style_pass packs raw cells and records applied=False
    rep_raw = generate_vdtm_face(tmp_path, rebuild_atlas=True, auto_register=False, style_pass=False, cell_res=256)
    assert rep_raw["atlas_size"] == [1024, 512]
    assert rep_raw["style_pass"]["applied"] is False
    assert rep_raw["style_pass"]["source"] == "none"
