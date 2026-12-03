"""Focused checks for guide reference framing (`prepare_reference_painting`) and per-view 3D head registration."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from puppet_studio.orbit_guide import prepare_reference_painting
from puppet_studio.orbit_vdtm import register_cutout_head, solve_head_view_shift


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
