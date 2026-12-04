"""Tests for the structured 3D Mannequin & Framing stage (`puppet_studio.mannequin`)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from puppet_studio.mannequin import (
    MANNEQUIN_SPEC,
    build_orbit_guide_from_mannequin,
    list_presets,
    list_templates,
    main as mannequin_main,
    mannequin_from_preset,
    mannequin_from_scaffold,
    mannequin_from_template,
    render_mannequin_gate,
    validate_mannequin,
)


def test_presets_all_pass_framing_gate(tmp_path: Path):
    presets = list_presets()
    ids = {p["id"] for p in presets}
    assert {"humanoid-neutral", "broad-brute", "winged-biped", "quadruped"}.issubset(ids)

    for pid in ("humanoid-neutral", "broad-brute", "slender-elf", "crouched-goblin", "winged-biped", "quadruped"):
        doc = mannequin_from_preset(pid)
        assert doc["spec"] == MANNEQUIN_SPEC
        png = tmp_path / f"{pid}.png"
        gjson = tmp_path / f"{pid}_gate.json"
        gate = render_mannequin_gate(doc, png, gjson, tile_size=192)
        assert png.is_file() and png.stat().st_size > 1000
        assert gjson.is_file()
        assert gate["clipped_pixels"] == 0, f"{pid} clipped: {gate}"
        assert gate["gate"] == "pass", f"{pid} failed gate: {gate}"


def test_template_import_and_validation():
    templates = list_templates()
    if not templates:
        pytest.skip("no templates in checkout")
    doc = mannequin_from_template(templates[0], spread_arms_deg=6.0, hands="open", pitch_deg=20.0)
    assert doc["hands"] == "open"
    assert doc["framing"]["pitch_deg"] == 20.0
    # Validation clamps extreme out-of-range parameters safely
    doc["framing"]["pitch_deg"] = 999.0
    doc["framing"]["fill_frac"] = 0.05
    clean = validate_mannequin(doc)
    assert clean["framing"]["pitch_deg"] == 45.0
    assert clean["framing"]["fill_frac"] == 0.65


def test_gate_warns_when_wrists_collide_with_torso(tmp_path: Path):
    doc = mannequin_from_preset("humanoid-neutral")
    # Jam both wrists right into the pelvis/waist
    doc["joints"]["r_wrist"] = [-0.04, 0.90, 0.0]
    doc["joints"]["l_wrist"] = [0.04, 0.90, 0.0]
    gate = render_mannequin_gate(doc, tmp_path / "tight.png", tmp_path / "tight.json", tile_size=160)
    assert gate["gate"] == "warn"
    assert any("wrists very close" in w for w in gate["warnings"])


def test_scaffold_import_detects_creature_010_antlers(tmp_path: Path):
    scaf = Path("/home/agent/dev/asset-pipeline/outputs/characters/creature-010/rig/scaffold.glb")
    if not scaf.is_file():
        pytest.skip("creature-010 scaffold.glb not present on disk")
    doc = mannequin_from_scaffold(scaf)
    assert doc["source"] == "scaffold:scaffold.glb"
    assert len(doc["primitives"]) >= 2, "expected auto-detected crown/antler primitives"
    gate = render_mannequin_gate(doc, tmp_path / "c10.png", tmp_path / "c10_gate.json", tile_size=192)
    assert gate["clipped_pixels"] == 0
    assert gate["gate"] == "pass"


def test_build_orbit_guide_from_mannequin_and_cli(tmp_path: Path):
    char_dir = tmp_path / "hero_demo"
    char_dir.mkdir()
    rc = mannequin_main(["build", str(char_dir), "--preset", "winged-biped", "--pitch", "20"])
    assert rc == 0
    m_path = char_dir / "orbit/guide/mannequin.json"
    assert m_path.is_file()
    assert (char_dir / "orbit/guide/mannequin_check.png").is_file()
    assert (char_dir / "orbit/guide/mannequin_gate.json").is_file()

    # Render tiny 4-frame orbit guide directly from mannequin.json (skipping ffmpeg for speed)
    res = build_orbit_guide_from_mannequin(
        m_path, char_dir / "orbit/guide", frames_override=4, size_override=128, encode_video=False
    )
    assert res["status"] == "ok"
    assert res["frames"] == 4
    cams = json.loads((char_dir / "orbit/guide/cameras.json").read_text(encoding="utf-8"))
    assert len(cams["cameras"]) == 4
    assert cams["archetype"] == "winged_biped"
    assert (char_dir / "orbit/guide/shaded/000.png").is_file()
    assert (char_dir / "orbit/guide/depth/000.png").is_file()


def test_relaxed_hands_are_mirror_images_and_curl_toward_the_body(tmp_path: Path):
    import numpy as np

    from puppet_studio.mannequin import mannequin_to_primitives
    from puppet_studio.orbit_guide import relaxed_hand_capsules

    elbow, wrist = np.array([0.30, 1.10, -0.02]), np.array([0.38, 0.85, 0.03])
    flip = np.array([-1.0, 1.0, 1.0])
    for turn in (0.0, 45.0):
        left = relaxed_hand_capsules(elbow, wrist, 1.0, 1.0, turn)
        right = relaxed_hand_capsules(elbow * flip, wrist * flip, -1.0, 1.0, turn)
        assert len(left) == len(right) == 15                      # 4 fingers x (metacarpal + 2 joints) + 3 for the thumb
        for (a, b, r0, r1), (ra, rb, rr0, rr1) in zip(left, right):
            np.testing.assert_allclose(a * flip, ra, atol=1e-12)
            np.testing.assert_allclose(b * flip, rb, atol=1e-12)
            assert (r0, r1) == (rr0, rr1)
    # Palm to the body: the fingertips curl in toward it, and the thumb points forward.
    left = relaxed_hand_capsules(elbow, wrist, 1.0)
    knuckle, fingertip, thumb_tip = left[1][0], left[2][1], left[-1][1]
    assert fingertip[0] < knuckle[0]
    assert thumb_tip[2] > wrist[2] + 0.04
    assert fingertip[1] < wrist[1] - 0.12                          # a hand's length below the wrist

    doc = validate_mannequin(mannequin_from_template("modular-base-front", hands="relaxed"))
    assert doc["hands"] == "relaxed" and doc["hand_turn_deg"] == 0.0
    _, prims = mannequin_to_primitives(doc)
    assert sum(1 for p in prims if p.get("hand")) == 30
    doc["hand_turn_deg"] = 45
    assert validate_mannequin(doc)["hand_turn_deg"] == 45.0
    gate = render_mannequin_gate(doc, tmp_path / "check.png", tmp_path / "gate.json")
    assert gate["gate"] == "pass"


def test_reference_prompt_and_agreement_come_from_the_mannequin(tmp_path: Path):
    from PIL import Image

    from puppet_studio.generate import mannequin_agreement, mannequin_hands_phrase, render_mannequin_3d
    from puppet_studio.templates import load_template

    char_dir = tmp_path / "hero"
    (char_dir / "orbit" / "guide").mkdir(parents=True)
    template = load_template("modular-base-front")
    assert mannequin_hands_phrase(char_dir) is None                      # no mannequin yet

    def write(hands: str, turn: float) -> None:
        doc = validate_mannequin({**mannequin_from_template("modular-base-front", hands=hands), "hand_turn_deg": turn})
        (char_dir / "orbit" / "guide" / "mannequin.json").write_text(json.dumps(doc))

    write("fists", 0)
    assert mannequin_hands_phrase(char_dir) is None                      # plain hands keep the template's wording
    # The hands are worded from the mannequin, so prompt and mannequin cannot ask for different ones.
    write("relaxed", 0)
    assert "edge-on" in mannequin_hands_phrase(char_dir)
    write("relaxed", 45)
    assert "half faces the viewer" in mannequin_hands_phrase(char_dir)
    write("relaxed", 80)
    assert "backs of the hands facing the viewer" in mannequin_hands_phrase(char_dir)

    # A painting that is the mannequin itself agrees with it; one with its hands elsewhere does not.
    write("relaxed", 45)
    front = render_mannequin_3d(char_dir, template)
    assert front.size == tuple(template["size"])
    front.save(char_dir / "same.png")
    same = mannequin_agreement(char_dir, char_dir / "same.png", template, char_dir / "check.png")
    assert same["figure"] > 0.98 and same["hands"] > 0.95
    assert (char_dir / "check.png").exists()
    write("relaxed", 0)
    moved = render_mannequin_3d(char_dir, template)
    moved.save(char_dir / "other.png")
    write("relaxed", 45)
    other = mannequin_agreement(char_dir, char_dir / "other.png", template)
    assert other["figure"] > 0.95                                        # the body has not moved
    assert other["hands"] < same["hands"] - 0.05                         # only the hands differ, and it shows


def test_poselock_ref_maps_prompts_graphs_and_rgba_chroma_preservation(tmp_path: Path):
    import numpy as np
    from PIL import Image
    from puppet_studio.poselock_ref import (
        STYLE_LORA,
        build_poselock_prompts,
        build_stage1_graph,
        build_stage2_graph,
        render_mannequin_poselock_maps,
    )
    from puppet_studio.segment import border_chroma_key

    char_dir = tmp_path / "adv_poselock"
    doc = mannequin_from_preset("humanoid-neutral", hands="relaxed")
    doc["hand_turn_deg"] = 0.0
    m_path = char_dir / "orbit" / "guide" / "mannequin.json"
    m_path.parent.mkdir(parents=True, exist_ok=True)
    m_path.write_text(json.dumps(doc), encoding="utf-8")

    maps = render_mannequin_poselock_maps(char_dir, width=208, height=304)
    for key in ("depth", "mask", "shaded", "slate"):
        assert maps[key].is_file(), f"missing poselock map {key}"
        im = Image.open(maps[key])
        assert im.size == (208, 304)

    depth_arr = np.asarray(Image.open(maps["depth"]).convert("L"))
    assert depth_arr[0, 0] == 0 and depth_arr.max() > 180

    qwen_p, krea_p = build_poselock_prompts("adventurer in linen tunic", doc, finish="warm-pulp")
    assert "palm-inward" in qwen_p and "edge-on" in qwen_p
    assert "rd_gouache" in krea_p and "edge-on" in krea_p

    g1 = build_stage1_graph(
        prompt=qwen_p,
        seed=5102,
        width=832,
        height=1216,
        ctrl_remote="d.png",
        slate_remote="s.png",
        mask_remote="m.png",
    )
    assert g1["2d_cn"]["class_type"] == "ZImageFunControlnet"
    assert g1["8_qwen_sampler"]["inputs"]["denoise"] == 1.0

    g2 = build_stage2_graph(prompt=krea_p, seed=5102, stage1_remote="s1.png", style_strength=0.60, retro_strength=0.35)
    assert g2["14_lora_style"]["inputs"]["lora_name"] == STYLE_LORA
    assert g2["21b_bg_model"]["inputs"]["bg_removal_name"] == "birefnet.safetensors"
    assert g2["21c_rmbg"]["class_type"] == "RemoveBackground"

    # Pre-matted RGBA images with dark-slate clothing must preserve their alpha untouched.
    rgba = np.zeros((32, 32, 4), dtype=np.uint8)
    rgba[:, :, :3] = (48, 52, 59)  # exact dark slate color
    rgba[8:24, 10:22, 3] = 255     # dark slate breeches inside alpha mask
    keyed = border_chroma_key(Image.fromarray(rgba, mode="RGBA"))
    alpha = np.asarray(keyed.getchannel("A"))
    assert int(alpha[16, 16]) == 255
    assert int(alpha[0, 0]) == 0


def test_flat_mannequin_feet_and_relaxed_orbit_prompt():
    from puppet_studio.mannequin import mannequin_to_primitives
    from puppet_studio.orbit import compose_orbit_prompt

    doc = mannequin_from_preset("humanoid-neutral")
    assert doc["hands"] == "relaxed"
    assert float(doc.get("hand_turn_deg", 0.0)) == 0.0
    _, prims = mannequin_to_primitives(doc)
    # Find the horizontal foot sole capsules (those spanning forward in Z from heel to toe)
    soles = [p for p in prims if p["kind"] == "capsule" and p["part"].startswith("shin_") and abs(p["b"][2] - p["a"][2]) > 0.08]
    assert len(soles) == 2
    for s in soles:
        heel_bottom = float(s["a"][1] - s["r0"])
        toe_bottom = float(s["b"][1] - s["r1"])
        assert abs(heel_bottom - toe_bottom) < 1e-6, f"foot sole not flat: heel={heel_bottom} toe={toe_bottom}"

    op = compose_orbit_prompt("adventurer", hands="relaxed", hand_turn_deg=0.0)
    assert "palms facing inward" in op and "thumbs pointing forward" in op


def test_hand_parts_split_skin_sample_and_sculpted_meshes():
    import numpy as np
    from puppet_studio.hand_parts import build_hand_mesh, sample_skin_tint, split_hand_triangles

    joints = {
        "r_elbow": [-0.30, 1.11, -0.015],
        "r_wrist": [-0.385, 0.87, 0.035],
        "l_elbow": [0.30, 1.11, -0.015],
        "l_wrist": [0.385, 0.87, 0.035],
    }
    bone_names = ["pelvis", "spine1", "spine2", "head", "upperarm_r", "forearm_r", "upperarm_l", "forearm_l"]

    for kind in ("fist", "open"):
        for side in ("r", "l"):
            V, N, F, C, M = build_hand_mesh(
                kind,
                elbow=np.array(joints[f"{side}_elbow"]),
                wrist=np.array(joints[f"{side}_wrist"]),
                side=side,
                height_m=1.72,
            )
            assert len(V) > 4000 and len(F) > 8000
            assert N.shape == V.shape and C.shape == (len(V), 3) and M.shape == (len(V),)
            assert np.all(np.isfinite(V)) and np.all(np.isfinite(N))

    # Build a synthetic mesh with 1 torso tri, 1 right-hand tri, and 1 left-hand tri
    V_syn = np.array([
        [0.0, 1.1, 0.0], [0.05, 1.1, 0.0], [0.0, 1.15, 0.0],          # torso
        [-0.40, 0.82, 0.05], [-0.41, 0.78, 0.05], [-0.39, 0.80, 0.07], # hand_r
        [0.40, 0.82, 0.05], [0.41, 0.78, 0.05], [0.39, 0.80, 0.07],    # hand_l
    ], dtype=np.float64)
    F_syn = np.array([[0, 1, 2], [3, 4, 5], [6, 7, 8]], dtype=np.int32)
    bids = np.zeros((9, 4), dtype=np.uint8)
    bw = np.zeros((9, 4), dtype=np.float64)
    bids[0:3, 0], bw[0:3, 0] = 2, 1.0
    bids[3:6, 0], bw[3:6, 0] = 5, 1.0
    bids[6:9, 0], bw[6:9, 0] = 7, 1.0
    hr_m, hl_m, hbones = split_hand_triangles(V_syn, F_syn, bids, bw, joints, bone_names)
    assert list(hr_m) == [False, True, False]
    assert list(hl_m) == [False, False, True]
    assert hbones == {"bone_r": 5, "bone_l": 7}

    # Skin palette sampling falls back cleanly on sparse meshes and yields valid 3-stop shadow/mid/lit RGB
    from puppet_studio.hand_parts import compute_wrist_anchors, sample_skin_palette

    fb = np.full((9, 3), [180.0, 125.0, 95.0], dtype=np.float32)
    tint = sample_skin_tint(V_syn, fb, bids, bw, joints, bone_names)
    assert len(tint) == 3 and all(0.08 <= c <= 0.96 for c in tint)
    pal = sample_skin_palette(V_syn, fb, bids, bw, joints, bone_names)
    assert set(pal.keys()) == {"shadow", "mid", "lit"}
    assert sum(pal["shadow"]) < sum(pal["mid"]) < sum(pal["lit"])
    anchors = compute_wrist_anchors(V_syn, F_syn, (~hr_m) & (~hl_m), hr_m, hl_m, joints)
    assert "r" in anchors and "l" in anchors and anchors["r"]["rx"] > 0.01

    # Planar wrist slicing cleanly splits a straddling triangle right onto the cut plane
    from puppet_studio.hand_parts import slice_mesh_at_wrist_planes

    V_str = np.array([
        [-0.35, 0.96, 0.02], [-0.41, 0.80, 0.05], [-0.36, 0.95, 0.04],
    ], dtype=np.float64)
    N_str = np.tile([[0.0, 0.0, 1.0]], (3, 1))
    F_str = np.array([[0, 1, 2]], dtype=np.int32)
    b_str = np.zeros((3, 4), dtype=np.uint8); b_str[:, 0] = 5
    w_str = np.zeros((3, 4), dtype=np.float64); w_str[:, 0] = 1.0
    fb_str = np.full((3, 3), 160.0, dtype=np.float32)
    bm_str = np.array([True]); hm_str = np.array([False])
    V_s, N_s, F_s, _, _, _, _, _ = slice_mesh_at_wrist_planes(
        V_str, N_str, F_str, b_str, w_str, fb_str, bm_str, hm_str, joints, bone_names,
    )
    assert len(V_s) == 5 and len(F_s) == 3  # 1 straddling tri split cleanly into 3 non-straddling tris


def test_static_npc_mannequin_comes_from_the_stick(tmp_path: Path):
    """A static NPC's short-chain scaffold has no limbs: the stick from static_rig.py gives them (npc-018, 2026-12-04)."""
    from puppet_studio.mannequin import mannequin_from_stick, render_mannequin_gate

    stick = {"joints": {
        "neck": [0.0, 1.393, 0.0], "rsho": [-0.167, 1.316, -0.03], "relb": [-0.231, 1.07, -0.093], "rwri": [-0.257, 0.823, -0.148],
        "rhip": [-0.089, 0.808, -0.016], "rkne": [-0.098, 0.428, -0.017], "rank": [-0.098, 0.08, -0.017],
        "lsho": [0.167, 1.316, 0.03], "lelb": [0.232, 1.116, 0.099], "lwri": [0.258, 0.916, 0.161],
        "lhip": [0.089, 0.808, 0.016], "lkne": [0.098, 0.428, 0.017], "lank": [0.098, 0.08, 0.017]}}
    (tmp_path / "fit-static.json").write_text(json.dumps(stick))
    (tmp_path / "scaffold.json").write_text(json.dumps({"height_m": 1.78, "view_yaw": -10, "joint_places": {"Head": [0, 1.531, 0]}}))
    doc = mannequin_from_stick(tmp_path / "fit-static.json", tmp_path / "scaffold.json", pitch_deg=0)
    j = doc["joints"]
    assert doc["source"].startswith("stick:") and doc["framing"]["pitch_deg"] == 0
    assert j["r_wrist"][1] < j["r_elbow"][1] < j["r_shoulder"][1]          # arms hang
    assert j["head"][1] > j["neck"][1] > j["r_hip"][1] > j["r_knee"][1] > j["r_ankle"][1]
    assert abs(j["r_hip"][0] + j["l_hip"][0]) < 1e-6                       # centred on the hips
    gate = render_mannequin_gate(doc, tmp_path / "check.png", tmp_path / "gate.json")
    assert gate["gate"] == "pass" and gate["clipped_pixels"] == 0
