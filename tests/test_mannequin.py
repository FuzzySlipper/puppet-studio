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
