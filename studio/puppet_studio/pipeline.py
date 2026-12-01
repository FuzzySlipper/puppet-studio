"""Core puppet-studio workspace orchestration: init, compile, audit, bake,
inspect, live mask-brush edits, live pivot/grip nudges, and spatial agent flags.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from . import CORE_BIN, LEG_PARTS, PART_NAMES
from .segment import (
    apply_brush_strokes,
    audit_label_map,
    auto_heal_orphans,
    apply_body_zones,
    border_chroma_key,
    key_green_pockets,
    crop_parts_from_labels,
    render_label_overlay,
    segment_from_pose,
)
from .spec_builder import build_puppet_spec


def _require_core() -> Path:
    if not CORE_BIN.exists():
        raise FileNotFoundError(
            f"puppet-studio-core binary not found at {CORE_BIN}. "
            f"Run `cargo build --release -p puppet-studio-cli` first."
        )
    return CORE_BIN


def _run_core(args: list[str]) -> tuple[str, float]:
    core = _require_core()
    t0 = time.time()
    p = subprocess.run([str(core)] + args, capture_output=True, text=True)
    dt = time.time() - t0
    if p.returncode != 0:
        raise RuntimeError(
            f"puppet-studio-core failed ({p.returncode}) in {dt:.2f}s:\n"
            f"CMD: {' '.join(args)}\nSTDOUT:\n{p.stdout}\nSTDERR:\n{p.stderr}"
        )
    return p.stdout.strip(), dt


def load_character_config(char_dir: Path) -> dict[str, Any]:
    return json.loads((char_dir / "character.json").read_text())


def save_character_config(char_dir: Path, cfg: dict[str, Any]) -> None:
    (char_dir / "character.json").write_text(json.dumps(cfg, indent=2) + "\n")


def load_pose(char_dir: Path) -> dict[str, Any]:
    return json.loads((char_dir / "pose.json").read_text())


def load_labels(char_dir: Path) -> np.ndarray:
    return np.array(Image.open(char_dir / "part_labels.png").convert("L"), dtype=np.uint8)


def save_labels(char_dir: Path, labels: np.ndarray) -> None:
    Image.fromarray(labels, "L").save(char_dir / "part_labels.png")


def load_flags(char_dir: Path) -> list[dict[str, Any]]:
    fp = char_dir / "review-flags.json"
    if not fp.exists():
        return []
    data = json.loads(fp.read_text())
    return data.get("flags", []) if isinstance(data, dict) else []


def save_flags(char_dir: Path, flags: list[dict[str, Any]]) -> None:
    (char_dir / "review-flags.json").write_text(
        json.dumps({"spec": "puppet-review-flags/1", "flags": flags}, indent=2) + "\n"
    )


def init_character(
    char_dir: Path,
    source_png: Path,
    pose_json_path: Path,
    name: str | None = None,
    archetype: str = "melee",
    weapon: dict[str, Any] | None = None,
    head_override: dict[str, Any] | None = None,
    tint: list[float] | None = None,
    viewport: list[float] | None = None,
    bake_scale: float = 384.0 / 840.0,
    auto_heal: bool = False,
    measure: bool = False,
    template: str | None = None,
    pivot_overrides: dict[str, list[float]] | None = None,
    backfill: str | None = None,
    cutout: dict[str, Any] | None = None,
    view_yaw: float | None = None,
) -> dict[str, Any]:
    """Initialize a new character directory from a pose-locked art PNG + pose JSON.

    `view_yaw` is the facing of a turnaround cell: the template's skeleton is seen from there.

    With `measure`, the template pose is replaced by joints and a weapon grip
    measured on the painting (see `measure.py`) before the parts are cut.
    The figure is keyed off a flat background, or with `cutout` ({"host", "describe",
    "model", "seed"}) cut out of a busy one by AlphaAnything (see `alphacut.py`).
    """
    char_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source_png, char_dir / "source.png")
    shutil.copy2(pose_json_path, char_dir / "pose.json")

    pose = load_pose(char_dir)
    if cutout:
        from .alphacut import cut_out

        rgba = cut_out(char_dir, cutout["host"], cutout["describe"], cutout.get("model", "klein"), cutout.get("seed", 42))
    else:
        rgba = key_green_pockets(border_chroma_key(Image.open(char_dir / "source.png")))
    rgba.save(char_dir / "source_rgba.png")

    if template or pivot_overrides:
        # Recorded first: measure reads the template's zones and the pivot overrides.
        early = {"template": template, "pivot_overrides": pivot_overrides or {}}
        (char_dir / "character.json").write_text(json.dumps(early) + "\n")
    if measure:
        from .measure import measure_character

        measure_character(char_dir, resegment=False)
        pose = load_pose(char_dir)
    labels = segment_character(rgba, pose, template, cut_layers(char_dir, backfill, rgba.size))
    if auto_heal:
        labels, _ = auto_heal_orphans(labels)
    save_labels(char_dir, labels)

    # Copy any external weapon or head override into assets/ inside the character dir
    # so the character directory is 100% self-contained!
    assets_dir = char_dir / "assets"
    weapon_local = None
    if weapon:
        assets_dir.mkdir(exist_ok=True)
        wsrc = Path(weapon["file"])
        wdst = assets_dir / wsrc.name
        if wsrc.resolve() != wdst.resolve():
            shutil.copy2(wsrc, wdst)
        weapon_local = dict(weapon)
        weapon_local["file"] = f"assets/{wsrc.name}"

    head_local = None
    if head_override:
        assets_dir.mkdir(exist_ok=True)
        hsrc = Path(head_override["file"])
        hdst = assets_dir / hsrc.name
        if hsrc.resolve() != hdst.resolve():
            shutil.copy2(hsrc, hdst)
        head_local = dict(head_override)
        head_local["file"] = f"assets/{hsrc.name}"

    cfg: dict[str, Any] = {
        "spec": "puppet-character/1",
        "name": name or char_dir.name,
        "archetype": archetype,
        "fps": 12,
        "tint": tint if tint is not None else [1.0, 1.0, 1.0],
        "viewport": viewport if viewport is not None else [-420.0, -90.0, 960.0, 1260.0],
        "bake_scale": round(bake_scale, 6),
        "weapon": weapon_local,
        "head_override": head_local,
        "pivot_overrides": pivot_overrides or {},
        "z_order": {},
    }
    if template:
        from .templates import load_template

        cfg["template"] = template
        # Which way the figure faces sets which way it moves (spec_builder) and exports.
        loaded = load_template(template)
        facing = loaded.get("facing", "right")
        if facing != "right":
            cfg["facing"] = facing
        # Painted with its arms spread, posed narrow: the rig turns the arms into the rest pose.
        if view_yaw is not None:
            cfg["view_yaw"] = view_yaw
        if "skeleton" in loaded:
            from .skeleton import facing as seen_from, rest_directions

            skeleton = loaded["skeleton"] if view_yaw is None else seen_from(loaded["skeleton"], view_yaw)
            directions = rest_directions(skeleton)
            if directions:
                cfg["rest_pose"] = directions
    if backfill and backfill != "smear":
        cfg["backfill"] = backfill
    save_character_config(char_dir, cfg)
    save_flags(char_dir, [])
    return build_character(char_dir, bake=True, save_frames=True)


def segment_character(rgba: Image.Image, pose: dict[str, Any], template: str | None,
                      layers: list[dict[str, Any]] | None = None) -> np.ndarray:
    """Part labels cut from the pose, the arms along See-through `layers` when there are some,
    with the template's body zones (wings, capes) given to the body. A template with
    `"legs": "parts"` cuts the legs into parts of their own (the rig poses them)."""
    legs = False
    if template:
        from .templates import load_template

        legs = load_template(template).get("legs") == "parts"
    labels = segment_from_pose(rgba, pose, legs=legs)
    if layers:
        from .seethrough import limb_cut

        labels = limb_cut(layers, labels, pose["joints"])
    if template:
        from .templates import load_template

        zones = load_template(template).get("body_zones")
        if zones:
            labels = apply_body_zones(labels, pose, zones)
    return labels


def cut_layers(char_dir: Path, backfill: str | None, size: tuple[int, int]) -> list[dict[str, Any]] | None:
    """The See-through layers the parts are cut along: a character backfilling from See-through
    whose layers were made from this painting; else None (the joint capsules alone)."""
    if backfill != "seethrough" or not (char_dir / "seethrough" / "layers.json").exists():
        return None
    from . import seethrough

    try:
        return seethrough.load_layers(char_dir, size)
    except ValueError:
        return None  # made from another painting: the build says so when it loads them


def _rect_str(cfg: dict[str, Any]) -> str:
    vp = cfg.get("viewport", [-420.0, -90.0, 960.0, 1260.0])
    return ",".join(str(float(v)) for v in vp)


def build_character(
    char_dir: Path,
    bake: bool = False,
    save_frames: bool = False,
    animation: str = "combat_reel",
    inspect_frame: int = 26,
) -> dict[str, Any]:
    """Crop parts from `part_labels.png`, compile declarative `spec.json` -> `build/puppet.clm`,
    render static `inspect.png`, run orphan-island + geometry audits, and optionally bake sheet.
    """
    cfg = load_character_config(char_dir)
    pose = load_pose(char_dir)
    rgba = Image.open(char_dir / "source_rgba.png").convert("RGBA")
    labels = load_labels(char_dir)

    t0 = time.time()
    parts_dir = char_dir / "parts"
    backfill = cfg.get("backfill", "smear")
    layer_fills = None
    layer_parts = None
    garments = None
    if backfill == "seethrough":
        from . import seethrough

        layers = seethrough.load_layers(char_dir, rgba.size)
        labels, garments = seethrough.body_garments(layers, labels, pose["joints"])
        layer_fills, layer_parts = seethrough.part_fills(layers, labels)
    parts_meta = crop_parts_from_labels(rgba, labels, pose, parts_dir, z_order=cfg.get("z_order"), seethrough=layer_fills)
    leg_parts = [part for part in LEG_PARTS if part in parts_meta]
    render_label_overlay(rgba, labels).save(char_dir / "label_overlay.png")
    orphans = audit_label_map(labels)

    spec = build_puppet_spec(char_dir, cfg, pose, parts_meta)
    build_dir = char_dir / "build"
    build_dir.mkdir(exist_ok=True)
    spec_path = build_dir / "puppet.spec.json"
    spec_path.write_text(json.dumps(spec, indent=2) + "\n")

    clm_path = build_dir / "puppet.clm"
    report_path = build_dir / "build-report.json"
    rect_s = _rect_str(cfg)
    scale = float(cfg.get("bake_scale", 384.0 / 840.0))

    compile_out, dt_compile = _run_core(
        [
            "compile",
            "--spec",
            str(spec_path),
            "--images",
            str(parts_dir),
            "--out",
            str(clm_path),
            "--report",
            str(report_path),
            "--rect",
            rect_s,
            "--allow-folds",
        ]
    )
    compile_rep = json.loads(compile_out)

    inspect_path = build_dir / "inspect.png"
    _, dt_inspect = _run_core(
        [
            "inspect",
            str(clm_path),
            "--animation",
            animation,
            "--frame",
            str(inspect_frame),
            "--rect",
            rect_s,
            "--scale",
            str(scale),
            "--out",
            str(inspect_path),
        ]
    )

    bake_summary = None
    dt_bake = 0.0
    if bake:
        bake_summary, dt_bake = bake_character(
            char_dir,
            animation=animation,
            save_frames=save_frames,
        )

    flags = load_flags(char_dir)
    open_flags = [f for f in flags if not f.get("resolved", False)]

    folds = compile_rep.get("folds", [])
    outside = compile_rep.get("outside", [])
    status = "ok"
    if compile_rep.get("failed") or folds:
        status = "error"
    elif orphans or outside or open_flags:
        status = "warn"

    measurement = None
    if (char_dir / "measurement.json").exists():
        report = json.loads((char_dir / "measurement.json").read_text())["report"]
        measurement = {
            "max_drift_px": report["max_drift_px"],
            "kept_template": report["kept_template"],
            "grip": ("measured" if report["grip"] else "unmeasured") if cfg.get("weapon") else "no weapon",
        }
    warnings = list(compile_rep.get("warnings", []))
    if cfg.get("weapon") and not pose.get("grip", {}).get("l") and "l_fist" not in pose["joints"]:
        warnings.append(
            "PS07_GRIP_UNMEASURED: the weapon pivots at a guess along the forearm; "
            "run `puppet-studio measure <char>` to place it in the painted fist"
        )
        if status == "ok":
            status = "warn"

    from .audits import run_audits, write_sheet

    painted_body = layer_fills["body_legs"]["mask"] if layer_fills and "body_legs" in layer_fills else None
    checked = run_audits(char_dir, labels, painted_body)
    warnings.extend(checked["warnings"])
    if checked["warnings"] and status == "ok":
        status = "warn"
    frames_dir = char_dir / "baked" / animation / "frames"
    frame_paths = [frames_dir / f"f_{i:04d}.png" for i in (0, 24, 36)] if frames_dir.exists() else []
    write_sheet(char_dir, checked, [p for p in frame_paths if p.exists()])

    # Timings vary run to run, so they are reported but not written: audit.json
    # is tracked beside the sources and should only change when the rig does.
    audit = {
        "spec": "puppet-audit/1",
        "character": cfg.get("name", char_dir.name),
        "id": char_dir.name,
        "status": status,
        "measurement": measurement,
        "checks": checked["checks"],
        "assertions": {
            "passed": compile_rep.get("passed", []),
            "failed": compile_rep.get("failed", []),
            "warnings": warnings,
        },
        "orphan_islands": orphans,
        "folds": folds,
        "viewport_outside": outside,
        "open_flags": len(open_flags),
        "total_flags": len(flags),
        "clips": compile_rep.get("clips", []),
        "clm_sha256": compile_rep.get("sha256"),
        "bake": bake_summary,
    }
    if layer_parts is not None:
        audit["backfill"] = {"from": "seethrough", "layers": layer_parts,
                             "smeared": [part for part in PART_NAMES + leg_parts if part not in layer_fills],
                             "body_garments": garments}
    if audit["bake"]:
        audit["bake"] = {k: v for k, v in audit["bake"].items() if k not in ("elapsed_s", "timings_s")}
        if "out_dir" in audit["bake"]:
            audit["bake"]["out_dir"] = str(Path(audit["bake"]["out_dir"]).resolve().relative_to(char_dir.resolve()))
    (char_dir / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    return {
        **audit,
        "timings_s": {
            "total": round(time.time() - t0, 3),
            "compile": round(dt_compile, 3),
            "inspect": round(dt_inspect, 3),
            "bake": round(dt_bake, 3),
        },
    }


def bake_character(
    char_dir: Path,
    animation: str = "combat_reel",
    scale: float | None = None,
    pot: bool = False,
    save_frames: bool = True,
) -> tuple[dict[str, Any], float]:
    """Bake a `.clm` clip into transparent RGBA8 sprite sheet(s) + TexturePacker `sheet.json`."""
    cfg = load_character_config(char_dir)
    clm_path = char_dir / "build/puppet.clm"
    if not clm_path.exists():
        build_character(char_dir, bake=False)
    out_dir = char_dir / "baked" / animation
    if out_dir.exists():
        shutil.rmtree(out_dir)
    use_scale = float(scale if scale is not None else cfg.get("bake_scale", 384.0 / 840.0))
    args = [
        "bake",
        str(clm_path),
        "--animation",
        animation,
        "--rect",
        _rect_str(cfg),
        "--scale",
        str(use_scale),
        "--out-dir",
        str(out_dir),
        "--padding",
        "2",
        "--namespace",
        f"{char_dir.name}/{animation}",
    ]
    if pot:
        args.append("--pot")
    if save_frames:
        args.append("--frames")
    out, dt = _run_core(args)
    summary = json.loads(out)
    # audit.json describes the last build (and its combat_reel bake); baking other
    # clips for export must not rewrite it.
    return summary, dt


def apply_mask_brush_edit(
    char_dir: Path,
    target_part: str,
    strokes: list[dict[str, float]],
    rebake: bool = True,
) -> dict[str, Any]:
    """Direct UI Part-Mask Brush edit: update `part_labels.png`, rebuild `.clm`, refresh preview!"""
    rgba = Image.open(char_dir / "source_rgba.png").convert("RGBA")
    labels = load_labels(char_dir)
    updated = apply_brush_strokes(labels, rgba, target_part, strokes)
    save_labels(char_dir, updated)
    return build_character(char_dir, bake=rebake, save_frames=rebake)


def auto_heal_character(char_dir: Path, rebake: bool = True) -> dict[str, Any]:
    """Automatically heal disconnected orphan pixel islands in `part_labels.png` and rebuild."""
    labels = load_labels(char_dir)
    healed, n_healed = auto_heal_orphans(labels)
    save_labels(char_dir, healed)
    audit = build_character(char_dir, bake=rebake, save_frames=rebake)
    audit["healed_islands"] = n_healed
    return audit


BACKFILLS = ("smear", "seethrough")


def set_backfill(char_dir: Path, backfill: str) -> dict[str, Any]:
    """Choose what fills behind each part ("smear", or "seethrough" from `seethrough/`), keep the
    choice in generation.json's fixes so rebuilds keep it, and rebuild."""
    if backfill not in BACKFILLS:
        raise ValueError(f"backfill is one of {', '.join(BACKFILLS)}, not {backfill!r}")
    record_path = char_dir / "generation.json"
    if record_path.exists():
        record = json.loads(record_path.read_text())
        fixes = record.setdefault("fixes", {})
        if backfill == "smear":
            fixes.pop("backfill", None)
        else:
            fixes["backfill"] = backfill
        record_path.write_text(json.dumps(record, indent=2) + "\n")
    cfg = load_character_config(char_dir)
    if backfill == "smear":
        cfg.pop("backfill", None)
    else:
        cfg["backfill"] = backfill
    save_character_config(char_dir, cfg)
    # The parts are cut along the layers with See-through, along the joints without: re-cut.
    rgba = Image.open(char_dir / "source_rgba.png").convert("RGBA")
    save_labels(char_dir, segment_character(rgba, load_pose(char_dir), cfg.get("template"),
                                            cut_layers(char_dir, backfill, rgba.size)))
    return build_character(char_dir, bake=True, save_frames=True)


def update_character_controls(
    char_dir: Path,
    pivot_overrides: dict[str, list[float]] | None = None,
    weapon_patch: dict[str, Any] | None = None,
    z_order: dict[str, float] | None = None,
    viewport: list[float] | None = None,
    rebake: bool = True,
) -> dict[str, Any]:
    """Live pivot / weapon-grip / z-order / viewport tweak directly from UI -> rebuild!"""
    cfg = load_character_config(char_dir)
    if pivot_overrides is not None:
        po = cfg.setdefault("pivot_overrides", {})
        for k, v in pivot_overrides.items():
            if v is None:
                po.pop(k, None)
            else:
                po[k] = [round(float(v[0]), 2), round(float(v[1]), 2)]
    if weapon_patch is not None and cfg.get("weapon") is not None:
        for k, v in weapon_patch.items():
            cfg["weapon"][k] = float(v) if isinstance(v, (int, float)) else v
    if z_order is not None:
        zo = cfg.setdefault("z_order", {})
        for k, v in z_order.items():
            zo[k] = float(v)
    if viewport is not None and len(viewport) == 4:
        cfg["viewport"] = [float(v) for v in viewport]
    save_character_config(char_dir, cfg)
    return build_character(char_dir, bake=rebake, save_frames=rebake)


def add_review_flag(char_dir: Path, payload: dict[str, Any]) -> dict[str, Any]:
    """Save a spatial 'Flag for Agent' pin with auto-cropped zoomed PNG evidence."""
    flags = load_flags(char_dir)
    fid = f"flag_{len(flags) + 1:03d}"
    flags_dir = char_dir / "flags"
    flags_dir.mkdir(exist_ok=True)

    anim = str(payload.get("animation", "combat_reel"))
    frame = int(payload.get("frame", 0))
    bbox = payload.get("bbox_px")  # [x0, y0, x1, y1] in frame pixels
    crop_rel = None

    look = payload.get("look")  # a wardrobe's {"outfit", "head"}: its frames are that look's preview
    frames_dir = char_dir / "baked" / "looks" / look["outfit"] / look["head"] / "frames" if look else char_dir / "baked" / anim / "frames"
    frame_png = frames_dir / f"f_{frame:04d}.png"
    if frame_png.exists() and bbox and len(bbox) == 4:
        im = Image.open(frame_png).convert("RGBA")
        # Composite onto dark slate so zoomed crop is immediately legible to agents/humans.
        bg = Image.new("RGBA", im.size, (34, 38, 46, 255))
        bg.alpha_composite(im)
        x0, y0, x1, y1 = [int(round(v)) for v in bbox]
        pad = 20
        cx0 = max(0, min(x0, x1) - pad)
        cy0 = max(0, min(y0, y1) - pad)
        cx1 = min(im.width, max(x0, x1) + pad)
        cy1 = min(im.height, max(y0, y1) + pad)
        if cx1 > cx0 and cy1 > cy0:
            crop = bg.crop((cx0, cy0, cx1, cy1)).convert("RGB")
            crop_path = flags_dir / f"{fid}.png"
            crop.save(crop_path)
            crop_rel = f"flags/{fid}.png"

    entry = {
        "id": fid,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "animation": anim,
        "look": look,
        "frame": frame,
        "tag": str(payload.get("tag", "re-segment")),
        "part": payload.get("part"),
        "bbox_px": bbox,
        "source_bbox_px": payload.get("source_bbox_px"),
        "note": str(payload.get("note", "")).strip(),
        "crop": crop_rel,
        "resolved": False,
    }
    flags.append(entry)
    save_flags(char_dir, flags)

    # Refresh open_flags count in audit.json
    if (char_dir / "audit.json").exists():
        audit = json.loads((char_dir / "audit.json").read_text())
        open_n = sum(1 for f in flags if not f.get("resolved", False))
        audit["open_flags"] = open_n
        audit["total_flags"] = len(flags)
        if open_n > 0 and audit["status"] == "ok":
            audit["status"] = "warn"
        (char_dir / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    return entry


def set_flag_resolved(char_dir: Path, flag_id: str, resolved: bool = True) -> dict[str, Any]:
    flags = load_flags(char_dir)
    found = None
    for f in flags:
        if f.get("id") == flag_id:
            f["resolved"] = bool(resolved)
            found = f
            break
    if found is None:
        raise KeyError(f"unknown flag id '{flag_id}'")
    save_flags(char_dir, flags)
    if (char_dir / "audit.json").exists():
        audit = json.loads((char_dir / "audit.json").read_text())
        open_n = sum(1 for f in flags if not f.get("resolved", False))
        audit["open_flags"] = open_n
        audit["total_flags"] = len(flags)
        if open_n == 0 and not audit.get("orphan_islands") and not audit.get("viewport_outside") and not audit.get("folds"):
            audit["status"] = "ok"
        (char_dir / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    return found


def list_workspace_characters(workspace_dir: Path) -> list[dict[str, Any]]:
    chars = []
    if not workspace_dir.exists():
        return chars
    from .wardrobe import WARDROBE_FILE

    for sub in sorted(workspace_dir.iterdir()):
        if sub.is_dir() and (sub / WARDROBE_FILE).exists():
            chars.append(_wardrobe_entry(sub))
            continue
        if not sub.is_dir() or not (sub / "character.json").exists():
            continue
        cfg = load_character_config(sub)
        audit = json.loads((sub / "audit.json").read_text()) if (sub / "audit.json").exists() else {}
        flags = load_flags(sub)
        pose = load_pose(sub) if (sub / "pose.json").exists() else {}
        baked_frames_dir = sub / "baked/combat_reel/frames"
        frame_count = len(list(baked_frames_dir.glob("f_*.png"))) if baked_frames_dir.exists() else 0
        chars.append(
            {
                "id": sub.name,
                "kind": "character",
                "name": cfg.get("name", sub.name),
                "archetype": cfg.get("archetype", "melee"),
                "fps": cfg.get("fps", 12),
                "frame_count": frame_count,
                "config": cfg,
                "pose": pose,
                "audit": audit,
                "flags": flags,
                "parts": PART_NAMES,
            }
        )
    return chars


def _wardrobe_entry(wardrobe_dir: Path) -> dict[str, Any]:
    """A wardrobe on the Triage Wall: its looks' previews, and its base character's rig settings."""
    from .wardrobe import load_wardrobe, read_looks

    cfg = load_wardrobe(wardrobe_dir)
    base_dir = (wardrobe_dir / cfg["base"]).resolve()
    base_cfg = load_character_config(base_dir) if (base_dir / "character.json").exists() else {}
    return {
        "id": wardrobe_dir.name,
        "kind": "wardrobe",
        "name": wardrobe_dir.name,
        "archetype": f"wardrobe of {base_dir.name}",
        "base": base_dir.name,
        "fps": base_cfg.get("fps", 12),
        "frame_count": 0,
        "config": base_cfg,
        "pose": {},
        "audit": {},
        "flags": load_flags(wardrobe_dir),
        "parts": PART_NAMES,
        "looks": read_looks(wardrobe_dir, cfg),
    }
