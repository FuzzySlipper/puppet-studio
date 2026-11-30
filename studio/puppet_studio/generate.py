"""Generate candidate paintings from a template, then pick one into a measured, audited rig.

`generate_character` draws the template's mannequin in a character's colours,
asks ComfyUI (a style preset: models, LoRAs, sampler, prompt words) for one
img2img painting per seed, does the same for a weapon from a silhouette, and
records everything in the character's `generation.json`, so the run can be
repeated and reviewed. `pick_character` cuts out the chosen weapon (its grip
point comes from the silhouette), initialises the rig from the chosen
painting with the template's pose, measures it on the painting and builds it.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from . import REPO_ROOT, comfy
from .segment import border_chroma_key, key_green_pockets
from .templates import TEMPLATES_DIR, compose_prompt, load_template, parse_colour, render_mannequin

STYLES_DIR = REPO_ROOT / "styles"
WEAPON_COLOURS = {"blade": "#787c88", "handle": "#3c2c22", "guard": "#605040", "head": "#c8bea0"}


def load_style(style: str) -> dict[str, Any]:
    path = Path(style)
    if not path.exists():
        path = STYLES_DIR / f"{style}.json"
    if not path.exists():
        known = ", ".join(sorted(p.stem for p in STYLES_DIR.glob("*.json")))
        raise FileNotFoundError(f"No style '{style}' (a JSON file, or one of: {known})")
    return json.loads(path.read_text())


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def weapon_silhouette(kind: str, colours: dict[str, str] | None = None) -> tuple[Image.Image, tuple[float, float], dict[str, Any]]:
    """A flat silhouette of `kind` on green, upright, and the canvas point where the fist closes on it."""
    spec_all = json.loads((TEMPLATES_DIR / "weapons.json").read_text())
    if kind not in spec_all["kinds"]:
        raise KeyError(f"No weapon kind '{kind}'; kinds: {', '.join(sorted(spec_all['kinds']))}")
    spec = spec_all["kinds"][kind]
    palette = {k: parse_colour(v) for k, v in {**WEAPON_COLOURS, **(colours or {})}.items()}
    w, h = spec_all["canvas"]
    img = Image.new("RGB", (w, h), (0, 255, 0))
    d = ImageDraw.Draw(img)
    ink = (28, 22, 18)
    cx = w // 2
    if "blade" in spec:
        half, tip, guard_y = spec["blade"]
        gw, gt = spec["guard"]
        hw, top, bottom = spec["handle"]
        d.polygon([(cx, tip), (cx + half, tip + 90), (cx + half, guard_y), (cx - half, guard_y), (cx - half, tip + 90)],
                  fill=palette["blade"], outline=ink)
        d.rectangle([cx - gw, guard_y, cx + gw, guard_y + gt], fill=palette["guard"], outline=ink, width=5)
        d.rectangle([cx - hw, top, cx + hw, bottom], fill=palette["handle"], outline=ink, width=5)
        p = spec["pommel"]
        d.ellipse([cx - p, bottom - 10, cx + p, bottom + p + 10], fill=palette["guard"], outline=ink, width=5)
        grip = (cx, top + (bottom - top) * spec["grip"])
    else:
        hw, top, bottom = spec["shaft"]
        d.rectangle([cx - hw, top, cx + hw, bottom], fill=palette["handle"], outline=ink, width=5)
        head_half, head_top, head_bottom = spec["head"]
        if kind == "axe":
            d.polygon([(cx, head_top), (cx + head_half, head_top - 20), (cx + head_half, head_bottom + 20), (cx, head_bottom)],
                      fill=palette["blade"], outline=ink)
        else:
            d.ellipse([cx - head_half, head_top, cx + head_half, head_bottom], fill=palette["head"], outline=ink, width=6)
        grip = (cx, top + (bottom - top) * spec["grip"])
    return img, grip, spec


def generate_character(
    char_dir: Path,
    template_id: str,
    style_name: str,
    subject: str,
    seeds: list[int],
    host: str,
    colours: dict[str, str] | None = None,
    name: str | None = None,
    weapon: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Paint one candidate per seed (and per weapon seed) and write generation.json."""
    char_dir.mkdir(parents=True, exist_ok=True)
    template = load_template(template_id)
    style = load_style(style_name)
    prompt = compose_prompt(template, style, subject, armed=weapon is not None)
    mannequin = char_dir / "mannequin.png"
    render_mannequin(template, colours).save(mannequin)

    record_path = char_dir / "generation.json"
    record = json.loads(record_path.read_text()) if record_path.exists() else {}
    record.update({
        "spec": "puppet-generation/1",
        "name": name or record.get("name") or char_dir.name,
        "template": {"id": template_id, "template_sha": _sha(Path(template["dir"]) / "template.json"),
                     "pose_sha": _sha(Path(template["dir"]) / "pose.json")},
        "style": style,
        "subject": subject,
        "colours": colours or {},
        "prompt": prompt,
        "host": host,
    })
    candidates = record.setdefault("candidates", {})
    remote = comfy.upload(host, mannequin)
    for seed in seeds:
        out = char_dir / "candidates" / f"seed-{seed}.png"
        comfy.run(host, comfy.img2img_graph(style, remote, prompt, seed, float(style["denoise"])), out)
        candidates[str(seed)] = str(out.relative_to(char_dir))

    if weapon:
        silhouette, grip, _ = weapon_silhouette(weapon["kind"], weapon.get("colours"))
        path = char_dir / "weapon-silhouette.png"
        silhouette.save(path)
        spec_all = json.loads((TEMPLATES_DIR / "weapons.json").read_text())
        weapon_prompt = " ".join(p for p in (style.get("prefix", ""), spec_all["prompt"].format(subject=weapon["subject"]),
                                             style.get("suffix", "")) if p)
        block = record.setdefault("weapon", {})
        block.update({"kind": weapon["kind"], "subject": weapon["subject"], "colours": weapon.get("colours", {}),
                      "prompt": weapon_prompt, "grip_canvas": [round(grip[0], 1), round(grip[1], 1)]})
        weapon_candidates = block.setdefault("candidates", {})
        remote_w = comfy.upload(host, path)
        for seed in weapon.get("seeds", seeds):
            out = char_dir / "candidates" / f"weapon-seed-{seed}.png"
            comfy.run(host, comfy.img2img_graph(style, remote_w, weapon_prompt, seed,
                                                float(style.get("weapon_denoise", style["denoise"]))), out)
            weapon_candidates[str(seed)] = str(out.relative_to(char_dir))

    record_path.write_text(json.dumps(record, indent=2) + "\n")
    return record


def cut_out_weapon(candidate: Path, grip_canvas: list[float], height: int, out: Path) -> dict[str, float]:
    """Key and crop a weapon painting to `height` px; returns grip_x/grip_y where the fist closes on it."""
    rgba = key_green_pockets(border_chroma_key(Image.open(candidate)))
    x0, y0, x1, y1 = rgba.getbbox()
    cropped = rgba.crop((x0, y0, x1, y1))
    scale = height / cropped.height
    width = max(1, round(cropped.width * scale))
    cropped = cropped.resize((width, height), Image.LANCZOS)
    padded = Image.new("RGBA", (width + 2, height + 2), (0, 0, 0, 0))
    padded.alpha_composite(cropped, (1, 1))
    out.parent.mkdir(parents=True, exist_ok=True)
    padded.save(out)
    gx = (1 + (grip_canvas[0] - x0) * scale) / padded.width
    gy = (1 + (grip_canvas[1] - y0) * scale) / padded.height
    return {"grip_x": round(float(np.clip(gx, 0, 1)), 4), "grip_y": round(float(np.clip(gy, 0, 1)), 4)}


def score_candidates(char_dir: Path, weapon_seed: int | None = None) -> list[dict[str, Any]]:
    """Build every candidate in a scratch copy and audit it; writes candidates/score.json, best first.

    The character folder is not changed. Candidates rank by fewest rig warnings, then by the worst
    limb bleed share and limb contact ratio (lower is better).
    """
    import shutil
    import tempfile

    record = json.loads((char_dir / "generation.json").read_text())
    rows = []
    for seed in sorted(record["candidates"], key=int):
        with tempfile.TemporaryDirectory() as tmp:
            trial = Path(tmp) / char_dir.name
            trial.mkdir()
            shutil.copy(char_dir / "generation.json", trial / "generation.json")
            shutil.copytree(char_dir / "candidates", trial / "candidates")
            audit = pick_character(trial, int(seed), weapon_seed)
        checks = audit.get("checks", {})
        codes = sorted(w.split(":")[0] for w in audit["assertions"]["warnings"])
        rows.append({
            "seed": int(seed),
            "status": audit["status"],
            "warnings": codes,
            "orphan_islands": len(audit.get("orphan_islands", [])),
            "max_bleed_share": max((v["share"] for v in checks.get("bleed", {}).values()), default=0.0),
            "max_contact_ratio": max((v["ratio"] for v in checks.get("contact", {}).values()), default=0.0),
            "grip": checks.get("grip", {}).get("source"),
        })
    rows.sort(key=lambda r: (len(r["warnings"]), r["orphan_islands"], r["max_bleed_share"], r["max_contact_ratio"]))
    (char_dir / "candidates" / "score.json").write_text(json.dumps(rows, indent=2) + "\n")
    return rows


def pick_character(
    char_dir: Path,
    seed: int,
    weapon_seed: int | None = None,
    weapon_scale: float = 0.95,
    pivots: dict[str, list[float]] | None = None,
) -> dict[str, Any]:
    """Build the rig from candidate `seed` (and weapon `weapon_seed`): init, measure, build and audit.

    `pivots` are joint fixes (pose pixels) kept in generation.json "fixes" so every rebuild applies them.
    """
    from .pipeline import build_character, init_character

    record_path = char_dir / "generation.json"
    record = json.loads(record_path.read_text())
    if pivots:
        record.setdefault("fixes", {}).setdefault("pivot_overrides", {}).update(pivots)
    fixes = record.get("fixes", {}).get("pivot_overrides", {})
    template = load_template(record["template"]["id"])
    candidate = char_dir / record["candidates"][str(seed)]

    weapon_cfg = None
    if weapon_seed is not None:
        block = record["weapon"]
        spec = json.loads((TEMPLATES_DIR / "weapons.json").read_text())["kinds"][block["kind"]]
        asset = char_dir / "assets" / f"weapon_{block['kind']}.png"
        grip = cut_out_weapon(char_dir / block["candidates"][str(weapon_seed)], block["grip_canvas"], spec["height"], asset)
        weapon_cfg = {"file": str(asset), **grip, "scale": weapon_scale}

    pose_file = Path(template["dir"]) / "pose.json"
    init_character(
        char_dir, candidate, pose_file,
        name=record["name"], archetype=template.get("archetype", "melee"), weapon=weapon_cfg,
        viewport=template.get("viewport"), bake_scale=template.get("bake_scale", 384.0 / 840.0),
        auto_heal=True, measure=True, template=record["template"]["id"], pivot_overrides=fixes,
        backfill=record.get("fixes", {}).get("backfill"),
    )
    audit = build_character(char_dir, bake=True, save_frames=True)
    record["picked"] = {"seed": seed, "weapon_seed": weapon_seed}
    record_path.write_text(json.dumps(record, indent=2) + "\n")
    return audit


def rebuild_character(char_dir: Path) -> dict[str, Any]:
    """Rebuild the rig from generation.json alone: its picked seeds and recorded fixes. Byte-reproducible."""
    record = json.loads((char_dir / "generation.json").read_text())
    picked = record.get("picked")
    if not picked:
        raise ValueError(f"{char_dir / 'generation.json'} has no pick yet; run `puppet-studio pick {char_dir} --seed N`.")
    return pick_character(char_dir, int(picked["seed"]),
                          int(picked["weapon_seed"]) if picked.get("weapon_seed") is not None else None)


def regenerate_from_record(char_dir: Path, host: str) -> dict[str, Any]:
    """Paint every recorded seed again (kept and pruned) from generation.json's template, style, subject and colours."""
    record = json.loads((char_dir / "generation.json").read_text())
    pruned = record.get("pruned", {})
    seeds = sorted({int(s) for s in record.get("candidates", {})} | set(pruned.get("figure", [])))
    weapon = None
    if record.get("weapon"):
        block = record["weapon"]
        weapon_seeds = sorted({int(s) for s in block.get("candidates", {})} | set(pruned.get("weapon", [])))
        weapon = {"kind": block["kind"], "subject": block["subject"], "colours": block.get("colours", {}), "seeds": weapon_seeds}
    style = record["style"]
    style_path = char_dir / ".style.json"
    style_path.write_text(json.dumps(style))  # the recorded style, even if styles/ has moved on
    try:
        result = generate_character(char_dir, record["template"]["id"], str(style_path), record["subject"], seeds, host,
                                    colours=record.get("colours"), name=record.get("name"), weapon=weapon)
    finally:
        style_path.unlink(missing_ok=True)
    result.pop("pruned", None)  # every seed is a candidate again
    (char_dir / "generation.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def prune_candidates(char_dir: Path) -> list[str]:
    """Delete candidates that weren't picked; generation.json keeps their seeds under "pruned"."""
    record_path = char_dir / "generation.json"
    record = json.loads(record_path.read_text())
    picked = record.get("picked", {})
    removed = []
    for key, table, keep in (("figure", record.get("candidates", {}), picked.get("seed")),
                             ("weapon", record.get("weapon", {}).get("candidates", {}), picked.get("weapon_seed"))):
        for seed in list(table):
            if keep is None or int(seed) != int(keep):
                (char_dir / table.pop(seed)).unlink(missing_ok=True)
                record.setdefault("pruned", {}).setdefault(key, []).append(int(seed))
                removed.append(f"{key}:{seed}")
    record_path.write_text(json.dumps(record, indent=2) + "\n")
    return removed
