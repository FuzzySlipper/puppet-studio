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
import shutil
import threading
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


def _mannequin_front(char_dir: Path, template: dict[str, Any], colours: dict[str, Any] | None = None):
    """The character's 3D mannequin from the front at eye level on the template's canvas:
    `(image, figure_mask, hand_mask)`, the masks boolean arrays the size of the image."""
    import numpy as np

    from .mannequin import mannequin_to_primitives
    from .orbit import ORBIT_PART_ID
    from .orbit_guide import DEFAULT_BACKDROP, make_ortho_camera, render_frame_analytic

    doc = json.loads((char_dir / "orbit" / "guide" / "mannequin.json").read_text())
    _, prims = mannequin_to_primitives(doc)
    width, height = (int(v) for v in template.get("size", (768, 1024)))
    y_min = min(
        float(p["center"][1] - p["radii"][1]) if p["kind"] == "ellipsoid"
        else min(float(p["a"][1]) - p["r0"], float(p["b"][1]) - p["r1"])
        for p in prims
    )
    y_max = max(
        float(p["center"][1] + p["radii"][1]) if p["kind"] == "ellipsoid"
        else max(float(p["a"][1]) + p["r0"], float(p["b"][1]) + p["r1"])
        for p in prims
    )
    if (width, height) == (832, 1216):
        fig_h = max(y_max - y_min, 0.2)
        ortho_scale = fig_h / 0.87
        target = np.array([0.0, 0.5 * (y_min + y_max), 0.0])
        cam = make_ortho_camera(0.0, 0.0, target, ortho_scale)
    else:
        # Head just under the top margin and feet near the bottom, as the template's own mannequin sits.
        px_per_m = 0.84 * height / max(y_max, 1e-3)
        ground_row = 0.92 * height
        target = np.array([0.0, (ground_row - 0.5 * height) / px_per_m, 0.0])
        cam = make_ortho_camera(0.0, 0.0, target, height / px_per_m)

    shaded, depth, part_id, _ = render_frame_analytic(prims, cam, height, lighting="even")
    palette = dict(template.get("colours", {}))
    palette.update(colours or {})

    def rgb(key: str) -> np.ndarray:
        return np.array(parse_colour(palette.get(key, "#b0a090")), dtype=np.float32)[:3]

    part_colour = {
        "head": rgb("head"), "torso": rgb("torso"),
        **{f"{part}_{side}": rgb(part) for part in ("upperarm", "forearm", "thigh", "shin") for side in ("l", "r")},
    }
    canvas = np.tile(np.array(DEFAULT_BACKDROP, dtype=np.float32), (height, height, 1))
    light = shaded[..., 0].astype(np.float32) / 255.0
    for name, pid in ORBIT_PART_ID.items():
        if name in part_colour:
            where = part_id == pid
            canvas[where] = part_colour[name] * (0.55 + 0.45 * light[where, None])
    hand_mask = np.zeros((height, height), dtype=bool)
    hands = [p for p in prims if p.get("hand")]
    if hands:
        _, hand_depth, hand_id, _ = render_frame_analytic(hands, cam, height, lighting="even")
        hand_mask = (hand_id > 0) & (hand_depth.astype(np.int16) >= depth.astype(np.int16) - 1)
        canvas[hand_mask] = rgb("skin") * (0.55 + 0.45 * light[hand_mask, None])
    x0 = (height - width) // 2
    image = Image.fromarray(canvas.clip(0, 255).astype(np.uint8), "RGB").crop((x0, 0, x0 + width, height))
    return image, (part_id > 0)[:, x0:x0 + width], hand_mask[:, x0:x0 + width]


def render_mannequin_3d(char_dir: Path, template: dict[str, Any], colours: dict[str, Any] | None = None) -> Image.Image:
    """The character's own 3D mannequin (`orbit/guide/mannequin.json`) seen from the front at eye
    level, in the template's region colours on its canvas, with the hands in skin colour.

    A draft painted over this has its limbs and hands where the orbit guide will have them, so
    the orbit only has to keep what the painting and the guide already agree on."""
    return _mannequin_front(char_dir, template, colours)[0]


def mannequin_hands_phrase(char_dir: Path) -> str | None:
    """Words for the hands the character's 3D mannequin has, or None when it has plain ones.

    A painting only matches the mannequin's hands if the prompt asks for the same hands, so the
    prompt takes its wording from the mannequin instead of from whoever is writing the subject."""
    path = char_dir / "orbit" / "guide" / "mannequin.json"
    if not path.exists():
        return None
    doc = json.loads(path.read_text())
    if doc.get("hands") != "relaxed":
        return None
    turn = float(doc.get("hand_turn_deg") or 0.0)
    line = "both hands empty and open, hanging straight in line with the forearms, fingers straight, slightly apart and pointing down"
    if turn < 20.0:
        return line + ", palms turned flat in toward the thighs so each hand is seen edge-on, thumbs pointing forward toward the viewer"
    if turn < 65.0:
        return line + (", palms turned in and half backward so the back of each hand half faces the viewer, "
                       "thumbs on the inner side nearest the thighs")
    return line + ", backs of the hands facing the viewer, thumbs pointing in toward the thighs"


def mannequin_agreement(char_dir: Path, painting: Path, template: dict[str, Any], overlay: Path | None = None) -> dict[str, Any]:
    """How well a front painting sits on the character's 3D mannequin, each figure from 0 to 1.

    `figure` is the overlap of the two outlines; `hand_r` and `hand_l` the same inside a box
    round each mannequin hand. `overlay` gets the painting with the mannequin's outline drawn
    on it (cyan, hands yellow), for looking at before the orbit is run."""
    import numpy as np
    from scipy.ndimage import binary_dilation, binary_erosion

    _, figure, hands = _mannequin_front(char_dir, template)
    im_rgba = Image.open(painting).convert("RGBA").resize((figure.shape[1], figure.shape[0]), Image.LANCZOS)
    rgba_arr = np.asarray(im_rgba)
    if (rgba_arr[..., 3] < 20).mean() > 0.05:
        paint = rgba_arr[..., 3] > 20
        bg = Image.new("RGBA", im_rgba.size, (48, 52, 59, 255))
        bg.alpha_composite(im_rgba)
        art = np.asarray(bg.convert("RGB")).astype(np.int32)
    else:
        im_rgb = im_rgba.convert("RGB")
        art = np.asarray(im_rgb).astype(np.int32)
        border_px = np.concatenate([art[0], art[-1], art[:, 0], art[:, -1]], axis=0)
        med = np.median(border_px, axis=0)
        if med[1] > med[0] * 1.15 + 20 and med[1] > med[2] * 1.15 + 20:
            paint = ~((art[..., 1] > art[..., 0] * 1.15 + 20) & (art[..., 1] > art[..., 2] * 1.15 + 20))
        else:
            from .segment import border_chroma_key

            keyed = border_chroma_key(im_rgba)
            paint = np.asarray(keyed)[..., 3] > 20

    def overlap(a: np.ndarray, b: np.ndarray) -> float:
        return round(float((a & b).sum()) / max(1, int((a | b).sum())), 3)

    out: dict[str, Any] = {"figure": overlap(figure, paint)}
    mid = figure.shape[1] // 2
    for name, cols in (("hand_r", slice(0, mid)), ("hand_l", slice(mid, None))):   # the figure's right is the image's left
        side = np.zeros_like(hands)
        side[:, cols] = hands[:, cols]
        if not side.any():
            continue
        ys, xs = np.nonzero(side)
        pad = max(8, int(0.5 * (ys.max() - ys.min())))
        box = (slice(max(0, ys.min() - pad // 2), ys.max() + pad), slice(max(0, xs.min() - pad), xs.max() + pad))
        out[name] = overlap(figure[box], paint[box])
    if "hand_r" in out and "hand_l" in out:
        out["hands"] = round(0.5 * (out["hand_r"] + out["hand_l"]), 3)
    if overlay is not None:
        shown = art.astype(np.uint8).copy()
        shown[figure & ~binary_erosion(figure, iterations=2)] = (0, 255, 255)
        shown[binary_dilation(hands) & ~binary_erosion(hands)] = (255, 235, 0)
        Image.fromarray(shown, "RGB").save(overlay)
        out["overlay"] = str(overlay)
    return out


def pick_source(char_dir: Path, seed: int) -> dict[str, Any]:
    """Make one draft the character's source painting: `source.png`, and `picked_seed` in generation.json.

    For a character whose painting feeds the orbit and never becomes a 2D rig; `pick_character`
    is the pick that also measures and builds one."""
    record_path = char_dir / "generation.json"
    record = json.loads(record_path.read_text())
    rel = record.get("candidates", {}).get(str(seed))
    if rel is None or not (char_dir / rel).exists():
        raise ValueError(f"{char_dir.name} has no draft painted with seed {seed}")
    shutil.copy2(char_dir / rel, char_dir / "source.png")
    record["picked_seed"] = int(seed)
    out: dict[str, Any] = {"status": "ok", "picked_seed": int(seed), "source": str(char_dir / "source.png")}
    if (char_dir / "orbit" / "guide" / "mannequin.json").exists():
        # What the orbit is about to be asked to reconcile: the painting against the guide's mannequin.
        template = load_template(record["template"]["id"])
        if record.get("template", {}).get("size"):
            template = {**template, "size": record["template"]["size"]}
        out["agreement"] = mannequin_agreement(char_dir, char_dir / "source.png", template, char_dir / "reference_check.png")
        record["agreement"] = {k: v for k, v in out["agreement"].items() if k != "overlay"}
    record_path.write_text(json.dumps(record, indent=2) + "\n")
    return out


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
    made_from: int | None = None,
    strength: float | None = None,
    note: str | None = None,
    preview: bool = False,
    over_mannequin: bool = False,
    denoise: float | None = None,
) -> dict[str, Any]:
    """Paint one round of drafts, one per seed (and per weapon seed), and record it in generation.json.

    The first round paints over the template's mannequin, or with `over_mannequin` over the
    character's own 3D mannequin seen from the front (`render_mannequin_3d`). A round `made_from` a draft paints over
    that draft's painting at `strength` (how far it may move away: 0.3 keeps it close, 0.7 loosely),
    which is how a round follows the draft Patch picked on the review page.
    """
    char_dir.mkdir(parents=True, exist_ok=True)
    template = load_template(template_id)
    style = load_style(style_name)
    mannequin = char_dir / "mannequin.png"
    (render_mannequin_3d(char_dir, template, colours) if over_mannequin else render_mannequin(template, colours)).save(mannequin)
    hands_phrase = mannequin_hands_phrase(char_dir) if over_mannequin else None
    if hands_phrase:
        # The prompt describes the hands the mannequin has, so the two cannot ask for different ones.
        template = {**template, "hands": {"armed": hands_phrase, "unarmed": hands_phrase}}

    record_path = char_dir / "generation.json"
    record = json.loads(record_path.read_text()) if record_path.exists() else {}
    # A later round of an armed character keeps its fists without naming the weapon again.
    prompt = compose_prompt(template, style, subject, armed=weapon is not None or bool(record.get("weapon")))
    used = {s: r["round"] for r in rounds(record) for s in r["seeds"]}
    for seed in seeds:
        if seed in used:
            raise ValueError(f"Seed {seed} already names a draft (round {used[seed]}) of {char_dir.name}; "
                             "each draft has its own seed, so pass new ones or --count N.")
    if made_from is not None and str(made_from) not in record.get("candidates", {}):
        raise ValueError(f"{char_dir.name} has no draft painted with seed {made_from} "
                         f"(pruned drafts come back with `generate {char_dir} --from-record`).")
    round_entry = {
        "round": len(rounds(record)) + 1,
        # The template this round painted over (a later round may follow a changed template).
        "template": {"id": template_id, "template_sha": _sha(Path(template["dir"]) / "template.json"),
                     "pose_sha": _sha(Path(template["dir"]) / "pose.json")},
        "from": made_from,
        "strength": strength if made_from is not None else None,
        # How strongly a first round repaints the mannequin: a view template can hold its pose firmer.
        "denoise": float(denoise if denoise is not None else template.get("denoise", style["denoise"])),
        "subject": subject,
        "prompt": prompt,
        "seeds": list(seeds),
        "note": note or "",
        # What the round was painted over: the template's flat mannequin, or the character's own 3D one.
        "over": "mannequin-3d" if over_mannequin else "template",
    }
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
    painted = paint_round(char_dir, record, round_entry, host)
    if over_mannequin:
        # How well each draft sits on the mannequin it was painted over, hands included.
        round_entry["agreement"] = {
            str(seed): mannequin_agreement(char_dir, char_dir / rel, template) for seed, rel in painted.items()
        }

    weapon_block = None
    if weapon:
        silhouette, grip, _ = weapon_silhouette(weapon["kind"], weapon.get("colours"))
        path = char_dir / "weapon-silhouette.png"
        silhouette.save(path)
        spec_all = json.loads((TEMPLATES_DIR / "weapons.json").read_text())
        weapon_prompt = " ".join(p for p in (style.get("prefix", ""), spec_all["prompt"].format(subject=weapon["subject"]),
                                             style.get("suffix", "")) if p)
        weapon_block = dict(record.get("weapon", {}))
        weapon_block.update({"kind": weapon["kind"], "subject": weapon["subject"], "colours": weapon.get("colours", {}),
                             "prompt": weapon_prompt, "grip_canvas": [round(grip[0], 1), round(grip[1], 1)]})
        weapon_candidates = weapon_block.setdefault("candidates", {})
        remote_w = comfy.upload(host, path)
        for seed in weapon.get("seeds", seeds):
            out = char_dir / "candidates" / f"weapon-seed-{seed}.png"
            comfy.run(host, comfy.img2img_graph(style, remote_w, weapon_prompt, seed,
                                                float(style.get("weapon_denoise", style["denoise"]))), out)
            weapon_candidates[str(seed)] = str(out.relative_to(char_dir))

    # Painting takes minutes; Patch may mark drafts on the review page meanwhile, so add this
    # round to the record as it is now rather than writing back the copy read before painting.
    fresh = json.loads(record_path.read_text()) if record_path.exists() else {}
    fresh_rounds = rounds(fresh)
    fresh.update({k: record[k] for k in ("spec", "name", "template", "style", "subject", "colours", "prompt", "host")})
    fresh.setdefault("candidates", {}).update(painted)
    if weapon_block is not None:
        fresh["weapon"] = weapon_block
    round_entry["round"] = len(fresh_rounds) + 1
    fresh["rounds"] = fresh_rounds + [round_entry]
    record_path.write_text(json.dumps(fresh, indent=2) + "\n")
    if preview:
        preview_drafts(char_dir, seeds)
    return json.loads(record_path.read_text())


def paint_round(char_dir: Path, record: dict[str, Any], round_entry: dict[str, Any], host: str) -> dict[str, str]:
    """Paint a round's seeds over the mannequin (or the draft it is made from); returns seed -> painting."""
    style = record["style"]
    if round_entry.get("from") is None:
        init, denoise = char_dir / "mannequin.png", float(round_entry.get("denoise", style["denoise"]))
    else:
        init = char_dir / record["candidates"][str(round_entry["from"])]
        denoise = float(round_entry["strength"])
    remote = comfy.upload(host, init)
    painted = {}
    for seed in round_entry["seeds"]:
        out = char_dir / "candidates" / f"seed-{seed}.png"
        comfy.run(host, comfy.img2img_graph(style, remote, round_entry["prompt"], seed, denoise), out)
        painted[str(seed)] = str(out.relative_to(char_dir))
    return painted


# --- Draft rounds and their review -----------------------------------------------------------

MARKS = ("good", "maybe", "bad")
# The review page saves verdicts from several request threads; each one reads, changes and
# writes generation.json, so they take turns.
RECORD_LOCK = threading.Lock()
PREVIEW_DIR = "candidates/previews"
PREVIEW_HEIGHT = 288
FROM_STRENGTH = 0.5


def rounds(record: dict[str, Any]) -> list[dict[str, Any]]:
    """The record's rounds of drafts, oldest first. A record from before rounds were kept is one
    round of every seed it painted (kept and pruned)."""
    if "rounds" in record:
        return record["rounds"]
    seeds = sorted({int(s) for s in record.get("candidates", {})} | set(record.get("pruned", {}).get("figure", [])))
    if not seeds:
        return []
    return [{"round": 1, "from": None, "strength": None, "subject": record.get("subject", ""),
             "prompt": record.get("prompt", ""), "seeds": seeds, "note": ""}]


def next_seeds(record: dict[str, Any], count: int) -> list[int]:
    """`count` seeds after every seed the record has used."""
    used = [s for r in rounds(record) for s in r["seeds"]]
    start = max(used) + 1 if used else 1001
    return list(range(start, start + count))


def chosen_seed(record: dict[str, Any]) -> int | None:
    """The draft Patch picked most recently on the review page (newest round with a pick)."""
    for entry in reversed(rounds(record)):
        chosen = entry.get("review", {}).get("chosen")
        if chosen is not None:
            return int(chosen)
    return None


def _round_of(record: dict[str, Any], seed: int) -> dict[str, Any]:
    for entry in rounds(record):
        if seed in entry["seeds"]:
            return entry
    raise ValueError(f"No draft with seed {seed}")


def review_draft(char_dir: Path, seed: int, mark: str | None = None, note: str | None = None,
                 chosen: bool | None = None) -> dict[str, Any]:
    """Record Patch's verdict on one draft: a mark (good/maybe/bad, "" clears it), a note, and
    whether it is the round's pick (one per round). Returns the round's review."""
    with RECORD_LOCK:
        return _review_draft(char_dir, seed, mark, note, chosen)


def _review_draft(char_dir: Path, seed: int, mark: str | None, note: str | None, chosen: bool | None) -> dict[str, Any]:
    record_path = char_dir / "generation.json"
    record = json.loads(record_path.read_text())
    record["rounds"] = rounds(record)
    entry = _round_of(record, seed)
    review = entry.setdefault("review", {})
    key = str(seed)
    if mark is not None:
        if mark and mark not in MARKS:
            raise ValueError(f"A mark is one of {', '.join(MARKS)} (or empty to clear it), not '{mark}'")
        marks = review.setdefault("marks", {})
        if mark:
            marks[key] = mark
        else:
            marks.pop(key, None)
    if note is not None:
        notes = review.setdefault("notes", {})
        if note.strip():
            notes[key] = note.strip()
        else:
            notes.pop(key, None)
    if chosen is not None:
        if chosen:
            review["chosen"] = seed
            review.pop("closed", None)
        elif review.get("chosen") == seed:
            review["chosen"] = None
    record_path.write_text(json.dumps(record, indent=2) + "\n")
    return review


def note_round(char_dir: Path, round_number: int, note: str) -> dict[str, Any]:
    """Patch's note on a whole round: what the next round should change."""
    def change(review: dict[str, Any]) -> None:
        if note.strip():
            review["note"] = note.strip()
        else:
            review.pop("note", None)
    return _change_round(char_dir, round_number, change)


def close_round(char_dir: Path, round_number: int, closed: bool = True) -> dict[str, Any]:
    """Patch is done with a round without picking any of it: the next round starts from the
    template again, following the round's notes. A closed round can be opened again."""
    def change(review: dict[str, Any]) -> None:
        if closed:
            if review.get("chosen") is not None:
                raise ValueError(f"Round {round_number} has a pick ({review['chosen']}); unpick it to close the round without one")
            review["closed"] = True
        else:
            review.pop("closed", None)
    return _change_round(char_dir, round_number, change)


def _change_round(char_dir: Path, round_number: int, change) -> dict[str, Any]:
    with RECORD_LOCK:
        record_path = char_dir / "generation.json"
        record = json.loads(record_path.read_text())
        record["rounds"] = rounds(record)
        entry = next((r for r in record["rounds"] if r["round"] == round_number), None)
        if entry is None:
            raise ValueError(f"{char_dir.name} has no round {round_number}")
        change(entry.setdefault("review", {}))
        record_path.write_text(json.dumps(record, indent=2) + "\n")
        return entry["review"]


def drafts_summary(char_dir: Path) -> dict[str, Any]:
    """Every round with its drafts and Patch's verdicts: what the review page shows and an agent reads back."""
    record = json.loads((char_dir / "generation.json").read_text())
    candidates = record.get("candidates", {})
    picked_seed = (record.get("picked") or {}).get("seed")
    out_rounds = []
    for entry in rounds(record):
        review = entry.get("review", {})
        drafts = []
        for seed in entry["seeds"]:
            key = str(seed)
            preview = char_dir / PREVIEW_DIR / f"seed-{seed}.webp"
            image = candidates.get(key)
            drafts.append({
                "seed": seed,
                # None once pruned (or never copied here): `generate --from-record` paints it again.
                "image": image if image and (char_dir / image).is_file() else None,
                "preview": str(preview.relative_to(char_dir)) if preview.exists() else None,
                "audit": entry.get("audits", {}).get(key),
                "mark": review.get("marks", {}).get(key),
                "note": review.get("notes", {}).get(key, ""),
                "chosen": review.get("chosen") == seed,
            })
        out_rounds.append({
            "round": entry["round"],
            "from": entry.get("from"),
            "strength": entry.get("strength"),
            "subject": entry.get("subject", ""),
            "note": entry.get("note", ""),
            "drafts": drafts,
            "chosen": review.get("chosen"),
            "closed": bool(review.get("closed")),
            "review_note": review.get("note", ""),
            "built": picked_seed if picked_seed in entry["seeds"] else None,
        })
    latest = out_rounds[-1] if out_rounds else None
    return {
        "id": char_dir.name,
        "name": record.get("name", char_dir.name),
        "template": record.get("template", {}).get("id"),
        "rounds": out_rounds,
        "chosen": chosen_seed(record),
        "picked": picked_seed,
        # Nothing waits on Patch once the newest round has a pick, a built rig, or he closed it.
        "settled": latest is None or latest["chosen"] is not None or latest["built"] is not None or latest["closed"],
    }


def _trial_build(char_dir: Path, seed: int, weapon_seed: int | None, smear: bool = False,
                 frames_to: Path | None = None) -> dict[str, Any]:
    """Build candidate `seed` in a scratch copy of the character (the folder is not changed) and
    return its audit; with `frames_to`, keep its combat reel there as an animated preview."""
    import shutil
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        trial = Path(tmp) / char_dir.name
        trial.mkdir()
        record = json.loads((char_dir / "generation.json").read_text())
        if smear:
            # A draft has no See-through layers yet: preview it with the smear backfill (no GPU).
            record.get("fixes", {}).pop("backfill", None)
        (trial / "generation.json").write_text(json.dumps(record))
        shutil.copytree(char_dir / "candidates", trial / "candidates", ignore=shutil.ignore_patterns("previews"))
        audit = pick_character(trial, seed, weapon_seed)
        if frames_to is not None:
            if (trial / "facings").is_dir():
                # A turnaround: every facing walking, side by side.
                facing_frames = [sorted((d / "baked" / "walk" / "frames").glob("f_*.png"))
                                 for d in sorted((trial / "facings").iterdir(), key=_facing_order(trial))]
                count = min(len(f) for f in facing_frames) if facing_frames else 0
                if count:
                    joined = Path(tmp) / "joined"
                    joined.mkdir()
                    for i in range(count):
                        cells = [Image.open(f[i]).convert("RGBA") for f in facing_frames]
                        frame = Image.new("RGBA", (sum(c.width for c in cells), max(c.height for c in cells)))
                        x = 0
                        for c in cells:
                            frame.alpha_composite(c, (x, 0))
                            x += c.width
                        frame.save(joined / f"f_{i:04d}.png")
                    save_preview(sorted(joined.glob("f_*.png")), frames_to, fps=12)
            else:
                frames = sorted((trial / "baked" / "combat_reel" / "frames").glob("f_*.png"))
                if frames:
                    save_preview(frames, frames_to, fps=int(audit.get("fps", 12) or 12))
    return audit


def _facing_order(char_dir: Path):
    """Sort key: a turnaround's facings in the template's order."""
    record = json.loads((char_dir / "generation.json").read_text())
    ids = [f["id"] for f in load_template(record["template"]["id"])["turnaround"]["facings"]]
    return lambda d: ids.index(d.name) if d.name in ids else len(ids)


def save_preview(frames: list[Path], out: Path, fps: int = 12) -> None:
    """An animated WebP of `frames`, PREVIEW_HEIGHT tall, cropped to what the figure ever covers."""
    images = [Image.open(f).convert("RGBA") for f in frames]
    box = None
    for img in images:
        b = img.getbbox()
        if b:
            box = b if box is None else (min(box[0], b[0]), min(box[1], b[1]), max(box[2], b[2]), max(box[3], b[3]))
    if box is not None:
        images = [img.crop(box) for img in images]
    scale = PREVIEW_HEIGHT / images[0].height
    size = (max(1, round(images[0].width * scale)), PREVIEW_HEIGHT)
    images = [img.resize(size, Image.LANCZOS) for img in images]
    out.parent.mkdir(parents=True, exist_ok=True)
    images[0].save(out, save_all=True, append_images=images[1:], duration=round(1000 / fps), loop=0,
                   quality=80, method=4)


def preview_drafts(char_dir: Path, seeds: list[int] | None = None) -> dict[str, Any]:
    """Rig and animate each draft roughly (measured joints, smear backfill) so it can be judged
    moving; keeps candidates/previews/seed-N.webp and each draft's audit in its round."""
    record_path = char_dir / "generation.json"
    record = json.loads(record_path.read_text())
    weapon = record.get("weapon", {})
    weapon_seed = (record.get("picked") or {}).get("weapon_seed")
    if weapon_seed is None and weapon.get("candidates"):
        weapon_seed = int(sorted(weapon["candidates"], key=int)[0])
    todo = seeds if seeds is not None else [int(s) for s in record.get("candidates", {})]
    audits = {}
    for seed in todo:
        audit = _trial_build(char_dir, seed, weapon_seed, smear=True,
                             frames_to=char_dir / PREVIEW_DIR / f"seed-{seed}.webp")
        audits[str(seed)] = {"status": audit["status"],
                             "warnings": sorted(w.split(":")[0] for w in audit["assertions"]["warnings"]),
                             "orphan_islands": len(audit.get("orphan_islands", []))}
    record = json.loads(record_path.read_text())  # as it is now: Patch may have marked drafts meanwhile
    record["rounds"] = rounds(record)
    for entry in record["rounds"]:
        for seed in entry["seeds"]:
            if str(seed) in audits:
                entry.setdefault("audits", {})[str(seed)] = audits[str(seed)]
    record_path.write_text(json.dumps(record, indent=2) + "\n")
    return audits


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
    record = json.loads((char_dir / "generation.json").read_text())
    rows = []
    for seed in sorted(record["candidates"], key=int):
        audit = _trial_build(char_dir, int(seed), weapon_seed)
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
    if "turnaround" in template:
        audit = pick_turnaround(char_dir, record, template, candidate)
        record["picked"] = {"seed": seed, "weapon_seed": None}
        record_path.write_text(json.dumps(record, indent=2) + "\n")
        return audit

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


def pick_turnaround(char_dir: Path, record: dict[str, Any], template: dict[str, Any], sheet_path: Path) -> dict[str, Any]:
    """A turnaround painting cut into its facings (`facings/<id>/`), each a rig of its own seen
    from its facing's yaw, baked walking. Returns one audit for all of them."""
    import tempfile

    from .pipeline import bake_character, init_character
    from .skeleton import facing, pose_json

    turnaround = template["turnaround"]
    cw, ch = turnaround["cell"]
    facings = turnaround["facings"]
    sheet = Image.open(sheet_path).convert("RGB")
    if sheet.size != (cw * len(facings), ch):
        sheet = sheet.resize((cw * len(facings), ch), Image.LANCZOS)
    per_facing: dict[str, Any] = {}
    warnings: list[str] = []
    for i, f in enumerate(facings):
        fdir = char_dir / "facings" / f["id"]
        fdir.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory() as tmp:
            cell, pose = Path(tmp) / "cell.png", Path(tmp) / "pose.json"
            sheet.crop((i * cw, 0, (i + 1) * cw, ch)).save(cell)
            pose.write_text(json.dumps(pose_json(facing(template["skeleton"], f["yaw"]))))
            audit = init_character(
                fdir, cell, pose, name=f"{record['name']} ({f['id']})", archetype=template.get("archetype", "melee"),
                viewport=template.get("viewport"), bake_scale=template.get("bake_scale", 384.0 / 840.0),
                auto_heal=True, measure=True, template=record["template"]["id"],
                backfill=record.get("fixes", {}).get("backfill"), view_yaw=float(f["yaw"]),
            )
        bake_character(fdir, animation="walk", save_frames=True)
        per_facing[f["id"]] = {"status": audit["status"],
                               "warnings": sorted(w.split(":")[0] for w in audit["assertions"]["warnings"])}
        for w in audit["assertions"]["warnings"]:
            code, _, rest = w.partition(":")
            warnings.append(f"{code}: [{f['id']}]{rest}")
    order = {"ok": 0, "warn": 1, "error": 2}
    status = max((a["status"] for a in per_facing.values()), key=lambda s: order.get(s, 1))
    return {"status": status, "assertions": {"warnings": warnings}, "facings": per_facing, "orphan_islands": [], "checks": {}}


def rebuild_character(char_dir: Path) -> dict[str, Any]:
    """Rebuild the rig from generation.json alone: its picked seeds and recorded fixes. Byte-reproducible."""
    record = json.loads((char_dir / "generation.json").read_text())
    picked = record.get("picked")
    if not picked:
        raise ValueError(f"{char_dir / 'generation.json'} has no pick yet; run `puppet-studio pick {char_dir} --seed N`.")
    return pick_character(char_dir, int(picked["seed"]),
                          int(picked["weapon_seed"]) if picked.get("weapon_seed") is not None else None)


def regenerate_from_record(char_dir: Path, host: str) -> dict[str, Any]:
    """Paint every recorded draft again (kept and pruned), round by round, from generation.json's
    template, style, colours and each round's prompt. A round made from a draft is painted after it."""
    record_path = char_dir / "generation.json"
    record = json.loads(record_path.read_text())
    template = load_template(record["template"]["id"])
    style = record["style"]  # as recorded, even if styles/ has moved on
    render_mannequin(template, record.get("colours")).save(char_dir / "mannequin.png")
    record["rounds"] = rounds(record)
    for entry in record["rounds"]:
        # The prompt is composed again from the current template, so template fixes reach a repaint.
        entry["prompt"] = compose_prompt(template, style, entry["subject"], armed=bool(record.get("weapon")))
        record.setdefault("candidates", {}).update(paint_round(char_dir, record, entry, host))
    if record["rounds"]:
        record["prompt"] = record["rounds"][-1]["prompt"]

    if record.get("weapon"):
        block = record["weapon"]
        spec_all = json.loads((TEMPLATES_DIR / "weapons.json").read_text())
        block["prompt"] = " ".join(p for p in (style.get("prefix", ""), spec_all["prompt"].format(subject=block["subject"]),
                                               style.get("suffix", "")) if p)
        silhouette, _, _ = weapon_silhouette(block["kind"], block.get("colours"))
        path = char_dir / "weapon-silhouette.png"
        silhouette.save(path)
        remote_w = comfy.upload(host, path)
        seeds = sorted({int(s) for s in block.get("candidates", {})} | set(record.get("pruned", {}).get("weapon", [])))
        for seed in seeds:
            out = char_dir / "candidates" / f"weapon-seed-{seed}.png"
            comfy.run(host, comfy.img2img_graph(style, remote_w, block["prompt"], seed,
                                                float(style.get("weapon_denoise", style["denoise"]))), out)
            block.setdefault("candidates", {})[str(seed)] = str(out.relative_to(char_dir))
    record.pop("pruned", None)  # every seed is a candidate again
    record_path.write_text(json.dumps(record, indent=2) + "\n")
    return record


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
