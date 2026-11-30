"""Wardrobes: one base body rig dressed in swappable outfit and head layers.

A wardrobe folder holds `wardrobe.json` (spec `puppet-wardrobe/1`):

    {
      "spec": "puppet-wardrobe/1",
      "base": "../adventurer_m",            # a picked character (pose.json, part_labels.png)
      "body": "man",                        # how prompts name the body
      "outfits": {"plate": {"description": "...", "seed": 4600, "paired": ["../adventurer_f"]}, ...},
      "heads": {"braided": {"description": "...", "seed": 4400}, ...}
    }

and, for every entry, the paintings it was cut from: `outfits/<id>.png` (the
base painting dressed by a Qwen-Image edit, head kept by mask),
`skin/<id>.png` (that painting with bare skin recoloured magenta) and
`heads/<id>.png` (the base painting with a new head). Each painting has the
edit's `.json` record beside it (prompt, seed, inputs). `wardrobe outfit` and
`wardrobe head` paint them through ComfyUI; everything after is local and
reproducible from the paintings.

`build_wardrobe` cuts the layers (into `build/layers/`) and compiles one `.clm`
holding the base and every layer, with params `outfit` (0 = none, then 1, 2,
... in `wardrobe.json` order) and `head` (0 = the base's own head):

- An outfit layer is the dressed painting minus its bare skin and the head, cut
  along the base's own part labels, so a sleeve rides the arm it was painted
  on; pixels past the base's silhouette (a robe's hem) join the nearest part.
- An outfit's cut-away marks base pixels the outfit removed (a fitted sleeve
  narrower than the bare arm, a shoe smaller than the foot). Its parts are
  never drawn: they mask the base parts (Catchlight `DodgeMask`), and their
  scale is bound to the outfit param so the mask only bites while it is worn.
- A head layer is the new head plus changed pixels touching it (hair over the
  shoulders), drawn on the head pivot; the base head hides while it is worn.

Each layer part's opacity is bound to its param, so a host picks a combination
per appearance with a parameter call, and the clips the base rig plays animate
every layer. See experiments/wardrobe/README.md for how this was found.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from collections import deque
from typing import Any

import numpy as np
from PIL import Image, ImageFilter

from . import PART_NAME_TO_ID, PART_NAMES
from .pipeline import _rect_str, _run_core, load_character_config, load_labels, load_pose
from .segment import border_chroma_key, crop_parts_from_labels, key_green_pockets
from .spec_builder import _scalar_binding_1d, build_puppet_spec

HEAD = PART_NAME_TO_ID["head"]
LAYER_Z = {"outfit": 0.2, "head": 0.1}
SPEC = "puppet-wardrobe/1"
WARDROBE_FILE = "wardrobe.json"
KINDS = ("outfit", "head")
REPO_ROOT = Path(__file__).resolve().parents[2]

KEEP = ("Keep the head, face, hair, pose, body proportions, hands, framing and the flat bright green background exactly the same. "
        "Same painted illustration style, crisp dark ink outlines.")
KEEP_ALL = ("Keep every head, face, hair, pose, body proportions, hands, framing and the flat bright green background exactly the same. "
            "Same painted illustration style, crisp dark ink outlines.")
SKIN = ("Recolour every area of bare skin on the body (neck, arms, hands, fingers, legs, feet) to flat solid magenta (#FF00FF). "
        "Keep all clothing, armour, footwear, the head and the green background exactly unchanged in shape and colour.")
SKIN_SEED = 4300
NEW_HEAD = ("Change only the head into {description}. Same head size, position and angle, facing three-quarters right, same neck. "
            "Keep the body, pose, clothing, hands and the flat bright green background exactly the same. "
            "Same painted illustration style, crisp dark ink outlines.")


# --- Masks and layer cutting (pure: images in, images out) -------------------------------------

def _grow(mask: np.ndarray, size: int) -> np.ndarray:
    return np.array(Image.fromarray(mask.astype(np.uint8) * 255).filter(ImageFilter.MaxFilter(size))) > 0


def _smooth(mask: np.ndarray, size: int) -> np.ndarray:
    return np.array(Image.fromarray(mask.astype(np.uint8) * 255).filter(ImageFilter.MedianFilter(size))) > 0


def head_masks(labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(keep_head, head_region) edit masks, white = may change: everything but the head, and the head with a margin."""
    head = _grow(labels == HEAD, 9)
    return ~head, _grow(head, 41)


def _keyed(painting: Image.Image) -> np.ndarray:
    return np.array(key_green_pockets(border_chroma_key(painting.convert("RGBA"))))


def cut_outfit_layer(labels: np.ndarray, dressed: Image.Image, skin: Image.Image) -> Image.Image:
    """The dressed figure minus its bare skin (magenta in `skin`) and the base's head."""
    rgba = _keyed(dressed)
    s = np.array(skin.convert("RGB").resize(rgba.shape[1::-1])).astype(np.int32)
    r, g, b = s[..., 0], s[..., 1], s[..., 2]
    bare = _grow((r > 150) & (b > 150) & (g < 0.6 * np.minimum(r, b)), 5)
    keep = _smooth((rgba[..., 3] > 0) & ~bare & ~_grow(labels == HEAD, 3), 5)
    rgba[..., 3] = np.where(keep, rgba[..., 3], 0)
    return Image.fromarray(rgba, "RGBA")


def cut_away(labels: np.ndarray, base_rgba: Image.Image, dressed: Image.Image) -> Image.Image:
    """Base body pixels (not the head) where the dressed painting is background."""
    rgba = _keyed(dressed)
    base = np.array(base_rgba.convert("RGBA"))
    cut = _grow(_smooth((base[..., 3] > 0) & (rgba[..., 3] == 0) & (labels != HEAD), 3), 5)
    out = np.zeros_like(base)
    out[..., :3] = 255
    out[..., 3] = np.where(cut, 255, 0)
    return Image.fromarray(out, "RGBA")


def cut_head_layer(labels: np.ndarray, base_rgba: Image.Image, painted: Image.Image) -> Image.Image:
    """The painted head plus changed pixels connected to it inside the head region (hair over the shoulders)."""
    rgba = _keyed(painted)
    base = np.array(base_rgba.convert("RGBA"))
    _, region = head_masks(labels)

    def blur(a: np.ndarray) -> np.ndarray:
        return np.array(Image.fromarray(a).filter(ImageFilter.GaussianBlur(2))).astype(np.float32)

    changed = np.sqrt(((blur(rgba[..., :3]) - blur(base[..., :3])) ** 2).sum(axis=2)) > 45
    head = _grow(labels == HEAD, 7)
    cand = _smooth(region & (rgba[..., 3] > 0) & (head | changed), 5)
    keep = cand & head
    queue = deque(zip(*np.nonzero(keep)))
    h, w = keep.shape
    while queue:
        y, x = queue.popleft()
        for ny, nx in ((y + 1, x), (y - 1, x), (y, x + 1), (y, x - 1)):
            if 0 <= ny < h and 0 <= nx < w and cand[ny, nx] and not keep[ny, nx]:
                keep[ny, nx] = True
                queue.append((ny, nx))
    rgba[..., 3] = np.where(keep, rgba[..., 3], 0)
    return Image.fromarray(rgba, "RGBA")


# --- The record ---------------------------------------------------------------------------------

def load_wardrobe(wardrobe_dir: Path) -> dict[str, Any]:
    path = wardrobe_dir / WARDROBE_FILE
    if not path.exists():
        raise ValueError(f"{wardrobe_dir} is not a wardrobe (no {WARDROBE_FILE}); start one with `puppet-studio wardrobe new`.")
    cfg = json.loads(path.read_text())
    if cfg.get("spec") != SPEC:
        raise ValueError(f"{path}: spec is {cfg.get('spec')!r}, not {SPEC!r}.")
    return cfg


def _save(wardrobe_dir: Path, cfg: dict[str, Any]) -> None:
    (wardrobe_dir / WARDROBE_FILE).write_text(json.dumps(cfg, indent=2) + "\n")


def _base_dir(wardrobe_dir: Path, cfg: dict[str, Any]) -> Path:
    return (wardrobe_dir / cfg["base"]).resolve()


def new_wardrobe(wardrobe_dir: Path, base_dir: Path, body: str) -> dict[str, Any]:
    """Start a wardrobe over a picked character (its painting, pose and part labels)."""
    base_dir = base_dir.resolve()
    for need in ("source.png", "source_rgba.png", "pose.json", "part_labels.png"):
        if not (base_dir / need).exists():
            raise ValueError(f"{base_dir} has no {need}: a wardrobe's base is a picked character (`puppet-studio pick`).")
    wardrobe_dir.mkdir(parents=True, exist_ok=True)
    if (wardrobe_dir / WARDROBE_FILE).exists():
        raise ValueError(f"{wardrobe_dir / WARDROBE_FILE} already exists.")
    cfg = {"spec": SPEC, "base": os.path.relpath(base_dir, wardrobe_dir.resolve()), "body": body, "outfits": {}, "heads": {}}
    _save(wardrobe_dir, cfg)
    return cfg


def choices(cfg: dict[str, Any]) -> dict[str, list[str]]:
    """Each param's choices by value: outfit 0 is none, head 0 is the base's own."""
    return {"outfit": ["none", *cfg.get("outfits", {})], "head": ["base", *cfg.get("heads", {})]}


def resolve_wear(cfg: dict[str, Any], wear: dict[str, str]) -> dict[str, int]:
    """Param values for named choices, e.g. {"outfit": "plate"} -> {"outfit": 2}."""
    known = choices(cfg)
    values = {}
    for kind, name in wear.items():
        if kind not in known:
            raise ValueError(f"'{kind}' is not a wardrobe param; params are {', '.join(KINDS)}.")
        if name not in known[kind]:
            raise ValueError(f"'{name}' is not one of this wardrobe's {kind}s: {', '.join(known[kind])}.")
        values[kind] = known[kind].index(name)
    return values


# --- Painting (Qwen-Image edits through ComfyUI) ----------------------------------------------

def _qwen_tool() -> Path:
    root = Path(os.environ.get("ASSET_PIPELINE", REPO_ROOT.parent / "asset-pipeline"))
    tool = root / "tools/texture-edit/qwen_edit.py"
    if not tool.exists():
        raise ValueError(f"Qwen edit tool not found at {tool}; set ASSET_PIPELINE to the asset-pipeline checkout.")
    return tool


def _qwen_edit(image: Path, mask: Path | None, prompt: str, seed: int, out: Path, host: str, resolution: int) -> None:
    """One Qwen-Image edit; keeps the result and its `.json` record (prompt, seed, inputs), drops the tool's previews."""
    out.parent.mkdir(parents=True, exist_ok=True)
    args = [sys.executable, str(_qwen_tool()), "--image", str(image), "--seed", str(seed), "--prompt", prompt,
            "--out", str(out), "--resolution", str(resolution)]
    if mask is not None:
        args += ["--mask", str(mask)]
    env = {**os.environ, "COMFY_URL": host if host.startswith("http") else f"http://{host}"}
    done = subprocess.run(args, env=env, capture_output=True, text=True)
    if done.returncode != 0 or not out.exists():
        raise RuntimeError(f"Qwen edit for {out.name} failed: {done.stderr.strip()[-800:] or done.stdout.strip()[-800:]}")
    for suffix in (".edit.png", ".mask.png", ".history.json", ".prompt.json", ".guide.png"):
        Path(str(out) + suffix).unlink(missing_ok=True)


def _mask_file(labels: np.ndarray, which: int, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(head_masks(labels)[which].astype(np.uint8) * 255).save(path)
    return path


def paint_outfit(wardrobe_dirs: list[Path], outfit_id: str, description: str, seed: int, host: str) -> dict[str, Any]:
    """Dress each wardrobe's base in `description`; with several wardrobes, in one side-by-side edit so they wear one design."""
    cfgs = [load_wardrobe(d) for d in wardrobe_dirs]
    bases = [_base_dir(d, c) for d, c in zip(wardrobe_dirs, cfgs)]
    paintings = [Image.open(b / "source.png").convert("RGB") for b in bases]
    if len({p.size for p in paintings}) != 1:
        raise ValueError("Paired outfits need bases on the same canvas size (the same template).")
    work = wardrobe_dirs[0] / "build" / "paint"
    w, h = paintings[0].size
    if len(paintings) == 1:
        image, mask = bases[0] / "source.png", _mask_file(load_labels(bases[0]), 0, work / "keep_head.png")
        prompt = f"Dress the {cfgs[0]['body']} in {description}. {KEEP}"
        resolution = 1024
    else:
        strip = Image.new("RGB", (w * len(paintings), h))
        mask_strip = np.zeros((h, w * len(paintings)), dtype=bool)
        for i, (p, b) in enumerate(zip(paintings, bases)):
            strip.paste(p, (i * w, 0))
            mask_strip[:, i * w:(i + 1) * w] = head_masks(load_labels(b))[0]
        image, mask = work / f"{outfit_id}.bases.png", work / f"{outfit_id}.keep_heads.png"
        work.mkdir(parents=True, exist_ok=True)
        strip.save(image)
        Image.fromarray(mask_strip.astype(np.uint8) * 255).save(mask)
        people = "both people" if len(paintings) == 2 else f"all {len(paintings)} people"
        prompt = (f"Dress {people} in the identical outfit: {description}. The same design, trim and colours on each, "
                  f"fitted to each body. {KEEP_ALL}")
        resolution = max(1024, round((w * len(paintings) * h) ** 0.5))
    painted = work / f"{outfit_id}.png"
    _qwen_edit(image, mask, prompt, seed, painted, host, resolution)
    record = json.loads(Path(str(painted) + ".json").read_text())
    result = Image.open(painted).convert("RGB").resize((w * len(paintings), h))
    out = {}
    for i, (d, c) in enumerate(zip(wardrobe_dirs, cfgs)):
        dressed = d / "outfits" / f"{outfit_id}.png"
        dressed.parent.mkdir(parents=True, exist_ok=True)
        result.crop((i * w, 0, (i + 1) * w, h)).save(dressed)
        Path(str(dressed) + ".json").write_text(json.dumps({**record, "split": {"index": i, "of": len(paintings), "width": w}}, indent=1) + "\n")
        skin = d / "skin" / f"{outfit_id}.png"
        _qwen_edit(dressed, None, SKIN, SKIN_SEED, skin, host, 1024)
        entry = {"description": description, "seed": seed}
        others = [os.path.relpath(o.resolve(), d.resolve()) for o in wardrobe_dirs if o != d]
        if others:
            entry["paired"] = others
        c.setdefault("outfits", {})[outfit_id] = entry
        _save(d, c)
        out[str(d)] = {"outfit": str(dressed), "skin": str(skin)}
    return {"outfit": outfit_id, "painted": out, "prompt": prompt, "seed": seed}


def paint_head(wardrobe_dir: Path, head_id: str, description: str, seed: int, host: str) -> dict[str, Any]:
    """Paint a new head on the wardrobe's base, changing only the head region."""
    cfg = load_wardrobe(wardrobe_dir)
    base = _base_dir(wardrobe_dir, cfg)
    mask = _mask_file(load_labels(base), 1, wardrobe_dir / "build" / "paint" / "head_region.png")
    painted = wardrobe_dir / "heads" / f"{head_id}.png"
    _qwen_edit(base / "source.png", mask, NEW_HEAD.format(description=description), seed, painted, host, 1024)
    cfg.setdefault("heads", {})[head_id] = {"description": description, "seed": seed}
    _save(wardrobe_dir, cfg)
    return {"head": head_id, "painted": str(painted)}


# --- Building and baking ------------------------------------------------------------------------

def _cut_layers(wardrobe_dir: Path, cfg: dict[str, Any], labels: np.ndarray, base_rgba: Image.Image) -> dict[str, list[tuple[str, Image.Image, Image.Image | None]]]:
    """Every outfit and head layer (with an outfit's cut-away), cut from its paintings; also saved in build/layers/."""
    out_dir = wardrobe_dir / "build" / "layers"
    out_dir.mkdir(parents=True, exist_ok=True)
    layers: dict[str, list[tuple[str, Image.Image, Image.Image | None]]] = {"outfit": [], "head": []}
    for outfit_id in cfg.get("outfits", {}):
        dressed = _open(wardrobe_dir / "outfits" / f"{outfit_id}.png", base_rgba.size)
        skin = _open(wardrobe_dir / "skin" / f"{outfit_id}.png", None)  # at the edit's own size; the cut scales it
        layer, cut = cut_outfit_layer(labels, dressed, skin), cut_away(labels, base_rgba, dressed)
        layer.save(out_dir / f"outfit_{outfit_id}.png")
        cut.save(out_dir / f"cut_{outfit_id}.png")
        layers["outfit"].append((outfit_id, layer, cut))
    for head_id in cfg.get("heads", {}):
        layer = cut_head_layer(labels, base_rgba, _open(wardrobe_dir / "heads" / f"{head_id}.png", base_rgba.size))
        layer.save(out_dir / f"head_{head_id}.png")
        layers["head"].append((head_id, layer, None))
    return layers


def _open(path: Path, size: tuple[int, int] | None) -> Image.Image:
    if not path.exists():
        raise ValueError(f"{path} is missing: paint it with `puppet-studio wardrobe outfit` or `wardrobe head`.")
    image = Image.open(path).convert("RGBA")
    if size is not None and image.size != size:
        raise ValueError(f"{path} is {image.size}, not the base canvas {size}.")
    return image




def _labels_for_outfit(labels: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Base labels over the layer's pixels, never the head; pixels the base doesn't cover take the nearest part."""
    lab = np.where(mask & (labels > 0) & (labels != HEAD), labels, 0)
    todo = mask & (lab == 0)
    while todo.any():
        grown = lab.copy()
        padded = np.pad(lab, 1)
        h, w = lab.shape
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            shifted = padded[1 - dy:1 - dy + h, 1 - dx:1 - dx + w]  # each pixel's neighbour; nothing wraps at the edges
            take = todo & (grown == 0) & (shifted > 0)
            grown[take] = shifted[take]
        if np.array_equal(grown, lab):
            break  # pixels cut off from every part stay out
        lab = grown
        todo = mask & (lab == 0)
    return lab


def _opacity_steps(param: str, node: str, index: int, count: int) -> dict[str, Any]:
    """Opacity 1 while `param` equals `index`, 0 at every other choice 0..count (keys are normalised to 0..1)."""
    keys = [k / count for k in range(count + 1)]
    values = [1.0 if k == index else 0.0 for k in range(count + 1)]
    return _scalar_binding_1d(param, node, "Opacity", values, keys)


def _scale_steps(param: str, node: str, index: int, count: int) -> list[dict[str, Any]]:
    """Full size while `param` equals `index`, collapsed to nothing at every other choice."""
    keys = [k / count for k in range(count + 1)]
    values = [1.0 if k == index else 0.0 for k in range(count + 1)]
    return [_scalar_binding_1d(param, node, axis, values, keys) for axis in ("TransformSX", "TransformSY")]


def _add_layer_parts(spec: dict[str, Any], base_meta: dict[str, Any], meta: dict[str, Any], prefix: str, z_step: float) -> list[str]:
    """Add a part node beside each base part the layer covers, on the same pivot, offset by the crop's move."""
    nodes = spec["structure"]["nodes"]
    by_id = {n["id"]: n for n in nodes}
    added = []
    for pname in PART_NAMES:
        m = meta.get(pname)
        if not m or m.get("empty") or pname not in by_id:
            continue
        base_node, b = by_id[pname], base_meta[pname]
        # The base node sits at its crop's centre relative to its pivot; move by the difference in centres (Y-up).
        dx = (m["x"] + m["w"] / 2.0) - (b["x"] + b["w"] / 2.0)
        dy = -((m["y"] + m["h"] / 2.0) - (b["y"] + b["h"] / 2.0))
        node = json.loads(json.dumps(base_node))
        node["id"] = node["name"] = f"{prefix}__{pname}"
        node["z_order"] = base_node["z_order"] + z_step
        t = base_node["transform"]["translation"]
        node["transform"]["translation"] = [round(t[0] + dx, 4), round(t[1] + dy, 4), t[2]]
        part = node["kind"]["Part"]
        part["mesh"] = _resize_mesh(part["mesh"], m["w"], m["h"], b["w"], b["h"])
        part["albedo"] = f"tex_{prefix}__{pname}"
        part["tint"] = [1.0, 1.0, 1.0]
        spec["textures"].append({"id": part["albedo"], "file": f"{prefix}/{pname}.png", "alpha": "Straight"})
        nodes.append(node)
        added.append(node["id"])
    return added


def _resize_mesh(mesh: dict[str, Any], w: float, h: float, base_w: float, base_h: float) -> dict[str, Any]:
    """The base part's grid mesh, scaled from the base crop's size to this layer crop's size."""
    out = json.loads(json.dumps(mesh))
    v = out["verts"]
    sx, sy = w / base_w, h / base_h
    out["verts"] = [round(v[i] * (sx if i % 2 == 0 else sy), 4) for i in range(len(v))]
    return out
def build_wardrobe(wardrobe_dir: Path) -> dict[str, Any]:
    """Cut every layer, write `build/wardrobe.spec.json` and compile `build/wardrobe.clm`."""
    cfg = load_wardrobe(wardrobe_dir)
    base_dir = _base_dir(wardrobe_dir, cfg)
    char_cfg = load_character_config(base_dir)
    pose = load_pose(base_dir)
    labels = load_labels(base_dir)
    rgba = Image.open(base_dir / "source_rgba.png").convert("RGBA")
    layers = _cut_layers(wardrobe_dir, cfg, labels, rgba)

    build_dir = wardrobe_dir / "build"
    parts_dir = build_dir / "parts"
    if parts_dir.exists():
        shutil.rmtree(parts_dir)
    # Previews of the old rig would show what it no longer is.
    shutil.rmtree(wardrobe_dir / "baked" / "looks", ignore_errors=True)
    base_meta = crop_parts_from_labels(rgba, labels, pose, parts_dir)
    spec = build_puppet_spec(base_dir, char_cfg, pose, base_meta)
    spec["name"] = wardrobe_dir.name
    bindings = spec["structure"]["bindings"]

    for kind in KINDS:
        entries = layers[kind]
        for index, (layer_id, layer, cut) in enumerate(entries, start=1):
            mask = np.array(layer)[..., 3] > 0
            lab = _labels_for_outfit(labels, mask) if kind == "outfit" else np.where(mask, HEAD, 0).astype(labels.dtype)
            prefix = f"{kind}_{layer_id}"
            meta = crop_parts_from_labels(layer, lab, pose, parts_dir / prefix)
            for node_id in _add_layer_parts(spec, base_meta, meta, prefix, LAYER_Z[kind] * index / len(entries)):
                bindings.append(_opacity_steps(kind, node_id, index, len(entries)))
            if cut is not None:
                cut_lab = np.where(np.array(cut)[..., 3] > 0, labels, 0)
                cut_meta = crop_parts_from_labels(cut, cut_lab, pose, parts_dir / f"cut_{layer_id}")
                for node_id in _add_layer_parts(spec, base_meta, cut_meta, f"cut_{layer_id}", 0.0):
                    by_id = {n["id"]: n for n in spec["structure"]["nodes"]}
                    by_id[node_id]["enabled"] = False  # a mask only, never drawn
                    base_part = node_id.split("__", 1)[1]
                    by_id[base_part]["kind"]["Part"]["masks"].append({"source": node_id, "mode": "DodgeMask"})
                    bindings.extend(_scale_steps(kind, node_id, index, len(entries)))

    if layers["head"]:
        bindings.append(_opacity_steps("head", "head", 0, len(layers["head"])))
    params = spec["structure"]["params"]
    named = choices(cfg)
    for kind in KINDS:
        count = len(named[kind]) - 1
        if count:
            params.append({"id": kind, "name": kind, "min": 0.0, "max": float(count), "default": 0.0})

    spec_path = build_dir / "wardrobe.spec.json"
    spec_path.write_text(json.dumps(spec, indent=2) + "\n")
    clm_path = build_dir / "wardrobe.clm"
    out, _ = _run_core(["compile", "--spec", str(spec_path), "--images", str(parts_dir), "--out", str(clm_path),
                        "--report", str(build_dir / "build-report.json"), "--rect", _rect_str(char_cfg), "--allow-folds"])
    wardrobe = {kind: names[1:] for kind, names in named.items() if len(names) > 1}
    (build_dir / "choices.json").write_text(json.dumps(wardrobe, indent=2) + "\n")
    return {"status": "ok", "clm": str(clm_path), "wardrobe": wardrobe, "compile": json.loads(out)}


def bake_wardrobe(wardrobe_dir: Path, wear: dict[str, str], animation: str, scale: float | None = None,
                  save_frames: bool = True, out_dir: Path | None = None) -> dict[str, Any]:
    """Bake one clip of one combination into `baked/<animation>/` (the layout `bake` gives a
    character), or into `out_dir`."""
    cfg = load_wardrobe(wardrobe_dir)
    values = resolve_wear(cfg, wear)
    clm_path = wardrobe_dir / "build" / "wardrobe.clm"
    if not clm_path.exists():
        build_wardrobe(wardrobe_dir)
    char_cfg = load_character_config(_base_dir(wardrobe_dir, cfg))
    out_dir = out_dir or wardrobe_dir / "baked" / animation
    if out_dir.exists():
        shutil.rmtree(out_dir)
    use_scale = float(scale if scale is not None else char_cfg.get("bake_scale", 384.0 / 840.0))
    args = ["bake", str(clm_path), "--animation", animation, "--rect", _rect_str(char_cfg), "--scale", str(use_scale),
            "--out-dir", str(out_dir), "--padding", "2", "--namespace", f"{wardrobe_dir.name}/{animation}"]
    if save_frames:
        args.append("--frames")
    for kind, value in values.items():
        args += ["--set", f"{kind}={value}"]
    out, _ = _run_core(args)
    summary = json.loads(out)
    summary["wear"] = wear
    return summary


# --- Looks: what the Triage Wall shows ----------------------------------------------------------

LOOK_CLIP = "combat_reel"


def looks(cfg: dict[str, Any]) -> list[dict[str, str]]:
    """Every combination a host can dress the rig in: each outfit (and none) with each head (and the base's)."""
    named = choices(cfg)
    return [{"outfit": outfit, "head": head} for outfit in named["outfit"] for head in named["head"]]


def look_dir(wardrobe_dir: Path, look: dict[str, str]) -> Path:
    """Where a look's `combat_reel` preview is baked: `baked/looks/<outfit>/<head>/` (sheet, frames, bake.json)."""
    return wardrobe_dir / "baked" / "looks" / look["outfit"] / look["head"]


def bake_look(wardrobe_dir: Path, look: dict[str, str]) -> dict[str, Any]:
    """Bake one look's preview, recording the bake's folds and viewport clips in its `bake.json`."""
    out_dir = look_dir(wardrobe_dir, look)
    summary = bake_wardrobe(wardrobe_dir, dict(look), LOOK_CLIP, save_frames=True, out_dir=out_dir)
    record = {"look": look, "frames": summary.get("frames"), "folds": summary.get("folds", 0), "outside": summary.get("outside", [])}
    (out_dir / "bake.json").write_text(json.dumps(record, indent=2) + "\n")
    return record


def bake_looks(wardrobe_dir: Path, missing_only: bool = False) -> dict[str, Any]:
    """Bake every look's preview, or with `missing_only` only the looks without one."""
    cfg = load_wardrobe(wardrobe_dir)
    baked, kept = [], []
    for look in looks(cfg):
        if missing_only and (look_dir(wardrobe_dir, look) / "bake.json").exists():
            kept.append(look)
            continue
        baked.append(bake_look(wardrobe_dir, look))
    return {"status": "ok", "baked": baked, "kept": len(kept)}


def read_looks(wardrobe_dir: Path, cfg: dict[str, Any]) -> list[dict[str, Any]]:
    """Each look with its baked preview's frame count, folds and clips (0 frames: not baked yet)."""
    out = []
    for look in looks(cfg):
        record_path = look_dir(wardrobe_dir, look) / "bake.json"
        record = json.loads(record_path.read_text()) if record_path.exists() else {}
        frames_dir = look_dir(wardrobe_dir, look) / "frames"
        frame_count = len(list(frames_dir.glob("f_*.png"))) if frames_dir.exists() else 0
        out.append({**look, "frame_count": frame_count, "folds": record.get("folds", 0), "outside": record.get("outside", [])})
    return out
