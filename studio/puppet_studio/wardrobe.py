"""Wardrobes: one base body rig dressed in swappable outfit and head layers.

A wardrobe folder holds `wardrobe.json`:

    {
      "base": "../base_m",                       # a built character (pose.json, part_labels.png)
      "outfits": {"leather": {"layer": "layers/leather_m.png", "cut": "layers/cut_leather_m.png"}, ...},
      "heads": {"elder": "heads/elder_m.png", ...}
    }

Every layer is an RGBA image on the base painting's canvas, painted over the
base and cut from it (see experiments/wardrobe/README.md). Outfit layers are
cut along the base's own part labels, so a sleeve rides the arm it was painted
on, and pixels past the base's silhouette (a robe's hem) join the nearest part.
A head layer is drawn on the head pivot and replaces the base head.

An outfit's optional `cut` image marks base pixels the outfit removed (a fitted
sleeve narrower than the bare arm, a shoe smaller than the foot). Its parts are
never drawn: they mask the base parts (Catchlight `DodgeMask`), and their scale
is bound to the outfit param so the mask only bites while that outfit is worn.

`build_wardrobe` compiles one `.clm` holding the base and every layer, with two
params: `outfit` (0 = none, then 1, 2, ... in `wardrobe.json` order) and `head`
(0 = the base's own head). Each layer part's opacity is bound to its param, so
a host picks a combination per appearance with a parameter call, and the clips
the base rig plays animate every layer.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from . import PART_NAME_TO_ID, PART_NAMES
from .pipeline import _rect_str, _run_core, load_character_config, load_labels, load_pose
from .segment import crop_parts_from_labels
from .spec_builder import _scalar_binding_1d, build_puppet_spec

HEAD = PART_NAME_TO_ID["head"]
LAYER_Z = {"outfit": 0.2, "head": 0.1}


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
    cfg = json.loads((wardrobe_dir / "wardrobe.json").read_text())
    base_dir = (wardrobe_dir / cfg["base"]).resolve()
    char_cfg = load_character_config(base_dir)
    pose = load_pose(base_dir)
    labels = load_labels(base_dir)
    rgba = Image.open(base_dir / "source_rgba.png").convert("RGBA")

    parts_dir = wardrobe_dir / "parts"
    base_meta = crop_parts_from_labels(rgba, labels, pose, parts_dir)
    spec = build_puppet_spec(base_dir, char_cfg, pose, base_meta)
    spec["name"] = wardrobe_dir.name

    outfits = list(cfg.get("outfits", {}).items())
    heads = list(cfg.get("heads", {}).items())
    bindings = spec["structure"]["bindings"]
    choices: dict[str, list[str]] = {"outfit": ["none"], "head": ["base"]}

    for kind, layers in (("outfit", outfits), ("head", heads)):
        for index, (layer_id, entry) in enumerate(layers, start=1):
            path = entry["layer"] if isinstance(entry, dict) else entry
            layer = Image.open(wardrobe_dir / path).convert("RGBA")
            if layer.size != rgba.size:
                raise ValueError(f"{kind} '{layer_id}' is {layer.size}, not the base canvas {rgba.size}")
            mask = np.array(layer)[..., 3] > 0
            lab = _labels_for_outfit(labels, mask) if kind == "outfit" else np.where(mask, HEAD, 0).astype(labels.dtype)
            prefix = f"{kind}_{layer_id}"
            meta = crop_parts_from_labels(layer, lab, pose, parts_dir / prefix)
            for node_id in _add_layer_parts(spec, base_meta, meta, prefix, LAYER_Z[kind] * index / len(layers)):
                bindings.append(_opacity_steps(kind, node_id, index, len(layers)))
            if isinstance(entry, dict) and entry.get("cut"):
                cut = Image.open(wardrobe_dir / entry["cut"]).convert("RGBA")
                cut_lab = np.where(np.array(cut)[..., 3] > 0, labels, 0)
                cut_meta = crop_parts_from_labels(cut, cut_lab, pose, parts_dir / f"cut_{layer_id}")
                for node_id in _add_layer_parts(spec, base_meta, cut_meta, f"cut_{layer_id}", 0.0):
                    by_id = {n["id"]: n for n in spec["structure"]["nodes"]}
                    by_id[node_id]["enabled"] = False  # a mask only, never drawn
                    base_part = node_id.split("__", 1)[1]
                    by_id[base_part]["kind"]["Part"]["masks"].append({"source": node_id, "mode": "DodgeMask"})
                    bindings.extend(_scale_steps(kind, node_id, index, len(layers)))
            choices[kind].append(layer_id)

    if heads:
        bindings.append(_opacity_steps("head", "head", 0, len(heads)))
    params = spec["structure"]["params"]
    for kind in ("outfit", "head"):
        count = len(choices[kind]) - 1
        if count:
            params.append({"id": kind, "name": kind, "min": 0.0, "max": float(count), "default": 0.0})

    build_dir = wardrobe_dir / "build"
    build_dir.mkdir(exist_ok=True)
    spec_path = build_dir / "wardrobe.spec.json"
    spec_path.write_text(json.dumps(spec, indent=2) + "\n")
    clm_path = build_dir / "wardrobe.clm"
    out, _ = _run_core(["compile", "--spec", str(spec_path), "--images", str(parts_dir), "--out", str(clm_path),
                        "--report", str(build_dir / "build-report.json"), "--rect", _rect_str(char_cfg), "--allow-folds"])
    result = {"clm": str(clm_path), "choices": choices, "compile": json.loads(out)}
    (build_dir / "choices.json").write_text(json.dumps(choices, indent=2) + "\n")
    return result


def bake_combination(wardrobe_dir: Path, outfit: int, head: int, animation: str, out_dir: Path, scale: float | None = None) -> dict[str, Any]:
    """Bake one clip of one outfit/head combination from the compiled wardrobe."""
    cfg = json.loads((wardrobe_dir / "wardrobe.json").read_text())
    char_cfg = load_character_config((wardrobe_dir / cfg["base"]).resolve())
    use_scale = float(scale if scale is not None else char_cfg.get("bake_scale", 384.0 / 840.0))
    out, _ = _run_core(["bake", str(wardrobe_dir / "build" / "wardrobe.clm"), "--animation", animation,
                        "--rect", _rect_str(char_cfg), "--scale", str(use_scale), "--out-dir", str(out_dir),
                        "--padding", "2", "--frames", "--set", f"outfit={outfit}", "--set", f"head={head}"])
    return json.loads(out)
