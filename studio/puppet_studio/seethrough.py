"""See-through layers: what a painting's covered parts look like, for backfill.

See-through (ComfyUI-See-through, layerdifforg weights) splits one character painting into
semantic layers (face, hair, topwear, handwear-l/-r, bottomwear, footwear, ...) and paints
each one whole, including what other layers cover: the torso under an arm, the far arm
behind the body. `decompose` runs it on a ComfyUI host that has the nodes and keeps the
layers in the character's `seethrough/` folder, so builds and rebuilds need no GPU.

`part_fills` turns those layers into per-part colour for backfill: each layer belongs to
the parts its visible pixels fall on in `part_labels.png`, and a layer on several parts
(an arm on upper arm and forearm) is split between them by growing each part's own pixels
through it. Only covered pixels are used; what a part shows is always the painting's.
"""

from __future__ import annotations

import hashlib
import json
import time
import urllib.parse
import urllib.request
import uuid
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from . import PART_NAME_TO_ID, PART_NAMES, comfy

FOLDER = "seethrough"
LAYER_MODEL = "layerdifforg/seethroughv0.0.2_layerdiff3d"
DEPTH_MODEL = "layerdifforg/seethroughv0.0.1_marigold"
DEFAULTS = {"seed": 42, "resolution": 1280, "steps": 30, "depth_resolution": 720}
SOLID = 128  # a layer pixel counts as painted from this alpha up
SHARE = 0.10  # a layer belongs to every part holding at least this share of its visible pixels
# (an arm layer puts 15-60% on the upper arm; a torso layer 2-8% on the shoulders the arms own)
MIN_PIXELS = 150  # ... and at least this many of them


def painting_sha256(painting: Path) -> str:
    return hashlib.sha256(painting.read_bytes()).hexdigest()


def graph(image_name: str, prefix: str, seed: int, resolution: int, steps: int, depth_resolution: int) -> dict[str, Any]:
    local = {"quant_mode": "none", "cache_tag_embeds": True, "group_offload": False, "auto_download": False}
    return {
        "load": {"class_type": "LoadImage", "inputs": {"image": image_name}},
        "layer_model": {"class_type": "SeeThrough_LoadLayerDiffModel", "inputs": {"model": LAYER_MODEL, **local}},
        "depth_model": {"class_type": "SeeThrough_LoadDepthModel", "inputs": {"model": DEPTH_MODEL, **local}},
        "layers": {"class_type": "SeeThrough_GenerateLayers", "inputs": {
            "image": ["load", 0], "layerdiff_model": ["layer_model", 0], "seed": seed,
            "resolution": resolution, "num_inference_steps": steps}},
        "depth": {"class_type": "SeeThrough_GenerateDepth", "inputs": {
            "layers": ["layers", 0], "depth_model": ["depth_model", 0], "seed": seed, "resolution_depth": depth_resolution}},
        "post": {"class_type": "SeeThrough_PostProcess", "inputs": {"layers_depth": ["depth", 0], "tblr_split": True, "use_lama": False}},
        "save": {"class_type": "SeeThrough_SavePSD", "inputs": {"parts": ["post", 0], "filename_prefix": prefix}},
    }


def _fetch(host: str, filename: str) -> bytes:
    query = urllib.parse.urlencode({"filename": filename, "subfolder": "", "type": "output"})
    return urllib.request.urlopen(f"http://{host}/view?{query}", timeout=120).read()


def decompose(char_dir: Path, host: str, seed: int = DEFAULTS["seed"], resolution: int = DEFAULTS["resolution"],
              steps: int = DEFAULTS["steps"], depth_resolution: int = DEFAULTS["depth_resolution"],
              timeout_s: float = 3600) -> dict[str, Any]:
    """Run See-through on the character's `source.png` on `host` and keep its layers in `seethrough/`."""
    painting = char_dir / "source.png"
    token = uuid.uuid4().hex[:10]
    prefix = f"puppet-studio-st-{token}"
    image_name = comfy.upload(host, painting)
    body = json.dumps({"prompt": graph(image_name, prefix, seed, resolution, steps, depth_resolution)}).encode()
    request = urllib.request.Request(f"http://{host}/prompt", data=body, headers={"Content-Type": "application/json"})
    prompt_id = json.loads(urllib.request.urlopen(request, timeout=60).read())["prompt_id"]
    started = time.time()
    while True:
        if time.time() - started > timeout_s:
            raise TimeoutError(f"See-through prompt {prompt_id} did not finish within {timeout_s:.0f}s on {host}")
        time.sleep(3)
        history = json.loads(urllib.request.urlopen(f"http://{host}/history/{prompt_id}", timeout=60).read())
        if prompt_id not in history:
            continue
        status = history[prompt_id].get("status", {})
        if status.get("status_str") == "error":
            raise RuntimeError(f"See-through failed on {host} (prompt {prompt_id}): {json.dumps(status)[:2000]}")
        if status.get("completed"):
            break
    seconds = round(time.time() - started)

    # SavePSD reports no files to ComfyUI; it names its layers file in seethrough_psd_info.log.
    info_name = _fetch(host, "seethrough_psd_info.log").decode().strip()
    if not info_name.startswith(prefix):
        raise RuntimeError(f"Another See-through job on {host} finished at the same moment ({info_name}); run this again.")
    info = json.loads(_fetch(host, info_name))

    out = char_dir / FOLDER
    out.mkdir(exist_ok=True)
    for old in out.glob("*.png"):
        old.unlink()
    layers = []
    for entry in info["layers"]:
        name = entry["name"].replace(" ", "-")
        (out / f"{name}.png").write_bytes(_fetch(host, entry["filename"]))
        layers.append({"name": name, "file": f"{name}.png", "left": entry["left"], "top": entry["top"],
                       "depth": round(float(entry["depth_median"]), 6)})
    record = {
        "painting_sha256": painting_sha256(painting),
        "frame": [int(info["width"]), int(info["height"])],
        "models": {"layers": LAYER_MODEL, "depth": DEPTH_MODEL},
        "seed": seed, "resolution": resolution, "steps": steps, "depth_resolution": depth_resolution,
        "seconds": seconds,
        "layers": sorted(layers, key=lambda layer: layer["depth"]),  # nearest first
    }
    (out / "layers.json").write_text(json.dumps(record, indent=2) + "\n")
    return record


def load_layers(char_dir: Path, size: tuple[int, int]) -> list[dict[str, Any]]:
    """The kept layers in painting pixels (`size` = width, height), nearest first.

    See-through works on the painting padded to a centred square and scaled to its frame;
    this undoes both. Raises when there are none or they were made from another painting.
    """
    folder = char_dir / FOLDER
    record_path = folder / "layers.json"
    if not record_path.exists():
        raise FileNotFoundError(
            f"{char_dir.name} backfills from See-through but has no {FOLDER}/layers.json; "
            f"run `puppet-studio seethrough {char_dir} --comfy HOST:PORT`, or `puppet-studio backfill {char_dir} smear`.")
    record = json.loads(record_path.read_text())
    if record["painting_sha256"] != painting_sha256(char_dir / "source.png"):
        raise ValueError(
            f"{char_dir.name}'s {FOLDER}/ layers were made from another source.png; "
            f"run `puppet-studio seethrough {char_dir} --comfy HOST:PORT` again.")
    w, h = size
    side = max(w, h)
    px, py = (side - w) // 2, (side - h) // 2
    frame_w, frame_h = record["frame"]
    out = []
    for layer in record["layers"]:
        crop = Image.open(folder / layer["file"]).convert("RGBA")
        canvas = Image.new("RGBA", (frame_w, frame_h), (0, 0, 0, 0))
        canvas.paste(crop, (int(layer["left"]), int(layer["top"])))
        if (frame_w, frame_h) != (side, side):
            canvas = canvas.resize((side, side), Image.Resampling.LANCZOS)
        rgba = np.array(canvas)[py:py + h, px:px + w]
        out.append({"name": layer["name"], "depth": layer["depth"], "rgba": rgba})
    return out


def _grow_owners(seeds: np.ndarray, domain: np.ndarray) -> np.ndarray:
    """Spread the nonzero `seeds` labels ring by ring through `domain` (8-neighbour);
    each domain pixel takes the label that reaches it first."""
    h, w = seeds.shape
    owner = np.where(domain, seeds, 0)
    todo = domain & (owner == 0)
    while todo.any():
        padded = np.pad(owner, 1)
        reached = np.zeros_like(owner)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dx or dy:
                    shifted = padded[1 - dy:1 - dy + h, 1 - dx:1 - dx + w]  # shifted[y, x] = owner[y - dy, x - dx]
                    reached = np.where(reached == 0, shifted, reached)
        new = todo & (reached > 0)
        if not new.any():
            break
        owner[new] = reached[new]
        todo &= ~new
    return owner


def part_fills(layers: list[dict[str, Any]], labels: np.ndarray) -> tuple[dict[str, dict[str, np.ndarray]], dict[str, list[str]]]:
    """Per part, See-through's colour (`rgb`) and where it has some (`mask`), from the layers
    that belong to it; and which parts each layer was given to."""
    solid = [layer["rgba"][..., 3] >= SOLID for layer in layers]
    taken = np.zeros(labels.shape, dtype=bool)
    assigned: dict[str, list[str]] = {}
    for layer, mask in zip(layers, solid):  # nearest first: a layer's visible pixels are those nothing nearer covers
        visible = mask & ~taken
        taken |= mask
        counts = {part: int((visible & (labels == PART_NAME_TO_ID[part])).sum()) for part in PART_NAMES}
        total = sum(counts.values())
        assigned[layer["name"]] = [part for part, n in counts.items()
                                   if total and n >= MIN_PIXELS and n >= SHARE * total]

    h, w = labels.shape
    fills: dict[str, dict[str, np.ndarray]] = {
        part: {"rgb": np.zeros((h, w, 3), dtype=np.float32), "mask": np.zeros((h, w), dtype=bool)} for part in PART_NAMES
    }
    # Farthest first, so a nearer layer of the same part paints over a farther one.
    for layer, mask in reversed(list(zip(layers, solid))):
        parts = assigned[layer["name"]]
        if not parts:
            continue
        if len(parts) == 1:
            owners = {parts[0]: mask}
        else:
            seeds = np.zeros(labels.shape, dtype=np.int32)
            for part in parts:
                seeds[labels == PART_NAME_TO_ID[part]] = PART_NAME_TO_ID[part]
            ys, xs = np.nonzero(mask)
            y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
            grown = np.zeros(labels.shape, dtype=np.int32)
            grown[y0:y1, x0:x1] = _grow_owners(seeds[y0:y1, x0:x1], mask[y0:y1, x0:x1])
            owners = {part: grown == PART_NAME_TO_ID[part] for part in parts}
        for part, own in owners.items():
            fills[part]["rgb"][own] = layer["rgba"][own, :3]
            fills[part]["mask"] |= own
    return {part: fill for part, fill in fills.items() if fill["mask"].any()}, assigned
