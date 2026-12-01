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

`limb_cut` cuts the arms along the layers' outlines instead of the joint capsules' straight
lines (the segmentation bake-off in experiments/segmentation-bakeoff/ chose it), and
`body_garments` gives the body what the layers say is its clothing: a tabard edge or a
robe's fringe that a cut put in an arm and would swing with it.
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

from PIL import ImageDraw, ImageFilter

from . import ALL_PARTS, LEG_PARTS, PART_NAME_TO_ID, PART_NAMES, comfy
from .audits import _dilate3

FOLDER = "seethrough"
LAYER_MODEL = "layerdifforg/seethroughv0.0.2_layerdiff3d"
DEPTH_MODEL = "layerdifforg/seethroughv0.0.1_marigold"
DEFAULTS = {"seed": 42, "resolution": 1280, "steps": 30, "depth_resolution": 720}
SOLID = 128  # a layer pixel counts as painted from this alpha up
SHARE = 0.10  # a layer belongs to every part holding at least this share of its visible pixels
# (an arm layer puts 15-60% on the upper arm; a torso layer 2-8% on the shoulders the arms own)
MIN_PIXELS = 150  # ... and at least this many of them
LIMBS = ("upperarm_r", "forearm_r", "upperarm_l", "forearm_l")
# A body-only layer showing on more than this share of a limb is that limb's own sleeve or
# pauldron, which See-through paints into topwear (a ghoul's 72%, a cultist's sleeves 97%),
# not body cloth the cut caught (a tabard edge 1-31%).
WORN_BY_LIMB = 0.5
# Body cloth lies along the body: every pixel of a piece within this many arm lengths of the
# body's own pixels of that layer (a tabard edge or shirt 0.25-0.33). A sleeve's fringe hangs
# on out along the arm (a cultist's 0.53) and must keep riding with it.
ALONG_BODY = 0.4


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


def _assign(layers: list[dict[str, Any]], labels: np.ndarray) -> tuple[list[np.ndarray], np.ndarray, dict[str, list[str]]]:
    """Each layer's solid pixels; the index of the frontmost layer at each pixel (-1 for none);
    and the parts each layer belongs to."""
    solid = [layer["rgba"][..., 3] >= SOLID for layer in layers]
    front = np.full(labels.shape, -1, dtype=np.int32)
    assigned: dict[str, list[str]] = {}
    for index, (layer, mask) in enumerate(zip(layers, solid)):  # nearest first: a layer's visible pixels are those nothing nearer covers
        visible = mask & (front < 0)
        front[visible] = index
        counts = {part: int((visible & (labels == PART_NAME_TO_ID[part])).sum()) for part in ALL_PARTS}
        total = sum(counts.values())
        assigned[layer["name"]] = [part for part, n in counts.items()
                                   if total and n >= MIN_PIXELS and n >= SHARE * total]
    return solid, front, assigned


def _touching(pieces: np.ndarray, anchor: np.ndarray) -> np.ndarray:
    """The 8-connected pieces of `pieces` that touch `anchor` (grown from it ring by ring)."""
    ys, xs = np.nonzero(pieces)
    y0, y1, x0, x1 = max(ys.min() - 1, 0), ys.max() + 2, max(xs.min() - 1, 0), xs.max() + 2
    box, near = pieces[y0:y1, x0:x1], anchor[y0:y1, x0:x1]
    kept = box & _dilate3(near)
    while True:
        grown = box & _dilate3(kept)
        if (grown == kept).all():
            break
        kept = grown
    out = np.zeros_like(pieces)
    out[y0:y1, x0:x1] = kept
    return out


# limb_cut: a capsule arm part the layers cover less of than this is kept as the capsules cut it
# (a sleeve inside topwear, an arm See-through left out: the dread knight's near arm).
LAYER_COVER = 0.5
OUTLINE = 4  # body slivers thinner than about twice this between an arm and the ground join the arm
SPECK = 0.02  # pieces of a layer's arm under this share of the largest are dropped


def _filled(mask: np.ndarray) -> np.ndarray:
    """`mask` with its holes filled: what the ground can't reach from the border."""
    im = Image.fromarray(np.pad(mask, 1).astype(np.uint8) * 255).copy()  # fromarray's image is read-only: floodfill would do nothing
    ImageDraw.floodfill(im, (0, 0), 128)
    return (np.array(im) != 128)[1:-1, 1:-1]


def _filter(mask: np.ndarray, kind: type, size: int) -> np.ndarray:
    return np.array(Image.fromarray(mask.astype(np.uint8) * 255).filter(kind(size))) > 0


def limb_cut(layers: list[dict[str, Any]], labels: np.ndarray, joints: dict[str, Any]) -> np.ndarray:
    """Part labels with the arms cut along the See-through layers (`labels` are the joint
    capsules' cut; the head and body come from them).

    Arm pixels are those whose frontmost layer belongs to an arm; holes are filled and specks
    dropped; a capsule arm part the layers mostly miss is kept whole; the thin ink outline the
    layers stop inside of joins the arm (left as body, it makes the body's backfill bridge the
    arm, a dark ghost arm behind a swing); then each arm pixel goes to the nearest arm bone."""
    from .segment import _connected_components_4, _dist_to_segment, lerp

    _, front, assigned = _assign(layers, labels)
    arm_ids = [PART_NAME_TO_ID[p] for p in LIMBS]
    fg = labels > 0
    arms = np.zeros(labels.shape, dtype=bool)
    for index, layer in enumerate(layers):
        if any(p in LIMBS for p in assigned[layer["name"]]):
            arms |= front == index
    arms = _filled(arms & fg) & fg & (labels != PART_NAME_TO_ID["head"])
    pieces = _connected_components_4(arms)
    if pieces:
        for size, _, points in pieces:
            if size < SPECK * pieces[0][0]:
                ys, xs = zip(*points)
                arms[list(ys), list(xs)] = False
    for part in LIMBS:
        own = labels == PART_NAME_TO_ID[part]
        if own.any() and (arms & own).sum() < LAYER_COVER * own.sum():
            arms |= own
    body = fg & ~arms & (labels != PART_NAME_TO_ID["head"])
    size = 2 * OUTLINE + 1
    thick = _filter(_filter(body, ImageFilter.MinFilter, size), ImageFilter.MaxFilter, size)
    arms |= body & ~thick & _filter(arms, ImageFilter.MaxFilter, 2 * size + 1)

    h, w = labels.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    bones = {
        "upperarm_r": (joints["r_shoulder"], joints["r_elbow"]),
        "forearm_r": (joints["r_elbow"], lerp(joints["r_elbow"], joints["r_wrist"], 1.32)),
        "upperarm_l": (joints["l_shoulder"], joints["l_elbow"]),
        "forearm_l": (joints["l_elbow"], lerp(joints["l_elbow"], joints["l_wrist"], 1.32)),
    }
    nearest = np.argmin(np.stack([_dist_to_segment(xx, yy, a[0], a[1], b[0], b[1]) for a, b in bones.values()]), axis=0)
    out = labels.copy()
    out[np.isin(labels, arm_ids) & ~arms] = PART_NAME_TO_ID["body_legs"]
    for index, part in enumerate(bones):
        out[arms & (nearest == index)] = PART_NAME_TO_ID[part]
    return out


def body_garments(layers: list[dict[str, Any]], labels: np.ndarray,
                  joints: dict[str, Any]) -> tuple[np.ndarray, dict[str, dict[str, int]]]:
    """`labels` with body clothing cut into a limb given back to the body; and what moved
    ({limb: {layer: pixels}}).

    A limb's pixels move when their frontmost layer belongs to the body alone, that layer
    shows on at most `WORN_BY_LIMB` of the limb, and the piece they form touches the body's
    pixels of that layer and lies within `ALONG_BODY` arm lengths of them: cloth that goes on
    from the body's, so it stays with the body."""
    from .segment import _arm_length, _grown

    _, front, assigned = _assign(layers, labels)
    body = labels == PART_NAME_TO_ID["body_legs"]
    reach = ALONG_BODY * _arm_length(joints, labels.shape[0])
    out = labels.copy()
    moved: dict[str, dict[str, int]] = {}
    for part in (*LIMBS, *LEG_PARTS):  # a cape over a leg goes back to the body like a tabard over an arm
        limb = labels == PART_NAME_TO_ID[part]
        if not limb.any():
            continue
        for index, layer in enumerate(layers):
            if assigned[layer["name"]] != ["body_legs"]:
                continue
            worn = limb & (front == index)
            if not worn.any() or worn.sum() > WORN_BY_LIMB * limb.sum():
                continue
            body_cloth = body & (front == index)
            far = worn & ~_grown(body_cloth, reach)
            if far.any():
                worn &= ~_touching(worn, far)
            cloth = _touching(worn, body_cloth) if worn.any() else worn
            if cloth.any():
                out[cloth] = PART_NAME_TO_ID["body_legs"]
                moved.setdefault(part, {})[layer["name"]] = int(cloth.sum())
    return out, moved


def part_fills(layers: list[dict[str, Any]], labels: np.ndarray) -> tuple[dict[str, dict[str, np.ndarray]], dict[str, list[str]]]:
    """Per part, See-through's colour (`rgb`) and where it has some (`mask`), from the layers
    that belong to it; and which parts each layer was given to."""
    solid, _, assigned = _assign(layers, labels)

    h, w = labels.shape
    fills: dict[str, dict[str, np.ndarray]] = {
        part: {"rgb": np.zeros((h, w, 3), dtype=np.float32), "mask": np.zeros((h, w), dtype=bool)} for part in ALL_PARTS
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
