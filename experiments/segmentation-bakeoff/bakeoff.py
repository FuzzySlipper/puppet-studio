"""Segmentation bake-off: which method decides best which painted pixels are arm, head or body.

    python3 bakeoff.py masks  --host HOST:PORT --methods lip,deeplab,segformer,sam3 --out OUT CHAR_DIR...
    python3 bakeoff.py layers --host HOST:PORT --out OUT CHAR_DIR...      (See-through, for figures without seethrough/)
    python3 bakeoff.py score  --out OUT CHAR_DIR...

Every method only says which pixels are arm. One shared step makes part labels from that: arm
pixels go to the nearest of the four arm bones (so upper arm vs forearm and left vs right always
come from the measured joints), the head is the joint capsules' head for every method, the rest
of the figure is body, then the template's body zones. So the scores compare where each method
puts the arm's outline, not how it names sides. (Head masks are kept in the .npz files: SAM3's
point prompt caught only a visor slit, the parsers hair and horns; heads are not where rigs tear.)

Scores per figure and method (`score` writes OUT/scores.json and sheets):
- the rig audits (`audits.run_audits`): contact (tear risk) and bleed;
- ink: the share of the limb/head-to-body cut lying on the painting's ink lines, over the
  share of all figure pixels that do (1.0 is a cut placed at random; a cut along the painted
  outline between arm and torso scores high);
- arm cover: method arm pixels over the joint capsules' arm pixels (a method that misses an
  arm leaves it painted on the body, which no audit sees);
- crack: gap pixels opened in the baked combat_reel beyond the rest frame (`build`, scale 1).
"""

from __future__ import annotations

import argparse
import io
import json
import shutil
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "studio"))

from puppet_studio import PART_NAME_TO_ID, comfy, seethrough  # noqa: E402
from puppet_studio.audits import _dilate3, run_audits  # noqa: E402
from puppet_studio.segment import _dist_to_segment, apply_body_zones, lerp, segment_from_pose  # noqa: E402

ARMS = ["upperarm_r", "forearm_r", "upperarm_l", "forearm_l"]
# Easy-Use humanSegmentation classes (mask_components): arms with hands/gloves, and the head.
PARSERS = {
    "lip": ("human_parsing_lip", [3, 14, 15], [1, 2, 4, 13]),  # LIP: glove, left/right arm; hat, hair, sunglasses, face
    "deeplab": ("human_parts (deeplabv3p)", [7, 8], [1, 2, 3]),  # positions: left/right arm; face, hair, glasses
    "segformer": ("segformer_b3_clothes", [14, 15], [1, 2, 3, 11]),  # left/right arm; hat, hair, sunglasses, face
}
SAM3 = "sam3.1_multiplex_fp16.safetensors"


# ---------------------------------------------------------------- ComfyUI
def _queue(host: str, graph: dict[str, Any], timeout_s: float = 3600) -> dict[str, Any]:
    body = json.dumps({"prompt": graph}).encode()
    request = urllib.request.Request(f"http://{host}/prompt", data=body, headers={"Content-Type": "application/json"})
    reply = json.loads(urllib.request.urlopen(request, timeout=60).read())
    if reply.get("node_errors"):
        raise RuntimeError(json.dumps(reply["node_errors"])[:2000])
    prompt_id = reply["prompt_id"]
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        time.sleep(2)
        history = json.loads(urllib.request.urlopen(f"http://{host}/history/{prompt_id}", timeout=60).read())
        entry = history.get(prompt_id)
        if not entry:
            continue
        if entry.get("status", {}).get("status_str") == "error":
            raise RuntimeError(f"{prompt_id}: {json.dumps(entry['status'])[:2000]}")
        if entry.get("status", {}).get("completed"):
            return entry["outputs"]
    raise TimeoutError(prompt_id)


def _fetch_mask(host: str, outputs: dict[str, Any], node: str, size: tuple[int, int]) -> np.ndarray:
    image = outputs[node]["images"][0]
    query = urllib.parse.urlencode({k: image[k] for k in ("filename", "subfolder", "type")})
    im = Image.open(io.BytesIO(urllib.request.urlopen(f"http://{host}/view?{query}", timeout=120).read())).convert("L")
    if im.size != size:
        im = im.resize(size, Image.Resampling.BILINEAR)
    return np.array(im) >= 128


def _save(graph: dict[str, Any], node: str, mask: list[Any]) -> None:
    graph[f"{node}_img"] = {"class_type": "MaskToImage", "inputs": {"mask": mask}}
    graph[node] = {"class_type": "SaveImage", "inputs": {"images": [f"{node}_img", 0], "filename_prefix": "bakeoff"}}


def parser_masks(host: str, method: str, painting: Path, size: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    name, arms, head = PARSERS[method]
    g: dict[str, Any] = {"load": {"class_type": "LoadImage", "inputs": {"image": comfy.upload(host, painting)}}}
    for key, components in (("arms", arms), ("head", head)):
        g[f"seg_{key}"] = {"class_type": "easy humanSegmentation", "inputs": {
            "image": ["load", 0], "method": name, "confidence": 0.4, "crop_multi": 0.0,
            "mask_components": ",".join(str(c) for c in components)}}
        _save(g, f"out_{key}", [f"seg_{key}", 1])
    outputs = _queue(host, g)
    return _fetch_mask(host, outputs, "out_arms", size), _fetch_mask(host, outputs, "out_head", size)


def sam3_masks(host: str, painting: Path, joints: dict[str, Any], size: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """SAM3 with point prompts from the measured joints: each arm clicked along its own bones,
    the chest, hips and the other arm as negatives; the head at the nose, the chest negative."""
    def pts(points: list[list[float]]) -> str:
        return json.dumps([{"x": int(round(p[0])), "y": int(round(p[1]))} for p in points])

    chest = lerp(joints["neck"], lerp(joints["r_hip"], joints["l_hip"], 0.5), 0.35)
    belly = lerp(joints["neck"], lerp(joints["r_hip"], joints["l_hip"], 0.5), 0.75)
    side_points = {}
    for s in ("r", "l"):
        sh, el, wr = joints[f"{s}_shoulder"], joints[f"{s}_elbow"], joints[f"{s}_wrist"]
        side_points[s] = [lerp(sh, el, 0.5), el, lerp(el, wr, 0.5), lerp(el, wr, 1.1)]
    g: dict[str, Any] = {
        "load": {"class_type": "LoadImage", "inputs": {"image": comfy.upload(host, painting)}},
        "ckpt": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": SAM3}},
    }
    prompts = {
        "arm_r": (side_points["r"], [chest, belly, joints["nose"]] + side_points["l"][:2]),
        "arm_l": (side_points["l"], [chest, belly, joints["nose"]] + side_points["r"][:2]),
        "head": ([joints["nose"], lerp(joints["r_eye"], joints["l_eye"], 0.5)], [chest, belly]),
    }
    for key, (pos, neg) in prompts.items():
        g[f"pos_{key}"] = {"class_type": "PrimitiveString", "inputs": {"value": pts(pos)}}
        g[f"neg_{key}"] = {"class_type": "PrimitiveString", "inputs": {"value": pts(neg)}}
        g[f"det_{key}"] = {"class_type": "SAM3_Detect", "inputs": {
            "model": ["ckpt", 0], "image": ["load", 0], "threshold": 0.5, "refine_iterations": 2,
            "individual_masks": False, "positive_coords": [f"pos_{key}", 0], "negative_coords": [f"neg_{key}", 0]}}
        _save(g, f"out_{key}", [f"det_{key}", 0])
    outputs = _queue(host, g)
    arms = _fetch_mask(host, outputs, "out_arm_r", size) | _fetch_mask(host, outputs, "out_arm_l", size)
    return arms, _fetch_mask(host, outputs, "out_head", size)


def seethrough_masks(char: Path, rgba: Image.Image, capsules: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """See-through: pixels whose frontmost layer belongs to an arm (or the head), by position."""
    layers = seethrough.load_layers(char, rgba.size)
    _, front, assigned = seethrough._assign(layers, capsules)
    arms = np.zeros(capsules.shape, bool)
    head = np.zeros(capsules.shape, bool)
    for index, layer in enumerate(layers):
        parts = assigned[layer["name"]]
        if any(p in ARMS for p in parts):
            arms |= front == index
        elif parts == ["head"] or (parts and "head" in parts and "body_legs" not in parts):
            head |= front == index
    return arms, head


# ---------------------------------------------------------------- labels
def compose(rgba: Image.Image, pose: dict[str, Any], arms: np.ndarray, head: np.ndarray,
            zones: list[Any] | None) -> np.ndarray:
    # `head` is the capsules' head (see the module docstring).
    """Part labels from a method's arm and head pixels (see the module docstring)."""
    fg = np.array(rgba)[..., 3] > 20
    j = pose["joints"]
    h, w = fg.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    bones = {
        "upperarm_r": (j["r_shoulder"], j["r_elbow"]),
        "forearm_r": (j["r_elbow"], lerp(j["r_elbow"], j["r_wrist"], 1.32)),
        "upperarm_l": (j["l_shoulder"], j["l_elbow"]),
        "forearm_l": (j["l_elbow"], lerp(j["l_elbow"], j["l_wrist"], 1.32)),
    }
    arms = with_outline(clean(arms & fg), fg)
    dist = np.stack([_dist_to_segment(xx, yy, a[0], a[1], b[0], b[1]) for a, b in bones.values()])
    nearest = np.argmin(dist, axis=0)
    labels = np.zeros((h, w), np.uint8)
    labels[fg] = PART_NAME_TO_ID["body_legs"]
    labels[fg & head] = PART_NAME_TO_ID["head"]
    for index, part in enumerate(bones):
        labels[fg & arms & (nearest == index)] = PART_NAME_TO_ID[part]
    if zones:
        labels = apply_body_zones(labels, pose, zones)
    return labels


def clean(mask: np.ndarray, keep: float = 0.02) -> np.ndarray:
    """A method's arm mask with its holes filled and its specks dropped (pieces under `keep` of
    the largest), the same for every method: a hole left as body stays behind when the arm moves."""
    from scipy import ndimage

    filled = ndimage.binary_fill_holes(mask)
    pieces, count = ndimage.label(filled, structure=np.ones((3, 3)))
    if count == 0:
        return filled
    sizes = ndimage.sum(filled, pieces, range(1, count + 1))
    return np.isin(pieces, 1 + np.flatnonzero(sizes >= keep * sizes.max()))


FALLBACK = 0.5  # a capsule arm part the method covers less than this of is taken whole


def with_fallback(arms: np.ndarray, capsules: np.ndarray) -> np.ndarray:
    """A method's arms plus each capsule arm part it mostly missed (a sleeve inside topwear, an
    arm See-through left out): the missed part then moves as the capsules cut it."""
    out = arms.copy()
    for part in ARMS:
        own = capsules == PART_NAME_TO_ID[part]
        if own.any() and (arms & own).sum() < FALLBACK * own.sum():
            out |= own
    return out


def with_outline(arms: np.ndarray, fg: np.ndarray, r: int = 4) -> np.ndarray:
    """Give an arm the thin slivers of figure left between it and the background (its ink
    outline, which a mask can stop just inside of): left as body, such a ribbon makes the body's
    backfill bridge the whole arm, and a dark ghost arm stays behind when it moves."""
    from scipy import ndimage

    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    disk = xx * xx + yy * yy <= r * r
    body = fg & ~arms
    thick = ndimage.binary_opening(body, structure=disk)
    sliver = body & ~thick & ndimage.binary_dilation(arms, structure=disk, iterations=2)
    return arms | sliver


def ink_score(rgba: Image.Image, labels: np.ndarray) -> dict[str, float]:
    """How much of the limb/head-to-body cut lies on ink, relative to chance."""
    arr = np.array(rgba).astype(np.float32)
    fg = arr[..., 3] > 20
    lum = 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]
    gy, gx = np.gradient(lum)
    grad = np.hypot(gx, gy)
    ink = fg & ((lum <= np.percentile(lum[fg], 20)) | (grad >= np.percentile(grad[fg], 80)))
    near_ink = _dilate3(_dilate3(ink))
    body = labels == PART_NAME_TO_ID["body_legs"]
    other = fg & ~body
    cut = (body & _dilate3(other)) | (other & _dilate3(body))
    if not cut.any():
        return {"ink": 0.0, "cut_px": 0}
    on = float(near_ink[cut].mean())
    chance = float(near_ink[fg].mean())
    return {"ink": round(on / chance, 3), "cut_px": int(cut.sum())}


def cracks(frames: Path, r: int = 5) -> int:
    """Gap pixels the figure closes over (morphological close), summed over frames, minus the rest frame's share."""
    from scipy import ndimage

    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    disk = xx * xx + yy * yy <= r * r
    counts = []
    for p in sorted(frames.glob("f_*.png")):
        a = np.array(Image.open(p))[..., 3] > 128
        counts.append(int((ndimage.binary_closing(a, structure=disk) & ~a).sum()))
    return int(sum(c - counts[0] for c in counts))


# ---------------------------------------------------------------- phases
def load(char: Path) -> tuple[Image.Image, dict[str, Any], dict[str, Any]]:
    rgba = Image.open(char / "source_rgba.png").convert("RGBA")
    pose = json.loads((char / "pose.json").read_text())
    cfg = json.loads((char / "character.json").read_text())
    return rgba, pose, cfg


def zones_of(cfg: dict[str, Any]) -> list[Any] | None:
    if not cfg.get("template"):
        return None
    from puppet_studio.templates import load_template

    return load_template(cfg["template"]).get("body_zones")


def cmd_masks(args: argparse.Namespace) -> None:
    for char in args.chars:
        rgba, pose, _ = load(char)
        painting = args.out / char.name / "painting.png"
        painting.parent.mkdir(parents=True, exist_ok=True)
        # The figure on white, so the parsers see what the painting shows and no green ground.
        flat = Image.new("RGB", rgba.size, (255, 255, 255))
        flat.paste(rgba, mask=rgba.getchannel("A"))
        flat.save(painting)
        for method in args.methods.split(","):
            target = args.out / char.name / f"{method}.npz"
            if target.exists():
                continue
            started = time.time()
            if method == "sam3":
                arms, head = sam3_masks(args.host, painting, pose["joints"], rgba.size)
            else:
                arms, head = parser_masks(args.host, method, painting, rgba.size)
            np.savez_compressed(target, arms=arms, head=head)
            print(char.name, method, f"{time.time() - started:.0f}s", int(arms.sum()), int(head.sum()), flush=True)


def cmd_layers(args: argparse.Namespace) -> None:
    for char in args.chars:
        work = args.out / char.name / "st"
        if (char / seethrough.FOLDER / "layers.json").exists() or (work / seethrough.FOLDER / "layers.json").exists():
            continue
        work.mkdir(parents=True, exist_ok=True)
        shutil.copy(char / "source.png", work / "source.png")
        seethrough.decompose(work, args.host)
        print(char.name, "layers", flush=True)


def cmd_score(args: argparse.Namespace) -> None:
    from puppet_studio.pipeline import build_character
    from puppet_studio.segment import render_label_overlay

    scores: dict[str, Any] = {}
    for char in args.chars:
        rgba, pose, cfg = load(char)
        zones = zones_of(cfg)
        capsules = segment_from_pose(rgba, pose)
        capsules_z = apply_body_zones(capsules, pose, zones) if zones else capsules
        cap_arms = np.isin(capsules_z, [PART_NAME_TO_ID[p] for p in ARMS])
        head = capsules == PART_NAME_TO_ID["head"]
        methods: dict[str, np.ndarray] = {"capsules": capsules_z}
        layer_dir = char if (char / seethrough.FOLDER / "layers.json").exists() else args.out / char.name / "st"
        if (layer_dir / seethrough.FOLDER / "layers.json").exists():
            arms, _ = seethrough_masks(layer_dir, rgba, capsules)
            methods["seethrough"] = compose(rgba, pose, arms, head, zones)
            methods["seethrough_fallback"] = compose(rgba, pose, with_fallback(arms, capsules), head, zones)
        for npz in sorted((args.out / char.name).glob("*.npz")):
            methods[npz.stem] = compose(rgba, pose, np.load(npz)["arms"], head, zones)

        scores[char.name] = {}
        for method, labels in methods.items():
            work = args.out / char.name / "rigs" / method
            if work.exists():
                shutil.rmtree(work)
            work.mkdir(parents=True)
            for name in ("source.png", "source_rgba.png", "pose.json"):
                shutil.copy(char / name, work / name)
            # Smear backfill for every method: See-through backfill would move garment pixels
            # between parts after the method chose them.
            (work / "character.json").write_text(json.dumps({k: v for k, v in cfg.items() if k != "backfill"}))
            for folder in ("assets", seethrough.FOLDER):
                if (char / folder).exists():
                    shutil.copytree(char / folder, work / folder)
            if (char / "measurement.json").exists():
                shutil.copy(char / "measurement.json", work / "measurement.json")
            Image.fromarray(labels).save(work / "part_labels.png")
            render_label_overlay(rgba, labels).save(args.out / char.name / f"overlay_{method}.png")
            built = build_character(work, bake=True, save_frames=True)
            checked = run_audits(work)
            arm_px = int(np.isin(labels, [PART_NAME_TO_ID[p] for p in ARMS]).sum())
            scores[char.name][method] = {
                "status": built["status"],
                "warnings": [w.split(":")[0] for w in built["assertions"]["warnings"]],
                "contact": {p: v["ratio"] for p, v in checked["checks"]["contact"].items()},
                "bleed": {p: v["share"] for p, v in checked["checks"]["bleed"].items()},
                **ink_score(rgba, labels),
                "arm_cover": round(arm_px / max(int(cap_arms.sum()), 1), 3),
                "crack": cracks(work / "baked" / "combat_reel" / "frames"),
            }
            print(char.name, method, json.dumps(scores[char.name][method]), flush=True)
    (args.out / "scores.json").write_text(json.dumps(scores, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    for name in ("masks", "layers", "score"):
        p = sub.add_parser(name)
        p.add_argument("chars", type=Path, nargs="+")
        p.add_argument("--out", type=Path, required=True)
        if name != "score":
            p.add_argument("--host", required=True)
        if name == "masks":
            p.add_argument("--methods", default="lip,deeplab,segformer,sam3")
    args = parser.parse_args()
    {"masks": cmd_masks, "layers": cmd_layers, "score": cmd_score}[args.cmd](args)


if __name__ == "__main__":
    main()
