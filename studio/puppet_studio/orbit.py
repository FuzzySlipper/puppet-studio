"""Skeleton-guided H3 REF2VA orbit pipeline for puppet-studio.

Turns one approved character painting (plus a template's 3D skeleton) into:
  1. `orbit/guide/` — native 3D capsule shaded + depth orbit guide (no Blender)
  2. `orbit/frames/` — 73-frame style-preserving H3 REF2VA orbit clip via ComfyUI
  3. `orbit/bank/` — 24-angle 3D-depth-aware per-part view bank (with occlusion filtering
     and optional See-through torso backfill)
  4. `build/orbit.clm` — single Catchlight `.clm` puppet holding all 8 unmirrored facings
     switched by a `facing` parameter (`0..7`: s, sw, w, nw, n, ne, e, se)

Shared-guide modular wardrobes reuse the base body's exact `orbit/guide/` so dressed outfits
and alternate heads land pixel-registered on the same 3D skeleton across all 360 degrees.
"""

from __future__ import annotations

from collections import deque
import json
import math
from pathlib import Path
import shutil
import time
import urllib.parse
import urllib.request
from typing import Any

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import binary_dilation, distance_transform_edt, label as cc_label

from . import comfy
from .orbit_guide import (
    DEFAULT_BACKDROP,
    DEFAULT_FRAMES,
    DEFAULT_PITCH,
    DEFAULT_SIZE,
    ORBIT_PART_ID,
    ORBIT_PARTS,
    build_orbit_guide,
    build_primitives,
    prepare_reference_painting,
    project_point,
    render_frame_analytic,
)
from .pipeline import _rect_str, _run_core
from .skeleton import facing as skeleton_facing, walk_turns
from .spec_builder import _build_clips, _default_transform, _grid_mesh, _scalar_binding_1d
from .templates import load_template
from .wardrobe import _opacity_steps

ORBIT_DIR = "orbit"
FACING_NAMES = ("s", "sw", "w", "nw", "n", "ne", "e", "se")
FACING_YAWS = (0.0, -45.0, -90.0, -135.0, 180.0, 135.0, 90.0, 45.0)
FACING_FRAMES_73 = (0, 9, 18, 27, 36, 45, 54, 63)

H3_DEFAULTS = {
    "unet": "minimax_h3_ref2va_pruned_int8_convrot.safetensors",
    "vae": "minimax_h3_video_vae_fp16.safetensors",
    "lora": "minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16.safetensors",
    "control_model": "minimax_h3_fun_controlnet_union_pruned_int8_convrot.safetensors",
    "clip_nvfp4": "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
    "clip_int8": "qwen3vl_32b_minimax_h3_int8_convrot.safetensors",
    "steps": 4,
    "depth_strength": 0.5,
    "sampler": "res_multistep",
    "scheduler": "simple",
}

PART_OVERLAY_COLORS = {
    "torso": (210, 60, 60),
    "head": (240, 220, 70),
    "upperarm_r": (60, 160, 240),
    "forearm_r": (110, 220, 255),
    "upperarm_l": (170, 90, 240),
    "forearm_l": (230, 140, 255),
    "thigh_r": (70, 200, 110),
    "shin_r": (130, 245, 160),
    "thigh_l": (240, 140, 50),
    "shin_l": (255, 195, 100),
}


# --- Character context & default orbit prompt ------------------------------------------------

def _character_defaults(char_dir: Path) -> dict[str, Any]:
    """Read template id, source painting, subject, and style summary from character/generation records."""
    cfg_path = char_dir / "character.json"
    gen_path = char_dir / "generation.json"
    cfg = json.loads(cfg_path.read_text()) if cfg_path.exists() else {}
    gen = json.loads(gen_path.read_text()) if gen_path.exists() else {}

    template_id = cfg.get("template") or (gen.get("template", {}).get("id") if isinstance(gen.get("template"), dict) else None)
    subject = gen.get("subject") or cfg.get("name") or char_dir.name
    style_desc = ""
    if isinstance(gen.get("style"), dict):
        prefix = gen["style"].get("prefix", "")
        suffix = gen["style"].get("suffix", "")
        style_desc = ", ".join(p.strip(" ,") for p in (prefix, suffix) if p)

    source = None
    if (char_dir / "source.png").exists():
        source = char_dir / "source.png"
    elif gen.get("rounds"):
        for r in reversed(gen["rounds"]):
            chosen = r.get("review", {}).get("chosen")
            if chosen is not None and str(chosen) in gen.get("candidates", {}):
                cand = char_dir / gen["candidates"][str(chosen)]
                if cand.exists():
                    source = cand
                    break

    armed = bool(cfg.get("weapon") or gen.get("weapon"))
    return {
        "template_id": template_id,
        "subject": subject,
        "style_desc": style_desc,
        "source": source,
        "armed": armed,
        "cfg": cfg,
        "gen": gen,
    }


def compose_orbit_prompt(
    subject: str,
    *,
    pitch_deg: float = DEFAULT_PITCH,
    lighting: str = "even",
    hands: str = "fists",
    style_desc: str = "",
    has_back: bool = False,
    backdrop_name: str = "bright green",
) -> str:
    """Build a crisp H3 REF2VA turntable prompt aligned with the native guide."""
    view_phrase = (
        f"a fixed elevated {pitch_deg:.0f}-degree overhead angle"
        if pitch_deg >= 8.0
        else "eye level"
    )
    light_phrase = (
        "evenly lit from all directions with soft neutral ambient lighting"
        if lighting == "even"
        else "fixed soft studio lighting"
    )
    hand_phrase = (
        "clenched empty hands"
        if hands == "fists"
        else "relaxed open empty hands"
    )
    back_phrase = (
        " <Picture 2> is the approved back appearance."
        if has_back
        else ""
    )
    style_tail = f" {style_desc}." if style_desc else " crisp dark ink outlines, opaque matte gouache illustration style."
    return (
        f"<Video 1> is a guide to the camera path, viewpoint, timing and studio lighting. "
        f"The camera orbits smoothly once 360 degrees around one stationary figure from {view_phrase}, "
        f"at an even speed and fixed distance: starting at the front view, passing round the right side at one quarter, "
        f"directly behind at halfway, round the left side at three quarters, and returning smoothly to the opening front view. "
        f"<Picture 1> is the approved front appearance of {subject}.{back_phrase} "
        f"Keep that exact face, proportions, costume, colours and 2D painted style consistently in every view including the back and sides.{style_tail} "
        f"The figure stands perfectly still in the exact stance of <Video 1>, feet planted apart, arms held clear of the torso with {hand_phrase}. "
        f"The entire figure stays inside the frame. Plain flat solid {backdrop_name} backdrop, {light_phrase}, "
        f"with no floor, no cast shadow, and no props. Only the camera moves. The figure does not turn, shift, breathe or sway."
    )


# --- Step 1: Native 3D guide -----------------------------------------------------------------

def make_guide(
    char_dir: Path,
    *,
    template_id: str | None = None,
    front: Path | None = None,
    back: Path | None = None,
    subject: str | None = None,
    pitch_deg: float = DEFAULT_PITCH,
    path: str = "level",
    lighting: str = "even",
    hands: str | None = None,
    size: int = DEFAULT_SIZE,
    frames: int = DEFAULT_FRAMES,
    spread_arms_deg: float = 0.0,
    backdrop: tuple[int, int, int] = DEFAULT_BACKDROP,
    prompt: str | None = None,
    encode_video: bool = True,
) -> dict[str, Any]:
    """Create `<char-dir>/orbit/guide/` using puppet-studio's native 3D capsule renderer."""
    info = _character_defaults(char_dir)
    tid = template_id or info["template_id"]
    if not tid:
        raise ValueError(f"{char_dir}: no template recorded; pass --template <id> (a template with a 3D skeleton).")
    template = load_template(tid)
    front_path = front or info["source"]
    if front_path is None or not front_path.exists():
        raise ValueError(f"{char_dir}: no source painting found; pass --source <front.png>.")
    hand_mode = hands or ("fists" if info["armed"] else "open")

    orbit_dir = char_dir / ORBIT_DIR
    guide_dir = orbit_dir / "guide"
    summary = build_orbit_guide(
        template,
        guide_dir,
        front_painting=front_path,
        back_painting=back,
        size=size,
        frames=frames,
        pitch_deg=pitch_deg,
        path=path,
        lighting=lighting,
        hands=hand_mode,
        backdrop=backdrop,
        spread_arms_deg=spread_arms_deg,
        encode_video=encode_video,
    )
    prompt_text = prompt or compose_orbit_prompt(
        subject or info["subject"],
        pitch_deg=pitch_deg,
        lighting=lighting,
        hands=hand_mode,
        style_desc=info["style_desc"],
        has_back=back is not None,
    )
    (orbit_dir / "prompt.txt").write_text(prompt_text.strip() + "\n")
    summary["prompt_file"] = str(orbit_dir / "prompt.txt")
    return summary


# --- Step 2: Self-contained ComfyUI H3 REF2VA runner -----------------------------------------

def _detect_h3_clip(host: str, explicit: str | None = None) -> str:
    if explicit:
        return explicit
    try:
        info = json.loads(urllib.request.urlopen(f"http://{host}/object_info/CLIPLoader", timeout=15).read())
        choices = info["CLIPLoader"]["input"]["required"]["clip_name"][0]
        # Prefer NVFP4 on Blackwell (gpu-lab) when available, else INT8 ConvRot (Strix Halo)
        if H3_DEFAULTS["clip_nvfp4"] in choices and ("192.168.1.20" in host or "gpu-lab" in host):
            return H3_DEFAULTS["clip_nvfp4"]
        if H3_DEFAULTS["clip_int8"] in choices:
            return H3_DEFAULTS["clip_int8"]
        if H3_DEFAULTS["clip_nvfp4"] in choices:
            return H3_DEFAULTS["clip_nvfp4"]
    except Exception:
        pass
    return H3_DEFAULTS["clip_nvfp4"] if "192.168.1.20" in host else H3_DEFAULTS["clip_int8"]


def _h3_orbit_graph(
    *,
    video_name: str,
    depth_name: str,
    image_names: list[str],
    prompt: str,
    size: int,
    frames: int,
    seed: int,
    clip_name: str,
    unet_name: str,
    vae_name: str,
    lora_name: str | None,
    control_model: str,
    depth_strength: float,
    steps: int,
    sampler: str,
    scheduler: str,
    prefix: str,
    free_after_encode: bool = True,
) -> dict[str, Any]:
    enc: dict[str, Any] = {
        "clip": ["2", 0],
        "vae": ["3", 0],
        "prompt": prompt,
        "width": size,
        "height": size,
        "length": frames,
        "ref_image_size": "match",
        "ref_videos.ref_video_0": ["22", 0],
    }
    g: dict[str, Any] = {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": unet_name, "weight_dtype": "default"}},
        "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": clip_name, "type": "minimax", "device": "default"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": vae_name}},
        "21": {"class_type": "LoadVideo", "inputs": {"file": video_name}},
        "22": {"class_type": "GetVideoComponents", "inputs": {"video": ["21", 0]}},
        "20": {"class_type": "MiniMaxH3ReferenceToVideo", "inputs": enc},
    }
    for i, name in enumerate(image_names):
        g[str(10 + i)] = {"class_type": "LoadImage", "inputs": {"image": name}}
        enc[f"ref_images.ref_image_{i}"] = [str(10 + i), 0]

    pos: list[Any] = ["20", 0]
    lat: list[Any] = ["20", 1]
    if free_after_encode:
        g["25"] = {
            "class_type": "VRAM_Debug",
            "inputs": {"empty_cache": True, "gc_collect": True, "unload_all_models": True, "any_input": pos},
        }
        pos = ["25", 0]

    model: list[Any] = ["1", 0]
    if lora_name:
        g["4"] = {
            "class_type": "LoraLoaderModelOnly",
            "inputs": {"model": model, "lora_name": lora_name, "strength_model": 1.0},
        }
        model = ["4", 0]

    if depth_strength > 0.0:
        g["60p"] = {"class_type": "ModelPatchLoader", "inputs": {"name": control_model}}
        g["70c"] = {"class_type": "LoadVideo", "inputs": {"file": depth_name}}
        g["80c"] = {"class_type": "GetVideoComponents", "inputs": {"video": ["70c", 0]}}
        g["90c"] = {
            "class_type": "MiniMaxH3FunControlNetApply",
            "inputs": {
                "model": model,
                "model_patch": ["60p", 0],
                "vae": ["3", 0],
                "strength": float(depth_strength),
                "start_percent": 0.0,
                "end_percent": 1.0,
                "control_video": ["80c", 0],
            },
        }
        model = ["90c", 0]

    g.update({
        "30": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": sampler}},
        "31": {"class_type": "BasicScheduler", "inputs": {"model": model, "scheduler": scheduler, "steps": steps, "denoise": 1.0}},
        "32": {"class_type": "BasicGuider", "inputs": {"model": model, "conditioning": pos}},
        "33": {"class_type": "RandomNoise", "inputs": {"noise_seed": seed}},
        "34": {"class_type": "SamplerCustomAdvanced", "inputs": {"noise": ["33", 0], "guider": ["32", 0], "sampler": ["30", 0], "sigmas": ["31", 0], "latent_image": lat}},
        "35": {"class_type": "VAEDecode", "inputs": {"samples": ["34", 0], "vae": ["3", 0]}},
        "36": {"class_type": "SaveImage", "inputs": {"images": ["35", 0], "filename_prefix": prefix}},
    })
    return g


def _upload_named(host: str, path: Path) -> str:
    """Upload an image or MP4 to ComfyUI's input directory and return its relative name."""
    name = comfy.upload(host, path)
    return name


def run_orbit(
    char_dir: Path,
    host: str,
    *,
    guide_from: Path | None = None,
    front: Path | None = None,
    back: Path | None = None,
    prompt_text: str | None = None,
    seed: int = 610113050,
    steps: int = H3_DEFAULTS["steps"],
    depth_strength: float = H3_DEFAULTS["depth_strength"],
    lora: str | None = H3_DEFAULTS["lora"],
    clip_name: str | None = None,
    timeout_s: float = 14400.0,
) -> dict[str, Any]:
    """Run H3 REF2VA on `host` using `<char-dir>/orbit/guide/` (or `--guide-from` for shared-guide wardrobes)."""
    orbit_dir = char_dir / ORBIT_DIR
    orbit_dir.mkdir(parents=True, exist_ok=True)
    guide_dir = (guide_from / ORBIT_DIR / "guide") if (guide_from and (guide_from / ORBIT_DIR / "guide").exists()) else (guide_from or (orbit_dir / "guide"))
    if not (guide_dir / "cameras.json").exists() or not (guide_dir / "shaded.mp4").exists():
        raise FileNotFoundError(f"Orbit guide not found at {guide_dir}; run `puppet-studio orbit guide` first.")

    cam_doc = json.loads((guide_dir / "cameras.json").read_text())
    size = int(cam_doc["size"])
    frames = int(cam_doc["frames"])
    backdrop = tuple(int(c) for c in cam_doc.get("backdrop", DEFAULT_BACKDROP))

    # Prepare reference image(s) framed identically to the guide
    refs_dir = orbit_dir / "refs"
    refs_dir.mkdir(exist_ok=True)
    ref_paths: list[Path] = []
    if front is not None:
        ref_paths.append(prepare_reference_painting(front, refs_dir / "ref_front.png", size=size, backdrop=backdrop))
    elif (orbit_dir / "guide" / "ref_front.png").exists() and guide_from is None:
        ref_paths.append(orbit_dir / "guide" / "ref_front.png")
    else:
        info = _character_defaults(char_dir)
        if info["source"] is None:
            raise ValueError(f"{char_dir}: pass --source <front.png> for shared-guide orbit.")
        ref_paths.append(prepare_reference_painting(info["source"], refs_dir / "ref_front.png", size=size, backdrop=backdrop))

    if back is not None:
        ref_paths.append(prepare_reference_painting(back, refs_dir / "ref_back.png", size=size, backdrop=backdrop))
    elif guide_from is None and (guide_dir / "ref_back.png").exists():
        ref_paths.append(guide_dir / "ref_back.png")

    if prompt_text is None:
        pfile = orbit_dir / "prompt.txt"
        if pfile.exists():
            prompt_text = pfile.read_text().strip()
        else:
            info = _character_defaults(char_dir)
            prompt_text = compose_orbit_prompt(
                info["subject"],
                pitch_deg=float(cam_doc.get("pitch_deg", DEFAULT_PITCH)),
                lighting=str(cam_doc.get("lighting", "even")),
                hands=str(cam_doc.get("hands", "fists")),
                style_desc=info["style_desc"],
                has_back=len(ref_paths) > 1,
            )
            pfile.write_text(prompt_text + "\n")

    resolved_clip = _detect_h3_clip(host, clip_name)
    vid_name = _upload_named(host, guide_dir / "shaded.mp4")
    dep_name = _upload_named(host, guide_dir / "depth.mp4")
    img_names = [_upload_named(host, p) for p in ref_paths]

    prefix = f"puppet-orbit/{char_dir.name}"
    graph = _h3_orbit_graph(
        video_name=vid_name,
        depth_name=dep_name,
        image_names=img_names,
        prompt=prompt_text,
        size=size,
        frames=frames,
        seed=seed,
        clip_name=resolved_clip,
        unet_name=H3_DEFAULTS["unet"],
        vae_name=H3_DEFAULTS["vae"],
        lora_name=lora,
        control_model=H3_DEFAULTS["control_model"],
        depth_strength=depth_strength,
        steps=steps,
        sampler=H3_DEFAULTS["sampler"],
        scheduler=H3_DEFAULTS["scheduler"],
        prefix=prefix,
    )
    (orbit_dir / "workflow-api.json").write_text(json.dumps(graph, indent=1))

    t0 = time.time()
    req = urllib.request.Request(
        f"http://{host}/prompt",
        data=json.dumps({"prompt": graph, "client_id": "puppet-studio-orbit"}).encode(),
        headers={"Content-Type": "application/json"},
    )
    res = json.loads(urllib.request.urlopen(req, timeout=120).read())
    pid = res.get("prompt_id")
    if res.get("node_errors") or not pid:
        raise RuntimeError(f"ComfyUI rejected orbit graph: {json.dumps(res)[:1500]}")

    missing = 0
    while True:
        try:
            hist = json.loads(urllib.request.urlopen(f"http://{host}/history/{pid}", timeout=60).read()).get(pid)
            q = None if hist else json.loads(urllib.request.urlopen(f"http://{host}/queue", timeout=60).read())
        except (OSError, ValueError):
            time.sleep(8)
            continue
        if hist and hist.get("status", {}).get("completed") is not None:
            break
        if q is not None:
            in_q = any(item[1] == pid for item in q.get("queue_running", []) + q.get("queue_pending", []))
            if in_q:
                missing = 0
            else:
                missing += 1
                if missing >= 3:
                    raise RuntimeError(f"ComfyUI orbit job {pid} disappeared from queue/history (server restart?).")
        if time.time() - t0 > timeout_s:
            raise TimeoutError(f"ComfyUI orbit job {pid} timed out after {timeout_s:.0f}s.")
        time.sleep(8)

    st = hist["status"]
    if st.get("status_str") != "success":
        raise RuntimeError(f"ComfyUI orbit job {pid} failed: {json.dumps(st)[:1500]}")

    frames_dir = orbit_dir / "frames"
    if frames_dir.exists():
        shutil.rmtree(frames_dir)
    frames_dir.mkdir(parents=True)
    count = 0
    for node_id, out in hist.get("outputs", {}).items():
        if node_id != "36":
            continue
        for im in out.get("images", []):
            query = urllib.parse.urlencode({"filename": im["filename"], "subfolder": im.get("subfolder", ""), "type": im.get("type", "output")})
            (frames_dir / f"frame_{count + 1:05d}_.png").write_bytes(
                urllib.request.urlopen(f"http://{host}/view?{query}", timeout=120).read()
            )
            count += 1

    # Write 8-direction raw contact sheet
    saved = sorted(frames_dir.glob("*.png"))
    if len(saved) >= 8:
        idxs = [round(i * (len(saved) - 1) / 8) for i in range(8)]
        tile = 272
        sheet = Image.new("RGB", (tile * 4, tile * 2), (24, 26, 32))
        dr = ImageDraw.Draw(sheet)
        for i, fidx in enumerate(idxs):
            thumb = Image.open(saved[fidx]).resize((tile, tile), Image.LANCZOS)
            x, y = (i % 4) * tile, (i // 4) * tile
            sheet.paste(thumb, (x, y))
            dr.rectangle([x + 4, y + 4, x + 100, y + 22], fill=(0, 0, 0))
            dr.text((x + 8, y + 7), f"f={fidx:02d} ({FACING_NAMES[i]})", fill=(255, 255, 255))
        sheet.save(orbit_dir / "orbit_8dir_raw.png")

    run_rec = {
        "status": "ok",
        "prompt_id": pid,
        "seconds": round(time.time() - t0, 1),
        "frames": count,
        "size": size,
        "seed": seed,
        "steps": steps,
        "depth_strength": depth_strength,
        "host": host,
        "clip": resolved_clip,
        "lora": lora,
        "guide_dir": str(guide_dir.resolve()),
        "refs": [str(p.resolve()) for p in ref_paths],
        "prompt": prompt_text,
    }
    (orbit_dir / "run.json").write_text(json.dumps(run_rec, indent=2) + "\n")
    return run_rec


# --- Step 3: Chroma cutout & 24-angle 3D-depth-aware part view bank --------------------------

def cutout_orbit_frame(im: Image.Image) -> Image.Image:
    """Cut figure from chroma-green orbit backdrop, cleanly clearing green floor shadow and interior pockets."""
    arr = np.asarray(im.convert("RGBA"), dtype=np.float32)
    r, g, b = arr[..., 0], arr[..., 1], arr[..., 2]
    h, w = r.shape
    is_green = (g > r + 18.0) & (g > b + 18.0) & (g > 35.0)
    vis = np.zeros((h, w), dtype=bool)
    q: deque[tuple[int, int]] = deque()
    for x in range(w):
        for y in (0, h - 1):
            if is_green[y, x] and not vis[y, x]:
                vis[y, x] = True
                q.append((y, x))
    for y in range(h):
        for x in (0, w - 1):
            if is_green[y, x] and not vis[y, x]:
                vis[y, x] = True
                q.append((y, x))
    while q:
        y, x = q.popleft()
        for ny, nx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
            if 0 <= ny < h and 0 <= nx < w and not vis[ny, nx] and is_green[ny, nx]:
                vis[ny, nx] = True
                q.append((ny, nx))
    pocket = (~vis) & (g > np.maximum(r, b) + 32.0) & (g > 70.0)
    bg = vis | pocket

    out_arr = arr.copy()
    out_arr[bg, 3] = 0.0
    near = binary_dilation(bg, iterations=2) & (~bg)
    cap = np.maximum(r, b) + 6.0
    green_excess = g - np.maximum(r, b)
    fringe = near & (green_excess > 12.0)
    out_arr[fringe, 3] = np.clip(255.0 * (1.0 - (green_excess[fringe] - 12.0) / 35.0), 0.0, 255.0)
    out_arr[near, 1] = np.minimum(out_arr[near, 1], cap[near])
    return Image.fromarray(out_arr.clip(0, 255).astype(np.uint8), "RGBA")


def _norm(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-8 else np.array([0.0, 1.0, 0.0], dtype=np.float64)


def part_anchors_3d(j: dict[str, np.ndarray]) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Canonical (anchor_A, tip_B, front_hint) in character space for each rigid view-bank part."""
    pelvis = 0.5 * (j["r_hip"] + j["l_hip"])
    fwd = np.array([0.0, 0.0, 1.0])
    r_fist = j["r_wrist"] + 0.30 * (j["r_wrist"] - j["r_elbow"])
    l_fist = j["l_wrist"] + 0.30 * (j["l_wrist"] - j["l_elbow"])
    r_sh_arm = j["r_shoulder"] + 0.16 * (j["r_elbow"] - j["r_shoulder"])
    l_sh_arm = j["l_shoulder"] + 0.16 * (j["l_elbow"] - j["l_shoulder"])
    return {
        "torso": (pelvis, j["neck"], fwd),
        "head": (j["neck"], j["head"], fwd),
        "upperarm_r": (r_sh_arm, j["r_elbow"], fwd),
        "forearm_r": (j["r_elbow"], r_fist, fwd),
        "upperarm_l": (l_sh_arm, j["l_elbow"], fwd),
        "forearm_l": (j["l_elbow"], l_fist, fwd),
        "thigh_r": (j["r_hip"], j["r_knee"], fwd),
        "shin_r": (j["r_knee"], j["r_ankle"], fwd),
        "thigh_l": (j["l_hip"], j["l_knee"], fwd),
        "shin_l": (j["l_knee"], j["l_ankle"], fwd),
    }


def bone_local_frame(a: np.ndarray, b: np.ndarray, front_hint: np.ndarray) -> np.ndarray:
    """3x3 matrix whose rows are orthonormal (x_axis, y_axis_along_bone, z_front)."""
    y = _norm(b - a)
    z = front_hint - np.dot(front_hint, y) * y
    if np.linalg.norm(z) < 1e-4:
        alt = np.array([1.0, 0.0, 0.0]) if abs(y[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        z = alt - np.dot(alt, y) * y
    z = _norm(z)
    x = _norm(np.cross(y, z))
    return np.stack([x, y, z], axis=0)


def segment_orbit_frame(
    rgba: np.ndarray,
    j: dict[str, np.ndarray],
    cam: dict[str, Any],
    *,
    tabard_between_legs: bool = True,
) -> tuple[np.ndarray, dict[str, float], np.ndarray, dict[str, float]]:
    """3D depth-aware capsule segmentation using the exact camera basis from `orbit_guide.py`."""
    h, w = rgba.shape[:2]
    fg = rgba[..., 3] > 24
    if not np.any(fg):
        z = np.zeros((h, w), dtype=np.uint8)
        return z, {p: 0.0 for p in ORBIT_PARTS}, np.zeros((h, w), dtype=bool), {p: 1.0 for p in ORBIT_PARTS}

    ortho = float(cam["ortho_scale"])
    px_per_m = w / ortho

    pelvis = 0.5 * (j["r_hip"] + j["l_hip"])
    chest = 0.5 * (j["r_shoulder"] + j["l_shoulder"])
    r_fist = j["r_wrist"] + 0.34 * (j["r_wrist"] - j["r_elbow"])
    l_fist = j["l_wrist"] + 0.34 * (j["l_wrist"] - j["l_elbow"])
    r_arm_start = j["r_shoulder"] + 0.22 * (j["r_elbow"] - j["r_shoulder"])
    l_arm_start = j["l_shoulder"] + 0.22 * (j["l_elbow"] - j["l_shoulder"])

    capsules: list[tuple[str, np.ndarray, np.ndarray, float, float]] = [
        ("head", j["head"] + np.array([0, -0.025, 0]), j["head"] + np.array([0, 0.04, 0]), 0.112, 0.02),
        ("torso", pelvis + np.array([0, 0.02, 0]), chest + np.array([0, -0.05, 0]), 0.145, 0.0),
        ("torso", j["r_shoulder"], j["l_shoulder"], 0.105, 0.015),
        ("torso", j["r_shoulder"] + np.array([-0.02, -0.01, 0]), j["r_shoulder"] + np.array([-0.055, -0.045, 0]), 0.082, 0.015),
        ("torso", j["l_shoulder"] + np.array([0.02, -0.01, 0]), j["l_shoulder"] + np.array([0.055, -0.045, 0]), 0.082, 0.015),
        # Tight arm radii + fist capture so hands never bleed onto hip/torso
        ("upperarm_r", r_arm_start, j["r_elbow"], 0.045, 0.025),
        ("forearm_r", j["r_elbow"], j["r_wrist"], 0.046, 0.03),
        ("forearm_r", j["r_wrist"], r_fist, 0.056, 0.032),
        ("upperarm_l", l_arm_start, j["l_elbow"], 0.045, 0.025),
        ("forearm_l", j["l_elbow"], j["l_wrist"], 0.046, 0.03),
        ("forearm_l", j["l_wrist"], l_fist, 0.056, 0.032),
        # Legs + feet
        ("thigh_r", j["r_hip"] + np.array([-0.015, -0.05, 0]), j["r_knee"], 0.072, 0.0),
        ("shin_r", j["r_knee"], j["r_ankle"], 0.055, 0.0),
        ("shin_r", j["r_ankle"], j["r_toe"], 0.052, 0.01),
        ("thigh_l", j["l_hip"] + np.array([0.015, -0.05, 0]), j["l_knee"], 0.072, 0.0),
        ("shin_l", j["l_knee"], j["l_ankle"], 0.055, 0.0),
        ("shin_l", j["l_ankle"], j["l_toe"], 0.052, 0.01),
    ]
    if tabard_between_legs:
        tabard_mid = pelvis + np.array([0.0, -0.22, 0.02])
        tabard_tip = pelvis + np.array([0.0, -0.36, 0.02])
        tabard_back = pelvis + np.array([0.0, -0.32, -0.04])
        capsules.extend([
            ("torso", pelvis, tabard_mid, 0.095, 0.005),
            ("torso", tabard_mid, tabard_tip, 0.068, 0.005),
            ("torso", pelvis, tabard_back, 0.085, 0.005),
        ])

    ys_fg, xs_fg = np.nonzero(fg)
    y0, y1 = int(ys_fg.min()), int(ys_fg.max()) + 1
    x0, x1 = int(xs_fg.min()), int(xs_fg.max()) + 1
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    fg_sub = fg[y0:y1, x0:x1]

    n_parts = len(ORBIT_PARTS)
    part_best_dist = np.full((n_parts, y1 - y0, x1 - x0), 1e6, dtype=np.float32)
    part_best_depth = np.full((n_parts, y1 - y0, x1 - x0), -1e6, dtype=np.float32)

    for pname, pa, pb, rad_m, dbias in capsules:
        pid = ORBIT_PART_ID[pname] - 1
        ax, ay, az = project_point(pa, cam, w)
        bx, by, bz = project_point(pb, cam, w)
        vx, vy = bx - ax, by - ay
        seg_len2 = vx * vx + vy * vy
        t = np.zeros_like(xx) if seg_len2 < 1e-4 else np.clip(((xx - ax) * vx + (yy - ay) * vy) / seg_len2, 0.0, 1.0)
        dist_px = np.hypot(xx - (ax + t * vx), yy - (ay + t * vy))
        norm_dist = dist_px / max(rad_m * px_per_m, 1.0)
        depth = az + t * (bz - az) + dbias
        better = norm_dist < part_best_dist[pid]
        part_best_dist[pid] = np.where(better, norm_dist, part_best_dist[pid])
        part_best_depth[pid] = np.where(better, depth, part_best_depth[pid])

    inside = part_best_dist <= 1.02
    any_inside = inside.any(axis=0)
    score_inside = np.where(inside, part_best_depth - 0.05 * part_best_dist, -1e9)
    winner_inside = np.argmax(score_inside, axis=0) + 1
    winner_nearest = np.argmin(part_best_dist, axis=0) + 1
    labels_sub = np.where(fg_sub, np.where(any_inside, winner_inside, winner_nearest), 0).astype(np.uint8)

    # Orphan pixel-island cleanup (< 4% of part's largest component)
    for pname in ORBIT_PARTS:
        pid = ORBIT_PART_ID[pname]
        m = labels_sub == pid
        if not m.any():
            continue
        comp, n_comp = cc_label(m)
        if n_comp <= 1:
            continue
        counts = np.bincount(comp.ravel())
        counts[0] = 0
        biggest = counts.max()
        small = (comp > 0) & (counts[comp] < max(25, int(0.04 * biggest)))
        if small.any():
            keep = fg_sub & (~small) & (labels_sub > 0)
            if keep.any():
                _, idx = distance_transform_edt(~keep, return_indices=True)
                labels_sub[small] = labels_sub[idx[0][small], idx[1][small]]

    torso_cap = fg_sub & (part_best_dist[ORBIT_PART_ID["torso"] - 1] <= 1.05)
    visibility: dict[str, float] = {}
    torso_overlap: dict[str, float] = {}
    for pname in ORBIT_PARTS:
        pid = ORBIT_PART_ID[pname] - 1
        cap_mask = fg_sub & (part_best_dist[pid] <= 1.0)
        denom = int(cap_mask.sum())
        if denom < 20:
            visibility[pname] = 0.0
            torso_overlap[pname] = 1.0
        else:
            won_mask = cap_mask & (labels_sub == (pid + 1))
            visibility[pname] = round(int(won_mask.sum()) / denom, 3)
            torso_overlap[pname] = round(int((won_mask & torso_cap).sum()) / max(1, int(won_mask.sum())), 3)

    torso_id = ORBIT_PART_ID["torso"]
    arm_ids = [ORBIT_PART_ID[n] for n in ("upperarm_r", "forearm_r", "upperarm_l", "forearm_l")]
    torso_occ_sub = fg_sub & (part_best_dist[torso_id - 1] <= 1.05) & np.isin(labels_sub, arm_ids)

    labels = np.zeros((h, w), dtype=np.uint8)
    labels[y0:y1, x0:x1] = labels_sub
    torso_occ = np.zeros((h, w), dtype=bool)
    torso_occ[y0:y1, x0:x1] = torso_occ_sub
    return labels, visibility, torso_occ, torso_overlap


def _backfill_torso(rgba: np.ndarray, torso_mask: np.ndarray, occ_mask: np.ndarray) -> np.ndarray:
    out = np.zeros_like(rgba)
    out[torso_mask] = rgba[torso_mask]
    fill = occ_mask & (~torso_mask)
    if fill.any() and torso_mask.any():
        _, idx = distance_transform_edt(~torso_mask, return_indices=True)
        src = rgba[idx[0][fill], idx[1][fill]].astype(np.float32)
        src[..., :3] *= 0.88
        src[..., 3] = 255.0
        out[fill] = src.clip(0, 255).astype(np.uint8)
    return out


def _crop_part(
    rgba: np.ndarray,
    labels: np.ndarray,
    pname: str,
    anchor_px: tuple[float, float],
    tip_px: tuple[float, float],
    torso_occ: np.ndarray | None = None,
) -> tuple[Image.Image, dict[str, Any]] | None:
    pid = ORBIT_PART_ID[pname]
    mask = labels == pid
    if int(mask.sum()) < 40:
        return None
    if pname == "torso" and torso_occ is not None:
        part_rgba = _backfill_torso(rgba, mask, torso_occ)
        eff = part_rgba[..., 3] > 20
    else:
        part_rgba = np.zeros_like(rgba)
        part_rgba[mask] = rgba[mask]
        if pname not in ("torso", "head"):
            h, w = mask.shape
            ax, ay = anchor_px
            yy, xx = np.ogrid[:h, :w]
            near_hinge = ((xx - ax) ** 2 + (yy - ay) ** 2) <= (16.0 ** 2)
            dil = binary_dilation(mask, iterations=10) & near_hinge & (~mask) & (rgba[..., 3] > 20)
            if dil.any():
                _, idx = distance_transform_edt(~mask, return_indices=True)
                fill = rgba[idx[0][dil], idx[1][dil]].copy()
                fill[..., 3] = 240
                part_rgba[dil] = fill
        eff = part_rgba[..., 3] > 20

    ys, xs = np.nonzero(eff)
    pad = 4
    y0, y1 = max(0, int(ys.min()) - pad), min(rgba.shape[0], int(ys.max()) + 1 + pad)
    x0, x1 = max(0, int(xs.min()) - pad), min(rgba.shape[1], int(xs.max()) + 1 + pad)
    crop = Image.fromarray(part_rgba[y0:y1, x0:x1], "RGBA")
    dx, dy = tip_px[0] - anchor_px[0], tip_px[1] - anchor_px[1]
    meta = {
        "bbox": [x0, y0, x1 - x0, y1 - y0],
        "anchor_local": [round(anchor_px[0] - x0, 2), round(anchor_px[1] - y0, 2)],
        "tip_local": [round(tip_px[0] - x0, 2), round(tip_px[1] - y0, 2)],
        "angle_rad": round(math.atan2(dy, dx), 5),
        "length_px": round(math.hypot(dx, dy), 2),
    }
    return crop, meta


def build_bank(
    char_dir: Path,
    *,
    guide_dir: Path | None = None,
    frames_dir: Path | None = None,
    bank_dir: Path | None = None,
    step: int = 3,
    tabard_between_legs: bool = True,
) -> dict[str, Any]:
    """Segment sampled orbit frames (default: 24 angles every 15 deg) into a 3D-indexed per-part view bank."""
    orbit_dir = char_dir / ORBIT_DIR
    run_path = orbit_dir / "run.json"
    run_rec = json.loads(run_path.read_text()) if run_path.exists() else {}
    g_dir = guide_dir or (Path(run_rec["guide_dir"]) if run_rec.get("guide_dir") else orbit_dir / "guide")
    f_dir = frames_dir or (orbit_dir / "frames")
    b_dir = bank_dir or (orbit_dir / "bank")

    cam_doc = json.loads((g_dir / "cameras.json").read_text())
    cam_by_f = {int(c["frame"]): c for c in cam_doc["cameras"]}
    joints = {k: np.array(v, dtype=np.float64) for k, v in cam_doc["joints_m"].items()}
    anchors = part_anchors_3d(joints)
    rest_frames = {p: bone_local_frame(*anchors[p]) for p in ORBIT_PARTS}
    prims = build_primitives(joints, cam_doc.get("widths", {}), float(cam_doc["scale_from_template"]), hands=cam_doc.get("hands", "fists"))

    frame_files = sorted(f_dir.glob("*.png"))
    if not frame_files:
        raise FileNotFoundError(f"No orbit frames in {f_dir}; run `puppet-studio orbit run` first.")

    n_total = len(frame_files)
    # Sample every `step` frames plus guarantee all 8 canonical facings are included
    canonical = [round(i * (n_total - 1) / 8) for i in range(8)] if n_total >= 8 else list(range(n_total))
    sampled = sorted(set(range(0, max(1, n_total - 1), max(1, step))) | set(canonical))
    sampled = [f for f in sampled if f < n_total and f in cam_by_f]

    if b_dir.exists():
        shutil.rmtree(b_dir)
    (b_dir / "cutouts").mkdir(parents=True)
    for p in ORBIT_PARTS:
        (b_dir / "parts" / p).mkdir(parents=True)

    manifest: dict[str, Any] = {
        "spec": "puppet-orbit-bank/1",
        "guide_dir": str(g_dir.resolve()),
        "size": int(cam_doc["size"]),
        "pitch_deg": float(cam_doc["pitch_deg"]),
        "target": cam_doc["target"],
        "ortho_scale": float(cam_doc["ortho_scale"]),
        "joints_m": cam_doc["joints_m"],
        "sample_frames": sampled,
        "facing_frames": {FACING_NAMES[i]: canonical[i] for i in range(min(8, len(canonical)))},
        "frame_iou": {},
        "parts": {p: [] for p in ORBIT_PARTS},
    }

    overlay_imgs: dict[int, Image.Image] = {}
    torso_imgs: dict[int, Image.Image] = {}
    for f in sampled:
        cam = cam_by_f[f]
        rgba_im = cutout_orbit_frame(Image.open(frame_files[f]))
        rgba_im.save(b_dir / "cutouts" / f"f{f:02d}.png")
        rgba = np.asarray(rgba_im)
        w = rgba.shape[1]

        # Measure silhouette IoU against the native analytic guide
        _, _, g_pid, _ = render_frame_analytic(prims, cam, w, lighting="flat")
        m_h3 = rgba[..., 3] > 128
        m_gd = g_pid > 0
        iou = float((m_h3 & m_gd).sum()) / max(1, int((m_h3 | m_gd).sum()))
        manifest["frame_iou"][str(f)] = round(iou, 3)

        labels, visibility, torso_occ, torso_overlap = segment_orbit_frame(
            rgba, joints, cam, tabard_between_legs=tabard_between_legs
        )
        if f in canonical:
            ov = rgba[..., :3].astype(np.float32).copy()
            for pname in ORBIT_PARTS:
                m = labels == ORBIT_PART_ID[pname]
                ov[m] = 0.52 * ov[m] + 0.48 * np.array(PART_OVERLAY_COLORS[pname], dtype=np.float32)
            bg = np.full_like(ov, (42, 46, 54))
            al = rgba[..., 3:4] / 255.0
            overlay_imgs[f] = Image.fromarray((ov * al + bg * (1.0 - al)).clip(0, 255).astype(np.uint8), "RGB")

        v_to_cam = np.asarray(cam["v_to_cam"], dtype=np.float64)
        for pname in ORBIT_PARTS:
            pa, pb, _ = anchors[pname]
            ax, ay, _ = project_point(pa, cam, w)
            bx, by, _ = project_point(pb, cam, w)
            res = _crop_part(rgba, labels, pname, (ax, ay), (bx, by), torso_occ if pname == "torso" else None)
            if res is None:
                continue
            crop_im, meta = res
            rel = f"parts/{pname}/f{f:02d}.png"
            crop_im.save(b_dir / rel)
            if pname == "torso" and f in canonical:
                torso_imgs[f] = crop_im
            d_local = rest_frames[pname] @ v_to_cam
            manifest["parts"][pname].append({
                "frame": f,
                "azimuth_deg": float(cam["azimuth_deg"]),
                "file": rel,
                "visibility": visibility[pname],
                "torso_overlap": torso_overlap[pname],
                "local_view": [round(float(x), 5) for x in d_local],
                **meta,
            })

    (b_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    # Visual segmentation check sheet
    if canonical:
        tile = 220
        sheet = Image.new("RGB", (tile * len(canonical), tile * 2), (34, 38, 46))
        dr = ImageDraw.Draw(sheet)
        for i, f in enumerate(canonical):
            if f in overlay_imgs:
                sheet.paste(overlay_imgs[f].resize((tile, tile), Image.LANCZOS), (i * tile, 0))
            dr.text((i * tile + 6, 6), f"{FACING_NAMES[i]} IoU={manifest['frame_iou'].get(str(f), 0):.2f}", fill=(255, 255, 255))
            if f in torso_imgs:
                t_im = torso_imgs[f]
                t_bg = Image.new("RGBA", (tile, tile), (42, 46, 54, 255))
                sc = min((tile - 16) / t_im.width, (tile - 16) / t_im.height)
                tr = t_im.resize((max(1, int(t_im.width * sc)), max(1, int(t_im.height * sc))), Image.LANCZOS)
                t_bg.alpha_composite(tr, ((tile - tr.width) // 2, (tile - tr.height) // 2))
                sheet.paste(t_bg.convert("RGB"), (i * tile, tile))
        sheet.save(b_dir / "seg_check.png")

    mean_iou = round(sum(manifest["frame_iou"].values()) / max(1, len(manifest["frame_iou"])), 3)
    return {
        "status": "ok",
        "bank_dir": str(b_dir),
        "angles": len(sampled),
        "mean_iou": mean_iou,
        "facing_frames": manifest["facing_frames"],
        "part_counts": {p: len(manifest["parts"][p]) for p in ORBIT_PARTS},
    }


def entry_anchor_attached(entry: dict[str, Any], margin_px: float = 2.0) -> bool:
    """True when the part's proximal joint anchor sits inside (or within `margin_px` of) its cutout.

    Rejects occluded far-side limb cutouts where a near limb chopped off the knee/elbow/hip
    leaving only a detached distal stub (e.g. a floating foot with `anchor_local[1] < 0`).
    """
    _, _, bw, bh = entry["bbox"]
    ax, ay = entry["anchor_local"]
    return (-margin_px <= ax <= bw + margin_px) and (-margin_px <= ay <= bh + margin_px)


# --- Step 4: Rung 1 Single Multi-Facing Catchlight `.clm` (`facing` param 0..7) --------------

def build_orbit_clm(char_dir: Path, *, bank_dir: Path | None = None) -> dict[str, Any]:
    """Compile ONE Catchlight `.clm` (`build/orbit.clm`) holding all 8 unmirrored orbit facings.

    Switched by a `facing` parameter (`0..7` -> `s, sw, w, nw, n, ne, e, se`), using the same
    piecewise `Opacity` binding mechanism as `wardrobe.py`, with 3D-projected `walk` motion
    computed per facing from the template's 3D skeleton.
    """
    b_dir = bank_dir or (char_dir / ORBIT_DIR / "bank")
    manifest = json.loads((b_dir / "manifest.json").read_text())
    g_dir = Path(manifest["guide_dir"])
    cam_doc = json.loads((g_dir / "cameras.json").read_text())
    cam_by_f = {int(c["frame"]): c for c in cam_doc["cameras"]}
    joints = {k: np.array(v, dtype=np.float64) for k, v in cam_doc["joints_m"].items()}
    anchors = part_anchors_3d(joints)
    w = int(manifest["size"])

    # Load template skeleton for 3D walk_turns (fallback to lineup-front if guide came from a custom template)
    template = load_template(cam_doc.get("template_id") or "lineup-front")
    base_skel = template["skeleton"]

    build_dir = char_dir / "build"
    build_dir.mkdir(parents=True, exist_ok=True)
    textures: list[dict[str, Any]] = []
    nodes: list[dict[str, Any]] = [
        {
            "id": "root",
            "parent": None,
            "name": "Root",
            "enabled": True,
            "z_order": 0.0,
            "transform": _default_transform(),
            "lock_to_root": False,
            "kind": "Group",
        }
    ]
    bindings: list[dict[str, Any]] = []

    def img_to_world(x: float, y: float) -> tuple[float, float]:
        return (x - w / 2.0, w - y)

    def make_group(nid: str, parent: str, tx: float = 0.0, ty: float = 0.0) -> dict[str, Any]:
        return {
            "id": nid, "parent": parent, "name": nid, "enabled": True, "z_order": 0.0,
            "transform": _default_transform(tx, ty), "lock_to_root": False, "kind": "Group",
        }

    def make_part(nid: str, parent: str, tex_id: str, pw: float, ph: float, tx: float, ty: float, z: float) -> dict[str, Any]:
        return {
            "id": nid, "parent": parent, "name": nid, "enabled": True, "z_order": z,
            "transform": _default_transform(tx, ty), "lock_to_root": False,
            "kind": {
                "Part": {
                    "mesh": _grid_mesh(pw, ph, 4, 4),
                    "albedo": tex_id,
                    "opacity": 1.0,
                    "blend_mode": "Normal",
                    "tint": [1.0, 1.0, 1.0],
                    "screen_tint": [0.0, 0.0, 0.0],
                    "masks": [],
                    "mask_threshold": 0.5,
                    "slots": [],
                }
            },
        }

    facing_items = list(manifest["facing_frames"].items())
    n_facings = len(facing_items)
    # Build one facing subtree per direction; opacity switches cleanly on `facing` = 0 .. n_facings-1
    part_by_frame = {
        p: {int(e["frame"]): e for e in manifest["parts"][p]}
        for p in ORBIT_PARTS
    }

    for idx, (fname, f_id) in enumerate(facing_items):
        cam = cam_by_f[int(f_id)]
        f_root = f"facing_{fname}"
        nodes.append(make_group(f_root, "root"))

        # Project all 3D joints and exact part anchors for this facing
        proj = {k: project_point(v, cam, w) for k, v in joints.items()}
        world = {k: img_to_world(v[0], v[1]) for k, v in proj.items()}
        anchor_world = {
            p: img_to_world(*project_point(anchors[p][0], cam, w)[:2])
            for p in ORBIT_PARTS
        }

        # Compute depth-sorted z_order for this facing from actual 3D midpoint depths
        depths: dict[str, float] = {}
        for p in ORBIT_PARTS:
            pa, pb, _ = anchors[p]
            _, _, da = project_point(pa, cam, w)
            _, _, db = project_point(pb, cam, w)
            depths[p] = 0.5 * (da + db) + (0.04 if p == "head" else 0.0)
        z_rank = {p: float(rank) for rank, p in enumerate(sorted(ORBIT_PARTS, key=lambda k: depths[k]))}

        # Build joint pivots for this facing using the exact same proximal anchors as `build_bank`
        pelvis_w = anchor_world["torso"]
        ua_r_w = anchor_world["upperarm_r"]
        ua_l_w = anchor_world["upperarm_l"]
        pivots_def = {
            "torso": (f"{f_root}__torso_p", f_root, pelvis_w[0], pelvis_w[1]),
            "head": (f"{f_root}__head_p", f"{f_root}__torso_p", anchor_world["head"][0] - pelvis_w[0], anchor_world["head"][1] - pelvis_w[1]),
            "upperarm_r": (f"{f_root}__arm_r_p", f"{f_root}__torso_p", ua_r_w[0] - pelvis_w[0], ua_r_w[1] - pelvis_w[1]),
            "forearm_r": (f"{f_root}__forearm_r_p", f"{f_root}__arm_r_p", world["r_elbow"][0] - ua_r_w[0], world["r_elbow"][1] - ua_r_w[1]),
            "upperarm_l": (f"{f_root}__arm_l_p", f"{f_root}__torso_p", ua_l_w[0] - pelvis_w[0], ua_l_w[1] - pelvis_w[1]),
            "forearm_l": (f"{f_root}__forearm_l_p", f"{f_root}__arm_l_p", world["l_elbow"][0] - ua_l_w[0], world["l_elbow"][1] - ua_l_w[1]),
            "thigh_r": (f"{f_root}__thigh_r_p", f_root, world["r_hip"][0], world["r_hip"][1]),
            "shin_r": (f"{f_root}__shin_r_p", f"{f_root}__thigh_r_p", world["r_knee"][0] - world["r_hip"][0], world["r_knee"][1] - world["r_hip"][1]),
            "thigh_l": (f"{f_root}__thigh_l_p", f_root, world["l_hip"][0], world["l_hip"][1]),
            "shin_l": (f"{f_root}__shin_l_p", f"{f_root}__thigh_l_p", world["l_knee"][0] - world["l_hip"][0], world["l_knee"][1] - world["l_hip"][1]),
        }

        def _clm_entry_ok(pname: str, ent: dict[str, Any] | None) -> bool:
            if ent is None:
                return False
            if pname in ("torso", "head"):
                return True
            if ent["visibility"] < 0.45:
                return False
            if pname.startswith(("shin_", "forearm_")):
                return entry_anchor_attached(ent, margin_px=2.0)
            if pname.startswith("thigh_"):
                return entry_anchor_attached(ent, margin_px=4.0)
            return True

        for p in ORBIT_PARTS:
            pid_node, parent_id, ptx, pty = pivots_def[p]
            nodes.append(make_group(pid_node, parent_id, ptx, pty))
            # Pick this facing's part if unoccluded & joint-attached, else closest clean view from bank
            entry = part_by_frame[p].get(int(f_id))
            if not _clm_entry_ok(p, entry):
                cands = [e for e in manifest["parts"][p] if _clm_entry_ok(p, e)] or [
                    e for e in manifest["parts"][p] if e["visibility"] >= 0.35
                ] or manifest["parts"][p]
                if not cands:
                    continue
                v_cam = np.asarray(cam["v_to_cam"], dtype=np.float64)
                rest_f = bone_local_frame(*anchors[p])
                d_live = rest_f @ v_cam
                entry = max(cands, key=lambda e: float(np.dot(d_live, np.asarray(e["local_view"], dtype=np.float64))))

            bx, by, bw, bh = entry["bbox"]
            tex_id = f"tex_{f_root}_{p}"
            textures.append({"id": tex_id, "file": entry["file"], "alpha": "Straight"})
            # Align entry's anchor_local onto this facing's joint world position
            al_x, al_y = entry["anchor_local"]
            # Crop center offset from anchor in Y-up world coordinates
            cx_off = (bw / 2.0) - al_x
            cy_off = al_y - (bh / 2.0)
            part_node_id = f"{f_root}__{p}"
            nodes.append(make_part(part_node_id, pid_node, tex_id, float(bw), float(bh), cx_off, cy_off, z_rank[p]))
            bindings.append(_opacity_steps("facing", part_node_id, idx, max(1, n_facings - 1)))

        # Bind 3D walk cycle projected for this facing's exact yaw!
        yaw_deg = float(cam["azimuth_deg"])
        turns = walk_turns(skeleton_facing(base_skel, yaw_deg))
        bone_to_pivot = {
            "arm_r": f"{f_root}__arm_r_p", "forearm_r": f"{f_root}__forearm_r_p",
            "arm_l": f"{f_root}__arm_l_p", "forearm_l": f"{f_root}__forearm_l_p",
            "thigh_r": f"{f_root}__thigh_r_p", "shin_r": f"{f_root}__shin_r_p",
            "thigh_l": f"{f_root}__thigh_l_p", "shin_l": f"{f_root}__shin_l_p",
        }
        for bname, pnode in bone_to_pivot.items():
            bindings.append(_scalar_binding_1d("walk", pnode, "TransformRZ", turns[bname]))
            if any(abs(v - 1.0) > 1e-3 for v in turns[f"{bname}:length"]):
                bindings.append(_scalar_binding_1d("walk", pnode, "TransformSY", turns[f"{bname}:length"]))
        bindings.append(_scalar_binding_1d("walk", f_root, "TransformTY", [-b for b in turns["bob"]]))

    params = [
        {"id": "facing", "name": "facing", "min": 0.0, "max": float(max(0, n_facings - 1)), "default": 0.0},
        {"id": "breath", "name": "breath", "min": -1.0, "max": 1.0, "default": 0.0},
        {"id": "sway", "name": "sway", "min": -1.0, "max": 1.0, "default": 0.0},
        {"id": "windup", "name": "windup", "min": 0.0, "max": 1.0, "default": 0.0},
        {"id": "attack", "name": "attack", "min": 0.0, "max": 1.0, "default": 0.0},
        {"id": "recoil", "name": "recoil", "min": 0.0, "max": 1.0, "default": 0.0},
        {"id": "walk", "name": "walk", "min": 0.0, "max": 1.0, "default": 0.0},
    ]

    spec = {
        "spec": "puppet-spec/1",
        "name": f"{char_dir.name}_orbit",
        "textures": textures,
        "structure": {
            "nodes": nodes,
            "params": params,
            "bindings": bindings,
            "welds": [],
        },
        "animations": _build_clips(12, walk=True),
    }

    spec_path = build_dir / "orbit.spec.json"
    clm_path = build_dir / "orbit.clm"
    spec_path.write_text(json.dumps(spec, indent=2) + "\n")
    rect = f"-{w // 2},0,{w},{w}"
    out, _ = _run_core([
        "compile",
        "--spec", str(spec_path),
        "--images", str(b_dir),
        "--out", str(clm_path),
        "--report", str(build_dir / "orbit-build-report.json"),
        "--rect", rect,
        "--allow-folds",
    ])
    choices = {"facing": [name for name, _ in facing_items]}
    (build_dir / "orbit-choices.json").write_text(json.dumps(choices, indent=2) + "\n")
    return {
        "status": "ok",
        "clm": str(clm_path),
        "facings": choices["facing"],
        "compile": json.loads(out),
    }


# --- Step 5: Shared-guide modular wardrobe orbits --------------------------------------------

def run_wardrobe_orbit(
    wardrobe_dir: Path,
    *,
    kind: str,
    item_id: str,
    host: str | None = None,
    seed: int = 610113060,
    steps: int = H3_DEFAULTS["steps"],
    depth_strength: float = H3_DEFAULTS["depth_strength"],
    skip_run: bool = False,
) -> dict[str, Any]:
    """Run a wardrobe outfit or head through the base character's exact `orbit/guide/` and build its 24-angle bank.

    Because the 3D stick-figure guide video is pixel-identical to the base body's orbit, every
    part in the resulting outfit/head view bank aligns directly onto the base character's 3D
    skeleton across all 360 degrees.
    """
    from .wardrobe import _base_dir, load_wardrobe

    if kind not in ("outfit", "head"):
        raise ValueError(f"kind must be 'outfit' or 'head', not {kind!r}")
    cfg = load_wardrobe(wardrobe_dir)
    base_dir = _base_dir(wardrobe_dir, cfg)
    base_guide = base_dir / ORBIT_DIR / "guide"
    if not (base_guide / "cameras.json").exists():
        raise FileNotFoundError(
            f"Base character {base_dir} has no orbit guide at {base_guide}; run `puppet-studio orbit guide {base_dir}` first."
        )
    section = f"{kind}s"
    entries = cfg.get(section, {})
    if item_id not in entries:
        raise ValueError(f"Wardrobe {wardrobe_dir} has no {kind} '{item_id}'; known: {', '.join(sorted(entries))}")
    painting = wardrobe_dir / section / f"{item_id}.png"
    if not painting.exists():
        raise FileNotFoundError(f"Wardrobe {kind} painting not found: {painting}")

    item_dir = wardrobe_dir / ORBIT_DIR / section / item_id
    item_dir.mkdir(parents=True, exist_ok=True)
    cam_doc = json.loads((base_guide / "cameras.json").read_text())
    base_info = _character_defaults(base_dir)
    desc = entries[item_id].get("description", item_id)
    subject = (
        f"{base_info['subject']} wearing {desc}"
        if kind == "outfit"
        else f"{base_info['subject']} with {desc}"
    )
    prompt_text = compose_orbit_prompt(
        subject,
        pitch_deg=float(cam_doc.get("pitch_deg", DEFAULT_PITCH)),
        lighting=str(cam_doc.get("lighting", "even")),
        hands=str(cam_doc.get("hands", "fists")),
        style_desc=base_info["style_desc"],
    )

    run_rec = None
    if not skip_run:
        if not host:
            raise ValueError("orbit wardrobe needs --comfy HOST:PORT (unless --skip-run).")
        run_rec = run_orbit(
            item_dir,
            host,
            guide_from=base_guide,
            front=painting,
            prompt_text=prompt_text,
            seed=seed,
            steps=steps,
            depth_strength=depth_strength,
        )

    bank_rec = build_bank(item_dir, guide_dir=base_guide)
    return {
        "status": "ok",
        "wardrobe_dir": str(wardrobe_dir),
        "kind": kind,
        "id": item_id,
        "item_dir": str(item_dir),
        "shared_guide": str(base_guide),
        "run": run_rec,
        "bank": bank_rec,
    }

