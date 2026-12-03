"""Two-stage mannequin-pose-locked reference generator:

  Stage 1: Qwen-Image 2.1 + Fun ControlNet Union (832x1216, 25 steps, cfg 1.0, pure txt2img)
           locked directly to the character's own 3D mannequin depth map (`orbit/guide/mannequin.json`)
           plus a dilated border-lock mask on flat `#30343b` dark slate.
  Stage 2: Krea 2 Turbo img2img (8 steps, cfg 1.0, euler/simple, denoise 0.44) with the house-trained
           `rusty-dagger-style-v1-krea2` LoRA (`rd_gouache` @ 0.60) + optional `RetroInk` (@ 0.35).

Batches all Stage-1 seeds before Stage-2 seeds so each UNET stays warm on ComfyUI, scores every draft
against the 3D mannequin (`mannequin_agreement`), and records full provenance in `generation.json`.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
import time
import urllib.parse
import urllib.request
import uuid
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation

from .generate import load_template, mannequin_agreement, pick_source
from .mannequin import mannequin_to_primitives
from .orbit_guide import DEPTH_HALF_RANGE_M, make_ortho_camera, render_frame_analytic

SLATE_BG = (48, 52, 59)  # #30343b — native background of rusty-dagger-style-v1-krea2

DEFAULT_WIDTH = 832
DEFAULT_HEIGHT = 1216
DEFAULT_FILL_FRAC = 0.87

STYLE_ID = "rusty-dagger-style-v1-poselock"
QWEN_UNET = "qwen_image_2.1_int8_convrot.safetensors"
QWEN_CLIP = "qwen3vl_8b_int8_convrot.safetensors"
QWEN_VAE = "qwen_image_2.1_vae_bf16.safetensors"
QWEN_CTRL_PATCH = "qwen_image_2.1_fun_controlnet_union_int8_convrot.safetensors"

KREA_UNET = "krea2_turbo_fp8_scaled.safetensors"
KREA_CLIP = "qwen3vl_4b_fp8_scaled.safetensors"
KREA_VAE = "qwen_image_vae.safetensors"
STYLE_LORA = "rusty-dagger-style-v1-krea2.safetensors"
RETRO_LORA = "Retro_Dark_Fantasy_Illustration_krea2_3352765_epoch_8.safetensors"


def _comfy_url(host: str) -> str:
    h = host.strip().rstrip("/")
    if not h.startswith(("http://", "https://")):
        h = f"http://{h}"
    return h


def comfy_upload(comfy: str, path: Path, remote_name: str) -> str:
    boundary = "----PuppetPoselockUpload7MA4YWxkTrZu0gW"
    body = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="image"; filename="{remote_name}"\r\n'
        f"Content-Type: image/png\r\n\r\n"
    ).encode() + path.read_bytes() + (
        f"\r\n--{boundary}\r\n"
        f'Content-Disposition: form-data; name="overwrite"\r\n\r\ntrue\r\n'
        f"--{boundary}--\r\n"
    ).encode()
    req = urllib.request.Request(
        f"{_comfy_url(comfy)}/upload/image",
        data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
    )
    return json.loads(urllib.request.urlopen(req, timeout=120).read())["name"]


def submit_and_fetch_many(comfy: str, graph: dict[str, Any], save_node_ids: list[str]) -> dict[str, bytes]:
    base = _comfy_url(comfy)
    req = urllib.request.Request(
        f"{base}/prompt",
        json.dumps({"prompt": graph, "client_id": uuid.uuid4().hex}).encode(),
        {"Content-Type": "application/json"},
    )
    pid = json.loads(urllib.request.urlopen(req, timeout=120).read())["prompt_id"]
    while True:
        hist = json.loads(urllib.request.urlopen(f"{base}/history/{pid}", timeout=120).read())
        if pid in hist:
            break
        time.sleep(1.2)
    st = hist[pid]["status"]
    if st["status_str"] != "success":
        raise RuntimeError(f"ComfyUI job failed: {st}")
    outputs = hist[pid]["outputs"]
    result: dict[str, bytes] = {}
    for nid in save_node_ids:
        im_meta = outputs[nid]["images"][0]
        q = urllib.parse.urlencode({
            "filename": im_meta["filename"],
            "subfolder": im_meta.get("subfolder", ""),
            "type": im_meta.get("type", "output"),
        })
        result[nid] = urllib.request.urlopen(f"{base}/view?{q}", timeout=120).read()
    return result


def submit_and_fetch(comfy: str, graph: dict[str, Any], save_node_id: str) -> bytes:
    return submit_and_fetch_many(comfy, graph, [save_node_id])[save_node_id]


def render_mannequin_poselock_maps(
    char_dir: Path,
    *,
    width: int = DEFAULT_WIDTH,
    height: int = DEFAULT_HEIGHT,
    fill_frac: float = DEFAULT_FILL_FRAC,
    mask_dilate_px: int = 44,
) -> dict[str, Path]:
    """Render eye-level (pitch=0) depth map, dilated border-lock mask, and shaded mannequin PNG
    directly from `orbit/guide/mannequin.json` at `(width, height)`.

    Depth map matches the bright white-near / black-background convention used by
    `qwen_image_2.1_fun_controlnet_union` (matching `ybot-depth-832x1216.png`).
    """
    m_path = char_dir / "orbit" / "guide" / "mannequin.json"
    if not m_path.is_file():
        raise FileNotFoundError(f"Missing 3D mannequin at {m_path}; run the mannequin stage first.")
    doc = json.loads(m_path.read_text(encoding="utf-8"))
    _, prims = mannequin_to_primitives(doc)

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
    fig_h = max(y_max - y_min, 0.2)
    ortho_scale = fig_h / max(fill_frac, 0.2)
    target = np.array([0.0, 0.5 * (y_min + y_max), 0.0], dtype=np.float64)
    cam = make_ortho_camera(0.0, 0.0, target, ortho_scale)

    # Render square at `height x height` then center-crop to `width x height`
    shaded_sq, depth_sq, pid_sq, _ = render_frame_analytic(
        prims, cam, height, lighting="even", backdrop=SLATE_BG
    )
    x0 = max(0, (height - width) // 2)
    shaded = shaded_sq[:, x0 : x0 + width]
    depth = depth_sq[:, x0 : x0 + width]
    fg = (pid_sq[:, x0 : x0 + width]) > 0

    # Boost foreground depth into [180..255] bright white-near range (matches ybot-depth-832x1216.png
    # for Qwen Fun ControlNet Union depth conditioning while preserving 3D limb & finger relief).
    depth_ctrl = np.zeros_like(depth)
    if np.any(fg):
        vals = depth[fg].astype(np.float32)
        lo, hi = float(vals.min()), float(vals.max())
        norm = (vals - lo) / max(hi - lo, 1.0)
        depth_ctrl[fg] = np.rint(185.0 + 70.0 * norm).clip(185, 255).astype(np.uint8)

    # Dilated regeneration mask (white = regenerate character+garments, black = lock flat #30343b border)
    yy, xx = np.ogrid[-mask_dilate_px : mask_dilate_px + 1, -mask_dilate_px : mask_dilate_px + 1]
    disk = (xx * xx + yy * yy) <= (mask_dilate_px * mask_dilate_px)
    mask_bool = binary_dilation(fg, structure=disk)
    # Keep a clean 14px outer border locked to flat slate so background never drifts
    border = 14
    mask_bool[:border, :] = False
    mask_bool[-border:, :] = False
    mask_bool[:, :border] = False
    mask_bool[:, -border:] = False
    mask_u8 = np.where(mask_bool, 255, 0).astype(np.uint8)

    out_depth = char_dir / "mannequin_depth.png"
    out_mask = char_dir / "mannequin_mask.png"
    out_shaded = char_dir / "mannequin.png"
    out_slate = char_dir / "mannequin_slate.png"

    Image.fromarray(depth_ctrl, "L").convert("RGB").save(out_depth)
    Image.fromarray(mask_u8, "L").convert("RGB").save(out_mask)
    Image.fromarray(shaded, "RGB").save(out_shaded)
    Image.new("RGB", (width, height), SLATE_BG).save(out_slate)

    return {
        "depth": out_depth,
        "mask": out_mask,
        "shaded": out_shaded,
        "slate": out_slate,
    }


def _pose_clause_from_mannequin(doc: dict[str, Any], pronoun: str) -> str:
    pos = "his" if pronoun == "He" else ("her" if pronoun == "She" else "its")
    hands = str(doc.get("hands", "relaxed"))
    turn = float(doc.get("hand_turn_deg") or 0.0)
    if hands == "relaxed" and turn < 20.0:
        hand_text = (
            f"palms facing inward toward {pos} thighs so each hand is seen edge-on, "
            "thumbs pointing forward, fingers together and gently curled in a relaxed hanging hand "
            "(empty hands, holding nothing, not spread open)"
        )
    elif hands == "relaxed":
        hand_text = (
            f"palms turned in and slightly back toward {pos} thighs, thumbs on the inner side, "
            "fingers relaxed and gently curled (empty hands, holding nothing)"
        )
    elif hands == "fists":
        hand_text = "hands closed into relaxed empty fists"
    else:
        hand_text = "both hands empty, relaxed and open"

    return (
        "Standing straight and symmetric facing directly forward, head level and looking straight ahead, shoulders level. "
        f"Both arms hang down and slightly away from {pos} sides at about 20 to 22 degrees with a clear gap of background "
        f"between each arm, hand and {pos} hips, elbows softly bent slightly forward, wrists straight, {hand_text}. "
        "Legs straight and slightly apart, feet flat and parallel pointing straight ahead about hip-width apart with a clear "
        "gap between the legs from mid-thigh down."
    )


def build_poselock_prompts(
    subject: str,
    mannequin_doc: dict[str, Any],
    *,
    pronoun: str = "He",
    finish: str = "warm-pulp",
) -> tuple[str, str]:
    """Return `(stage1_qwen_prompt, stage2_krea_prompt)` aligned with `rusty-dagger` concept README."""
    pose_text = _pose_clause_from_mannequin(mannequin_doc, pronoun)
    subj = subject.strip().rstrip(".")

    if finish == "ink-wash":
        s1_style = (
            "Style: ART DIRECTION — WARM 1990s TABLETOP DARK FANTASY INK-WASH & MATTE GOUACHE\n\n"
            "Paint the character as a classic hand-painted dark-fantasy RPG character sheet with delicate warm "
            "dark-umber pen-and-ink seams and fine fold crosshatching over rich opaque matte gouache washes. "
            "Natural grounded adult proportions, weathered fabric and leather grain, well-lit expressive face in "
            "warm shaded skin tones with clear eyes (no pitch-black shadow obscuring the eyes, no glossy 3D airbrushing)."
        )
        s2_style = (
            "rd_gouache, dark_fantasy_illustration. "
            "Painted in the rich classic 1990s PC fantasy role-playing game character illustration style: "
            "fine warm dark-umber pen-and-ink fold seams and subtle crosshatching inside shadows, opaque matte gouache "
            "colour planes with weathered dry-brush fabric and leather grain (4 to 6 distinct painted value groups per "
            "material), well-lit expressive readable face in warm shaded skin tones, soft even overhead daylight equal "
            "on both sides. Plain flat solid dark slate-grey background, RGB 48,52,59, no floor, no scenery, no cast shadow, no border."
        )
    else:
        # Warm paperback pulp cover (README default sweet spot for rusty-dagger-style-v1-krea2)
        s1_style = (
            "Style: ART DIRECTION — CLASSIC 1980s AND 1990s PAPERBACK PULP FANTASY OIL & MATTE GOUACHE\n\n"
            "Paint the character in the lush, warm tradition of classic 1980s and 1990s paperback pulp fantasy novel "
            "cover art: rich dry-brush oil and opaque matte gouache brushwork, painterly tonal modeling with warm "
            "luminous skin and weathered fabric and leather textures, subtle soft dark-umber painted edges rather than "
            "hard comic-book ink outlines, zero comic-book crosshatching, vivid grounded local pigments, well-lit "
            "expressive readable face with clear eyes (no glossy 3D shading, no anime or cartoon stylization)."
        )
        s2_style = (
            "rd_gouache, dark_fantasy_illustration. "
            "Painted in the lush, warm tradition of classic 1980s and 1990s paperback pulp fantasy novel cover art: "
            "rich dry-brush oil and opaque matte gouache brushwork, painterly tonal modeling with warm luminous skin "
            "and weathered fabric and leather textures, subtle soft dark-umber painted edges rather than hard comic-book "
            "ink outlines, vivid grounded local pigments, soft even overhead daylight equal on both sides, well-lit "
            "expressive face. Plain flat dark slate-grey background, RGB 48,52,59, no floor, no scenery, no cast shadow, no border."
        )

    qwen_prompt = (
        "Task: Paint a full-length high-resolution dark-fantasy RPG character turnaround sheet from the front, "
        "following the exact 3D depth pose control map.\n\n"
        "CRITICAL POSE LOCK: Match the exact head size, shoulder width, arm spread, elbow bend, relaxed palm-inward "
        "thumb-forward gently curled hanging hands, and straight parallel hip-width feet of the 3D depth guide—do NOT "
        "turn the palms toward the camera, do NOT spread the fingers wide, and do NOT twist the hips or feet.\n\n"
        f"Subject and composition: {subj}. {pose_text}\n\n"
        f"{s1_style}\n\n"
        "Presentation: Full-length isolated standing figure from top of hair to boot soles filling ~87% of the "
        "vertical 832x1216 portrait frame on a perfectly flat solid dark slate grey background, RGB 48,52,59. "
        "Soft even overhead daylight equal on both sides. No floor, no scenery, no cast shadow, no text, no border."
    )

    krea_prompt = f"{s2_style}\n\nSubject and composition: {subj}. {pose_text}"
    return qwen_prompt, krea_prompt


def build_stage1_graph(
    *,
    prompt: str,
    seed: int,
    width: int,
    height: int,
    ctrl_remote: str,
    slate_remote: str,
    mask_remote: str,
    s1_strength: float = 0.90,
    s1_end: float = 0.72,
    steps: int = 25,
    filename_prefix: str = "puppet/poselock-s1",
) -> dict[str, Any]:
    """Pure txt2img Qwen-Image 2.1 + Fun ControlNet Union depth & border lock graph."""
    return {
        "2_qwen_unet": {
            "class_type": "UNETLoader",
            "inputs": {"unet_name": QWEN_UNET, "weight_dtype": "default"},
        },
        "3_qwen_clip": {
            "class_type": "CLIPLoader",
            "inputs": {"clip_name": QWEN_CLIP, "type": "qwen_image", "device": "default"},
        },
        "4_qwen_vae": {
            "class_type": "VAELoader",
            "inputs": {"vae_name": QWEN_VAE},
        },
        "5_qwen_cache": {
            "class_type": "QwenImage21Cache",
            "inputs": {"model": ["2_qwen_unet", 0], "device": "auto", "dtype": "default"},
        },
        "2b_patch": {
            "class_type": "ModelPatchLoader",
            "inputs": {"name": QWEN_CTRL_PATCH},
        },
        "2c_ctrl": {
            "class_type": "LoadImage",
            "inputs": {"image": ctrl_remote},
        },
        "2e_slate": {
            "class_type": "LoadImage",
            "inputs": {"image": slate_remote},
        },
        "2f_mask_im": {
            "class_type": "LoadImage",
            "inputs": {"image": mask_remote},
        },
        "2g_mask": {
            "class_type": "ImageToMask",
            "inputs": {"image": ["2f_mask_im", 0], "channel": "red"},
        },
        "2d_cn": {
            "class_type": "ZImageFunControlnet",
            "inputs": {
                "model": ["5_qwen_cache", 0],
                "model_patch": ["2b_patch", 0],
                "vae": ["4_qwen_vae", 0],
                "image": ["2c_ctrl", 0],
                "inpaint_image": ["2e_slate", 0],
                "mask": ["2g_mask", 0],
                "strength": float(s1_strength),
                "start_percent": 0.0,
                "end_percent": float(s1_end),
            },
        },
        "6_qwen_prompt": {
            "class_type": "TextEncodeQwenImage21",
            "inputs": {
                "clip": ["3_qwen_clip", 0],
                "vae": ["4_qwen_vae", 0],
                "prompt": prompt,
                "negative_prompt": "",
                "resolution": 1024,
            },
        },
        "7_qwen_latent": {
            "class_type": "EmptyLatentImage",
            "inputs": {"width": int(width), "height": int(height), "batch_size": 1},
        },
        "8_qwen_sampler": {
            "class_type": "KSampler",
            "inputs": {
                "model": ["2d_cn", 0],
                "positive": ["6_qwen_prompt", 0],
                "negative": ["6_qwen_prompt", 1],
                "latent_image": ["7_qwen_latent", 0],
                "seed": int(seed),
                "steps": int(steps),
                "cfg": 1.0,
                "sampler_name": "euler",
                "scheduler": "simple",
                "denoise": 1.0,
            },
        },
        "9_qwen_decode": {
            "class_type": "VAEDecode",
            "inputs": {"samples": ["8_qwen_sampler", 0], "vae": ["4_qwen_vae", 0]},
        },
        "10_save_stage1": {
            "class_type": "SaveImage",
            "inputs": {"images": ["9_qwen_decode", 0], "filename_prefix": filename_prefix},
        },
    }


def build_stage2_graph(
    *,
    prompt: str,
    seed: int,
    stage1_remote: str,
    denoise: float = 0.44,
    style_strength: float = 0.60,
    retro_strength: float = 0.35,
    steps: int = 8,
    filename_prefix: str = "puppet/poselock-s2",
) -> dict[str, Any]:
    """Krea 2 Turbo img2img style pass with house-trained `rusty-dagger-style-v1-krea2` LoRA."""
    g: dict[str, Any] = {
        "0_load_s1": {
            "class_type": "LoadImage",
            "inputs": {"image": stage1_remote},
        },
        "11_krea_unet": {
            "class_type": "UNETLoader",
            "inputs": {"unet_name": KREA_UNET, "weight_dtype": "default"},
        },
        "12_krea_clip": {
            "class_type": "CLIPLoader",
            "inputs": {"clip_name": KREA_CLIP, "type": "krea2", "device": "default"},
        },
        "13_krea_vae": {
            "class_type": "VAELoader",
            "inputs": {"vae_name": KREA_VAE},
        },
        "14_lora_style": {
            "class_type": "LoraLoaderModelOnly",
            "inputs": {
                "model": ["11_krea_unet", 0],
                "lora_name": STYLE_LORA,
                "strength_model": float(style_strength),
            },
        },
    }
    model_ref: list[Any] = ["14_lora_style", 0]
    if retro_strength > 0.0:
        g["15_lora_retro"] = {
            "class_type": "LoraLoaderModelOnly",
            "inputs": {
                "model": model_ref,
                "lora_name": RETRO_LORA,
                "strength_model": float(retro_strength),
            },
        }
        model_ref = ["15_lora_retro", 0]

    g.update({
        "17_krea_encode": {
            "class_type": "VAEEncode",
            "inputs": {"pixels": ["0_load_s1", 0], "vae": ["13_krea_vae", 0]},
        },
        "18_krea_prompt": {
            "class_type": "CLIPTextEncode",
            "inputs": {"clip": ["12_krea_clip", 0], "text": prompt},
        },
        "19_krea_zero_neg": {
            "class_type": "ConditioningZeroOut",
            "inputs": {"conditioning": ["18_krea_prompt", 0]},
        },
        "20_krea_sampler": {
            "class_type": "KSampler",
            "inputs": {
                "model": model_ref,
                "positive": ["18_krea_prompt", 0],
                "negative": ["19_krea_zero_neg", 0],
                "latent_image": ["17_krea_encode", 0],
                "seed": int(seed),
                "steps": int(steps),
                "cfg": 1.0,
                "sampler_name": "euler",
                "scheduler": "simple",
                "denoise": float(denoise),
            },
        },
        "21_krea_decode": {
            "class_type": "VAEDecode",
            "inputs": {"samples": ["20_krea_sampler", 0], "vae": ["13_krea_vae", 0]},
        },
        "21b_bg_model": {
            "class_type": "LoadBackgroundRemovalModel",
            "inputs": {"bg_removal_name": "birefnet.safetensors"},
        },
        "21c_rmbg": {
            "class_type": "RemoveBackground",
            "inputs": {
                "bg_removal_model": ["21b_bg_model", 0],
                "image": ["21_krea_decode", 0],
            },
        },
        "21d_mask_img": {
            "class_type": "MaskToImage",
            "inputs": {"mask": ["21c_rmbg", 0]},
        },
        "22_save_final": {
            "class_type": "SaveImage",
            "inputs": {"images": ["21_krea_decode", 0], "filename_prefix": filename_prefix},
        },
        "22b_save_mask": {
            "class_type": "SaveImage",
            "inputs": {"images": ["21d_mask_img", 0], "filename_prefix": f"{filename_prefix}-mask"},
        },
    })
    return g


def generate_poselock_reference(
    char_dir: Path,
    *,
    subject: str,
    seeds: list[int],
    host: str,
    name: str | None = None,
    pronoun: str = "He",
    finish: str = "warm-pulp",
    width: int = DEFAULT_WIDTH,
    height: int = DEFAULT_HEIGHT,
    s1_strength: float = 0.90,
    s1_end: float = 0.72,
    s1_steps: int = 25,
    s2_denoise: float = 0.44,
    style_strength: float = 0.60,
    retro_strength: float = 0.35,
    template_id: str = "modular-base-front",
    pick_best: bool = False,
    stage2_only: bool = False,
) -> dict[str, Any]:
    """Run Stage 1 (Qwen-Image 2.1 pose-lock) -> Stage 2 (Krea 2 rusty-dagger-style-v1) as one process."""
    char_dir = char_dir.resolve()
    m_path = char_dir / "orbit" / "guide" / "mannequin.json"
    if not m_path.is_file():
        raise FileNotFoundError(f"3D mannequin not found at {m_path}; run mannequin stage first.")
    mannequin_doc = json.loads(m_path.read_text(encoding="utf-8"))
    mannequin_sha = hashlib.sha256(m_path.read_bytes()).hexdigest()[:16]

    maps = render_mannequin_poselock_maps(char_dir, width=width, height=height)
    qwen_p, krea_p = build_poselock_prompts(subject, mannequin_doc, pronoun=pronoun, finish=finish)

    prefix = f"pl-{char_dir.name}"
    cand_dir = char_dir / "candidates"
    cand_dir.mkdir(parents=True, exist_ok=True)

    # Batch all Stage 1 seeds while Qwen-Image 2.1 UNET is hot (or reuse cached stage1 outputs)
    s1_paths: list[tuple[int, Path]] = []
    if stage2_only:
        for s in seeds:
            p1 = cand_dir / f"stage1-seed-{s}.png"
            if not p1.is_file():
                raise FileNotFoundError(f"--stage2-only requested but {p1} does not exist")
            s1_paths.append((s, p1))
    else:
        ctrl_rem = comfy_upload(host, maps["depth"], f"{prefix}-depth.png")
        slate_rem = comfy_upload(host, maps["slate"], f"{prefix}-slate.png")
        mask_rem = comfy_upload(host, maps["mask"], f"{prefix}-mask.png")
        for s in seeds:
            t0 = time.monotonic()
            g1 = build_stage1_graph(
                prompt=qwen_p,
                seed=s,
                width=width,
                height=height,
                ctrl_remote=ctrl_rem,
                slate_remote=slate_rem,
                mask_remote=mask_rem,
                s1_strength=s1_strength,
                s1_end=s1_end,
                steps=s1_steps,
                filename_prefix=f"puppet/{char_dir.name}-s1-{s}",
            )
            raw1 = submit_and_fetch(host, g1, "10_save_stage1")
            p1 = cand_dir / f"stage1-seed-{s}.png"
            p1.write_bytes(raw1)
            s1_paths.append((s, p1))
            print(f"[Stage 1 Qwen 2.1 s={s}] {time.monotonic() - t0:.1f}s -> {p1.name}", flush=True)

    # Batch all Stage 2 seeds while Krea 2 Turbo + rusty-dagger-style-v1-krea2 is hot
    template = load_template(template_id)
    template_for_check = {**template, "size": [width, height]}
    agreements: dict[str, dict[str, Any]] = {}
    cand_map: dict[str, str] = {}

    for s, p1 in s1_paths:
        t0 = time.monotonic()
        s1_rem = comfy_upload(host, p1, f"{prefix}-s1-{s}.png")
        g2 = build_stage2_graph(
            prompt=krea_p,
            seed=s,
            stage1_remote=s1_rem,
            denoise=s2_denoise,
            style_strength=style_strength,
            retro_strength=retro_strength,
            filename_prefix=f"puppet/{char_dir.name}-s2-{s}",
        )
        outs = submit_and_fetch_many(host, g2, ["22_save_final", "22b_save_mask"])
        rgb_im = Image.open(io.BytesIO(outs["22_save_final"])).convert("RGB")
        mask_im = Image.open(io.BytesIO(outs["22b_save_mask"])).convert("L")
        if mask_im.size != rgb_im.size:
            mask_im = mask_im.resize(rgb_im.size, Image.Resampling.BILINEAR)
        # Verify mask polarity: corners should be background (dark); invert if inverted
        m_arr = np.asarray(mask_im, dtype=np.uint8)
        corners = np.concatenate([m_arr[:8, :8].ravel(), m_arr[:8, -8:].ravel(), m_arr[-8:, :8].ravel(), m_arr[-8:, -8:].ravel()])
        if float(corners.mean()) > 128.0:
            m_arr = (255 - m_arr).astype(np.uint8)
            mask_im = Image.fromarray(m_arr, mode="L")
        rgba_im = rgb_im.convert("RGBA")
        rgba_im.putalpha(mask_im)
        p2 = cand_dir / f"seed-{s}.png"
        rgba_im.save(p2)
        cand_map[str(s)] = f"candidates/seed-{s}.png"
        ag = mannequin_agreement(char_dir, p2, template_for_check)
        agreements[str(s)] = {k: v for k, v in ag.items() if k != "overlay"}
        print(
            f"[Stage 2 Krea2 style-v1 s={s}] {time.monotonic() - t0:.1f}s -> {p2.name} "
            f"(agreement fig={ag.get('figure')} hands={ag.get('hands')})",
            flush=True,
        )

    # Update generation.json with clean, complete provenance
    record_path = char_dir / "generation.json"
    record = json.loads(record_path.read_text(encoding="utf-8")) if record_path.is_file() else {}
    loras_rec: list[list[Any]] = [[STYLE_LORA, style_strength]]
    if retro_strength > 0.0:
        loras_rec.append([RETRO_LORA, retro_strength])

    record["spec"] = "puppet-generation/1"
    if name:
        record["name"] = name
    elif not record.get("name"):
        record["name"] = char_dir.name
    record["template"] = {
        "id": template_id,
        "size": [width, height],
        "mannequin_sha": mannequin_sha,
    }
    orbit_style = (
        "classic 1980s/1990s paperback pulp fantasy opaque matte gouache and dry-brush oil painting style "
        "with subtle soft dark-umber painted edges and warm painterly tonal modeling"
        if finish == "warm-pulp"
        else "clean dark-umber pen-and-ink contour lines with flat opaque matte gouache washes"
    )
    record["style"] = {
        "id": STYLE_ID,
        "description": (
            f"Two-stage Qwen-Image 2.1 depth pose-lock ({s1_strength}/{s1_end}) -> "
            f"Krea 2 Turbo img2img (denoise {s2_denoise}) with house-trained {STYLE_LORA} @ {style_strength}"
            + (f" + RetroInk @ {retro_strength}" if retro_strength > 0 else "")
        ),
        "orbit_style": orbit_style,
        "stage1_unet": QWEN_UNET,
        "stage1_controlnet": QWEN_CTRL_PATCH,
        "unet": KREA_UNET,
        "clip": KREA_CLIP,
        "clip_type": "krea2",
        "vae": KREA_VAE,
        "loras": loras_rec,
        "denoise": s2_denoise,
        "finish": finish,
    }
    record["subject"] = subject
    record["prompt"] = krea_p
    record["stage1_prompt"] = qwen_p
    record["host"] = host
    existing_cands = dict(record.get("candidates") or {})
    existing_cands.update(cand_map)
    record["candidates"] = existing_cands

    rnds = list(record.get("rounds") or [])
    rnd_entry = {
        "round": len(rnds) + 1,
        "mode": "qwen-poselock-krea2",
        "over": "mannequin_depth",
        "mannequin_sha": mannequin_sha,
        "size": [width, height],
        "s1_strength": s1_strength,
        "s1_end": s1_end,
        "denoise": s2_denoise,
        "finish": finish,
        "subject": subject,
        "stage1_prompt": qwen_p,
        "prompt": krea_p,
        "seeds": list(seeds),
        "agreement": agreements,
    }
    rnds.append(rnd_entry)
    record["rounds"] = rnds
    record_path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")

    result: dict[str, Any] = {
        "status": "ok",
        "char_dir": str(char_dir),
        "seeds": list(seeds),
        "maps": {k: str(v) for k, v in maps.items()},
        "candidates": cand_map,
        "agreement": agreements,
    }

    if pick_best and agreements:
        best_seed = max(
            seeds,
            key=lambda s: (
                0.55 * float(agreements[str(s)].get("figure", 0.0))
                + 0.45 * float(agreements[str(s)].get("hands", 0.0))
            ),
        )
        result["picked"] = pick_source(char_dir, best_seed)

    return result


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("char_dir", type=Path, help="Character directory containing orbit/guide/mannequin.json")
    ap.add_argument("--subject", required=True, help="Character costume & appearance description")
    ap.add_argument("--name", default=None, help="Display name for generation.json")
    ap.add_argument("--pronoun", choices=["He", "She", "It"], default="He")
    ap.add_argument("--finish", choices=["warm-pulp", "ink-wash"], default="warm-pulp")
    ap.add_argument("--seeds", default="5101,5102,5103,5104", help="Comma-separated seed list")
    ap.add_argument("--comfy", default="192.168.1.20:8188", help="ComfyUI host[:port]")
    ap.add_argument("--width", type=int, default=DEFAULT_WIDTH)
    ap.add_argument("--height", type=int, default=DEFAULT_HEIGHT)
    ap.add_argument("--s1-strength", type=float, default=0.90)
    ap.add_argument("--s1-end", type=float, default=0.72)
    ap.add_argument("--s1-steps", type=int, default=25)
    ap.add_argument("--denoise", type=float, default=0.44, help="Stage 2 Krea2 denoise (0.38..0.48)")
    ap.add_argument("--style-strength", type=float, default=0.60, help="rusty-dagger-style-v1-krea2 strength")
    ap.add_argument("--retro-strength", type=float, default=0.35, help="RetroInk strength (0 to omit)")
    ap.add_argument("--template", default="modular-base-front")
    ap.add_argument("--pick-best", action="store_true", help="Auto-pick highest mannequin agreement seed into source.png")
    ap.add_argument("--stage2-only", action="store_true", help="Reuse existing candidates/stage1-seed-*.png and run Stage 2 + RMBG-2.0 only")
    args = ap.parse_args(argv)

    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    res = generate_poselock_reference(
        args.char_dir,
        subject=args.subject,
        seeds=seeds,
        host=args.comfy,
        name=args.name,
        pronoun=args.pronoun,
        finish=args.finish,
        width=args.width,
        height=args.height,
        s1_strength=args.s1_strength,
        s1_end=args.s1_end,
        s1_steps=args.s1_steps,
        s2_denoise=args.denoise,
        style_strength=args.style_strength,
        retro_strength=args.retro_strength,
        template_id=args.template,
        pick_best=args.pick_best,
        stage2_only=args.stage2_only,
    )
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
