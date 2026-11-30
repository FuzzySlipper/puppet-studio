"""Cut a painting out of a busy background with AlphaAnything, keeping the painting's pixels.

Template art is painted on flat green and keyed (`segment.border_chroma_key`). Art that
comes from elsewhere (hand-drawn, imported, painted in a scene) has no such ground.
AlphaAnything (an image-edit model with an alpha decoder, on ComfyUI) regenerates the
described figure as RGBA; only its alpha is used, put on the painting's own RGB, so joints,
labels and layers measured on the painting still land on it. The generated figure can
drift or be redrawn, so look at `cutout/alphaanything.png` beside the result.

The graphs follow asset-pipeline's `tools/alphaanything/cutout.py` (docs/alphaanything.md
there: hosts, models and licences). Klein (FLUX.2 Klein 9B, 4 steps, under a minute) is the
default; its licence restricts the weights, not what they make. Qwen-Image-Edit 2511
(about 6 minutes) is the other adapter, for a second opinion on a hard figure.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageChops

from . import comfy

FOLDER = "cutout"
# A shared ComfyUI queue can hold a job behind hours of others' work; waiting is not failing.
QUEUE_WAIT_S = 8 * 3600
# Pieces of alpha apart from the figure under this share of it are dropped: AlphaAnything keeps
# a few floor specks by the feet of a figure painted standing in a scene.
SPECK = 0.002
PREFIX = "Extract the object described by the text, preserving fine details and transparency: "
MODELS: dict[str, dict[str, Any]] = {
    "qwen": {
        "unet": "qwen_image_edit_2511_bf16.safetensors",
        "clip": "qwen_2.5_vl_7b.safetensors",
        "clip_type": "qwen_image",
        "vae": "qwen_image_vae.safetensors",
        "adapter": "qwen_image_edit_2511_i2rgba",
        "steps": 20,
        "cfg": 4.0,
    },
    "klein": {
        "unet": "flux-2-klein-9b.safetensors",
        "clip": "qwen_3_8b_fp8mixed.safetensors",
        "clip_type": "flux2",
        "vae": "flux2-vae.safetensors",
        "adapter": "flux2_klein_base_9b_i2rgba",
        "steps": 4,
        "cfg": 1.0,
    },
}


def _node(kind: str, **inputs: Any) -> dict[str, Any]:
    return {"class_type": kind, "inputs": inputs}


def graph(model: str, image_name: str, prompt: str, seed: int, megapixels: float) -> dict[str, Any]:
    m = MODELS[model]
    g = {
        "image": _node("LoadImage", image=image_name),
        "scale": _node("ImageScaleToTotalPixels", image=["image", 0], upscale_method="lanczos",
                       megapixels=megapixels, resolution_steps=16),
        "size": _node("GetImageSize", image=["scale", 0]),
        "unet": _node("UNETLoader", unet_name=m["unet"], weight_dtype="default"),
        "clip": _node("CLIPLoader", clip_name=m["clip"], type=m["clip_type"], device="default"),
        "vae": _node("VAELoader", vae_name=m["vae"]),
        "alpha": _node("AlphaAnythingLoRALoader", model=["unet", 0], adapter=m["adapter"], strength=1.0),
    }
    if model == "klein":
        g.update({
            "text": _node("CLIPTextEncode", clip=["clip", 0], text=prompt),
            "reference": _node("VAEEncode", pixels=["scale", 0], vae=["vae", 0]),
            "positive": _node("ReferenceLatent", conditioning=["text", 0], latent=["reference", 0]),
            "negative": _node("ConditioningZeroOut", conditioning=["positive", 0]),
            "latent": _node("EmptyFlux2LatentImage", width=["size", 0], height=["size", 1], batch_size=1),
            "sigmas": _node("Flux2Scheduler", steps=m["steps"], width=["size", 0], height=["size", 1]),
            "guider": _node("CFGGuider", model=["alpha", 0], positive=["positive", 0], negative=["negative", 0], cfg=m["cfg"]),
            "noise": _node("RandomNoise", noise_seed=seed),
            "sampler": _node("KSamplerSelect", sampler_name="euler"),
            "sample": _node("SamplerCustomAdvanced", noise=["noise", 0], guider=["guider", 0],
                            sampler=["sampler", 0], sigmas=["sigmas", 0], latent_image=["latent", 0]),
        })
    else:
        for name, text in (("positive", prompt), ("negative", " ")):
            g[name] = _node("TextEncodeQwenImageEditPlus", clip=["clip", 0], vae=["vae", 0], image1=["scale", 0], prompt=text)
        g.update({
            "shift": _node("ModelSamplingAuraFlow", model=["alpha", 0], shift=3.1),
            "cfgnorm": _node("CFGNorm", model=["shift", 0], strength=1.0),
            "latent": _node("EmptyLatentImage", width=["size", 0], height=["size", 1], batch_size=1),
            "sample": _node("KSampler", model=["cfgnorm", 0], positive=["positive", 0], negative=["negative", 0],
                            latent_image=["latent", 0], seed=seed, steps=m["steps"], cfg=m["cfg"],
                            sampler_name="euler", scheduler="simple", denoise=1.0),
        })
    g["decode"] = _node("AlphaAnythingVaeDecode", samples=["sample", 0], vae=["vae", 0], alpha=["alpha", 1])
    g["save"] = _node("SaveImage", images=["decode", 0], filename_prefix="puppet-studio-cutout")
    return g


def apply_alpha(painting: Image.Image, generated: Image.Image) -> Image.Image:
    """The painting's RGB under the generated layer's alpha (resized to the painting)."""
    if "A" not in generated.getbands():
        raise ValueError("AlphaAnything returned an image without an alpha channel")
    alpha = generated.getchannel("A")
    if alpha.size != painting.size:
        alpha = alpha.resize(painting.size, Image.Resampling.LANCZOS)
    out = painting.convert("RGBA")
    out.putalpha(ImageChops.multiply(out.getchannel("A"), alpha))
    return _without_specks(out)


def _without_specks(rgba: Image.Image) -> Image.Image:
    from .segment import _connected_components_4

    arr = np.array(rgba)
    pieces = _connected_components_4(arr[..., 3] > 20)
    if not pieces:
        return rgba
    for size, _, points in pieces[1:]:
        if size < SPECK * pieces[0][0]:
            ys, xs = zip(*points)
            arr[list(ys), list(xs), 3] = 0
    # Clear the faint alpha around a dropped speck as well.
    keep = np.zeros(arr.shape[:2], dtype=bool)
    for size, _, points in pieces:
        if size >= SPECK * pieces[0][0]:
            ys, xs = zip(*points)
            keep[list(ys), list(xs)] = True
    from .audits import _dilate3

    near = _dilate3(_dilate3(keep))
    arr[~near & (arr[..., 3] <= 20), 3] = 0
    return Image.fromarray(arr, "RGBA")


def cut_out(char_dir: Path, host: str, describe: str, model: str = "klein", seed: int = 42,
            megapixels: float = 1.0) -> Image.Image:
    """Run AlphaAnything on the character's `source.png`; keep its layer and settings in `cutout/`
    and return the painting cut out by its alpha."""
    painting_path = char_dir / "source.png"
    prompt = PREFIX + describe.strip()
    out_dir = char_dir / FOLDER
    out_dir.mkdir(exist_ok=True)
    generated_path = out_dir / "alphaanything.png"
    started = time.time()
    comfy.run(host, graph(model, comfy.upload(host, painting_path), prompt, seed, megapixels), generated_path, timeout_s=QUEUE_WAIT_S)
    record = {
        "method": "alphaanything",
        "model": model,
        "weights": {k: MODELS[model][k] for k in ("unet", "adapter")},
        "describe": describe.strip(),
        "seed": seed,
        "steps": MODELS[model]["steps"],
        "cfg": MODELS[model]["cfg"],
        "megapixels": megapixels,
        "seconds": round(time.time() - started),
        "painting_sha256": hashlib.sha256(painting_path.read_bytes()).hexdigest(),
    }
    (out_dir / "record.json").write_text(json.dumps(record, indent=2) + "\n")
    with Image.open(painting_path) as painting, Image.open(generated_path) as generated:
        return apply_alpha(painting, generated)
