"""A small ComfyUI client: upload an image, queue an img2img graph, fetch the result.

Uploads go through curl: Python's urllib multipart upload was dropped by one
ComfyUI host on this LAN (RemoteDisconnected) where curl's was accepted.
"""

from __future__ import annotations

import json
import subprocess
import time
import urllib.request
from pathlib import Path
from typing import Any


def upload(host: str, path: Path, retries: int = 3) -> str:
    last_err: Exception | None = None
    for attempt in range(max(1, retries)):
        try:
            out = subprocess.run(
                ["curl", "-s", "--max-time", "120", "-F", f"image=@{path}", "--form-string", "overwrite=true",
                 f"http://{host}/upload/image"],
                check=True, capture_output=True, text=True,
            ).stdout
            return json.loads(out)["name"]
        except (subprocess.CalledProcessError, ValueError, KeyError) as exc:
            last_err = exc
            if attempt + 1 < retries:
                time.sleep(2.0 * (attempt + 1))
    assert last_err is not None
    raise last_err


def img2img_graph(style: dict[str, Any], init_name: str, prompt: str, seed: int, denoise: float) -> dict[str, Any]:
    graph: dict[str, Any] = {
        "unet": {"class_type": "UNETLoader", "inputs": {"unet_name": style["unet"], "weight_dtype": "default"}},
        "clip": {"class_type": "CLIPLoader", "inputs": {"clip_name": style["clip"], "type": style["clip_type"], "device": "default"}},
        "vae": {"class_type": "VAELoader", "inputs": {"vae_name": style["vae"]}},
        "init": {"class_type": "LoadImage", "inputs": {"image": init_name}},
        "latent": {"class_type": "VAEEncode", "inputs": {"pixels": ["init", 0], "vae": ["vae", 0]}},
        "text": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["clip", 0], "text": prompt}},
        "negative": {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["text", 0]}},
    }
    model = ["unet", 0]
    for index, (name, strength) in enumerate(style.get("loras", [])):
        graph[f"lora{index}"] = {"class_type": "LoraLoaderModelOnly", "inputs": {"model": model, "lora_name": name, "strength_model": strength}}
        model = [f"lora{index}", 0]
    graph["sample"] = {"class_type": "KSampler", "inputs": {
        "model": model, "positive": ["text", 0], "negative": ["negative", 0], "latent_image": ["latent", 0],
        "seed": seed, "steps": style["steps"], "cfg": style["cfg"], "sampler_name": style["sampler"],
        "scheduler": style["scheduler"], "denoise": denoise}}
    graph["decode"] = {"class_type": "VAEDecode", "inputs": {"samples": ["sample", 0], "vae": ["vae", 0]}}
    graph["save"] = {"class_type": "SaveImage", "inputs": {"images": ["decode", 0], "filename_prefix": "puppet-studio"}}
    return graph


def run(host: str, graph: dict[str, Any], out: Path, timeout_s: float = 1800) -> None:
    """Queue `graph`, wait for it, and save its first image to `out`."""
    request = urllib.request.Request(
        f"http://{host}/prompt", data=json.dumps({"prompt": graph}).encode(), headers={"Content-Type": "application/json"}
    )
    prompt_id = json.loads(urllib.request.urlopen(request, timeout=60).read())["prompt_id"]
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        time.sleep(2)
        history = json.loads(urllib.request.urlopen(f"http://{host}/history/{prompt_id}", timeout=60).read())
        if prompt_id not in history:
            continue
        entry = history[prompt_id]
        if entry.get("status", {}).get("status_str") == "error":
            raise RuntimeError(f"ComfyUI failed prompt {prompt_id}: {json.dumps(entry['status'])[:2000]}")
        images = [i for o in entry.get("outputs", {}).values() for i in o.get("images", [])]
        if images:
            image = images[0]
            url = f"http://{host}/view?filename={image['filename']}&subfolder={image['subfolder']}&type={image['type']}"
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(urllib.request.urlopen(url, timeout=120).read())
            return
    raise TimeoutError(f"ComfyUI prompt {prompt_id} did not finish within {timeout_s:.0f}s on {host}")
