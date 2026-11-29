"""Generate pose-locked enemy source art and weapons for these characters.

The recipe is the one embedded in the poselock-trio sources' PNG metadata:
Krea2 Turbo fp8 + Retro_Dark_Fantasy_Illustration LoRA 0.75, img2img over a
flat-colour mannequin (mannequins/, the trio's own) at denoise 0.8, 8 steps,
cfg 1, on a #00FF00 ground. Each enemy recolours a mannequin so the trio's
pose.json joints still fit. To make another enemy, add an ENEMIES entry (and a
WEAPONS entry for its weapon), generate a few seeds, pick one, and run
assemble.py.

usage: python3 -I generate.py COMFY_HOST:PORT OUTDIR mannequins [names...]
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
import urllib.request
import uuid
from pathlib import Path

from PIL import Image, ImageDraw

HERO = {
    "torso": (128, 72, 44), "boots": (88, 52, 34), "tabard": (48, 56, 92),
    "thigh": (76, 68, 58), "forearm": (110, 118, 130), "upperarm": (58, 66, 92),
    "head": (186, 134, 104), "pauldron": (118, 128, 142), "skin": (196, 140, 108),
    "belt": (78, 48, 30),
}
GOBLIN = {
    "vest": (82, 58, 38), "wrap": (92, 62, 42), "loin": (104, 52, 42),
    "skin_a": (96, 124, 62), "skin_b": (104, 136, 66), "skin_c": (88, 116, 56),
    "guard": (102, 92, 84), "belt": (68, 44, 28),
}

STYLE_HEAD = (
    "dark_fantasy_illustration, 1990s VGA CRPG monster sprite art in the style of "
    "Baldur's Gate and Darklands, "
)
STYLE_TAIL = (
    ", facing three-quarters right, both hands firmly clenched into tight closed gripping "
    "fists with curled fingers ready to hold a weapon handle, crisp dark ink outlines, rich "
    "matte gouache shading, isolated on a plain flat solid pure bright green background "
    "(#00FF00), no floor shadow, no text, no border, empty hands holding nothing"
)

ENEMIES = {
    "bone_guard": {
        "mannequin": "hero",
        "colours": {
            "torso": (54, 56, 64), "boots": (196, 186, 156), "tabard": (96, 30, 32),
            "thigh": (190, 180, 150), "forearm": (200, 190, 160), "upperarm": (192, 182, 152),
            "head": (216, 206, 176), "pauldron": (98, 82, 66), "skin": (206, 196, 166),
            "belt": (62, 42, 28),
        },
        "prompt": (
            "full-body undead skeleton warrior, yellowed cracked bones and grinning skull with "
            "hollow dark eye sockets, bony ribcage under a rotted blackened chainmail shirt, "
            "rusted iron shoulder plates, tattered dark crimson tabard, bony arms and bony legs, "
            "skeletal bony hands"
        ),
        "seeds": [9101, 9102, 9103],
    },
    "dread_knight": {
        "mannequin": "hero",
        "colours": {
            "torso": (42, 44, 52), "boots": (38, 40, 46), "tabard": (54, 30, 66),
            "thigh": (52, 54, 62), "forearm": (72, 74, 86), "upperarm": (58, 60, 70),
            "head": (62, 64, 74), "pauldron": (84, 88, 100), "skin": (66, 68, 78),
            "belt": (60, 34, 30),
        },
        "prompt": (
            "full-body towering dread knight in spiked blackened full plate armour, closed "
            "horned great helm with a narrow visor slit glowing faint red, ragged deep purple "
            "surcoat, black chainmail skirt, armoured gauntlets and sabatons"
        ),
        "seeds": [9201, 9202, 9203],
    },
    "cultist": {
        "mannequin": "hero",
        "colours": {
            "torso": (118, 26, 30), "boots": (54, 22, 24), "tabard": (32, 24, 28),
            "thigh": (108, 24, 28), "forearm": (102, 22, 26), "upperarm": (116, 26, 30),
            "head": (84, 18, 22), "pauldron": (128, 30, 34), "skin": (184, 164, 144),
            "belt": (70, 52, 30),
        },
        "prompt": (
            "full-body hooded dark cultist priest in long tattered blood-red robes, deep hood "
            "over a gaunt pale face with sunken eyes, black sash with a tarnished brass skull "
            "amulet, wide robe sleeves, pale bony hands"
        ),
        "seeds": [9301, 9302, 9303],
    },
    "gargoyle": {
        "mannequin": "goblin",
        "colours": {
            "vest": (92, 94, 100), "wrap": (86, 88, 94), "loin": (78, 80, 88),
            "skin_a": (118, 120, 124), "skin_b": (128, 130, 134), "skin_c": (108, 110, 116),
            "guard": (98, 100, 108), "belt": (70, 72, 78),
        },
        "prompt": (
            "full-body crouched stone gargoyle demon, cracked grey granite skin, horned "
            "snarling demonic head with glowing amber eyes, small bat wings folded tightly "
            "behind its shoulders, muscular stone arms, clawed stone feet, mossy weathered stone"
        ),
        "seeds": [9401, 9402, 9403],
    },
}

WEAPON_STYLE = (
    "dark_fantasy_illustration, 1990s VGA CRPG item sprite art in the style of Baldur's Gate "
    "and Darklands, a single {what}, standing perfectly vertical and upright with the point "
    "at the top and the handle at the bottom, centred, the whole weapon in frame, crisp dark "
    "ink outlines, rich matte gouache shading, isolated on a plain flat solid pure bright "
    "green background (#00FF00), no hand, no text, no border, no shadow"
)

WEAPONS = {
    "weapon_bone_sword": {
        "what": "notched rusty iron longsword with a pitted blade, a corroded crossguard and a "
                "grip wrapped in rotting black leather",
        "shape": "sword", "blade": (120, 104, 90), "hilt": (60, 46, 36), "guard": (96, 80, 60),
        "seeds": [9501, 9502],
    },
    "weapon_greatsword": {
        "what": "huge blackened steel greatsword with a long broad blade, a spiked black iron "
                "crossguard and a long dark leather grip",
        "shape": "greatsword", "blade": (70, 74, 86), "hilt": (40, 30, 30), "guard": (50, 52, 60),
        "seeds": [9601, 9602],
    },
    "weapon_skull_staff": {
        "what": "gnarled black wooden ritual staff topped with a yellowed human skull bound in "
                "rusty wire, with a red cloth ribbon",
        "shape": "staff", "blade": (200, 190, 160), "hilt": (60, 40, 30), "guard": (120, 30, 30),
        "seeds": [9701, 9702],
    },
}


def recolour(src: Image.Image, mapping: dict[tuple[int, int, int], tuple[int, int, int]]) -> Image.Image:
    rgb = src.convert("RGB")
    data = [mapping.get(px, px) for px in rgb.get_flattened_data()]
    out = Image.new("RGB", rgb.size)
    out.putdata(data)
    return out


def weapon_silhouette(spec: dict) -> Image.Image:
    w, h = 512, 1024
    img = Image.new("RGB", (w, h), (0, 255, 0))
    d = ImageDraw.Draw(img)
    ink = (28, 22, 18)
    cx = w // 2
    shape = spec["shape"]
    if shape == "staff":
        d.rectangle([cx - 14, 230, cx + 14, 980], fill=spec["hilt"], outline=ink, width=5)
        d.ellipse([cx - 80, 60, cx + 80, 250], fill=spec["blade"], outline=ink, width=6)
        d.rectangle([cx - 30, 250, cx + 30, 300], fill=spec["guard"], outline=ink, width=4)
    else:
        broad = 48 if shape == "greatsword" else 34
        top = 40
        guard_y = 700 if shape == "greatsword" else 690
        d.polygon(
            [(cx, top), (cx + broad, top + 90), (cx + broad, guard_y), (cx - broad, guard_y), (cx - broad, top + 90)],
            fill=spec["blade"], outline=ink,
        )
        d.rectangle([cx - 130, guard_y, cx + 130, guard_y + 36], fill=spec["guard"], outline=ink, width=5)
        d.rectangle([cx - 20, guard_y + 36, cx + 20, 940], fill=spec["hilt"], outline=ink, width=5)
        d.ellipse([cx - 36, 930, cx + 36, 990], fill=spec["guard"], outline=ink, width=5)
    return img


def upload(host: str, path: Path) -> str:
    out = subprocess.run(
        ["curl", "-s", "--max-time", "60", "-F", f"image=@{path}", "--form-string", "overwrite=true", f"http://{host}/upload/image"],
        check=True, capture_output=True, text=True,
    ).stdout
    return json.loads(out)["name"]


def graph(init_name: str, text: str, seed: int, denoise: float) -> dict:
    return {
        "unet": {"class_type": "UNETLoader", "inputs": {"unet_name": "krea2_turbo_fp8_scaled.safetensors", "weight_dtype": "default"}},
        "clip": {"class_type": "CLIPLoader", "inputs": {"clip_name": "qwen3vl_4b_fp8_scaled.safetensors", "type": "krea2", "device": "default"}},
        "vae": {"class_type": "VAELoader", "inputs": {"vae_name": "qwen_image_vae.safetensors"}},
        "init": {"class_type": "LoadImage", "inputs": {"image": init_name}},
        "latent": {"class_type": "VAEEncode", "inputs": {"pixels": ["init", 0], "vae": ["vae", 0]}},
        "text": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["clip", 0], "text": text}},
        "negative": {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["text", 0]}},
        "lora0": {"class_type": "LoraLoaderModelOnly", "inputs": {"model": ["unet", 0], "lora_name": "Retro_Dark_Fantasy_Illustration_krea2_3352765_epoch_8.safetensors", "strength_model": 0.75}},
        "sample": {"class_type": "KSampler", "inputs": {"model": ["lora0", 0], "positive": ["text", 0], "negative": ["negative", 0], "latent_image": ["latent", 0], "seed": seed, "steps": 8, "cfg": 1.0, "sampler_name": "euler", "scheduler": "simple", "denoise": denoise}},
        "decode": {"class_type": "VAEDecode", "inputs": {"samples": ["sample", 0], "vae": ["vae", 0]}},
        "save": {"class_type": "SaveImage", "inputs": {"images": ["decode", 0], "filename_prefix": "tales-wizardry-puppet"}},
    }


def run(host: str, prompt: dict, out: Path) -> None:
    req = urllib.request.Request(
        f"http://{host}/prompt", data=json.dumps({"prompt": prompt}).encode(),
        headers={"Content-Type": "application/json"},
    )
    pid = json.loads(urllib.request.urlopen(req, timeout=60).read())["prompt_id"]
    while True:
        time.sleep(3)
        hist = json.loads(urllib.request.urlopen(f"http://{host}/history/{pid}", timeout=60).read())
        if pid in hist:
            entry = hist[pid]
            if entry.get("status", {}).get("status_str") == "error":
                raise RuntimeError(json.dumps(entry["status"])[:2000])
            images = [i for o in entry["outputs"].values() for i in o.get("images", [])]
            if images:
                im = images[0]
                url = f"http://{host}/view?filename={im['filename']}&subfolder={im['subfolder']}&type={im['type']}"
                out.write_bytes(urllib.request.urlopen(url, timeout=120).read())
                return


def main() -> None:
    host, outdir, mdir = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
    names = sys.argv[4:] or list(ENEMIES) + list(WEAPONS)
    outdir.mkdir(parents=True, exist_ok=True)
    bases = {"hero": (Image.open(mdir / "mannequin_hero.png"), HERO), "goblin": (Image.open(mdir / "mannequin_goblin.png"), GOBLIN)}
    for name in names:
        if name in ENEMIES:
            spec = ENEMIES[name]
            base, keys = bases[spec["mannequin"]]
            mapping = {keys[k]: v for k, v in spec["colours"].items()}
            init = outdir / f"mannequin_{name}.png"
            recolour(base, mapping).save(init)
            text = STYLE_HEAD + spec["prompt"] + STYLE_TAIL
            denoise = 0.8
        else:
            spec = WEAPONS[name]
            init = outdir / f"silhouette_{name}.png"
            weapon_silhouette(spec).save(init)
            text = WEAPON_STYLE.format(what=spec["what"])
            denoise = 0.78
        remote = upload(host, init)
        for seed in spec["seeds"]:
            out = outdir / f"{name}_s{seed}.png"
            t0 = time.time()
            run(host, graph(remote, text, seed, denoise), out)
            print(f"{out.name} {time.time() - t0:.1f}s", flush=True)
        (outdir / f"{name}.prompt.txt").write_text(text + "\n")


if __name__ == "__main__":
    main()
