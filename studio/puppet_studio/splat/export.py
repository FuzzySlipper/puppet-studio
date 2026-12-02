"""Export stage: bind baked splat(s) to scaffold rig, bake clips, and package playable bundle (`export.py`)."""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any

from .pipeline import load_pipeline, mark_stage_done, mark_stage_failed, mark_stage_running


def _find_rusty_splat_scaffold_dir() -> Path:
    env = os.environ.get("SPLAT_SCAFFOLD_TOOLS")
    if env and Path(env).is_dir():
        return Path(env)
    candidates = [
        Path("/home/agent/dev/rusty-dagger/authoring/tools/people/splat/scaffold"),
        Path(__file__).resolve().parents[4] / "rusty-dagger/authoring/tools/people/splat/scaffold",
    ]
    for c in candidates:
        if (c / "export_workbench.py").exists():
            return c
    raise FileNotFoundError(
        "Could not locate export_bound.py / export_workbench.py; set SPLAT_SCAFFOLD_TOOLS to the scaffold tools dir."
    )


def run_export_stage(
    char_dir: Path,
    *,
    modes: list[str] | None = None,
    publish_target: bool = False,
) -> dict[str, Any]:
    """Bind baked splats onto `rig/scaffold.glb`, bake clips, and export `playable/`."""
    char_dir = Path(char_dir).resolve()
    doc = load_pipeline(char_dir)
    recipe = doc["recipe"]
    scaffold = char_dir / "rig/scaffold.glb"
    transform = char_dir / "prep/transform.json"
    if not scaffold.exists():
        raise FileNotFoundError(f"Missing scaffold rig: {scaffold}")
    if not transform.exists():
        raise FileNotFoundError(f"Missing alignment transform: {transform}")

    # Determine which baked modes to include (primary first, extras as live switchable variants!)
    if not modes:
        available = [m for m in (recipe.get("bake_mode", "fast"), "r1", "fast") if (char_dir / "bake" / m / "splat.npz").exists()]
        modes = list(dict.fromkeys(available))
    if not modes:
        raise FileNotFoundError(f"No baked `bake/<mode>/splat.npz` found in {char_dir}; run `puppet-studio splat bake` first.")

    tools_dir = _find_rusty_splat_scaffold_dir()
    clips_dir = Path(recipe["clips_dir"]) if recipe.get("clips_dir") else None
    loose_bones = ",".join(recipe.get("loose_bones") or [])
    loose_factor = str(recipe.get("loose_factor", 2.4))

    mark_stage_running(char_dir, "export", host="local")
    t0 = time.monotonic()
    try:
        py = sys.executable
        bound_specs: list[str] = []
        body_specs: list[str] = []
        bind_stats: dict[str, Any] = {}

        for m in modes:
            bdir = char_dir / "bake" / m
            splat_npz = bdir / "splat.npz"
            if not splat_npz.exists():
                raise FileNotFoundError(f"Missing bake output for mode '{m}': {splat_npz}")
            binding_npz = bdir / "binding.npz"
            discs_bin = bdir / "discs.bin"
            cmd = [py, str(tools_dir / "export_bound.py"), str(splat_npz), str(scaffold), str(transform), str(discs_bin), "--binding", str(binding_npz)]
            if loose_bones:
                cmd += ["--loose-bones", loose_bones, "--loose-factor", loose_factor]
            res = subprocess.run(cmd, check=True, capture_output=True, text=True)
            try:
                bind_stats[m] = json.loads(res.stdout.strip().splitlines()[-1])
            except Exception:
                bind_stats[m] = {"raw": res.stdout.strip()[-300:]}
            tag = f"mode_{m}"
            ident = f"{m}-400k"
            bound_specs += ["--bound", f"{tag}={splat_npz}:{binding_npz}:{scaffold}:{transform}"]
            body_specs += ["--body", f"{ident}={tag}"]

        scale = float(json.loads(transform.read_text(encoding="utf-8"))["scale"])
        metres = str(1.0 / scale)

        prep_clips = char_dir / "export_clips"
        playable_dir = char_dir / "playable"
        if prep_clips.exists():
            shutil.rmtree(prep_clips)
        if playable_dir.exists():
            shutil.rmtree(playable_dir)

        clip_args: list[str] = []
        clip_names: list[str] = []
        if clips_dir and clips_dir.is_dir():
            for cname in ("walking", "idle", "around"):
                cp = clips_dir / f"{cname}.json"
                if cp.exists():
                    clip_args += ["--clip", f"{cname}={cp}"]
                    clip_names.append(cname)

        subprocess.run(
            [py, str(tools_dir / "clip_compare.py"), "prep", str(prep_clips), "--metres", metres, "--views", "front,quarter"]
            + bound_specs + clip_args,
            check=True,
            capture_output=True,
            text=True,
        )
        subprocess.run(
            [py, str(tools_dir / "export_workbench.py"), str(scaffold), str(transform), str(prep_clips), str(playable_dir)]
            + body_specs,
            check=True,
            capture_output=True,
            text=True,
        )

        published_to = None
        if publish_target and recipe.get("export_target"):
            dst = Path(recipe["export_target"])
            dst.mkdir(parents=True, exist_ok=True)
            for item in playable_dir.iterdir():
                if item.is_file():
                    shutil.copy2(item, dst / item.name)
            published_to = str(dst)

        elapsed = time.monotonic() - t0
        metrics = {
            "modes": modes,
            "clips": clip_names,
            "binding": bind_stats,
            "published_to": published_to,
        }
        artifacts = {
            "playable_dir": "playable",
            "manifest": "playable/character.json",
            "rig_glb": "playable/scaffold.glb",
            "primary_vsplat": f"playable/{modes[0]}-400k.vsplat",
        }
        mark_stage_done(char_dir, "export", host="local", seconds=elapsed, metrics=metrics, artifacts=artifacts)
        return {"status": "ok", "seconds": round(elapsed, 2), "metrics": metrics, "artifacts": artifacts}
    except Exception as exc:
        mark_stage_failed(char_dir, "export", str(exc), host="local")
        raise
