"""Bake stage: clean distributed GPU runner for bound 3DGS (`bake.py`).

Dispatches `trainer_gsplat.py` to `den-m5` / `den-nimo` (Strix Halo) or `local`, wrapped in `asset-resources run` +
`flock` so shared GPU hosts stay coordinated.

This is the old fast route (`puppet-studio splat adopt/prep/bake/export`: r0 bake and distil), kept for the folders it made;
characters are made on the bound route now (`puppet splat`, rusty-dagger static-npc). Since 2026-11-28 the GPU lab is
ComfyUI-only for splat work, so a bake refuses gpu-lab (a recipe that still names it falls back to den-m5).
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import time
from typing import Any

from .pipeline import load_pipeline, mark_stage_done, mark_stage_failed, mark_stage_running

SCRIPT_DIR = Path(__file__).resolve().parent


def run_bake_stage(
    char_dir: Path,
    *,
    mode: str | None = None,
    gpu_host: str | None = None,
    steps: int | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Run bound 3DGS training on the selected GPU host and fetch `splat.npz` + `score.json`."""
    char_dir = Path(char_dir).resolve()
    doc = load_pipeline(char_dir)
    recipe = doc["recipe"]
    use_mode = mode or recipe.get("bake_mode", "fast")
    if gpu_host == "gpu-lab":
        raise SystemExit("gpu-lab is ComfyUI-only for splat work since 2026-11-28: bake on den-m5, den-nimo or local")
    host = gpu_host or recipe.get("gpu_host") or "den-m5"
    if host == "gpu-lab":   # a recipe written before 2026-11-28
        host = "den-m5"
    n_steps = int(steps or (recipe.get("bake_steps_fast", 10000) if use_mode == "fast" else recipe.get("bake_steps_r1", 15000)))
    cap = int(recipe.get("bake_cap", 400000))
    normal_init = bool(recipe.get("normal_init", True))

    prep_dir = char_dir / "prep" / use_mode
    tr_path = char_dir / "prep/transform.json"
    if not (prep_dir / "init_points.npz").exists() or not tr_path.exists():
        raise FileNotFoundError(f"Prep outputs missing in {prep_dir}; run `puppet-studio splat prep --mode {use_mode}` first.")

    transform = json.loads(tr_path.read_text(encoding="utf-8"))
    reach = round(float(recipe.get("shell_reach_m", 0.025)) * float(transform["scale"]), 5)

    bake_dir = char_dir / "bake" / use_mode
    bake_dir.mkdir(parents=True, exist_ok=True)
    log_path = bake_dir / "bake.log"

    eval_steps = "3000,5000,7500" if n_steps <= 10000 else "3000,5000,7500,10000"
    extra_flag = "" if normal_init else " --no-normal-init"
    train_cmd = (
        f"trainer_gsplat.py data out --steps {n_steps} --cap {cap} "
        f"--pose-lr 2e-5 --anchor-weight 4 --opacity-reg 0 "
        f"--shell data/shell.npz --shell-reach {reach} --eval-steps {eval_steps}{extra_flag}"
    )

    if dry_run:
        return {
            "dry_run": True,
            "host": host,
            "mode": use_mode,
            "steps": n_steps,
            "cap": cap,
            "reach": reach,
            "train_cmd": train_cmd,
        }

    mark_stage_running(char_dir, "bake", host=host)
    t0 = time.monotonic()
    try:
        char_id = doc.get("id", char_dir.name)
        purpose = f"puppet-studio splat bake ({char_id}, mode={use_mode}, {n_steps} steps)"

        if host == "local":
            py = shutil.which("python3") or "python3"
            local_stage = bake_dir / "_stage"
            local_stage.mkdir(exist_ok=True)
            shutil.copy2(SCRIPT_DIR / "trainer_gsplat.py", local_stage / "trainer_gsplat.py")
            if (local_stage / "data").is_symlink():
                (local_stage / "data").unlink()
            (local_stage / "data").symlink_to(prep_dir)
            cmd = f"{py} -u {train_cmd}"
            with log_path.open("w", encoding="utf-8") as lf:
                subprocess.run(cmd, shell=True, cwd=local_stage, stdout=lf, stderr=subprocess.STDOUT, check=True)
            for fn in ("splat.npz", "score.json", "poses.npz"):
                shutil.copy2(local_stage / "out" / fn, bake_dir / fn)
        else:
            lab_dir = f"/workspace/puppet-studio-splat/{char_id}/{use_mode}"
            if host == "gpu-lab":
                connect = os.path.expanduser("~/server-access/gpu-lab/connect")
                gpy = "/workspace/splat-probe/venv/bin/python"
                lockf = "/tmp/gpu-lab-claude.lock"
                resource = "lab-gsplat"
                remote_run = (
                    f"{connect} 'gpu-lab exec bash -c \""
                    f"echo 1000 > /proc/self/oom_score_adj; "
                    f"export TORCH_EXTENSIONS_DIR=/cache/torch_extensions/py312_cu130 OMP_NUM_THREADS=2; "
                    f"cd {lab_dir} && {gpy} -u {train_cmd}\"'"
                )
                rx_mkdir = f"{connect} 'gpu-lab exec mkdir -p {lab_dir}/data'"
                rx_untar = f"{connect} 'gpu-lab exec tar xf - --no-same-owner -C {lab_dir}'"
                rx_fetch = f"{connect} 'gpu-lab exec tar cf - -C {lab_dir}/out splat.npz score.json poses.npz'"
            else:
                gs = "/home/agent/.local/state/asset-gpu"
                lab_dir = f"{gs}/work/puppet-studio-splat/{char_id}/{use_mode}"
                gpy = f"{gs}/venv/bin/python"
                lockf = f"/tmp/halo-gpu-{host}.lock"
                resource = f"{host.removeprefix('den-')}-comfy"
                remote_run = f"ssh -o BatchMode=yes {host} 'export OMP_NUM_THREADS=8; cd {lab_dir} && nice -n 5 {gpy} -u {train_cmd}'"
                rx_mkdir = f"ssh -o BatchMode=yes {host} 'mkdir -p {lab_dir}/data'"
                rx_untar = f"ssh -o BatchMode=yes {host} 'tar xf - --no-same-owner -C {lab_dir}'"
                rx_fetch = f"ssh -o BatchMode=yes {host} 'tar cf - -C {lab_dir}/out splat.npz score.json poses.npz'"

            # Stage trainer + data, run under asset-resources + flock, fetch outputs
            stage_tmp = bake_dir / "_stage_send"
            stage_tmp.mkdir(exist_ok=True)
            shutil.copy2(SCRIPT_DIR / "trainer_gsplat.py", stage_tmp / "trainer_gsplat.py")
            if (stage_tmp / "data").is_symlink():
                (stage_tmp / "data").unlink()
            (stage_tmp / "data").symlink_to(prep_dir)

            ar = shutil.which("asset-resources")
            run_cmd = (
                f"asset-resources run --host {host} --resource {resource} --owner puppet-studio --purpose {json.dumps(purpose)} -- {remote_run}"
                if ar else remote_run
            )
            full_shell = (
                f"set -euo pipefail; "
                f"flock -w 3600 {lockf} bash -c '"
                f"set -euo pipefail; "
                f"{rx_mkdir}; "
                f"tar chf - -C {stage_tmp} trainer_gsplat.py data | {rx_untar}; "
                f"{run_cmd} 2>&1 | tee {log_path}; "
                f"{rx_fetch} | tar xf - -C {bake_dir}'"
            )
            subprocess.run(["bash", "-c", full_shell], check=True)

        score = json.loads((bake_dir / "score.json").read_text(encoding="utf-8"))
        elapsed = time.monotonic() - t0
        metrics = {
            "mode": use_mode,
            "steps": n_steps,
            "gaussians": score.get("gaussians"),
            "gpu_seconds": score.get("seconds"),
            "anchor_psnr": score.get("anchor", {}).get("psnr"),
            "anchor_subject_psnr": score.get("anchor", {}).get("subject_psnr"),
            "heldout_psnr": score.get("heldout", {}).get("psnr"),
            "heldout_subject_psnr": score.get("heldout", {}).get("subject_psnr"),
        }
        artifacts = {
            "splat_npz": f"bake/{use_mode}/splat.npz",
            "score_json": f"bake/{use_mode}/score.json",
            "poses_npz": f"bake/{use_mode}/poses.npz",
            "bake_log": f"bake/{use_mode}/bake.log",
        }
        mark_stage_done(char_dir, "bake", host=host, seconds=elapsed, metrics=metrics, artifacts=artifacts)
        return {"status": "ok", "seconds": round(elapsed, 2), "metrics": metrics, "artifacts": artifacts}
    except Exception as exc:
        mark_stage_failed(char_dir, "bake", str(exc), host=host)
        raise
