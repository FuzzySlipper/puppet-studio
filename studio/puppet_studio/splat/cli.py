"""CLI subcommand registration & dispatch for `puppet-studio splat ...` (`splat/cli.py`).

Kept cleanly isolated in its own module so `puppet_studio/cli.py` only needs a 2-line hook.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from .bake import run_bake_stage
from .export import run_export_stage
from .pipeline import (
    SPLAT_STAGES,
    adopt_dagger_character,
    discover_splat_characters,
    init_splat_character,
    load_pipeline,
)
from .prep import run_prep_stage
from .rig import run_rig_stage


def register_splat_subparser(subparsers: argparse._SubParsersAction) -> None:
    sp = subparsers.add_parser(
        "splat",
        help="Structured bound 3DGS splat character pipeline (init, adopt, status, rig, prep, bake, export)",
    )
    ss = sp.add_subparsers(dest="splat_cmd", required=True)

    p_init = ss.add_parser("init", help="Initialize a splat character workspace with an explicit recipe")
    p_init.add_argument("character", type=Path)
    p_init.add_argument("--mesh", type=Path, default=None, help="Source clay/mesher GLB")
    p_init.add_argument("--r0-data", type=Path, default=None, help="72-frame orbit training dataset dir")
    p_init.add_argument("--r1-data", type=Path, default=None, help="Repainted round-1 training dataset dir")
    p_init.add_argument("--template-joints", type=Path, default=None)
    p_init.add_argument("--clips-dir", type=Path, default=None)
    p_init.add_argument("--mode", choices=("fast", "r1"), default="fast")
    p_init.add_argument("--gpu", default="den-m5")
    p_init.add_argument("--profile", default=None, help="Project profile name (e.g. rusty-dagger)")

    p_adopt = ss.add_parser("adopt", help="Adopt an existing dagger-characters/<id> directory without duplicating frames")
    p_adopt.add_argument("character", type=Path)
    p_adopt.add_argument("--from-dagger", type=Path, required=True)
    p_adopt.add_argument("--mode", choices=("fast", "r1"), default="fast")
    p_adopt.add_argument("--gpu", default="den-m5")
    p_adopt.add_argument("--clips-dir", type=Path, default=None)
    p_adopt.add_argument("--template-joints", type=Path, default=None)

    p_st = ss.add_parser("status", help="Show stage status, metrics, and artifacts for a character or workspace")
    p_st.add_argument("target", type=Path)
    p_st.add_argument("--json", action="store_true", dest="as_json")

    p_rig = ss.add_parser("rig", help="Run robust arm-tracing + VDTM Laplacian heat-diffusion rig + pre-bake visual gate")
    p_rig.add_argument("character", type=Path)
    p_rig.add_argument("--remesh-output", action="store_true")

    p_prep = ss.add_parser("prep", help="Interior RGB edge-inpaint cutouts + align scaffold + harmonic color/normal init + shell")
    p_prep.add_argument("character", type=Path)
    p_prep.add_argument("--mode", choices=("fast", "r1"), default=None)
    p_prep.add_argument("--workers", type=int, default=8)

    p_bake = ss.add_parser("bake", help="Run the old fast-route bound 3DGS bake on den-m5 / den-nimo / local (never gpu-lab: ComfyUI-only)")
    p_bake.add_argument("character", type=Path)
    p_bake.add_argument("--mode", choices=("fast", "r1"), default=None)
    p_bake.add_argument("--gpu", default=None)
    p_bake.add_argument("--steps", type=int, default=None)
    p_bake.add_argument("--dry-run", action="store_true")

    p_exp = ss.add_parser("export", help="Bind splat(s) to scaffold rig, bake clips, and export playable Workbench bundle")
    p_exp.add_argument("character", type=Path)
    p_exp.add_argument("--modes", default=None, help="Comma-separated baked modes to bundle (e.g. r1,fast)")
    p_exp.add_argument("--publish-target", action="store_true", help="Copy playable outputs to recipe export_target")


def _print_status_table(doc: dict[str, Any]) -> None:
    print(f"Character: {doc.get('id')}  (profile={doc.get('project_profile') or 'generic'}, mode={doc['recipe'].get('bake_mode')})")
    for st in SPLAT_STAGES:
        info = doc["stages"].get(st, {})
        status = info.get("status", "pending")
        host = info.get("host") or "-"
        secs = f"{info['seconds']:.1f}s" if info.get("seconds") is not None else "-"
        extra = ""
        m = info.get("metrics") or {}
        if st == "rig" and m:
            extra = f"unweighted={m.get('unweighted_after_heat')} gate={'PASS' if m.get('gate_passed') else 'WARN'}"
        elif st == "prep" and m:
            extra = f"iou={m.get('alignment_iou')} grey={m.get('init', {}).get('grey_share_after_diffusion')}"
        elif st == "bake" and m:
            extra = f"heldout={m.get('heldout_psnr')} dB anchor={m.get('anchor_psnr')} dB"
        elif st == "export" and m:
            extra = f"modes={','.join(m.get('modes', []))} clips={','.join(m.get('clips', []))}"
        if info.get("error"):
            extra = f"ERR: {info['error'][:80]}"
        print(f"  {st:<8} {status:<8} host={host:<8} time={secs:<8} {extra}")


def dispatch_splat_cmd(args: argparse.Namespace) -> int:
    cmd = args.splat_cmd
    if cmd == "init":
        doc = init_splat_character(
            args.character,
            source_mesh=args.mesh,
            r0_data=args.r0_data,
            r1_data=args.r1_data,
            template_joints=args.template_joints,
            clips_dir=args.clips_dir,
            project_profile=args.profile,
            recipe_overrides={"bake_mode": args.mode, "gpu_host": args.gpu},
        )
        print(json.dumps({"status": "ok", "id": doc["id"], "stages": {k: v["status"] for k, v in doc["stages"].items()}}, indent=2))
        return 0

    if cmd == "adopt":
        doc = adopt_dagger_character(
            args.character,
            args.from_dagger,
            template_joints=args.template_joints,
            clips_dir=args.clips_dir,
            bake_mode=args.mode,
            gpu_host=args.gpu,
        )
        print(json.dumps({"status": "ok", "id": doc["id"], "inputs": doc["inputs"], "stages": {k: v["status"] for k, v in doc["stages"].items()}}, indent=2))
        return 0

    if cmd == "status":
        target: Path = args.target
        if (target / "splat_pipeline.json").exists():
            doc = load_pipeline(target)
            if args.as_json:
                print(json.dumps(doc, indent=2))
            else:
                _print_status_table(doc)
        else:
            chars = discover_splat_characters(target)
            if args.as_json:
                print(json.dumps({"workspace": str(target.resolve()), "characters": chars}, indent=2))
            else:
                if not chars:
                    print(f"No splat characters found under {target}")
                for c in chars:
                    st_str = " ".join(f"{k}:{v}" for k, v in c["stages"].items())
                    print(f"{c['id']:<20} [{c.get('bake_mode') or '-'}]  {st_str}")
        return 0

    if cmd == "rig":
        res = run_rig_stage(args.character, remesh_output=args.remesh_output)
        print(json.dumps(res, indent=2))
        return 0

    if cmd == "prep":
        res = run_prep_stage(args.character, mode=args.mode, workers=args.workers)
        print(json.dumps(res, indent=2))
        return 0

    if cmd == "bake":
        res = run_bake_stage(args.character, mode=args.mode, gpu_host=args.gpu, steps=args.steps, dry_run=args.dry_run)
        print(json.dumps(res, indent=2))
        return 0

    if cmd == "export":
        modes = [x.strip() for x in args.modes.split(",") if x.strip()] if args.modes else None
        res = run_export_stage(args.character, modes=modes, publish_target=args.publish_target)
        print(json.dumps(res, indent=2))
        return 0

    raise SystemExit(f"Unknown splat subcommand: {cmd}")
