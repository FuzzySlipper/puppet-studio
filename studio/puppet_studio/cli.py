"""Unified `puppet-studio` CLI for agents, humans, and game-engine integrations."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from .pipeline import (
    auto_heal_character,
    bake_character,
    build_character,
    init_character,
    list_workspace_characters,
)
from .server import serve_studio


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="puppet-studio",
        description="Catchlight-core + rig-c-audited 2D/2.5D character studio & Monkey+Agent review server",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_init = sub.add_parser("init", help="Initialize a character folder from pose-locked art + pose JSON")
    p_init.add_argument("char_dir", type=Path)
    p_init.add_argument("--source", type=Path, required=True, help="Pose-locked character PNG")
    p_init.add_argument("--pose", type=Path, required=True, help="Pose skeleton JSON")
    p_init.add_argument("--name", default=None)
    p_init.add_argument("--archetype", default="melee", choices=["melee", "caster"])
    p_init.add_argument("--auto-heal", action="store_true", help="Automatically heal orphan pixel islands")
    p_init.add_argument("--measure", action="store_true", help="Measure joints and weapon grip on the painting (RTMW) before cutting parts")

    sub.add_parser("setup-measure", help="Create the pinned CPU venv `measure` runs RTMW in")

    p_measure = sub.add_parser(
        "measure",
        help="Replace pose.json's template joints with joints and a weapon grip measured on the painting (RTMW)",
    )
    p_measure.add_argument("char_dir", type=Path)
    p_measure.add_argument("--floor", type=float, default=None, help="Minimum RTMW score to trust a joint (default 3.0)")
    p_measure.add_argument("--keep-labels", action="store_true", help="Keep part_labels.png (hand-painted fixes) instead of re-segmenting")

    p_build = sub.add_parser("build", help="Crop parts, compile declarative spec -> .clm, and audit")
    p_build.add_argument("char_dir", type=Path)
    p_build.add_argument("--bake", action="store_true", help="Also bake transparent sprite sheet + frames")
    p_build.add_argument("--frames", action="store_true", help="Save individual baked frames when baking")
    p_build.add_argument("--animation", default="combat_reel")

    p_bake = sub.add_parser("bake", help="Bake a character clip to transparent RGBA sprite sheet + JSON-Hash")
    p_bake.add_argument("char_dir", type=Path)
    p_bake.add_argument("--animation", default="combat_reel")
    p_bake.add_argument("--scale", type=float, default=None)
    p_bake.add_argument("--pot", action="store_true", help="Round sprite sheet pages to power of two")
    p_bake.add_argument("--frames", action="store_true", help="Also emit raw transparent frames/")

    p_heal = sub.add_parser("heal", help="Auto-heal disconnected orphan pixel islands in part_labels.png")
    p_heal.add_argument("char_dir", type=Path)
    p_heal.add_argument("--no-bake", action="store_true")

    p_audit = sub.add_parser("audit", help="Print audit summary for one character or an entire workspace")
    p_audit.add_argument("target", type=Path)

    p_serve = sub.add_parser("serve", help="Launch the embeddable Monkey+Agent Triage Wall & Studio Web UI")
    p_serve.add_argument("workspace", type=Path, help="Directory containing one or more character folders")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8975)

    args = parser.parse_args(argv)

    if args.cmd == "init":
        rep = init_character(
            args.char_dir,
            args.source,
            args.pose,
            name=args.name,
            archetype=args.archetype,
            auto_heal=args.auto_heal,
            measure=args.measure,
        )
        print(json.dumps(rep, indent=2))
        return 0
    if args.cmd == "setup-measure":
        from .measure import setup_measure

        print(json.dumps(setup_measure(), indent=2))
        return 0
    if args.cmd == "measure":
        from .measure import DEFAULT_FLOOR, measure_character

        rep = measure_character(
            args.char_dir,
            floor=args.floor if args.floor is not None else DEFAULT_FLOOR,
            resegment=not args.keep_labels,
        )
        print(json.dumps(rep, indent=2))
        return 0
    if args.cmd == "build":
        rep = build_character(
            args.char_dir,
            bake=args.bake,
            save_frames=args.frames,
            animation=args.animation,
        )
        print(json.dumps(rep, indent=2))
        return 0 if rep["status"] != "error" else 1
    if args.cmd == "bake":
        summary, dt = bake_character(
            args.char_dir,
            animation=args.animation,
            scale=args.scale,
            pot=args.pot,
            save_frames=args.frames,
        )
        summary["elapsed_s"] = round(dt, 3)
        print(json.dumps(summary, indent=2))
        return 0
    if args.cmd == "heal":
        rep = auto_heal_character(args.char_dir, rebake=not args.no_bake)
        print(json.dumps(rep, indent=2))
        return 0
    if args.cmd == "audit":
        if (args.target / "character.json").exists():
            rep = build_character(args.target, bake=False)
            print(json.dumps(rep, indent=2))
        else:
            chars = list_workspace_characters(args.target)
            print(json.dumps([c["audit"] for c in chars], indent=2))
        return 0
    if args.cmd == "serve":
        serve_studio(args.workspace, host=args.host, port=args.port)
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
