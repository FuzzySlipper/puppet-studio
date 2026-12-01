"""Unified `puppet-studio` CLI for agents, humans, and game-engine integrations."""

from __future__ import annotations

import argparse
import json
import os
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
    p_init.add_argument("--cutout", choices=["key", "alphaanything"], default="key",
                        help="key: remove a flat background colour (template art is on green); alphaanything: cut the "
                             "described figure out of a busy background on ComfyUI, keeping the painting's pixels (kept in cutout/)")
    p_init.add_argument("--describe", help="With --cutout alphaanything: the whole figure to keep, e.g. 'the armoured knight, "
                                           "including his sword, cape and both feet'")
    p_init.add_argument("--comfy", default=os.environ.get("PUPPET_STUDIO_COMFY"), help="With --cutout alphaanything: HOST:PORT of a ComfyUI with the AlphaAnything nodes (den-m5 or the GPU lab)")
    p_init.add_argument("--cutout-model", choices=["klein", "qwen"], default="klein",
                        help="klein (FLUX.2 Klein 9B, ~45 s) or qwen (Qwen-Image-Edit 2511, ~6 min; a second opinion)")
    p_init.add_argument("--cutout-seed", type=int, default=42)

    sub.add_parser("setup-measure", help="Create the pinned CPU venv `measure` runs RTMW in")

    p_tpl = sub.add_parser("templates", help="List character templates (templates/<id>/) and styles (styles/)")
    p_tpl.add_argument("--write-pose", metavar="ID", default=None,
                       help="Write a skeleton template's pose.json from its 3D skeleton (after changing the skeleton)")

    p_gen = sub.add_parser(
        "generate",
        help="Paint candidates for a character from a template mannequin through ComfyUI; records generation.json",
    )
    p_gen.add_argument("char_dir", type=Path)
    p_gen.add_argument("--from-record", action="store_true", help="Paint every seed in generation.json again with its recorded template, style, subject and colours")
    p_gen.add_argument("--template", help="Template id (see `puppet-studio templates`)")
    p_gen.add_argument("--style", help="Style id in styles/ or a style JSON path")
    p_gen.add_argument("--subject", help="What the character is: body, face, clothing, armour")
    p_gen.add_argument("--seeds", help="Comma-separated seeds, one draft each (each draft has its own seed)")
    p_gen.add_argument("--count", type=int, default=None, help="Instead of --seeds: this many drafts on the next unused seeds")
    p_gen.add_argument("--from", dest="made_from", default=None, metavar="SEED|chosen",
                       help="Paint this round over a draft instead of the mannequin: its seed, or 'chosen' for the "
                            "draft Patch picked on the review page. Template, style, subject and colours default to the record's.")
    p_gen.add_argument("--strength", type=float, default=None,
                       help=f"With --from: how far the round may move from that draft (0.3 close variations, 0.7 loose; default {0.5})")
    p_gen.add_argument("--note", default=None, help="What this round tries (shown above it on the review page), e.g. 'hood up, arms lower, per your note'")
    p_gen.add_argument("--no-preview", action="store_true", help="Skip rigging and animating each draft for the review page")
    p_gen.add_argument("--colour", action="append", default=[], metavar="REGION=#RRGGBB", help="Mannequin region colour hint (repeatable)")
    p_gen.add_argument("--name", default=None)
    p_gen.add_argument("--weapon-kind", default=None, help="sword, greatsword, staff or axe (templates/weapons.json)")
    p_gen.add_argument("--weapon-subject", default=None)
    p_gen.add_argument("--weapon-colour", action="append", default=[], metavar="PART=#RRGGBB")
    p_gen.add_argument("--weapon-seeds", default=None, help="Seeds for the weapon (default: --seeds)")
    p_gen.add_argument("--comfy", default=os.environ.get("PUPPET_STUDIO_COMFY"), help="ComfyUI host:port (or PUPPET_STUDIO_COMFY)")

    p_rebuild = sub.add_parser("rebuild", help="Rebuild a picked character from generation.json alone (picked seeds and fixes); byte-reproducible")
    p_rebuild.add_argument("char_dir", type=Path)

    p_pick = sub.add_parser("pick", help="Build the rig from a generated candidate: init with the template pose, measure, build, audit")
    p_pick.add_argument("char_dir", type=Path)
    p_pick.add_argument("--seed", type=int, default=None, help="The draft to build (default: the one Patch picked on the review page)")
    p_pick.add_argument("--weapon-seed", type=int, default=None)
    p_pick.add_argument("--pivot", action="append", default=[], metavar="JOINT=X,Y",
                        help="Place a joint by hand (pose pixels), e.g. when PS11 says RTMW was unsure; kept in generation.json fixes")
    p_pick.add_argument("--prune", action="store_true", help="After picking, delete the candidates not picked (seeds stay in generation.json)")
    p_pick.add_argument("--score", action="store_true", help="Instead of picking, build and audit every candidate and rank them (candidates/score.json)")

    p_drafts = sub.add_parser("drafts", help="Each round of drafts with Patch's marks, notes and pick from the review page (JSON)")
    p_drafts.add_argument("char_dir", type=Path)
    p_drafts.add_argument("--preview", action="store_true", help="First rig and animate drafts that have no preview yet (no GPU)")

    p_measure = sub.add_parser(
        "measure",
        help="Replace pose.json's template joints with joints and a weapon grip measured on the painting (RTMW)",
    )
    p_measure.add_argument("char_dir", type=Path)
    p_measure.add_argument("--floor", type=float, default=None, help="Minimum RTMW score to trust a joint (default 3.0)")
    p_measure.add_argument("--keep-labels", action="store_true", help="Keep part_labels.png (hand-painted fixes) instead of re-segmenting")

    p_st = sub.add_parser(
        "seethrough",
        help="Split the painting into See-through layers on ComfyUI (kept in seethrough/), backfill from them and rebuild",
    )
    p_st.add_argument("char_dir", type=Path)
    p_st.add_argument("--comfy", default=os.environ.get("PUPPET_STUDIO_COMFY"), help="ComfyUI host:port with the See-through nodes (or PUPPET_STUDIO_COMFY)")
    p_st.add_argument("--seed", type=int, default=42)
    p_st.add_argument("--resolution", type=int, default=1280)
    p_st.add_argument("--steps", type=int, default=30)

    p_fill = sub.add_parser("backfill", help="Choose what fills behind a part: smear (default) or seethrough (needs `seethrough` once); rebuilds")
    p_fill.add_argument("char_dir", type=Path)
    p_fill.add_argument("kind", choices=["smear", "seethrough"])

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

    p_ward = sub.add_parser("wardrobe", help="Swappable outfits and heads on one base rig (see `wardrobe -h`)")
    wsub = p_ward.add_subparsers(dest="wardrobe_cmd", required=True)
    w_new = wsub.add_parser("new", help="Start a wardrobe over a picked character")
    w_new.add_argument("wardrobe_dir", type=Path)
    w_new.add_argument("--base", type=Path, required=True, help="The picked character the wardrobe dresses")
    w_new.add_argument("--body", required=True, help="How prompts name the body, e.g. man, woman, dwarf")
    w_out = wsub.add_parser("outfit", help="Paint an outfit on each wardrobe's base (several: one side-by-side edit, one design)")
    w_out.add_argument("wardrobe_dirs", type=Path, nargs="+")
    w_out.add_argument("--id", required=True)
    w_out.add_argument("--describe", required=True, help="The outfit, e.g. 'a fitted brown leather jerkin, dark trousers and knee boots'")
    w_out.add_argument("--seed", type=int, default=4600)
    w_out.add_argument("--comfy", default=os.environ.get("PUPPET_STUDIO_COMFY"), help="ComfyUI host:port with Qwen-Image-2.1 (or PUPPET_STUDIO_COMFY)")
    w_head = wsub.add_parser("head", help="Paint a new head on a wardrobe's base")
    w_head.add_argument("wardrobe_dir", type=Path)
    w_head.add_argument("--id", required=True)
    w_head.add_argument("--describe", required=True, help="The head, e.g. 'a weathered old man with a long white beard'")
    w_head.add_argument("--seed", type=int, default=4400)
    w_head.add_argument("--comfy", default=os.environ.get("PUPPET_STUDIO_COMFY"))
    w_build = wsub.add_parser("build", help="Cut every layer from its paintings and compile build/wardrobe.clm (no GPU)")
    w_build.add_argument("wardrobe_dir", type=Path)
    w_bake = wsub.add_parser("bake", help="Bake one clip of one combination into baked/<animation>/")
    w_bake.add_argument("wardrobe_dir", type=Path)
    w_bake.add_argument("--animation", default="idle")
    w_bake.add_argument("--wear", action="append", default=[], metavar="PARAM=CHOICE", help="e.g. outfit=plate, head=braided (repeatable)")
    w_bake.add_argument("--scale", type=float, default=None)
    w_bake.add_argument("--frames", action="store_true")
    w_looks = wsub.add_parser("looks", help="Bake the combat_reel preview of every outfit and head into baked/looks/<outfit>/<head>/ (the Triage Wall's)")
    w_looks.add_argument("wardrobe_dir", type=Path)
    w_looks.add_argument("--missing", action="store_true", help="Only the looks without a preview")

    p_serve = sub.add_parser("serve", help="Launch the embeddable Monkey+Agent Triage Wall & Studio Web UI")
    p_serve.add_argument("workspace", type=Path, help="Directory containing one or more character folders")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8975)

    args = parser.parse_args(argv)

    if args.cmd == "init":
        cutout = None
        if args.cutout == "alphaanything":
            if not args.describe or not args.comfy:
                parser.error("--cutout alphaanything needs --describe and --comfy HOST:PORT (or PUPPET_STUDIO_COMFY)")
            cutout = {"host": args.comfy, "describe": args.describe, "model": args.cutout_model, "seed": args.cutout_seed}
        rep = init_character(
            args.char_dir,
            args.source,
            args.pose,
            name=args.name,
            archetype=args.archetype,
            auto_heal=args.auto_heal,
            measure=args.measure,
            cutout=cutout,
        )
        print(json.dumps(rep, indent=2))
        return 0
    if args.cmd == "templates":
        from .generate import STYLES_DIR
        from .templates import TEMPLATES_DIR, list_templates, load_template

        if args.write_pose:
            from .skeleton import pose_json

            path = TEMPLATES_DIR / args.write_pose / "template.json"
            if not path.exists():
                parser.error(f"no template '{args.write_pose}'; templates: {', '.join(list_templates())}")
            template = json.loads(path.read_text())  # its pose.json may not exist yet
            if "skeleton" not in template:
                parser.error(f"template '{args.write_pose}' has no 3D skeleton; its pose.json is edited by hand")
            pose = pose_json(template["skeleton"])
            (TEMPLATES_DIR / args.write_pose / "pose.json").write_text(json.dumps(pose, indent=2) + "\n")
            print(json.dumps(pose, indent=2))
            return 0

        print(json.dumps({
            "templates": {t: load_template(t)["description"] for t in list_templates()},
            "styles": sorted(p.stem for p in STYLES_DIR.glob("*.json")),
        }, indent=2))
        return 0
    if args.cmd == "generate":
        from .generate import generate_character

        if not args.comfy:
            parser.error("generate needs --comfy HOST:PORT (or PUPPET_STUDIO_COMFY)")
        if args.from_record:
            from .generate import regenerate_from_record

            record = regenerate_from_record(args.char_dir, args.comfy)
            print(json.dumps({"candidates": record["candidates"], "weapon": record.get("weapon", {}).get("candidates")}, indent=2))
            return 0
        from .generate import FROM_STRENGTH, chosen_seed, next_seeds

        record_path = args.char_dir / "generation.json"
        record = json.loads(record_path.read_text()) if record_path.exists() else {}
        made_from = None
        if args.made_from is not None:
            if not record:
                parser.error(f"--from needs drafts to work from, and {args.char_dir} has no generation.json yet")
            if args.made_from == "chosen":
                made_from = chosen_seed(record)
                if made_from is None:
                    parser.error("--from chosen: no draft is picked on the review page yet (`puppet-studio drafts` shows the rounds)")
            else:
                made_from = int(args.made_from)
            # A round from a draft keeps the record's template, style, subject and colours unless told otherwise.
            args.template = args.template or record.get("template", {}).get("id")
            args.subject = args.subject or record.get("subject")
            style = args.style
            if not style and record.get("style"):
                style = str(args.char_dir / ".style.json")
                Path(style).write_text(json.dumps(record["style"]))
            args.style = style
        elif args.strength is not None:
            parser.error("--strength goes with --from")
        if args.count is not None:
            if args.seeds:
                parser.error("pass --seeds or --count, not both")
            args.seeds = ",".join(str(s) for s in next_seeds(record, args.count))
        missing = [f"--{n}" for n in ("template", "style", "subject", "seeds") if not getattr(args, n)]
        if missing:
            parser.error(f"generate needs {', '.join(missing)} (or --from-record)")

        def pairs(items: list[str]) -> dict[str, str]:
            return dict(item.split("=", 1) for item in items)

        seeds = [int(s) for s in args.seeds.split(",")]
        weapon = None
        if args.weapon_kind:
            weapon = {
                "kind": args.weapon_kind,
                "subject": args.weapon_subject or args.weapon_kind,
                "colours": pairs(args.weapon_colour),
                "seeds": [int(s) for s in args.weapon_seeds.split(",")] if args.weapon_seeds else seeds,
            }
        colours = pairs(args.colour) if args.colour else (record.get("colours") if made_from is not None else {})
        try:
            record = generate_character(
                args.char_dir, args.template, args.style, args.subject, seeds, args.comfy,
                colours=colours, name=args.name, weapon=weapon,
                made_from=made_from, strength=(args.strength if args.strength is not None else FROM_STRENGTH) if made_from is not None else None,
                note=args.note, preview=not args.no_preview,
            )
        finally:
            (args.char_dir / ".style.json").unlink(missing_ok=True)
        from .generate import drafts_summary

        summary = drafts_summary(args.char_dir)
        print(json.dumps({"round": summary["rounds"][-1], "weapon": record.get("weapon", {}).get("candidates")}, indent=2))
        return 0
    if args.cmd == "drafts":
        from .generate import drafts_summary, preview_drafts

        if args.preview:
            summary = drafts_summary(args.char_dir)
            missing = [d["seed"] for r in summary["rounds"] for d in r["drafts"] if d["image"] and not d["preview"]]
            if missing:
                preview_drafts(args.char_dir, missing)
        print(json.dumps(drafts_summary(args.char_dir), indent=2))
        return 0
    if args.cmd == "rebuild":
        from .generate import rebuild_character

        rep = rebuild_character(args.char_dir)
        print(json.dumps(rep, indent=2))
        return 0 if rep["status"] != "error" else 1
    if args.cmd == "pick":
        from .generate import pick_character, score_candidates

        if args.score:
            print(json.dumps(score_candidates(args.char_dir, args.weapon_seed), indent=2))
            return 0
        if args.seed is None:
            from .generate import chosen_seed

            args.seed = chosen_seed(json.loads((args.char_dir / "generation.json").read_text()))
            if args.seed is None:
                parser.error("pick needs --seed, a draft picked on the review page (`puppet-studio serve`), or --score to rank the drafts")
        pivots = {}
        for item in args.pivot:
            joint, xy = item.split("=", 1)
            pivots[joint] = [float(v) for v in xy.split(",")]
        rep = pick_character(args.char_dir, args.seed, args.weapon_seed, pivots=pivots or None)
        if args.prune:
            from .generate import prune_candidates

            rep["pruned"] = prune_candidates(args.char_dir)
        print(json.dumps(rep, indent=2))
        return 0 if rep["status"] != "error" else 1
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
    if args.cmd == "seethrough":
        from . import seethrough
        from .pipeline import set_backfill

        if not args.comfy:
            parser.error("seethrough needs --comfy HOST:PORT (or PUPPET_STUDIO_COMFY)")
        record = seethrough.decompose(args.char_dir, args.comfy, seed=args.seed, resolution=args.resolution, steps=args.steps)
        audit = set_backfill(args.char_dir, "seethrough")
        print(json.dumps({"seethrough": {k: record[k] for k in ("seed", "resolution", "steps", "seconds")},
                          "status": audit["status"], "backfill": audit.get("backfill"),
                          "warnings": audit["assertions"]["warnings"]}, indent=2))
        return 0 if audit["status"] != "error" else 1
    if args.cmd == "backfill":
        from .pipeline import set_backfill

        audit = set_backfill(args.char_dir, args.kind)
        print(json.dumps({"status": audit["status"], "backfill": audit.get("backfill"),
                          "warnings": audit["assertions"]["warnings"]}, indent=2))
        return 0 if audit["status"] != "error" else 1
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
    if args.cmd == "wardrobe":
        from . import wardrobe

        try:
            if args.wardrobe_cmd == "new":
                rep = wardrobe.new_wardrobe(args.wardrobe_dir, args.base, args.body)
            elif args.wardrobe_cmd in ("outfit", "head"):
                if not args.comfy:
                    parser.error(f"wardrobe {args.wardrobe_cmd} needs --comfy HOST:PORT (or PUPPET_STUDIO_COMFY)")
                if args.wardrobe_cmd == "outfit":
                    rep = wardrobe.paint_outfit(args.wardrobe_dirs, args.id, args.describe, args.seed, args.comfy)
                else:
                    rep = wardrobe.paint_head(args.wardrobe_dir, args.id, args.describe, args.seed, args.comfy)
            elif args.wardrobe_cmd == "build":
                rep = wardrobe.build_wardrobe(args.wardrobe_dir)
            elif args.wardrobe_cmd == "looks":
                rep = wardrobe.bake_looks(args.wardrobe_dir, missing_only=args.missing)
            else:
                wear = dict(item.split("=", 1) for item in args.wear)
                rep = wardrobe.bake_wardrobe(args.wardrobe_dir, wear, args.animation, scale=args.scale, save_frames=args.frames)
        except (ValueError, RuntimeError) as err:
            print(json.dumps({"status": "error", "error": str(err)}, indent=2))
            return 1
        print(json.dumps(rep, indent=2))
        return 0
    if args.cmd == "serve":
        serve_studio(args.workspace, host=args.host, port=args.port)
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
