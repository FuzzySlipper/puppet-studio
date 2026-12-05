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
    p_gen.add_argument("--over-mannequin", action="store_true", help="Paint the drafts over the character's own 3D mannequin (orbit/guide/mannequin.json) seen from the front, so pose and hands match the guide the orbit will use. Template, style, subject and colours default to the record's")
    p_gen.add_argument("--denoise", type=float, default=None, help="How strongly this round repaints what it is painted over (the style's value when omitted); lower holds the mannequin's pose and hands more firmly")
    p_gen.add_argument("--pick-source", type=int, default=None, metavar="SEED", help="Make this draft the source painting (copies it to source.png and records picked_seed); for a character whose painting feeds the orbit. No GPU needed")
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

    p_orbit = sub.add_parser("orbit", help="3D-skeleton-guided H3 orbit -> 8 unmirrored facings & per-part view banks (see `orbit -h`)")
    osub = p_orbit.add_subparsers(dest="orbit_cmd", required=True)
    o_guide = osub.add_parser("guide", help="Render native 3D capsule orbit guide (shaded + depth MP4, cameras.json; no Blender)")
    o_guide.add_argument("--rig", default=None, choices=("humanoid", "winged_biped", "quadruped"), help="Rig to guide for. quadruped and winged_biped draw their own mannequin when no --template is given; humanoid uses --template")
    o_guide.add_argument("char_dir", type=Path)
    o_guide.add_argument("--template", default=None, help="Template id with a 3D skeleton (defaults to character/generation record)")
    o_guide.add_argument("--source", type=Path, default=None, help="Front painting PNG (defaults to source.png or picked draft)")
    o_guide.add_argument("--back", type=Path, default=None, help="Optional back painting PNG")
    o_guide.add_argument("--subject", default=None, help="Subject description for the default orbit prompt")
    o_guide.add_argument("--pitch", type=float, default=None, help="Camera elevation in degrees (default 25 overhead; 14 dialogue/portrait; 35 tactical; 0 eye-level)")
    o_guide.add_argument("--preset", choices=["overhead", "dialogue", "tactical", "eye"], default=None, help="Named pitch preset (overhead=25, dialogue=14, tactical=35, eye=0); overridden by --pitch")
    o_guide.add_argument("--path", choices=["level", "rise2"], default="level")
    o_guide.add_argument("--lighting", choices=["even", "top-soft", "keyfill", "flat"], default="even")
    o_guide.add_argument("--hands", choices=["fists", "open"], default=None)
    o_guide.add_argument("--spread", type=float, default=0.0, help="Optional outward arm spread in degrees for extra hip clearance")
    o_guide.add_argument("--size", type=int, default=1088)
    o_guide.add_argument("--frames", type=int, default=73)
    o_guide.add_argument("--prompt", default=None, help="Explicit H3 orbit prompt text")

    o_run = osub.add_parser("run", help="Run H3 REF2VA orbit on ComfyUI from `<char>/orbit/guide/` (or `--guide-from`)")
    o_run.add_argument("char_dir", type=Path)
    o_run.add_argument("--comfy", default=os.environ.get("PUPPET_STUDIO_COMFY"), help="ComfyUI host:port with H3 REF2VA nodes")
    o_run.add_argument("--guide-from", type=Path, default=None, help="Reuse another character's exact orbit/guide/ (for shared-guide wardrobes)")
    o_run.add_argument("--source", type=Path, default=None, help="Front reference painting PNG")
    o_run.add_argument("--back", type=Path, default=None, help="Optional back reference painting PNG")
    o_run.add_argument("--prompt", default=None)
    o_run.add_argument("--seed", type=int, default=610113050)
    o_run.add_argument("--steps", type=int, default=4)
    o_run.add_argument("--depth-strength", type=float, default=0.5)
    o_run.add_argument("--lora", default="minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16.safetensors")
    o_run.add_argument("--clip", default=None)

    o_bank = osub.add_parser("bank", help="Cut orbit frames into a 24-angle 3D-depth-aware per-part view bank (no GPU)")
    o_bank.add_argument("char_dir", type=Path)
    o_bank.add_argument("--guide-from", type=Path, default=None, help="Explicit guide folder if frames were generated from a shared guide")
    o_bank.add_argument("--step", type=int, default=3, help="Frame sampling stride (3 -> 24 angles every 15 deg)")
    o_bank.add_argument("--no-tabard", action="store_true", help="Do not reserve center cloth between legs on torso")

    o_build = osub.add_parser("build", help="Compile ONE runtime 24-angle Catchlight .clm (build/orbit.clm) with dynamic ZOrder, facings, outfits, weapon & mocaps")
    o_build.add_argument("char_dir", type=Path)
    o_build.add_argument("--clips", default=None, help="Comma-separated built-in clips (default: idle,walk,attack,recoil,turn360)")
    o_build.add_argument("--outfit", action="append", default=[], help="Modular shared-guide outfit bank as NAME=DIR (repeatable)")
    o_build.add_argument("--head", action="append", default=[], help="Modular shared-guide head bank as NAME=DIR (repeatable)")
    o_build.add_argument("--weapon", type=Path, default=None, help="Standalone weapon PNG compiled with dynamic 3D ZOrder (toggled by `weapon` param)")
    o_build.add_argument("--weapon-hand", choices=["l", "r"], default="l", help="Hand holding weapon for built-in clips (default: l)")
    o_build.add_argument("--mocap", action="append", default=[], help="Retargeted GLB/glTF mocap clip as NAME=PATH[:CLIP[:l|r]] (repeatable)")
    o_build.add_argument("--tex-size", type=int, default=384, help="Downscaled full-canvas texture size for compact VRAM (default: 384)")
    o_build.add_argument("--interp", action="store_true", help="Build 2.5D optical-flow view-interpolated Catchlight .clm (Deform + cross-fade, compact 12-kf rings)")
    o_build.add_argument("--turn-frames", type=int, default=None, help="Optional frame count override for the turn360 clip (e.g. 72 for smooth 5-deg slow turns)")

    o_bake = osub.add_parser("bake", help="Bake 3D-skeleton view-bank clip (dynamic 3D Z + modular outfits/heads/weapons/mocaps) to sprite sheet")
    o_bake.add_argument("char_dir", type=Path)
    o_bake.add_argument("--clip", default="walk", help="Built-in clip (walk, idle, attack, recoil, turn360) or output clip name with --mocap")
    o_bake.add_argument("--facing", default="all8", help="all8, or one of s, sw, w, nw, n, ne, e, se")
    o_bake.add_argument("--height", type=int, default=160, help="Target frame height in pixels")
    o_bake.add_argument("--frames", type=int, default=None)
    o_bake.add_argument("--fps", type=int, default=None)
    o_bake.add_argument("--outfit-bank", type=Path, default=None, help="Override body/limb parts from a shared-guide outfit orbit bank")
    o_bake.add_argument("--outfit-parts", default=None, help="Comma-separated parts to take from --outfit-bank")
    o_bake.add_argument("--head-bank", type=Path, default=None, help="Override head from a shared-guide head orbit bank")
    o_bake.add_argument("--weapon", type=Path, default=None, help="Standalone weapon PNG attached in 3D")
    o_bake.add_argument("--weapon-hand", choices=["l", "r"], default="l", help="Hand holding weapon (default: l)")
    o_bake.add_argument("--mocap", type=Path, default=None, help="Humanoid glTF/GLB mocap file to retarget onto the 3D skeleton")
    o_bake.add_argument("--mocap-clip", default=None, help="Animation clip name inside --mocap (defaults to first animation)")
    o_bake.add_argument("--interp", action="store_true", help="Use 2.5D optical-flow mesh warping & cross-fade (`orbit/interp/warp_bank.json`) instead of discrete angle swaps")
    o_bake.add_argument("--out-dir", type=Path, default=None)
    o_bake.add_argument("--preview-mp4", type=Path, default=None)

    o_int = osub.add_parser("interp", help="Compute 5-deg H3 orbit optical flow & fold-free 2.5D part warp grids (`orbit/interp/warp_bank.json`)")
    o_int.add_argument("char_dir", type=Path)
    o_int.add_argument("--step", type=int, default=6, help="Keyframe stride in orbit frames (6 -> 12 keyframes every 30 deg; 9 -> 8 keyframes every 45 deg)")
    o_int.add_argument("--grid", type=int, default=6, help="Deformable grid resolution per part (default: 6 -> 6x6 mesh, 50 tris)")
    o_int.add_argument("--flow-res", type=int, default=256, help="Optical-flow working resolution (default: 256)")

    o_ward = osub.add_parser("wardrobe", help="Run a wardrobe outfit or head through the base character's shared orbit guide and build its bank")
    o_ward.add_argument("wardrobe_dir", type=Path)
    o_ward.add_argument("--kind", choices=["outfit", "head"], required=True)
    o_ward.add_argument("--id", required=True)
    o_ward.add_argument("--comfy", default=os.environ.get("PUPPET_STUDIO_COMFY"))
    o_ward.add_argument("--seed", type=int, default=610113060)
    o_ward.add_argument("--steps", type=int, default=4)
    o_ward.add_argument("--depth-strength", type=float, default=0.5)
    o_ward.add_argument("--skip-run", action="store_true", help="Only rebuild the bank from already-generated orbit frames")

    o_ref = osub.add_parser("reference", help="Paint reference drafts of a creature over its rig mannequin, or pick one as source.png (rigs with no 2D puppet stage)")
    o_ref.add_argument("char_dir", type=Path)
    o_ref.add_argument("--rig", default="quadruped", choices=("quadruped",))
    o_ref.add_argument("--subject", default=None, help="What the creature is: body, head, coat, markings")
    o_ref.add_argument("--style", default="retro-dark-fantasy")
    o_ref.add_argument("--seeds", default="2001,2002,2003", help="Comma-separated seeds, one draft each")
    o_ref.add_argument("--pick", type=int, default=None, help="Make this draft's seed the character's source.png instead of painting")
    o_ref.add_argument("--comfy", default=os.environ.get("PUPPET_STUDIO_COMFY"), help="ComfyUI host:port")
    o_rig = osub.add_parser("vdtm-rig", help="Change the rig an existing VDTM proxy is skinned with (no GPU)")
    o_rig.add_argument("char_dir", type=Path)
    o_rig.add_argument("--rig", required=True, choices=("humanoid", "winged_biped", "quadruped"))
    o_vp = osub.add_parser("vdtm-proxy", help="Generate a VDTM proxy mesh: either controlled --parametric (zero-Blender Three.js + multi-view slider fit) or 4-view Hunyuan3D-2mv")
    o_vp.add_argument("char_dir", type=Path)
    o_vp.add_argument("--parametric", action="store_true", help="Build a controlled parametric humanoid proxy (zero Blender, zero GPU, exact part tags & hand-editable sliders)")
    o_vp.add_argument("--backend", default=None, choices=("builtin", "rusty-human"), help="With --parametric: generator backend ('builtin' Node/Three.js loft or 'rusty-human' MPFB2 studio; auto-selects 'rusty-human' when orbit/rusty_human.json is enabled)")
    o_vp.add_argument("--preset", default=None, help="With --backend rusty-human: preset id (defaults to orbit/rusty_human.json or mpfb-wayfarer)")
    o_vp.add_argument("--pose", default=None, help="With --backend rusty-human: named studio pose (defaults to orbit/rusty_human.json or portrait)")
    o_vp.add_argument("--quality", default=None, choices=("low", "medium"), help="With --backend rusty-human: mesh density LOD ('low' or 'medium'; defaults to orbit/rusty_human.json or medium)")
    o_vp.add_argument("--surface", default=None, choices=("styled", "blockout", "mannequin", "stick"), help="With --backend rusty-human: surface mode (defaults to orbit/rusty_human.json proxy_surface or styled)")
    o_vp.add_argument("--no-solidify", action="store_true", help="With --backend rusty-human: disable -1.5mm inner walls on DoubleSide garments/hair")
    o_vp.add_argument("--fit-source", action="store_true", help="With --backend rusty-human: auto-fit body proportions, boot cuffs, fullness, and arm/elbow stance directly to source.png before building")
    o_vp.add_argument("--no-fit", action="store_true", help="With --parametric: skip silhouette slider optimization and build directly from defaults / --params / --set")
    o_vp.add_argument("--params", type=Path, default=None, help="With --parametric: load starting slider values from a proxy_params.json file")
    o_vp.add_argument("--set", dest="set_sliders", action="append", default=None, metavar="KEY=VAL", help="With --parametric: override slider(s) explicitly (repeatable, e.g. --set pauldron_bulk=0.04 --set chest_width=0.02)")
    o_vp.add_argument("--subdiv", type=int, default=1, help="With --parametric: Catmull-Clark subdivision levels (default: 1)")
    o_vp.add_argument("--rig", default=None, choices=("humanoid", "winged_biped", "quadruped"), help="Rig to skin this proxy with (kept from the last proxy when omitted; defaults to the orbit guide's)")
    o_vp.add_argument("--comfy", default=os.environ.get("PUPPET_STUDIO_COMFY"), help="ComfyUI host:port with Hunyuan3D-2mv nodes")
    o_vp.add_argument("--seed", type=int, default=42)
    o_vp.add_argument("--steps", type=int, default=20)
    o_vp.add_argument("--resolution", type=int, default=304)
    o_vp.add_argument("--tris", type=int, default=20000, help="Target triangle count after Blender voxel remesh (0 keeps raw mesh)")
    o_vp.add_argument("--voxel-div", type=float, default=None, help="Voxel remesh divisor h/voxel_div (auto: 320 for relaxed 5-fingered hands, 160 otherwise)")
    o_vp.add_argument("--thicken", type=float, default=1.0, help="Thicken the raw surface by this many voxels before the remesh so thin cloaks and hems are not left full of holes (0 turns it off)")
    o_vp.add_argument("--remesh-only", action="store_true", help="Remesh the kept proxy_raw.glb again with --voxel-div/--thicken/--tris; no GPU or --comfy needed")
    o_vp.add_argument("--refine", action="store_true", help="After the proxy is built, run a second pass: redraw the orbit guide from the proxy's own shape, run the orbit again on it and cut a new bank, so the paintings fit the mesh. The proxy is kept; the first pass is set aside in orbit/pass1/")
    o_vp.add_argument("--refine-only", action="store_true", help="Run that second pass on the proxy that is already there, without building a new one")
    o_vp.add_argument("--refine-seed", type=int, default=None, help="Orbit seed for the second pass (the first pass's seed when omitted)")
    o_vp.add_argument("--restore-first-pass", action="store_true", help="Put back the first pass's bank and alignment that a second pass set aside; no GPU needed")
    o_vp.add_argument("--no-pitch-correct", action="store_true", help="Disable 1/cos(pitch) vertical un-foreshortening on conditioning cutouts")
    o_vp.add_argument("--two-view", action="store_true", help="Use front+back only instead of all 4 cardinal orbit cutouts")

    o_vb = osub.add_parser("vdtm-bake", help="Bake seamless 14-bone DQS Bone-Local VDTM sprite sheets (with optional modular head/outfit swaps)")
    o_vb.add_argument("char_dir", type=Path)
    o_vb.add_argument("--proxy", type=Path, default=None, help="Explicit .glb proxy mesh (defaults to <char>/orbit/vdtm/proxy.glb)")
    o_vb.add_argument("--outfit-dir", type=Path, default=None, help="Swap body/armor from another shared-guide VDTM character folder")
    o_vb.add_argument("--head-dir", type=Path, default=None, help="Swap head/helmet from another shared-guide VDTM character folder")
    o_vb.add_argument("--clip", default="walk", help="Built-in clip (walk, idle, attack, recoil, turn360) or output clip name with --mocap")
    o_vb.add_argument("--facing", default="all8", help="all8, or one of s, sw, w, nw, n, ne, e, se")
    o_vb.add_argument("--height", type=int, default=160, help="Target frame height in pixels")
    o_vb.add_argument("--pitch", type=float, default=None, help="Override camera pitch in degrees (e.g. 35 for tactical overhead; defaults to orbit pitch)")
    o_vb.add_argument("--frames", type=int, default=None)
    o_vb.add_argument("--fps", type=int, default=None)
    o_vb.add_argument("--weapon", type=Path, default=None, help="Standalone weapon PNG composited with exact 3D Z-buffer occlusion")
    o_vb.add_argument("--weapon-hand", choices=["l", "r"], default="l", help="Hand holding weapon (default: l)")
    o_vb.add_argument("--mocap", type=Path, default=None, help="Humanoid glTF/GLB mocap file to retarget onto the 14-bone DQS rig")
    o_vb.add_argument("--mocap-clip", default=None, help="Animation clip name inside --mocap (defaults to first animation)")
    o_vb.add_argument("--rvdtm", type=Path, default=None, help="Bake directly on GPU from an exported `.rvdtm` binary via `puppet-studio-core`")
    o_vb.add_argument("--head-rvdtm", type=Path, default=None, help="Modular head `.rvdtm` swapped on GPU during `--rvdtm` / `--gpu` bake")
    o_vb.add_argument("--gpu", action="store_true", help="Use GPU `puppet-studio-core vdtm-bake` (auto-exporting `<char>/build/vdtm.rvdtm` if missing)")
    o_vb.add_argument("--out-dir", type=Path, default=None)

    o_ve = osub.add_parser("vdtm-export", help="Export a portable compact binary `.rvdtm` runtime asset (<5 MB VRAM) with clips, sockets & modular slices")
    o_ve.add_argument("char_dir", type=Path)
    o_ve.add_argument("--out", type=Path, default=None, help="Output `.rvdtm` path (defaults to `<char>/build/vdtm.rvdtm`)")
    o_ve.add_argument("--proxy", type=Path, default=None, help="Explicit `.glb` proxy mesh")
    o_ve.add_argument("--clips", default="idle,walk,attack,recoil", help="Comma-separated built-in 3D clips to embed")
    o_ve.add_argument("--mocap", action="append", default=[], help="Retargeted GLB/glTF mocap clip as NAME=PATH[:CLIP[:l|r]] (repeatable)")
    o_ve.add_argument("--weapon-hand", choices=["l", "r"], default="l", help="Hand holding weapon socket in built-in clips")
    o_ve.add_argument("--max-tex-dim", type=int, default=256, help="Max tight-cropped view texture dimension (default 256; use 512 for hero close-ups)")
    o_ve.add_argument("--cloth", default=None, help="Optional comma-separated cloth pieces (robe_skirt,cape,tabard,sleeves,long_hair_hood); overrides cloth.json/character.json")
    o_ve.add_argument("--max-vram-mb", type=float, default=None, help="Hard GPU VRAM budget in MB (default 4.65 for <=256px, 18.0 for >256px)")
    o_ve.add_argument("--no-face", action="store_true", help="Do not embed orbit/vdtm/face_atlas.png even if present")

    o_vf = osub.add_parser("vdtm-face", help="Generate (or re-harmonize) a pixel-locked 4x2 straight-on animated face/viseme fusion atlas")
    o_vf.add_argument("char_dir", type=Path)
    o_vf.add_argument("--comfy", default=os.environ.get("PUPPET_STUDIO_COMFY"), help="ComfyUI host:port with Qwen-Image-2.1 + Krea 2 Turbo (or PUPPET_STUDIO_COMFY)")
    o_vf.add_argument("--proxy", type=Path, default=None, help="Explicit `.glb` proxy mesh")
    o_vf.add_argument("--cell-res", type=int, default=128, help="Per-cell face atlas resolution (default 128 -> 512x256, 1:1 texel match with 768px VDTM head)")
    o_vf.add_argument("--detail-match", type=float, default=0.55, help="Brush sharpness & contrast matching to VDTM head (0=crisp portrait, 1=full VDTM softness)")
    o_vf.add_argument("--skin-match", type=float, default=0.80, help="Skin tone RGB matching to VDTM head (0..1)")
    o_vf.add_argument("--feather", type=float, default=14.0, help="Interior face oval feather sigma in 512px units (default 14.0)")
    o_vf.add_argument("--seed", type=int, default=7100, help="Base seed for Qwen-Image-2.1 and Krea 2 style pass")
    o_vf.add_argument("--steps", type=int, default=24, help="Sampling steps for Qwen-Image-2.1")
    o_vf.add_argument("--no-style-pass", action="store_true", help="Skip the Krea 2 gouache + pixel-art harmonization pass and pack raw Qwen cells")
    o_vf.add_argument("--restylize", action="store_true", help="Re-run the Krea 2 pixel/style pass on existing face_cells/ even when --rebuild-atlas is set")
    o_vf.add_argument("--style-denoise", type=float, default=0.20, help="Krea 2 Turbo style/pixel pass img2img denoise (default 0.20)")
    o_vf.add_argument("--style-strength", type=float, default=0.50, help="rusty-dagger-style-v1-krea2 LoRA strength (default 0.50)")
    o_vf.add_argument("--pixel-lora", default="k2-pixel128.safetensors", help="Pixel-art LoRA for the Krea 2 style pass (pass 'none' to disable)")
    o_vf.add_argument("--pixel-strength", type=float, default=0.45, help="Pixel-art LoRA strength (default 0.45)")
    o_vf.add_argument("--rebuild-atlas", action="store_true", help="Re-register & re-harmonize atlas from existing face_cells/ without re-running Qwen")
    o_vf.add_argument("--no-auto-register", action="store_true", help="Keep raw orthographic head bounds instead of NCC eye/mouth registration")

    o_veng = osub.add_parser("vdtm-engine", help="Convert a `.rvdtm` asset into Engine-native live GPU VDTM bundle files (.vdtm descriptor + .vdtm.glb + color/depth atlases)")
    o_veng.add_argument("source", type=Path, help="Path to `.rvdtm` binary or character folder containing `build/vdtm.rvdtm`")
    o_veng.add_argument("--out-dir", type=Path, required=True, help="Output directory for `.vdtm`, `.vdtm.glb`, `_color.png`, and `_depth.png`")
    o_veng.add_argument("--name", default=None, help="Output base asset name (defaults to `.rvdtm` stem or character folder name)")
    o_veng.add_argument("--sharpness", type=float, default=10.0, help="Directional view-selection sharpness exponent (default 10.0)")
    o_veng.add_argument("--wardrobe", action="append", default=[], help="Modular wardrobe mapping as KIND:CHOICE=FILE (e.g. outfit:plate=bone_guard_plate.vdtm)")

    o_vview = osub.add_parser("vdtm-view", help="Launch interactive browser WebGL2 runtime orbit & zoom viewer for `.rvdtm` asset(s)")
    o_vview.add_argument("target", type=Path, help="Path to a `.rvdtm` file, character directory, or workspace containing `.rvdtm` assets")
    o_vview.add_argument("--host", default="127.0.0.1")
    o_vview.add_argument("--port", type=int, default=8976)
    o_vview.add_argument("--no-open", action="store_true", help="Do not launch a local browser automatically")

    p_serve = sub.add_parser("serve", help="Launch the embeddable Monkey+Agent Triage Wall & Studio Web UI")
    p_serve.add_argument("workspace", type=Path, help="Directory containing one or more character folders")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8975)

    from .splat.cli import register_splat_subparser

    register_splat_subparser(sub)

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

        if args.pick_source is not None:
            from .generate import pick_source

            print(json.dumps(pick_source(args.char_dir, args.pick_source), indent=2))
            return 0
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
        if args.over_mannequin:
            if made_from is not None:
                parser.error("--over-mannequin paints over the mannequin; --from paints over a draft. Pass one")
            if not (args.char_dir / "orbit" / "guide" / "mannequin.json").exists():
                parser.error(f"--over-mannequin needs {args.char_dir}/orbit/guide/mannequin.json: run the mannequin stage first")
            # The same character, repainted on its mannequin: keep the record's template, style and subject.
            args.template = args.template or record.get("template", {}).get("id")
            args.subject = args.subject or record.get("subject")
            if not args.style and record.get("style"):
                args.style = str(args.char_dir / ".style.json")
                Path(args.style).write_text(json.dumps(record["style"]))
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
        colours = pairs(args.colour) if args.colour else (record.get("colours") if made_from is not None or args.over_mannequin else {})
        try:
            record = generate_character(
                args.char_dir, args.template, args.style, args.subject, seeds, args.comfy,
                colours=colours, name=args.name, weapon=weapon,
                made_from=made_from, strength=(args.strength if args.strength is not None else FROM_STRENGTH) if made_from is not None else None,
                note=args.note, preview=not args.no_preview and not args.over_mannequin,
                over_mannequin=args.over_mannequin, denoise=args.denoise,
            )
        finally:
            (args.char_dir / ".style.json").unlink(missing_ok=True)
        from .generate import drafts_summary

        summary = drafts_summary(args.char_dir)
        print(json.dumps({"round": summary["rounds"][-1], "weapon": record.get("weapon", {}).get("candidates"),
                          "agreement_with_mannequin": record["rounds"][-1].get("agreement")}, indent=2))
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
    if args.cmd == "orbit":
        from . import orbit, orbit_bake

        try:
            if args.orbit_cmd == "guide":
                preset_pitches = {"overhead": 25.0, "dialogue": 14.0, "tactical": 35.0, "eye": 0.0}
                use_pitch = args.pitch if args.pitch is not None else preset_pitches.get(args.preset or "overhead", 25.0)
                if args.rig in ("quadruped", "winged_biped") and not args.template:
                    from . import orbit_vdtm_rig

                    rep = orbit_vdtm_rig.build_rig_guide(
                        args.char_dir, args.rig, source=args.source, subject=args.subject, pitch_deg=use_pitch,
                        size=args.size, frames=args.frames, lighting=args.lighting, prompt=args.prompt,
                    )
                    print(json.dumps(rep, indent=2))
                    return 0
                rep = orbit.make_guide(
                    args.char_dir,
                    template_id=args.template,
                    front=args.source,
                    back=args.back,
                    subject=args.subject,
                    pitch_deg=use_pitch,
                    path=args.path,
                    lighting=args.lighting,
                    hands=args.hands,
                    size=args.size,
                    frames=args.frames,
                    spread_arms_deg=args.spread,
                    prompt=args.prompt,
                )
            elif args.orbit_cmd == "run":
                if not args.comfy:
                    parser.error("orbit run needs --comfy HOST:PORT (or PUPPET_STUDIO_COMFY)")
                rep = orbit.run_orbit(
                    args.char_dir,
                    args.comfy,
                    guide_from=args.guide_from,
                    front=args.source,
                    back=args.back,
                    prompt_text=args.prompt,
                    seed=args.seed,
                    steps=args.steps,
                    depth_strength=args.depth_strength,
                    lora=args.lora or None,
                    clip_name=args.clip,
                )
            elif args.orbit_cmd == "bank":
                gdir = (args.guide_from / "orbit" / "guide") if (args.guide_from and (args.guide_from / "orbit" / "guide").exists()) else args.guide_from
                own_guide = args.char_dir / "orbit" / "guide" / "cameras.json"
                # Only a guide a rig drew for itself records its rig; those have no 2D puppet parts to cut.
                if gdir is None and own_guide.exists() and json.loads(own_guide.read_text()).get("rig"):
                    from . import orbit_vdtm_rig

                    print(json.dumps(orbit_vdtm_rig.build_cutout_bank(args.char_dir, step=args.step), indent=2))
                    return 0
                rep = orbit.build_bank(
                    args.char_dir,
                    guide_dir=gdir,
                    step=args.step,
                    tabard_between_legs=not args.no_tabard,
                )
            elif args.orbit_cmd == "build":
                def _parse_named_path(items: list[str], flag: str) -> list[tuple[str, Path]]:
                    out_pairs: list[tuple[str, Path]] = []
                    for item in items:
                        if "=" not in item:
                            raise ValueError(f"{flag} expects NAME=PATH, got {item!r}")
                        k, v = item.split("=", 1)
                        out_pairs.append((k.strip(), Path(v.strip())))
                    return out_pairs

                def _parse_mocaps(items: list[str]) -> list[tuple[str, Path, str | None, str | None]]:
                    out_mc: list[tuple[str, Path, str | None, str | None]] = []
                    for item in items:
                        if "=" not in item:
                            raise ValueError(f"--mocap expects NAME=PATH[:CLIP[:l|r]], got {item!r}")
                        name, rest = item.split("=", 1)
                        parts = rest.split(":")
                        mpath = Path(parts[0])
                        mclip = parts[1] if len(parts) > 1 and parts[1] else None
                        mhand = parts[2] if len(parts) > 2 and parts[2] else None
                        out_mc.append((name.strip(), mpath, mclip, mhand))
                    return out_mc

                clips_list = [c.strip() for c in args.clips.split(",") if c.strip()] if args.clips else None
                f_overrides = {"turn360": args.turn_frames} if args.turn_frames else None
                if args.interp:
                    from . import orbit_interp

                    rep = orbit_interp.build_orbit_clm_interp(
                        args.char_dir,
                        clips=clips_list,
                        outfits=_parse_named_path(args.outfit, "--outfit") or None,
                        heads=_parse_named_path(args.head, "--head") or None,
                        weapon_path=args.weapon,
                        weapon_hand=args.weapon_hand,
                        mocaps=_parse_mocaps(args.mocap) or None,
                        tex_size=args.tex_size,
                        frames_overrides=f_overrides,
                    )
                else:
                    rep = orbit.build_orbit_clm(
                        args.char_dir,
                        clips=clips_list,
                        outfits=_parse_named_path(args.outfit, "--outfit") or None,
                        heads=_parse_named_path(args.head, "--head") or None,
                        weapon_path=args.weapon,
                        weapon_hand=args.weapon_hand,
                        mocaps=_parse_mocaps(args.mocap) or None,
                        tex_size=args.tex_size,
                        frames_overrides=f_overrides,
                    )
            elif args.orbit_cmd == "interp":
                from . import orbit_interp

                rep = orbit_interp.build_warp_bank(
                    args.char_dir,
                    keyframe_step=args.step,
                    grid_n=args.grid,
                    flow_res=args.flow_res,
                )
            elif args.orbit_cmd == "bake":
                if args.interp:
                    from . import orbit_interp

                    rep = orbit_interp.bake_interp_sheet(
                        args.char_dir,
                        clip=args.clip,
                        facing=args.facing,
                        height=args.height,
                        frames_count=args.frames,
                        fps=args.fps,
                        weapon_path=args.weapon,
                        weapon_hand=args.weapon_hand,
                        mocap_path=args.mocap,
                        mocap_clip=args.mocap_clip,
                        out_dir=args.out_dir,
                    )
                else:
                    parts_override = tuple(p.strip() for p in args.outfit_parts.split(",") if p.strip()) if args.outfit_parts else orbit_bake.OUTFIT_DEFAULT_PARTS
                    rep = orbit_bake.bake_orbit_sheet(
                        args.char_dir,
                        clip=args.clip,
                        facing=args.facing,
                        height=args.height,
                        frames_count=args.frames,
                        fps=args.fps,
                        outfit_bank=args.outfit_bank,
                        outfit_parts=parts_override,
                        head_bank=args.head_bank,
                        weapon_path=args.weapon,
                        weapon_hand=args.weapon_hand,
                        mocap_path=args.mocap,
                        mocap_clip=args.mocap_clip,
                        out_dir=args.out_dir,
                        preview_mp4=args.preview_mp4,
                    )
            elif args.orbit_cmd == "vdtm-proxy":
                from . import orbit_vdtm

                from . import orbit_vdtm_rig
                from . import parametric_proxy

                if args.restore_first_pass:
                    print(json.dumps(orbit_vdtm_rig.restore_first_pass(args.char_dir), indent=2))
                    return 0
                rh_enabled = parametric_proxy.load_rusty_human_config(args.char_dir) is not None
                use_parametric = bool(args.parametric or (rh_enabled and not args.remesh_only))
                eff_backend = args.backend or ("rusty-human" if rh_enabled else "builtin")
                if not args.comfy and (args.refine or args.refine_only or (not args.remesh_only and not use_parametric)):
                    parser.error("orbit vdtm-proxy needs --comfy HOST:PORT (or PUPPET_STUDIO_COMFY), --parametric, or --remesh-only")
                if args.refine_only:
                    rep = orbit_vdtm_rig.refine_orbit_on_proxy(args.char_dir, args.comfy, seed=args.refine_seed)
                    print(json.dumps(rep, indent=2))
                    return 0

                prev_json = args.char_dir / "orbit" / "vdtm" / "proxy.json"
                keep_rig = args.rig or (json.loads(prev_json.read_text()).get("rig") if prev_json.exists() else None)
                if use_parametric:
                    if eff_backend == "rusty-human":
                        rep = parametric_proxy.generate_rusty_human_proxy(
                            args.char_dir,
                            preset=args.preset,
                            params_path=args.params,
                            set_overrides=args.set_sliders,
                            pose=args.pose,
                            quality=args.quality,
                            surface=args.surface,
                            solidify=not args.no_solidify,
                            fit_source=args.fit_source,
                        )
                    else:
                        rep = parametric_proxy.generate_parametric_proxy(
                            args.char_dir,
                            params_path=args.params,
                            set_overrides=args.set_sliders,
                            fit=not args.no_fit,
                            subdiv=args.subdiv,
                        )
                else:
                    rep = orbit_vdtm.generate_proxy_mesh(
                        args.char_dir,
                        args.comfy,
                        seed=args.seed,
                        steps=args.steps,
                        resolution=args.resolution,
                        target_tris=args.tris,
                        voxel_div=args.voxel_div,
                        thicken=args.thicken,
                        pitch_correct=not args.no_pitch_correct,
                        four_view=not args.two_view,
                        remesh_only=args.remesh_only,
                    )
                if keep_rig:
                    rep["rig"] = orbit_vdtm_rig.set_proxy_rig(args.char_dir, keep_rig)["rig"]
                if args.refine:
                    rep["refine"] = orbit_vdtm_rig.refine_orbit_on_proxy(args.char_dir, args.comfy, seed=args.refine_seed)
            elif args.orbit_cmd == "reference":
                from . import orbit_vdtm_rig

                if args.pick is not None:
                    rep = orbit_vdtm_rig.pick_rig_reference(args.char_dir, args.pick)
                else:
                    if not args.comfy or not args.subject:
                        parser.error("orbit reference needs --subject and --comfy HOST:PORT (or --pick SEED)")
                    rep = orbit_vdtm_rig.paint_rig_reference(
                        args.char_dir, args.rig, args.comfy, subject=args.subject, style=args.style,
                        seeds=tuple(int(x) for x in args.seeds.split(",") if x),
                    )
            elif args.orbit_cmd == "vdtm-rig":
                from . import orbit_vdtm_rig

                rep = orbit_vdtm_rig.set_proxy_rig(args.char_dir, args.rig)
            elif args.orbit_cmd == "vdtm-export":
                from . import orbit_vdtm

                def _parse_vdtm_mocaps(items: list[str]) -> list[tuple[str, Path, str | None, str | None]]:
                    out_mc: list[tuple[str, Path, str | None, str | None]] = []
                    for item in items:
                        if "=" not in item:
                            raise ValueError(f"--mocap expects NAME=PATH[:CLIP[:l|r]], got {item!r}")
                        name, rest = item.split("=", 1)
                        parts = rest.split(":")
                        mpath = Path(parts[0])
                        mclip = parts[1] if len(parts) > 1 and parts[1] else None
                        mhand = parts[2] if len(parts) > 2 and parts[2] else None
                        out_mc.append((name.strip(), mpath, mclip, mhand))
                    return out_mc

                clips_list = [c.strip() for c in args.clips.split(",") if c.strip()]
                vram_budget = args.max_vram_mb if args.max_vram_mb is not None else (4.65 if args.max_tex_dim <= 256 else 18.0)
                rep = orbit_vdtm.export_rvdtm(
                    args.char_dir,
                    out_path=args.out,
                    proxy_glb=args.proxy,
                    clips=clips_list,
                    mocaps=_parse_vdtm_mocaps(args.mocap) or None,
                    weapon_hand=args.weapon_hand,
                    max_tex_dim=args.max_tex_dim,
                    max_vram_mb=vram_budget,
                    include_face=not args.no_face,
                    cloth=args.cloth,
                )
            elif args.orbit_cmd == "vdtm-face":
                from . import orbit_vdtm

                rep = orbit_vdtm.generate_vdtm_face(
                    args.char_dir,
                    comfy_host=args.comfy,
                    proxy_glb=args.proxy,
                    cell_res=args.cell_res,
                    detail_match=args.detail_match,
                    skin_match=args.skin_match,
                    feather_sigma=args.feather,
                    seed=args.seed,
                    steps=args.steps,
                    style_pass=not args.no_style_pass,
                    restylize=args.restylize,
                    style_denoise=args.style_denoise,
                    style_strength=args.style_strength,
                    pixel_lora=None if str(args.pixel_lora).lower() in ("", "none") else args.pixel_lora,
                    pixel_strength=args.pixel_strength,
                    rebuild_atlas=args.rebuild_atlas,
                    auto_register=not args.no_auto_register,
                )
            elif args.orbit_cmd == "vdtm-view":
                from .server import serve_vdtm_viewer

                serve_vdtm_viewer(args.target, host=args.host, port=args.port, open_browser=not args.no_open)
                return 0
            elif args.orbit_cmd == "vdtm-engine":
                from . import orbit_vdtm

                wardrobe_map: dict[str, dict[str, str]] = {}
                for entry in args.wardrobe:
                    if "=" not in entry or ":" not in entry.split("=", 1)[0]:
                        raise ValueError(f"--wardrobe expects KIND:CHOICE=FILE, got {entry!r}")
                    lhs, rhs = entry.split("=", 1)
                    kind, choice = lhs.split(":", 1)
                    wardrobe_map.setdefault(kind.strip(), {})[choice.strip()] = rhs.strip()
                rep = orbit_vdtm.export_rvdtm_engine(
                    args.source,
                    args.out_dir,
                    name=args.name,
                    sharpness=args.sharpness,
                    wardrobe=wardrobe_map or None,
                )
            elif args.orbit_cmd == "vdtm-bake":
                from . import orbit_vdtm

                if args.rvdtm is not None or args.gpu:
                    body_root = args.outfit_dir or args.char_dir
                    rv_path = args.rvdtm or (body_root / "build" / "vdtm.rvdtm")
                    if not rv_path.exists():
                        orbit_vdtm.export_rvdtm(body_root, out_path=rv_path, proxy_glb=args.proxy, weapon_hand=args.weapon_hand)
                    head_rv = args.head_rvdtm
                    if head_rv is None and args.head_dir is not None:
                        head_rv = args.head_dir / "build" / "vdtm.rvdtm"
                        if not head_rv.exists():
                            orbit_vdtm.export_rvdtm(args.head_dir, out_path=head_rv, weapon_hand=args.weapon_hand)
                    elif head_rv is None and args.outfit_dir is not None and args.outfit_dir.resolve() != args.char_dir.resolve():
                        head_rv = args.char_dir / "build" / "vdtm.rvdtm"
                        if not head_rv.exists():
                            orbit_vdtm.export_rvdtm(args.char_dir, out_path=head_rv, weapon_hand=args.weapon_hand)
                    out_dir = args.out_dir or (args.char_dir / "baked" / f"vdtm_{args.clip}_{args.facing}")
                    rep = orbit_vdtm.bake_rvdtm_gpu(
                        rv_path,
                        clip=args.clip,
                        facing=args.facing,
                        out_dir=out_dir,
                        head_rvdtm=head_rv,
                        weapon_path=args.weapon,
                        pitch_deg=args.pitch,
                        height=args.height,
                        frames_count=args.frames,
                        per_facing_root=(args.char_dir / "baked") if args.out_dir is None else None,
                    )
                else:
                    rep = orbit_vdtm.bake_vdtm_sheet(
                        args.char_dir,
                        proxy_glb=args.proxy,
                        outfit_dir=args.outfit_dir,
                        head_dir=args.head_dir,
                        clip=args.clip,
                        facing=args.facing,
                        height=args.height,
                        pitch_deg=args.pitch,
                        frames_count=args.frames,
                        fps=args.fps,
                        weapon_path=args.weapon,
                        weapon_hand=args.weapon_hand,
                        mocap_path=args.mocap,
                        mocap_clip=args.mocap_clip,
                        out_dir=args.out_dir,
                    )
            else:
                rep = orbit.run_wardrobe_orbit(
                    args.wardrobe_dir,
                    kind=args.kind,
                    item_id=args.id,
                    host=args.comfy,
                    seed=args.seed,
                    steps=args.steps,
                    depth_strength=args.depth_strength,
                    skip_run=args.skip_run,
                )
        except (ValueError, RuntimeError, FileNotFoundError) as err:
            print(json.dumps({"status": "error", "error": str(err)}, indent=2))
            return 1
        print(json.dumps(rep, indent=2))
        return 0
    if args.cmd == "serve":
        serve_studio(args.workspace, host=args.host, port=args.port)
        return 0
    if args.cmd == "splat":
        from .splat.cli import dispatch_splat_cmd

        return dispatch_splat_cmd(args)
    return 2


if __name__ == "__main__":
    sys.exit(main())
