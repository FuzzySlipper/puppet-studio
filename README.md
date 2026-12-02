# Puppet Studio

**Puppet Studio** is a standalone 2D/2.5D character rigging, auditing, baking, and **Human ("Monkey") + Agent hybrid review studio** built on a fork of **Catchlight** (`hyperlogue/catchlight`) with declarative compiler, assertion gate, geometry audit, and sprite-sheet baking workflows adapted from **`rig-c`** (`rig-c/core`).

It supports **both runtime `.clm` puppets** (for large, high-resolution, dynamic characters with `MeshGroup`, `Weld`, `Spine`, and `Addon` swaps) **and native transparent GPU sprite-sheet baking** (`sheet.png` + TexturePacker `sheet.json` + world `(0,0)` `anchor` + 2 px clamped-edge gutter extrusion for crisp small/pixelated overhead CRPG characters).

---

## Architecture & Provenance

Dual-licensed under **MIT OR Apache-2.0** (see `LICENSE-MIT`, `LICENSE-APACHE`, and `NOTICE.md`).

1. **Rust Engine Core (`crates/puppet-studio-cli` → `puppet-studio-core`)**
   - **`compile`**: Single-shot declarative `puppet-spec/1` JSON → `.clm` compiler (with embedded `catchlight.animations` clips) gated by structural assertions (`PS01_MODEL_VALID`, `PS02_MESH_UVS_UNIT`, `PS03_NO_NAN_ON_STEP`, `PS04_ZERO_TRIANGLE_FOLDS`, `PS05_VIEWPORT_BOUNDS`, `PS06_DETERMINISTIC_EMIT`).
   - **Rig audits** (`studio/puppet_studio/audits.py`, run on every build and `audit`): the failures that show when a puppet moves, each warning naming its fix, with `build/audit/sheet.png` marking them beside baked frames. `PS07_GRIP_UNMEASURED` (weapon pivot at a guess; run `measure`), `PS08_LIMB_CONTACT` (a limb lying along the body hides unpainted body: tear risk, covered only by backfill's smear), `PS09_LIMB_BLEED` (limb pixels far from their bone, such as a wing or sleeve, swing with it), `PS10_GRIP` (pivot off the painted fist, or weapon hollow at `grip_x`/`grip_y`), `PS11_JOINT_UNMEASURED` (RTMW unsure of a structural joint; fix with `pivot_overrides` then `measure`).
   - **`bake`**: Native transparent RGBA8 GPU clip baker via `catchlight-wgpu` → shelf-packed `sheet.png`, TexturePacker JSON-Hash `sheet.json` with world `(0,0)` `anchor`, 2 px clamped-edge extrusion, `sheet-manifest.json`, triangle-fold audit, and viewport-clip warnings.
   - **`inspect`**: Static `<0.3s` headless diagnostic PNG rendering mesh wireframes, parent→child bone links, joint pivots, and world `(0,0)` crosshair.
   - **`render-frame`**: Instant single-frame transparent RGBA8 GPU renderer.
   - **`catchlight-editor-server` patch**: Allows iframe `frame-ancestors` when extra `allowed_origins` are explicitly configured.

2. **Studio Orchestration & Hybrid Review UI (`studio/` + `bin/puppet-studio`)**
   - **Pose-locked label-map segmentation** (`source.png` + `pose.json` → border chroma-key → editable `part_labels.png` + joint-underfilled `parts/`).
   - **Orphan pixel-island detector & auto-healer** (catches disconnected segmentation slivers like knuckles accidentally assigned to `body_legs`).
   - **Backfill and underlays**: each part gets smeared colour wherever another part hides it at rest (behind a part, in a `<part>__under` underlay node), so moving a limb shows plausible colour instead of a hole while the rest pose stays exactly as painted. `seethrough <char> --comfy HOST` fills covered pixels from See-through's whole-part layers instead, cuts the arms along the layers' outlines (experiments/segmentation-bakeoff/), and builds body clothing a cut put in an arm (a tabard edge) as body (kept in `<char>/seethrough/`; `backfill <char> smear|seethrough` switches).
   - **Skeleton-guided orbits, per-part view banks, 2.5D optical-flow warping & Bone-Local VDTM (`orbit`)**: renders a native analytic 3D capsule guide (`orbit guide`, zero Blender, compact fists/open hands, controllable studio lighting), runs a 73-frame style-preserving H3 REF2VA orbit (`orbit run`, `--guide-from` for shared-guide modular wardrobes, or `orbit wardrobe`), segments a 24-angle 3D-depth-aware part bank (`orbit bank`), computes dense 5°-step bidirectional optical flow & fold-free `6×6` deformable warp grids (`orbit interp`), compiles one runtime Catchlight `.clm` with live dynamic `ZOrder`, 8 unmirrored facings, modular `--outfit`/`--head` swaps, 3D `--weapon`, and retargeted glTF/GLB `--mocap` clips (`orbit build`, or `orbit build --interp` for 2.5D optical-flow `Deform` mesh warping & alpha-compensated cross-fade with ~half the VRAM), bakes offline sprite sheets (`orbit bake [--interp]`), or generates a fast ~20–35 s 4-view `Hunyuan3D-2mv` voxel-remeshed proxy (`orbit vdtm-proxy`), exports a compact portable binary `.rvdtm` runtime asset (`orbit vdtm-export`, <5 MB VRAM, served by the zero-unsafe `crates/rvdtm` WGSL/wgpu GPU renderer with real hardware Z-buffer, live clip cross-fading, arbitrary facing/pitch, and modular head/outfit/weapon swaps), and bakes seamless 14-bone Dual-Quaternion-skinned Bone-Local VDTM sprite sheets on CPU or GPU (`orbit vdtm-bake [--gpu]`, with rigid head/horn isolation, independent planted ankles, modular swaps, hunched combat mocap, and arbitrary `--pitch` re-angling without Gaussian splat baking).
   - **High-Leverage Monkey+Agent Web UI (`puppet-studio serve <workspace>`)** — embeddable in iframes (e.g. Rusty Tales Workbench in `rusty-goldbox`):
     - **Triage Wall**: Side-by-side looping animations at selectable target in-game scale (`144px` / `224px` / `360px`) with live audit pills.
       Wardrobes get one card each, with outfit and head pickers over the previews `wardrobe looks` bakes. The stage background is pickable (a loud colour for a moment shows stray or missing pixels; `B` flips back), and the inspector zooms with the wheel (middle-drag pans).
     - **Drafts**: each round of an agent's drafts, the painting beside a rough rig of it moving, with its audit. A person marks drafts good/maybe/bad (hover, `1`/`2`/`3`), leaves notes on drafts and rounds (saved as they type), and picks one (`P`) or closes the round without a pick; they're saved in the character's `generation.json`, `drafts <char>` reads them back, and `generate --from chosen` paints the next round over the pick. Drafts stay in the character folder; only a built pick is exported. Open it at `#drafts`.
     - **Part-Mask Brush (Direct Fix)**: Swipe over misplaced pixels directly on `part_labels.png` (with dashed orphan-island highlights) → rebuilds `.clm` + animation in seconds, zero prose roundtrip.
     - **Pivot & Grip Nudge (Direct Fix)**: Drag joint pins or tweak weapon grip offset/rotation/z-order directly into `character.json` → immediate rebuild.
     - **Spatial Flag-for-Agent Pins**: Scrub to any bad frame, drag a bounding box around the problem pixels, pick a tag (`re-segment`, `grip-offset`, `seam-gap`, `inpaint-underfill`, `motion-arc`, `regen-art`), and save structured `review-flags.json` + auto-cropped zoomed PNG evidence for any harness agent.

---

## Quick Start

```bash
# 1. Build the Rust core binary (uses rust-toolchain.toml -> 1.99.0)
cargo build --release -p puppet-studio-cli

# 2. Once per machine: the pinned CPU venv `measure` runs RTMW whole-body in
./bin/puppet-studio setup-measure

# 3. Generate rounds of drafts from a template (needs a ComfyUI host); a person picks one on the
#    review page (serve > Drafts), each round starts from the last pick, and the final pick is
#    built into a measured, audited rig. Each draft is rigged roughly and animated for review.
./bin/puppet-studio templates                         # templates/<id>/ and styles/
./bin/puppet-studio generate my-workspace/ghoul --template humanoid-armsclear --style retro-dark-fantasy \
    --subject "a gaunt grey ghoul in rags" --colour torso=#4a4a40 --count 4 --note "first look" \
    --weapon-kind sword --weapon-subject "a chipped iron sword" --comfy HOST:PORT
./bin/puppet-studio serve my-workspace                # http://127.0.0.1:8975/#drafts: mark, note, pick
./bin/puppet-studio drafts my-workspace/ghoul         # the verdicts as JSON
./bin/puppet-studio generate my-workspace/ghoul --from chosen --strength 0.5 --count 4 \
    --note "hood up, per the note" --comfy HOST:PORT  # the next round, over the pick
./bin/puppet-studio pick my-workspace/ghoul --weapon-seed 1 --prune  # build the pick
./bin/puppet-studio pick my-workspace/ghoul --score --weapon-seed 1  # or rank drafts by the rig audits
#    If an audit says RTMW was unsure of a joint (PS11), check the sheet and record the joint:
./bin/puppet-studio pick my-workspace/ghoul --seed 2 --weapon-seed 1 --pivot r_shoulder=316,469

# 4. Or initialize, build, audit, or bake from your own pose-locked art. --measure replaces the
#    template pose with joints and a weapon grip measured on the painting.
./bin/puppet-studio init my-workspace/hero --source hero.png --pose pose_hero.json --measure
#    Art on a busy background (not a flat colour): cut the figure out with AlphaAnything on a
#    ComfyUI host that has it (den-m5 or the GPU lab). Only its alpha is used, on the painting's own pixels;
#    the generated layer and its settings are kept in cutout/ to compare against.
./bin/puppet-studio init my-workspace/hero --source hero.png --pose pose_hero.json --measure \
  --cutout alphaanything --describe "the knight, his whole body from helmet to boots" --comfy 192.168.1.24:8188
./bin/puppet-studio measure my-workspace/hero        # re-measure an existing rig
./bin/puppet-studio build my-workspace/hero --bake --frames
./bin/puppet-studio heal my-workspace/hero
./bin/puppet-studio bake my-workspace/hero --animation combat_reel --pot

# 5. Launch the Monkey+Agent Triage Wall & Review Studio UI (embeddable)
./bin/puppet-studio serve examples/poselock-trio --port 8975
```

## Templates and styles

Start from [docs/views.md](docs/views.md): which view (camera height, facing, pose) a figure
needs for where it is shown, which template paints it, and plain words for the art terms.

- `templates/<id>/` holds a `template.json` (prompt pose words, mannequin region colours and widths,
  wing or cape `body_zones` that segment to the body, audit overrides, bake viewport) and the
  `pose.json` the mannequin is drawn from, so the painting and the rig's joints agree. Its `facing`
  (right, left or viewer) decides which way the rig moves (a viewer-facing foe looms toward the
  camera) and exports. View templates keep their pose as a 3D `skeleton` seen from the template's
  `view` (yaw, pitch); `pose.json` and the mannequin are its projection (`templates --write-pose ID`),
  and a skeleton's `rest` pose lets a figure be painted with its limbs spread (a sprint) and stand
  in a stance in the rig. A template with `"legs": "parts"` cuts each leg into thigh and shin, which
  the rig turns at hip and knee, keeping the feet planted as the body moves. `lineup-front` faces the viewer (first-person lineups); `battle-side` faces left nearly
  side-on (side-view battles); `tactical-side` is that pose seen from 35° above (tactical grids);
  `walk-overhead` is a turnaround (five facings in one painting) whose pick becomes a rig per facing,
  each walking with one cycle written on the skeleton (overworld and overhead walkers). `humanoid-armsclear` holds both arms clear of the body
  (no unpainted body behind a moving arm, but a rigging pose in game);
  `beast-crouched-winged` raises wings behind the shoulders. `templates/weapons.json` holds weapon
  silhouettes and where the fist closes on each, so a cut-out weapon's `grip_x`/`grip_y` are known.
- `styles/<id>.json` is the look: diffusion model, LoRAs, sampler, denoise and prompt words.
- A coloured grip-marker rod in the fist was tried and dropped (the model paints it as a second
  weapon); grips come from RTMW hand keypoints (`measure`). The Krea 2 OpenPose LoRA is not used:
  it blots images on every host tried.

## Directory Contract (Game-Engine & Harness-Agent Boundary)

Each character folder is self-contained and decoupled from any host game engine:

```text
<character_id>/
├── generation.json            # `generate`/`pick` record: template, style, prompts, seeds, picks, fixes, pruned seeds
├── mannequin.png              # The template mannequin in this character's colours (the img2img start)
├── candidates/                # Generated paintings and weapons (score.json ranks them by the rig audits)
├── source.png                 # Original pose-locked character art (the picked candidate)
├── source_rgba.png            # The figure cut out: border-flood-fill chroma key, or AlphaAnything alpha (cutout/)
├── pose.json                  # Skeleton joints (measured by `measure`) and the weapon grip
├── pose.template.json         # The template pose `measure` started from
├── measurement.json           # RTMW keypoints, per-joint drift from the template, grip
├── part_labels.png            # Editable uint8 pixel-to-part label map
├── character.json             # Declarative archetype, weapon, head override, pivots, z-order, viewport
├── review-flags.json          # Spatial human->agent flags with exact frame/bbox + crop paths
├── flags/flag_XXX.png         # Auto-saved zoomed frame crops for agent handoff
├── audit.json                 # Unified headless audit (assertions, rig checks, orphan islands, folds, viewport clips); byte-stable
├── build/
│   ├── puppet.clm             # Runtime Catchlight model (with embedded animations)
│   ├── puppet.spec.json       # Compiled declarative puppet-spec/1 JSON
│   ├── build-report.json      # Assertion gate verdicts
│   ├── audit/sheet.png        # Rig audit sheet: failing regions marked beside baked frames
│   └── inspect.png            # Static bone/mesh/pivot diagnostic overlay
└── baked/<clip>/
    ├── sheet.png              # Transparent RGBA8 sprite sheet (2px clamped-edge extrusion)
    ├── sheet.json             # TexturePacker JSON-Hash with world (0,0) anchor
    └── sheet-manifest.json    # Full viewport/anchor/folds/outside metadata
```
