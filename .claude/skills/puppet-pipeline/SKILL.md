---
name: puppet-pipeline
description: Make, fix or rebuild a rigged 2D puppet character (a Catchlight .clm with idle/attack/hit clips) from a generated painting with puppet-studio, or a game enemy/NPC that animates as a puppet. Use when asked to create a new character or enemy puppet, regenerate or repick one, fix a weapon that floats beside a hand, limbs that drag cloth or wings, tears when a limb moves, or an audit warning PS07-PS11, and before touching templates/, styles/ or a character's generation.json.
---

# Puppet pipeline

A character goes template -> painting -> measured rig -> audited -> exported.
Every decision lands in files, so the next agent can rebuild or change it
without this conversation. Commands are `bin/puppet-studio <cmd>`; in Rusty
Tales the same steps are `tales puppet <cmd>` (see its `tales schema puppets`).

## Once per machine

- `bin/puppet-studio setup-measure`: the pinned CPU venv for RTMW (pose and hand
  keypoints). `cargo build --release -p puppet-studio-cli` for the core.
- A ComfyUI host for painting: check `art-tools status` (LAN skill `art-tools`)
  and use an idle one; pass `--comfy HOST:PORT` or set `PUPPET_STUDIO_COMFY`.

## Make a character

1. Choose the view first: where will the figure be shown? `docs/views.md` says which
   view each place needs and why, with plain words for the art terms. First-person
   lineup foes (they face the party): `lineup-front`. Side-view battles: `battle-side`;
   tactical grids: `tactical-side` (the same pose seen from above); a figure that walks
   around a map: `walk-overhead` (one painting of five facings; the pick builds a rig per
   facing under `facings/`, each with a `walk` clip; leave weapons off walkers for now). The side templates
   are painted as a sprint, so all four limbs are painted whole and apart, with the legs
   as parts of their own; the rig turns arms and legs into a planted fighting stance
   (judge the rig preview, not the painting's pose). Use `backfill: seethrough` with both (`seethrough <char>` after
   the pick), since their arms sit near the body. `humanoid-armsclear` and
   `beast-crouched-winged` hold the arms out from the body (a rigging pose that reads as
   a mannequin in game); keep them for figures that can't have See-through layers.
   `bin/puppet-studio templates` lists templates and styles. A new body shape or view is
   a new template (below), not prompt tweaking. A template's `facing` (right, left,
   viewer) decides which way the rig moves and exports. View templates keep their pose
   as a 3D skeleton; after changing one, `templates --write-pose <id>`.
2. `generate <char-dir> --template T --style S --subject "what it is: body,
   face, clothing" --colour REGION=#RRGGBB ... --count 6 --note "what this
   round tries" [--weapon-kind sword|greatsword|staff|axe --weapon-subject
   "..." --weapon-seeds d,e]` paints round 1 of drafts (`--seeds a,b,c` names
   them instead; each draft has its own seed). The subject says what it is; the
   template already says the pose and the green ground, and closed fists when
   a weapon is asked for (open hands or claws without one). Ask for
   close-fitting sleeves on robed figures. Each draft is also rigged roughly
   (smear backfill, no GPU) and animated into `candidates/previews/` with its
   audit, so it can be judged moving. Look at every draft yourself.
3. Patch reviews drafts: `serve <workspace>` (in Rusty Tales, the Workbench's
   Puppets tab) > Drafts. He marks drafts good/maybe/bad, notes on a draft and
   on the round ("what should change next"), and picks one, or closes the round
   without a pick (`closed`: none of these; start the next round from the template,
   following his round note). Read it back with
   `drafts <char-dir>` (JSON: rounds, marks, notes, `chosen`). Then paint the
   next round over his pick: `generate <char-dir> --from chosen --strength S
   --count 4 --note "..."`; the record's template, style, subject and colours
   carry over (`--subject` changes what is asked for). Strength is how far a
   round may move from the pick: 0.3 for close variations, 0.5 to change a
   detail (hands, a hood), 0.7 to rethink it. Say in `--note` what you changed
   in answer to his notes; the page shows it above the round. Repeat until he
   is happy. With nobody reviewing, `pick <char-dir> --score` ranks the drafts
   by the rig audits instead (`candidates/score.json`).
4. `pick <char-dir> [--weapon-seed M] --prune` builds Patch's pick (or
   `--seed N`): weapon cut out with its grip point, joints and fist measured on
   the painting, parts cut, `.clm` compiled, clips baked, audits run. Pruning
   deletes the other drafts; every round stays in `generation.json`, and
   `generate --from-record` repaints them all, round by round.
5. Read `audit.json` and `build/audit/sheet.png` (failing regions marked beside
   baked attack frames). Ship only status `ok`, or a warning written down where
   the character lives with the reason.
6. Show it: post the sheet and an in-game clip to the Workbench feed
   (`send_media`). In Rusty Tales: `tales puppet export-sheet <char-dir> --module
   <module> --defs puppets.json --puppet --height <px> --world-height <cells>`,
   with `--height` and `--world-height` matched to the module's other figures
   (their `tales-export.json`: same frame height; world height in cells for how
   tall the body should stand beside them), then `scripts/playtest-clip.sh`.

Art not made from a template (hand-drawn, imported, painted in a scene) starts
with `init <char-dir> --source <png> --pose <pose.json> --measure`. A flat
background colour is keyed off. A busy one needs `--cutout alphaanything
--describe "the whole figure, with what it holds" --comfy HOST:PORT`, on a host
with the AlphaAnything nodes (den-m5 or the GPU lab, `art-tools resources`; wrap it in `art-tools usage run`).
AlphaAnything redraws the figure as RGBA, and only its alpha is used, on the
painting's own pixels. Compare `cutout/alphaanything.png` with
`source_rgba.png`: a redrawn figure that drifted cuts in the wrong place.
`--cutout-model klein` (the default, under a minute) or `qwen` (about 6 min;
a second opinion on a hard figure).

## What hides behind a part

A painting shows nothing of a part where another part covers it. Every build
**backfills** those pixels by smearing the part's own edge colours inward
(`segment.backfill_parts`), drawn only where something hides them at rest, so
the rest pose stays exactly as painted. A part continues a short way past its
cut, across a limb lying over it, and along its own bone. Pixels in front of a
part go in its own texture. Pixels behind it go in an underlay,
`parts/<part>__under.png`: a node on the part's pivot that draws just behind
what covers it, so the far arm swinging away shows torso, not background.
A smeared underlay is kept within 0.3 arm lengths of its part's hinge
(`UNDERLAY_HINGE_REACH`); farther down it only showed as a wedge swung out
past the body's outline.
Smear passes in a quick swing. Where a move reveals a large area for long,
regenerate with the limb clear (PS08), or fill from See-through.

`puppet-studio seethrough <char> --comfy HOST:PORT` splits the painting into
See-through layers (face, topwear, handwear-l/-r, footwear, ...), each painted
whole, including what's covered. It runs on a ComfyUI host that has the nodes:
the GPU lab or a Strix Halo; wrap the call in `art-tools usage run`. The layers
are kept in `<char>/seethrough/`, so builds and `rebuild` need no GPU. The
command then switches the character to `backfill: seethrough` and rebuilds.
Each layer goes to the parts its visible pixels land on (`audit.json`
`backfill.layers` lists which). Assignment goes by position, not by tag, so a
mislabelled layer, such as an armoured leg tagged `handwear`, still lands on
the right part. A part with layers fills exactly what they paint under other
parts, plus a thin smeared seam past its cut: real shoulders, not wedges. A
part with no layer keeps the smear (`backfill.smeared` names them; a robe's
sleeves often come back inside `topwear`). The arms are also cut along the
layers instead of the joint capsules' straight lines (`seethrough.limb_cut`; an
arm part the layers mostly miss keeps the capsules' cut), and `part_labels.png`
is re-cut when the backfill changes; the segmentation bake-off in
`experiments/segmentation-bakeoff/` chose this. The layers also give the body
its clothing back: a tabard edge or shirt that the joint cut put in an arm
(frontmost layer the body's alone, covering under half of the limb, lying
within 0.4 arm lengths of the body's own pixels of it) is built as body, so
it no longer swings with the arm. A sleeve's fringe that hangs on out along
the arm stays with it. `audit.json` `backfill.body_garments` lists what moved;
PS08 skips a limb over body the layers paint. `puppet-studio backfill
<char> smear` switches back. The choice is kept in `generation.json` fixes.
Layers made from another `source.png` are refused, so run `seethrough` again
after a new pick.

## Fix by recorded decision, never by hand-tuning

| Warning | Means | Fix |
| --- | --- | --- |
| PS07_GRIP_UNMEASURED | weapon pivot at a guess | `measure <char-dir>` (own art) or `pick` (generated) |
| PS08_LIMB_CONTACT | limb lies along the body: the body behind it was never painted, and only backfill's smear shows when it moves | repick a cleaner candidate, or regenerate (arms-clear template, close sleeves) |
| PS09_LIMB_BLEED | limb pixels far from the bone (wing, cape, sleeve) swing with it | template `body_zones` for that body shape; or brush them to body_legs in `serve` |
| PS10_GRIP | pivot off the painted fist, or the weapon is hollow at its grip | re-measure; check the weapon kind's grip in templates/weapons.json |
| PS11_JOINT_UNMEASURED | RTMW unsure (score < 3) of a structural joint | look at the sheet, then `pick ... --pivot JOINT=X,Y` (recorded in generation.json fixes) |

Do not edit `pose.json`, `rest_rot` or grip numbers by hand: `measure` and
`pick` overwrite them, and the next rebuild loses your edit. Put a judgement in
`--pivot` (generation.json `fixes`) or in the template.

## Rebuild and regenerate

- `rebuild <char-dir>` rebuilds from generation.json alone (picked seeds,
  fixes): byte-identical `.clm`. `tales puppet rebuild <folder>` also
  re-exports with the settings `tales-export.json` recorded.
- `generate <char-dir> --from-record --comfy HOST:PORT` repaints every recorded
  seed with the recorded template, style, subject and colours.

## Wardrobes: one rig, swappable outfits and heads

A wardrobe dresses one picked base body (plain clothes, bare-handed) in
outfit and head layers on its own rig, switched by `outfit` and `head` params:

```bash
bin/puppet-studio wardrobe new W_M --base BODY_M --body man          # and W_F over BODY_F, --body woman
bin/puppet-studio wardrobe outfit W_M W_F --id plate --describe "..." --comfy HOST:PORT   # one side-by-side edit: one design on both
bin/puppet-studio wardrobe head W_M --id braided --describe "..." --comfy HOST:PORT
bin/puppet-studio wardrobe build W_M                                  # cut layers, compile build/wardrobe.clm (no GPU)
bin/puppet-studio wardrobe bake W_M --animation idle --wear outfit=plate --wear head=braided --frames
bin/puppet-studio wardrobe looks W_M --missing                       # Triage Wall previews: baked/looks/<outfit>/<head>/
```

The Triage Wall shows a wardrobe one look at a time from those previews (`build` clears
them, since they show the old rig). Look at each outfit and head there, against a loud
background too: seams between layer parts show as lines of it.

`outfit` and `head` paint with Qwen-Image-2.1 through asset-pipeline's
`tools/texture-edit/qwen_edit.py` (`ASSET_PIPELINE`, default a sibling
checkout); each also paints a skin matte the layer cutter uses. Look at every
dressed painting before building: a drifted body means a new `--seed`. Bodies
of different builds have different joints, so each body type gets its own
wardrobe; pieces don't cross between them. How this was found, what failed and
what was measured: `experiments/wardrobe/README.md`.

## Change the pipeline itself

- A template is `templates/<id>/template.json` + `pose.json`: prompt pose words,
  mannequin region colours and widths, `body_zones` for wings or capes, `audit`
  overrides (e.g. `bleed_reach` for bulky beasts), bake viewport. The mannequin
  is drawn from the pose, so they cannot disagree. Prove a new template by
  generating three seeds and scoring them.
- A style is `styles/<id>.json`: models, LoRAs, sampler, denoise, prompt words.
- Audit thresholds live in `studio/puppet_studio/audits.py` with their
  calibration; change them only with a rig that shows the need.
- Dead ends already measured: the Krea 2 OpenPose ControlNet LoRA blots images
  on every LAN host (asset-pipeline #10030); a coloured grip-marker rod gets
  painted as a second weapon; per-frame silhouette comparison cannot tell tears
  from enclosed background.
