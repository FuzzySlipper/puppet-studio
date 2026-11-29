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

1. `bin/puppet-studio templates` lists templates and styles. Pick the template
   by body: `humanoid-armsclear` (standing biped, arms clear of the body),
   `beast-crouched-winged` (crouched, wings behind the shoulders). A new body
   shape is a new template (below), not prompt tweaking.
2. `generate <char-dir> --template T --style S --subject "what it is: body,
   face, clothing" --colour REGION=#RRGGBB ... --seeds a,b,c [--weapon-kind
   sword|greatsword|staff|axe --weapon-subject "..." --weapon-seeds d,e]`.
   The subject says what it is; the template already says the pose and the
   green ground, and closed fists when a weapon is asked for (open hands or
   claws without one). Ask for close-fitting sleeves on robed figures.
   Look at every candidate yourself.
3. `pick <char-dir> --score [--weapon-seed N]` builds and audits every candidate
   in scratch and ranks them (`candidates/score.json`). Prefer the top row unless
   it looks wrong.
4. `pick <char-dir> --seed N [--weapon-seed M] --prune` builds the chosen one:
   weapon cut out with its grip point, joints and fist measured on the painting,
   parts cut, `.clm` compiled, clips baked, audits run.
5. Read `audit.json` and `build/audit/sheet.png` (failing regions marked beside
   baked attack frames). Ship only status `ok`, or a warning written down where
   the character lives with the reason.
6. Show it: post the sheet and an in-game clip to the Workbench feed
   (`send_media`). In Rusty Tales: `tales puppet export-sheet <char-dir> --module
   <module> --defs puppets.json --puppet --height <px> --world-height <cells>`,
   with `--height` and `--world-height` matched to the module's other figures
   (their `tales-export.json`: same frame height; world height in cells for how
   tall the body should stand beside them), then `scripts/playtest-clip.sh`.

## Fix by recorded decision, never by hand-tuning

| Warning | Means | Fix |
| --- | --- | --- |
| PS07_GRIP_UNMEASURED | weapon pivot at a guess | `measure <char-dir>` (own art) or `pick` (generated) |
| PS08_LIMB_CONTACT | limb lies along the body: unpainted body shows when it moves | repick a cleaner candidate, or regenerate (arms-clear template, close sleeves) |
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

## Wardrobes: one rig, swappable outfits and heads (experimental)

`studio/puppet_studio/wardrobe.py` builds one `.clm` from a base body and
outfit/head layers painted over it, switched by `outfit` and `head` params
(`puppet-studio-core bake --set outfit=N --set head=M`). How the layers are
painted and cut, what was measured and what failed: `experiments/wardrobe/README.md`.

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
