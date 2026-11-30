# Segmentation bake-off (2026-11-30)

Which method decides best which painted pixels are arm and which are body? A cut that puts
torso in an arm swings a wedge of torso with it; a cut that leaves arm on the body leaves a
hand or a ghost arm behind. `bakeoff.py` runs each method, makes part labels the same way
for all of them (see its docstring: methods choose only the arm pixels; upper arm vs forearm
and left vs right come from the measured joints, the head from the capsules), builds and
bakes a rig from each, and scores it. `scores.json` holds the final numbers.

**Result: arms cut along See-through's layers, with the joint capsules for any arm part the
layers miss, is the default for characters that backfill from See-through**
(`seethrough.limb_cut`; `backfill: seethrough`). Characters without layers keep the
capsules, so a pick never waits on a GPU.

## Figures and methods

Nine figures: the seven Rusty Tales Wizardry Delve rigs (bone guard, cultist, dread knight,
gargoyle, ghoul, body_m, body_f) and two poselock-trio rigs (goblin_axe, hero_sword;
mage_staff is the same painting as hero_sword and was left out).

| Method | Where | What it gives |
| --- | --- | --- |
| capsules | puppet-studio | nearest bone capsule (the old default) |
| seethrough | See-through layers (GPU lab) | pixels whose frontmost layer belongs to an arm |
| seethrough_fallback | the same | plus each capsule arm part the layers cover under half of |
| sam3 | `sam3.1_multiplex` (GPU lab) | point prompts on each arm's bones, chest and other arm negative |
| lip, deeplab, segformer | Easy-Use `humanSegmentation` (GPU lab) | the parsers' arm and glove classes |

DensePose (`DensePosePreprocessor`) is only on den-m5, whose queue was held by other work
for hours that day; it was not run.

## Scores

| method | ink (1.0 = chance) | arm cover | crack px (frames over rest) | figures with audit warnings |
|---|---|---|---|---|
| capsules | 1.03 | 1.00 | 3105 | 2 |
| seethrough | 1.14 | 0.88 | 1834 | 3 |
| seethrough_fallback | 1.11 | 1.00 | 1977 | 4 |
| sam3 | 1.18 | 0.87 | 3351 | 4 |
| lip | 1.23 | 0.38 | 4445 | 4 |
| deeplab | 1.16 | 0.21 | 3313 | 6 |
| segformer | 1.16 | 0.25 | 4626 | 7 |

- **ink**: the share of the arm/body cut lying on the painting's ink lines over the share
  of all figure pixels that do. Capsules cut straight through cloth (1.03, near chance);
  the learned methods follow the painted outline.
- **arm cover**: method arm pixels over capsule arm pixels. The clothing parsers find bare
  skin and gloves only: armour, robes and monsters' arms stay body (0.0-0.33 on seven of
  nine figures), so they are out. See-through misses the dread knight's near arm (no layer)
  and the cultist's upper arms (inside topwear); the fallback restores them.
- **crack**: gap pixels the figure closes over in the baked combat reel. Noisy: the rags
  between strands count too.
- **audit warnings** were nearly all PS08 contact. Contact measures the arm-to-body border,
  which an accurate cut makes longer (the armhole), while capsules shorten it by giving the
  arm a wedge of torso. It is no fair judge between methods; with See-through backfill the
  body under the limb is painted, so PS08 now skips that (`run_audits(painted_body=...)`).

## Blind reviews

Moving frames (rest, wind-up, attack, recoil) of each figure's rigs, rows shuffled and
unlabelled, were judged by a fresh reviewer each time (fail = visible at sheet scale).

| | capsules | seethrough | sam3 |
| --- | --- | --- | --- |
| Review 1: firsts / fails (of 9) | 7 / 2 | 3 / 6 | 0 / 9 |
| Review 2, after the outline fix: firsts / fails | 3 / 3 | 7 / 2 | 2 / 7 |

Review 1 found dark ghost arms left at rest with SAM3 (every figure) and fragments with
See-through. Cause: both methods' masks stop just inside the arm's ink outline; the ribbon
left as body made the body's backfill bridge the whole arm. `bakeoff.compose` (and
`limb_cut`) now give thin body slivers between an arm and the ground to the arm, for every
method. In review 2 See-through's two fails were the coverage gaps above (a hand left
behind its sword, the cultist's sleeves); the fallback fixes both (checked by eye, not
re-reviewed). SAM3's remaining fails are hands and fists it leaves out. Capsules' fails are
the straight-edged torso wedges.

## Running it

```sh
python3 bakeoff.py masks  --host 192.168.1.20:8188 --out OUT CHAR_DIR...
python3 bakeoff.py layers --host 192.168.1.20:8188 --out OUT CHAR_DIR...
python3 bakeoff.py score  --out OUT CHAR_DIR...
```

`score` needs scipy (the studio itself doesn't); it writes `OUT/scores.json`, label
overlays and a rig per figure and method under `OUT/<figure>/rigs/`.
