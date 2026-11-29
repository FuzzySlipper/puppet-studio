# Wardrobe exploration: modular people from one rig (2026-11-29)

Can a 2D puppet person be split into a body, an outfit and a head that swap
freely, share one rig and one set of clips, and grow into a runtime equipment
swapper? This folder is the experiment: Patch's question, the art, the tools
and the measurements. The style is the Wizardry demo's (Krea 2 Turbo + Retro
Dark Fantasy LoRA for base bodies, Qwen-Image-2.1 edits for everything worn).

## What was built

| Step | How | Files |
| --- | --- | --- |
| Base bodies, male and female | `generate` on `humanoid-armsclear` (same template, so the same joint pegs), 3 seeds each, `pick --score`, picked male 1103 and female 1203; both audit `ok` | `base_m/`, `base_f/` |
| Head masks | `tools/masks.py`: the base's head label, dilated | `base_*/mask_*.png` |
| Outfits (leather, plate, robe) | `tools/outfits.sh`: a Qwen edit of the base painting, head kept by mask, about 9 s each on the 5090 | `outfits/*_m.png`, `*_f_text.png` |
| Outfit layers | `tools/layer.py`: the dressed figure minus its bare skin (a second Qwen edit recolours skin magenta: `skin/`) minus the head | `layers/<outfit>_<body>.png` |
| Cut-aways | `tools/cutaway.py`: base pixels the dressed painting removed (sleeve narrower than the arm, shoe smaller than the foot) | `layers/cut_*.png` |
| Heads (3 per body) | `tools/heads.sh`: a Qwen edit inside the head mask; `tools/head_layer.py` keeps the head plus changed hair touching it | `heads/`, `layers/head_*.png` |
| Wardrobe puppets | `studio/puppet_studio/wardrobe.py` (`build_wardrobe`, `bake_combination`): one `.clm` per body holding the base, every layer and two params, `outfit` and `head` | `wardrobe_m/`, `wardrobe_f/` (`wardrobe.json`) |
| Paired outfits | one Qwen edit over both bases side by side (`pair/`) | `pair/*_pair.png` |
| In-game trial | `rusty-tales-trial.patch`: an asset-sheet `puppet_params` field applied per appearance with the Engine's `SetPuppetParameter`, used on the Wizardry patrol and boss figures (reverted, not committed) | the patch |

The wardrobe is one rig: every layer part sits on the base part's pivot, so
the base's clips (idle, attack, recoil) animate everything. Each layer part's
opacity is bound to its param; a cut-away part is never drawn, masks the base
(Catchlight `DodgeMask`) and is scaled to nothing unless its outfit is worn.
`puppet-studio-core bake --set outfit=2 --set head=1` bakes one combination.

## Results

- **It works end to end.** 4 outfit choices × 4 heads × 2 bodies = 32 looks
  from 2 `.clm` files (3 MB each), all playing the same clips with no new rig
  work. In the Engine (Rusty Tales trial), two figures from the same wardrobe
  file wear different outfits and heads, set per appearance: opacity bindings
  and `DodgeMask` render there as in puppet-studio's baker.
- **Cost per piece is small.** An outfit is one Qwen edit per body plus one
  skin-matte edit (about 20 s on the 5090); a head is one edit (9 s). Painted
  on the base, pieces keep its pose, joints and style: dressed figures cover
  95–96% of the base's bare-arm pixels, so layers sit on the rig's limbs.
- **Cutting a layer needs a semantic matte.** Pixel differencing left holes
  wherever an outfit happened to match the base's colour; a colour rule for
  skin was patchy; asking Qwen for a garment-only picture dropped trousers,
  bracers and most of the plate. Recolouring bare skin magenta was clean on
  all six and is what `layer.py` uses.
- **Paper-doll poke-through is real and fixable.** Where an outfit is slimmer
  than the body the base showed past it (skin along a sleeve, toes past
  shoes). Cut-aways fixed every case seen.
- **Male and female versions of one item.** Three ways compared on the same
  outfits:

  | Way | Same design? | Paint | Base arms covered |
  | --- | --- | --- | --- |
  | Same text on each base | Same kind of garment, different details | Clean | 95–96% |
  | Female base + male outfit as reference image | Close copy | Speckled; a clean-up pass fixes it | 82% (body drifts toward the male physique) |
  | **Both bases side by side in one edit** | **Same design and trim** | Clean | **95–98%** |

  Painting both bodies in one image is the pairing workflow to use: one
  prompt, one design, fitted to each body.
- **Limits seen.** Outfits and heads are per body type; they don't cross from
  male to female (joints differ by up to 50 px). The base's linen shorts show
  under the mail skirt where the outfit was painted with bare thighs (reads as
  an underlayer; a base in darker underclothes would hide it). The flap at a
  raised shoulder is the existing hinge artefact of every puppet (Den stage 4,
  paint behind limbs). These bases have open hands; a base for armed people
  needs fists, which the template already asks for when a weapon is.

## Humble or big?

The evidence says the middle is cheap and solid, and the big version has a
clear path but two unknowns.

- **Proven now: whole outfits + heads per body type, one wardrobe per body.**
  Slots: body type (male/female; more builds are more bases), outfit, head,
  weapon (the existing socket). Each new outfit is about 30 s of GPU per pair
  of bodies. Runtime swapping is one param call per figure.
- **Next ambition: split slots** (torso, legs, feet, hands, helm, cloak). The
  layer cutter can split an outfit by body zones, and draw order per part
  already exists. Untested: whether boots from one outfit and trousers from
  another meet cleanly (overlay order should hide most seams), and cloaks or
  capes that hang behind the body need their own back layer.
- **Scale limit:** one `.clm` holds every piece, so a large catalogue means a
  large file. Catchlight already has addons (`catchlight-cli merge`) to install
  a piece into a base; the Engine's Puppets API only takes a whole `.clm`, so
  composing pieces at runtime would be an Engine request. Not needed below a
  few dozen pieces per body.

## Reproduce

The productised commands are `puppet-studio wardrobe new|outfit|head|build|bake`
(`studio/puppet_studio/wardrobe.py`; first used for Rusty Tales' Wizardry party,
`modules/wizardry-art/source/puppets/adventurer_*`). Their layer cutting is this
experiment's, and rebuilding `wardrobe_m` from these paintings with them gives a
byte-identical `.clm`. This folder keeps the experiment as it ran, with its
scripts and its older `wardrobe.json` shape (layer paths instead of paintings):

```bash
bin/puppet-studio generate experiments/wardrobe/base_m --template humanoid-armsclear --style retro-dark-fantasy --seeds 1101,1102,1103 ...   # see base_m/generation.json
bin/puppet-studio pick experiments/wardrobe/base_m --seed 1103
python3 experiments/wardrobe/tools/masks.py experiments/wardrobe/base_m
(cd ../asset-pipeline && ../puppet-studio/experiments/wardrobe/tools/outfits.sh BASE man OUT m)   # Qwen edits; prompts inside
python3 experiments/wardrobe/tools/layer.py BASE DRESSED.png SKIN.png LAYER.png
python3 experiments/wardrobe/tools/cutaway.py BASE DRESSED.png CUT.png
PYTHONPATH=studio python3 -c "from pathlib import Path; from puppet_studio.wardrobe import build_wardrobe; build_wardrobe(Path('experiments/wardrobe/wardrobe_m'))"
```

Every Qwen output has a `.json` beside it with its prompt, seed and inputs.
