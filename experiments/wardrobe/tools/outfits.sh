#!/usr/bin/env bash
# Paint each outfit onto a base body with Qwen-Image-2.1, keeping the head (mask) and everything else.
# usage: outfits.sh BASE_DIR GENDER_WORD OUT_DIR SUFFIX
set -euo pipefail
base=$1; who=$2; out=$3; sfx=$4
keep="Keep the head, face, hair, pose, body proportions, hands, framing and the flat bright green background exactly the same. Same painted illustration style, crisp dark ink outlines."
declare -A OUTFIT=(
  [leather]="a fitted brown leather jerkin with a high collar and laced front, studded leather bracers on the forearms, dark wool trousers and knee-high brown leather boots, a wide belt with a small pouch"
  [plate]="a suit of dark blued steel plate armour: breastplate, rounded pauldrons on both shoulders, steel vambraces on the forearms, a mail skirt over the thighs, steel greaves and sabatons on the feet, bare head"
  [robe]="a long dark blue wool wizard's robe reaching the ankles with close-fitting sleeves to the wrists, a rope belt, embroidered silver trim at the hem and cuffs, soft grey leather shoes"
)
for name in leather plate robe; do
  python3 tools/texture-edit/qwen_edit.py --image "$base/source.png" --mask "$base/mask_keep_head.png" --seed 4100 \
    --prompt "Dress the $who in $(echo ${OUTFIT[$name]}). $keep" --out "$out/${name}_$sfx.png" | tail -1
done
