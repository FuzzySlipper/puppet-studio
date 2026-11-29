#!/usr/bin/env bash
# Paint head variants onto a base body with Qwen-Image-2.1, changing only the head region (mask).
# usage: heads.sh BASE_DIR OUT_DIR SUFFIX "id|description" ...
set -euo pipefail
base=$1; out=$2; sfx=$3; shift 3
for spec in "$@"; do
  id=${spec%%|*}; desc=${spec#*|}
  python3 tools/texture-edit/qwen_edit.py --image "$base/source.png" --mask "$base/mask_head.png" --seed 4400 \
    --prompt "Change only the head into $desc. Same head size, position and angle, facing three-quarters right, same neck. Keep the body, pose, clothing, hands and the flat bright green background exactly the same. Same painted illustration style, crisp dark ink outlines." \
    --out "$out/${id}_$sfx.png" | tail -1
done
