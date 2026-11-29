"""Cut a dressed painting into an outfit layer over its base body.

usage: layer.py BASE_DIR DRESSED.png SKIN.png OUT.png

DRESSED is the base painting with an outfit painted on (head kept by mask).
SKIN is DRESSED with every area of bare skin recoloured flat magenta (a Qwen
recolour; see README). The layer is the dressed figure minus its skin and the
base's head, so bare arms and legs come from the base body and the layer holds
only clothing, armour and footwear.
"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "studio"))
from puppet_studio.segment import border_chroma_key, key_green_pockets  # noqa: E402

base_dir, dressed_path, skin_path, out_path = (Path(p) for p in sys.argv[1:5])
dressed = np.array(key_green_pockets(border_chroma_key(Image.open(dressed_path).convert("RGBA"))))
skin_rgb = np.array(Image.open(skin_path).convert("RGB").resize(dressed.shape[1::-1])).astype(np.int32)
r, g, b = skin_rgb[..., 0], skin_rgb[..., 1], skin_rgb[..., 2]
skin = (r > 150) & (b > 150) & (g < 0.6 * np.minimum(r, b))
skin = np.array(Image.fromarray(skin.astype(np.uint8) * 255).filter(ImageFilter.MaxFilter(5))) > 0
labels = np.array(Image.open(base_dir / "part_labels.png"))
head = np.array(Image.fromarray((labels == 2).astype(np.uint8) * 255).filter(ImageFilter.MaxFilter(3))) > 0
keep = (dressed[..., 3] > 0) & ~skin & ~head
keep = np.array(Image.fromarray(keep.astype(np.uint8) * 255).filter(ImageFilter.MedianFilter(5))) > 0
out = dressed.copy()
out[..., 3] = np.where(keep, dressed[..., 3], 0)
Image.fromarray(out, "RGBA").save(out_path)
print(f"{out_path}: {int(keep.sum())} px")
