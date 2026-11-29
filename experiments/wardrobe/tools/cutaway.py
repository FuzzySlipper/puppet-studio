"""The base pixels an outfit cut away: base body where the dressed painting is background.

usage: cutaway.py BASE_DIR DRESSED.png OUT.png
Where an outfit is slimmer than the body (a fitted sleeve, a shoe smaller than the
bare foot), the base would show past its edge. The wardrobe masks the base with
this image (Catchlight DodgeMask) while the outfit is worn.
"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "studio"))
from puppet_studio.segment import border_chroma_key, key_green_pockets  # noqa: E402

base_dir, dressed_path, out_path = (Path(p) for p in sys.argv[1:4])
dressed = np.array(key_green_pockets(border_chroma_key(Image.open(dressed_path).convert("RGBA"))))
base = np.array(Image.open(base_dir / "source_rgba.png").convert("RGBA"))
labels = np.array(Image.open(base_dir / "part_labels.png"))
cut = (base[..., 3] > 0) & (dressed[..., 3] == 0) & (labels != 2)
cut = np.array(Image.fromarray(cut.astype(np.uint8) * 255).filter(ImageFilter.MedianFilter(3)).filter(ImageFilter.MaxFilter(5))) > 0
out = np.zeros_like(base)
out[..., :3] = 255
out[..., 3] = np.where(cut, 255, 0)
Image.fromarray(out, "RGBA").save(out_path)
print(f"{out_path}: {int(cut.sum())} px")
