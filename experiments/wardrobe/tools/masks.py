"""Masks on a base body's canvas: the head (kept when painting outfits) and the rest."""
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

base = Path(sys.argv[1])
labels = np.array(Image.open(base / "part_labels.png"))
head = Image.fromarray(((labels == 2) * 255).astype(np.uint8)).filter(ImageFilter.MaxFilter(9))
# keep_head.png: white = may change (everything but the head), black = keep.
Image.fromarray(255 - np.array(head)).save(base / "mask_keep_head.png")
# head_only.png: white = the head and a margin around it, for painting new heads.
Image.fromarray(np.array(head.filter(ImageFilter.MaxFilter(41)))).save(base / "mask_head.png")
