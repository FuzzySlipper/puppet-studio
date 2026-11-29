"""Cut a head variant (painted over the base's head with a mask) into a head layer.

usage: head_layer.py BASE_DIR HEAD_PAINTING.png OUT.png
The layer is the painted figure inside the head mask, limited to the base's head
plus whatever changed and touches it (hair over the shoulders), so the unchanged
shirt and shoulders inside the mask stay with the body.
"""
import sys
from collections import deque
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "studio"))
from puppet_studio.segment import border_chroma_key, key_green_pockets  # noqa: E402

base_dir, painted_path, out_path = (Path(p) for p in sys.argv[1:4])
painted = np.array(key_green_pockets(border_chroma_key(Image.open(painted_path).convert("RGBA"))))
base = np.array(Image.open(base_dir / "source_rgba.png").convert("RGBA"))
labels = np.array(Image.open(base_dir / "part_labels.png"))
region = np.array(Image.open(base_dir / "mask_head.png")) > 127

def blur(a):
    return np.array(Image.fromarray(a).filter(ImageFilter.GaussianBlur(2))).astype(np.float32)

changed = np.sqrt(((blur(painted[..., :3]) - blur(base[..., :3])) ** 2).sum(axis=2)) > 45
head = np.array(Image.fromarray((labels == 2).astype(np.uint8) * 255).filter(ImageFilter.MaxFilter(7))) > 0
fg = painted[..., 3] > 0
cand = region & fg & (head | changed)
cand = np.array(Image.fromarray(cand.astype(np.uint8) * 255).filter(ImageFilter.MedianFilter(5))) > 0
# Keep what connects to the head.
keep = cand & head
q = deque(zip(*np.nonzero(keep)))
h, w = keep.shape
while q:
    y, x = q.popleft()
    for ny, nx in ((y + 1, x), (y - 1, x), (y, x + 1), (y, x - 1)):
        if 0 <= ny < h and 0 <= nx < w and cand[ny, nx] and not keep[ny, nx]:
            keep[ny, nx] = True
            q.append((ny, nx))
out = painted.copy()
out[..., 3] = np.where(keep, painted[..., 3], 0)
Image.fromarray(out, "RGBA").save(out_path)
print(f"{out_path}: {int(keep.sum())} px")
