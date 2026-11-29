"""RTMW whole-body keypoints for one painting, printed as JSON.

Runs in the measure venv (`puppet-studio setup-measure`), not the studio's
own Python: it needs rtmlib, onnxruntime and OpenCV. Imports nothing from
puppet_studio so it can run with `python -I`.

usage: python -I rtmw_worker.py IMAGE.png

Coordinates are source-image pixels, y down. Scores are rtmlib SimCC
confidences (about 0-10; the townsperson parts-rig route treats >= 3 as
measured). Body names follow puppet-studio's pose.json: l_* is the figure's
own left, which COCO also calls left.
"""

import contextlib
import json
import sys

import cv2
import numpy as np
import rtmlib
from rtmlib import Wholebody

COCO_BODY = [
    "nose", "l_eye", "r_eye", "l_ear", "r_ear", "l_shoulder", "r_shoulder", "l_elbow", "r_elbow",
    "l_wrist", "r_wrist", "l_hip", "r_hip", "l_knee", "r_knee", "l_ankle", "r_ankle",
]
LEFT_HAND = slice(91, 112)
RIGHT_HAND = slice(112, 133)


def main() -> None:
    rgba = cv2.imread(sys.argv[1], cv2.IMREAD_UNCHANGED)
    if rgba is None:
        raise SystemExit(f"can't read {sys.argv[1]}")
    if rgba.shape[2] == 4:
        alpha = rgba[..., 3:4].astype(np.float32) / 255
        image = (rgba[..., :3].astype(np.float32) * alpha + 255 * (1 - alpha)).astype(np.uint8)
    else:
        image = rgba[..., :3]

    # rtmlib reports model loading on stdout; keep stdout for the JSON answer.
    with contextlib.redirect_stdout(sys.stderr):
        model = Wholebody(mode="performance", backend="onnxruntime", device="cpu")
        keypoints, scores = model(image)
    if len(keypoints) == 0:
        print(json.dumps({"found": False}))
        return

    best = int(np.argmax(scores.mean(axis=1)))
    kp, sc = keypoints[best], scores[best]

    def points(indices: slice) -> list[list[float]]:
        return [[round(float(x), 2), round(float(y), 2), round(float(s), 3)]
                for (x, y), s in zip(kp[indices], sc[indices])]

    print(json.dumps({
        "found": True,
        "model": "rtmlib Wholebody performance (RTMW-x 384x288 + YOLOX-m)",
        "rtmlib": rtmlib.__version__ if hasattr(rtmlib, "__version__") else "unknown",
        "people": int(len(keypoints)),
        "body": {name: [round(float(kp[i][0]), 2), round(float(kp[i][1]), 2), round(float(sc[i]), 3)]
                 for i, name in enumerate(COCO_BODY)},
        "hands": {"l": points(LEFT_HAND), "r": points(RIGHT_HAND)},
    }))


if __name__ == "__main__":
    main()
