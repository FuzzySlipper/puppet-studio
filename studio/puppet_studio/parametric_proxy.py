"""Parametric Humanoid Proxy Generator & Multi-View Silhouette Slider Fitter.

Replaces black-box image-to-mesh proxy generation (Hunyuan3D-2mv) for humanoids with a
zero-Blender, controlled parametric Three.js humanoid builder (`scripts/parametric_humanoid.mjs`,
bootstrapped from `img2threejs/low-poly-humanoid` + `parametric-hands/hand.js`) fitted directly
to the calibrated multi-view orbit cutouts via readable physical sliders.

Key advantages over black-box image-to-mesh proxies:
  1. Zero coordinate drift: mesh is generated natively in canonical `mannequin.json` space.
  2. Zero wrist slicing & zero joint chasing: `parametric_parts.json` carries exact per-triangle
     semantic part labels (`body`, `head`, `hand_r`, `hand_l`), canonical joints, and analytic sockets.
  3. Readable, hand-editable sliders: prints the exact handles adjusted during image analysis,
     saves them to `orbit/vdtm/proxy_params.json`, and prints a one-line `--set key=val ...`
     command for direct human or agent tweaking in <0.3 s.
"""

from __future__ import annotations

import base64
import json
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from .orbit_vdtm import (
    ORBIT_DIR,
    VDTM_DIR,
    load_glb_trimesh,
    project_verts_ortho,
)

SCRIPT_PATH = Path(__file__).resolve().parents[2] / "scripts" / "parametric_humanoid.mjs"
RUSTY_HUMAN_SCRIPT_PATH = Path(__file__).resolve().parents[2] / "scripts" / "rusty_human_proxy.ts"
DEFAULT_RUSTY_HUMAN_DIR = Path("/home/agent/dev/experiments/rusty-human")
RUSTY_HUMAN_CONFIG_REL = Path(ORBIT_DIR) / "rusty_human.json"


def load_rusty_human_config(char_dir: Path) -> dict[str, Any] | None:
    """Return `orbit/rusty_human.json` dict when Rusty Human is enabled for `char_dir`, else `None`."""
    p = Path(char_dir) / RUSTY_HUMAN_CONFIG_REL
    if not p.is_file():
        return None
    try:
        doc = json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None
    if isinstance(doc, dict) and doc.get("enabled") is True:
        return doc
    return None

# Exact mirror of DEFAULT_SLIDERS & SLIDER_BOUNDS in scripts/parametric_humanoid.mjs
DEFAULT_SLIDERS: dict[str, float] = {
    # Body & proportion handles (metres delta unless noted)
    "shoulder_width": 0.0,
    "shoulder_height": 0.0,
    "chest_width": 0.0,
    "chest_depth": 0.0,
    "bust_depth": 0.0,
    "waist_width": 0.0,
    "waist_depth": 0.0,
    "hip_width": 0.0,
    "pelvis_depth": 0.0,
    "torso_z_shift": 0.0,
    "neck_radius": 0.0,
    "upperarm_girth": 0.0,
    "forearm_girth": 0.0,
    "thigh_girth": 0.0,
    "shin_girth": 0.0,
    "foot_length": 0.0,
    "sole_offset": 0.0,
    # Armor & garment silhouette handles
    "pauldron_bulk": 0.0,
    "collar_height": 0.0,
    "collar_radius": 0.0,
    "bracer_bulk": 0.0,
    "belt_bulge": 0.0,
    "tunic_flare": 0.0,
    "tunic_length": 0.0,
    "boot_cuff_bulk": 0.0,
    "boot_cuff_height": 0.30,
    # Head & hair silhouette handles
    "head_width": 0.0,
    "head_height": 0.0,
    "head_depth": 0.0,
    "jaw_width": 0.0,
    "chin_length": 0.0,
    "hair_crown_add": 0.012,
    "hair_side_width": 0.012,
    "hair_back_length": 0.030,
    "beard_drop": 0.0,
    # Hand scale multiplier
    "hand_scale": 1.0,
}

SLIDER_BOUNDS: dict[str, tuple[float, float]] = {
    "shoulder_width": (-0.045, 0.065),
    "shoulder_height": (-0.025, 0.055),
    "chest_width": (-0.050, 0.075),
    "chest_depth": (-0.035, 0.065),
    "bust_depth": (0.0, 0.060),
    "waist_width": (-0.045, 0.065),
    "waist_depth": (-0.035, 0.055),
    "hip_width": (-0.040, 0.065),
    "pelvis_depth": (-0.030, 0.055),
    "torso_z_shift": (-0.032, 0.032),
    "neck_radius": (-0.012, 0.025),
    "upperarm_girth": (-0.014, 0.045),
    "forearm_girth": (-0.012, 0.038),
    "thigh_girth": (-0.018, 0.048),
    "shin_girth": (-0.014, 0.042),
    "foot_length": (-0.030, 0.045),
    "sole_offset": (-0.040, 0.020),
    "pauldron_bulk": (0.0, 0.070),
    "collar_height": (0.0, 0.060),
    "collar_radius": (0.0, 0.035),
    "bracer_bulk": (0.0, 0.028),
    "belt_bulge": (0.0, 0.038),
    "tunic_flare": (0.0, 0.085),
    "tunic_length": (0.0, 0.45),
    "boot_cuff_bulk": (0.0, 0.042),
    "boot_cuff_height": (0.16, 0.46),
    "head_width": (-0.014, 0.018),
    "head_height": (-0.012, 0.012),
    "head_depth": (-0.014, 0.018),
    "jaw_width": (-0.012, 0.016),
    "chin_length": (-0.008, 0.008),
    "hair_crown_add": (0.0, 0.045),
    "hair_side_width": (0.0, 0.045),
    "hair_back_length": (0.0, 0.14),
    "beard_drop": (0.0, 0.045),
    "hand_scale": (0.80, 1.16),
}

# Staged optimization groups (broad silhouette first, details second)
FIT_STAGES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("torso_armor", (
        "torso_z_shift", "shoulder_height", "shoulder_width", "pauldron_bulk",
        "chest_width", "chest_depth", "waist_width", "waist_depth",
        "hip_width", "pelvis_depth", "collar_height", "collar_radius",
        "belt_bulge", "tunic_length", "tunic_flare", "bust_depth",
    )),
    ("limbs_boots", (
        "sole_offset", "upperarm_girth", "forearm_girth", "bracer_bulk",
        "thigh_girth", "shin_girth", "boot_cuff_bulk", "boot_cuff_height",
        "foot_length", "hand_scale",
    )),
    ("head_hair", (
        "head_width", "head_height", "head_depth", "jaw_width",
        "chin_length", "neck_radius",
        "hair_crown_add", "hair_side_width", "hair_back_length", "beard_drop",
    )),
)


def clamp_sliders(raw: dict[str, Any]) -> dict[str, float]:
    out = dict(DEFAULT_SLIDERS)
    for k, v in raw.items():
        if k not in out:
            continue
        lo, hi = SLIDER_BOUNDS[k]
        out[k] = round(float(np.clip(float(v), lo, hi)), 4)
    return out


def parse_slider_overrides(items: list[str] | None) -> dict[str, float]:
    """Parse repeatable `--set key=val` or comma-separated `k1=v1,k2=v2` arguments."""
    out: dict[str, float] = {}
    if not items:
        return out
    for raw in items:
        for tok in str(raw).replace(",", " ").split():
            tok = tok.strip()
            if not tok:
                continue
            if "=" not in tok:
                raise ValueError(f"Invalid --set entry {tok!r}; expected KEY=VALUE (e.g. pauldron_bulk=0.04)")
            k, v = tok.split("=", 1)
            k = k.strip()
            if k not in DEFAULT_SLIDERS:
                valid = ", ".join(sorted(DEFAULT_SLIDERS.keys()))
                raise ValueError(f"Unknown parametric slider {k!r}. Valid sliders: {valid}")
            lo, hi = SLIDER_BOUNDS[k]
            out[k] = round(float(np.clip(float(v), lo, hi)), 4)
    return out


def format_slider_diff(
    sliders: dict[str, float],
    *,
    char_dir_str: str = "<char_dir>",
    eps: float = 0.0015,
) -> tuple[dict[str, dict[str, float]], list[str], str]:
    """Return `(changed_dict, readable_lines, edit_command_str)` for non-default sliders."""
    changed: dict[str, dict[str, float]] = {}
    lines: list[str] = []
    set_tokens: list[str] = []
    for k, dv in DEFAULT_SLIDERS.items():
        v = float(sliders.get(k, dv))
        delta = v - dv
        if abs(delta) >= eps:
            changed[k] = {
                "default": round(dv, 4),
                "value": round(v, 4),
                "delta": round(delta, 4),
            }
            unit = "x" if k == "hand_scale" else "m"
            sign = "+" if delta >= 0 else ""
            lines.append(f"  {k:<18s} {dv:>7.4f} -> {v:>7.4f}{unit}  ({sign}{delta:.4f})")
            set_tokens.append(f"--set {k}={v:.4f}")
    if set_tokens:
        edit_cmd = (
            f"puppet-studio orbit vdtm-proxy {char_dir_str} --parametric --no-fit "
            + " ".join(set_tokens)
        )
    else:
        edit_cmd = f"puppet-studio orbit vdtm-proxy {char_dir_str} --parametric --no-fit"
    return changed, lines, edit_cmd


def rasterize_silhouette_mask(
    V: np.ndarray,
    F: np.ndarray,
    cam: dict[str, Any],
    size: int,
) -> np.ndarray:
    """Ultra-fast pure-NumPy orthographic triangle silhouette boolean mask `(size, size)`."""
    px, py, _ = project_verts_ortho(V, cam, size)
    x0, y0 = px[F[:, 0]], py[F[:, 0]]
    x1, y1 = px[F[:, 1]], py[F[:, 1]]
    x2, y2 = px[F[:, 2]], py[F[:, 2]]

    area2 = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0)
    keep = np.abs(area2) > 1e-4

    bx0 = np.maximum(0, np.ceil(np.minimum(np.minimum(x0, x1), x2) - 0.5).astype(np.int32))
    bx1 = np.minimum(size - 1, np.floor(np.maximum(np.maximum(x0, x1), x2) - 0.5).astype(np.int32))
    by0 = np.maximum(0, np.ceil(np.minimum(np.minimum(y0, y1), y2) - 0.5).astype(np.int32))
    by1 = np.minimum(size - 1, np.floor(np.maximum(np.maximum(y0, y1), y2) - 0.5).astype(np.int32))

    keep &= (bx0 <= bx1) & (by0 <= by1)
    idxs = np.nonzero(keep)[0]
    mask = np.zeros((size, size), dtype=bool)
    if len(idxs) == 0:
        return mask

    # Vectorized expansion for small triangles (most faces at 128-160px are 1-4 pixels!)
    w = bx1[idxs] - bx0[idxs] + 1
    h = by1[idxs] - by0[idxs] + 1
    small = (w <= 6) & (h <= 6)

    # Fast batch path for small triangles
    s_idxs = idxs[small]
    if len(s_idxs) > 0:
        sw = w[small]
        sh = h[small]
        areas_px = sw * sh
        total = int(areas_px.sum())
        if total > 0:
            t_rep = np.repeat(s_idxs, areas_px)
            # Build local (dx, dy) offsets inside each bbox
            starts = np.cumsum(areas_px) - areas_px
            local_i = np.arange(total, dtype=np.int32) - np.repeat(starts, areas_px)
            w_rep = np.repeat(sw, areas_px)
            gx = np.repeat(bx0[s_idxs], areas_px) + (local_i % w_rep)
            gy = np.repeat(by0[s_idxs], areas_px) + (local_i // w_rep)
            cx = gx.astype(np.float64) + 0.5
            cy = gy.astype(np.float64) + 0.5
            ax, ay = x0[t_rep], y0[t_rep]
            bx_, by_ = x1[t_rep], y1[t_rep]
            cx_, cy_ = x2[t_rep], y2[t_rep]
            e0 = (bx_ - ax) * (cy - ay) - (by_ - ay) * (cx - ax)
            e1 = (cx_ - bx_) * (cy - by_) - (cy_ - by_) * (cx - bx_)
            e2 = (ax - cx_) * (cy - cy_) - (ay - cy_) * (cx - cx_)
            a2 = area2[t_rep]
            inside = ((a2 < 0) & (e0 <= 1e-4) & (e1 <= 1e-4) & (e2 <= 1e-4)) | (
                (a2 > 0) & (e0 >= -1e-4) & (e1 >= -1e-4) & (e2 >= -1e-4)
            )
            mask[gy[inside], gx[inside]] = True

    # Loop only for the few large triangles
    for ti in idxs[~small]:
        xs = np.arange(bx0[ti], bx1[ti] + 1, dtype=np.float64) + 0.5
        ys = np.arange(by0[ti], by1[ti] + 1, dtype=np.float64) + 0.5
        gx, gy = np.meshgrid(xs, ys)
        ax, ay = x0[ti], y0[ti]
        bx_, by_ = x1[ti], y1[ti]
        cx_, cy_ = x2[ti], y2[ti]
        e0 = (bx_ - ax) * (gy - ay) - (by_ - ay) * (gx - ax)
        e1 = (cx_ - bx_) * (gy - by_) - (cy_ - by_) * (gx - bx_)
        e2 = (ax - cx_) * (gy - cy_) - (ay - cy_) * (gx - cx_)
        if area2[ti] < 0:
            hit = (e0 <= 1e-4) & (e1 <= 1e-4) & (e2 <= 1e-4)
        else:
            hit = (e0 >= -1e-4) & (e1 >= -1e-4) & (e2 >= -1e-4)
        if np.any(hit):
            mask[by0[ti] : by1[ti] + 1, bx0[ti] : bx1[ti] + 1] |= hit

    return mask


class ParametricHumanoidServer:
    """Persistent Node process running `parametric_humanoid.mjs --server` for ~2ms mesh queries."""

    def __init__(self, mannequin_path: Path, *, subdiv: int = 0) -> None:
        self.mannequin_path = Path(mannequin_path)
        self.subdiv = int(subdiv)
        self._proc: subprocess.Popen[str] | None = None

    def __enter__(self) -> ParametricHumanoidServer:
        node = shutil.which("node")
        if not node:
            raise RuntimeError("`node` not found on PATH; required for parametric humanoid generation.")
        self._proc = subprocess.Popen(
            [
                node,
                str(SCRIPT_PATH),
                "--server",
                "--mannequin",
                str(self.mannequin_path),
                "--subdiv",
                str(self.subdiv),
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        return self

    def __exit__(self, *exc: Any) -> None:
        if self._proc is not None:
            try:
                if self._proc.stdin:
                    self._proc.stdin.close()
                self._proc.wait(timeout=3)
            except Exception:
                self._proc.kill()
            self._proc = None

    def eval_mesh(
        self,
        params: dict[str, float],
        *,
        subdiv: int | None = None,
        low_poly_hands: bool = True,
    ) -> tuple[np.ndarray, np.ndarray]:
        assert self._proc is not None and self._proc.stdin is not None and self._proc.stdout is not None
        req = {
            "params": params,
            "subdiv": self.subdiv if subdiv is None else int(subdiv),
            "includeHands": True,
            "lowPolyHands": bool(low_poly_hands),
        }
        self._proc.stdin.write(json.dumps(req) + "\n")
        self._proc.stdin.flush()
        line = self._proc.stdout.readline()
        if not line:
            err = self._proc.stderr.read() if self._proc.stderr else ""
            raise RuntimeError(f"parametric_humanoid server exited unexpectedly: {err}")
        resp = json.loads(line)
        nv = int(resp["nv"])
        nf = int(resp["nf"])
        V = np.frombuffer(base64.b64decode(resp["v_b64"]), dtype=np.float32).reshape(nv, 3).astype(np.float64)
        F = np.frombuffer(base64.b64decode(resp["f_b64"]), dtype=np.uint32).reshape(nf, 3).astype(np.int32)
        return V, F


def _load_fit_views(
    char_dir: Path,
    *,
    bank_dir: Path | None = None,
    n_views: int = 8,
    fit_res: int = 144,
) -> list[tuple[int, float, dict[str, Any], np.ndarray]]:
    """Load `n_views` evenly-spaced calibrated cutouts & alpha masks around the 360° turntable."""
    b_dir = bank_dir or (char_dir / ORBIT_DIR / "bank")
    manifest = json.loads((b_dir / "manifest.json").read_text())
    cams_doc = json.loads((char_dir / ORBIT_DIR / "guide" / "cameras.json").read_text())
    cam_by_f = {int(c["frame"]): c for c in cams_doc["cameras"]}

    sample_fs: list[int] = [int(f) for f in manifest["sample_frames"]]
    if len(sample_fs) > n_views:
        idxs = np.linspace(0, len(sample_fs), n_views, endpoint=False, dtype=np.int32)
        chosen = [sample_fs[int(i)] for i in idxs]
    else:
        chosen = sample_fs

    views: list[tuple[int, float, dict[str, Any], np.ndarray]] = []
    for f in chosen:
        cam = cam_by_f[f]
        im = Image.open(b_dir / "cutouts" / f"f{f:02d}.png").convert("RGBA")
        if im.width != fit_res or im.height != fit_res:
            im = im.resize((fit_res, fit_res), Image.BILINEAR)
        alpha = (np.asarray(im, dtype=np.uint8)[..., 3] >= 128)
        views.append((f, float(cam.get("azimuth_deg", 0.0)), cam, alpha))
    return views


def _score_mesh_views(
    V: np.ndarray,
    F: np.ndarray,
    views: list[tuple[int, float, dict[str, Any], np.ndarray]],
    fit_res: int,
) -> tuple[float, list[float]]:
    ious: list[float] = []
    for _, _, cam, target_mask in views:
        pred = rasterize_silhouette_mask(V, F, cam, fit_res)
        inter = int(np.count_nonzero(pred & target_mask))
        union = int(np.count_nonzero(pred | target_mask))
        ious.append(inter / max(union, 1))
    return float(np.mean(ious)), ious


def _regularization_penalty(params: dict[str, float], weight: float = 0.0025) -> float:
    """Gentle L2 pull toward defaults so irrelevant sliders stay clean at 0."""
    acc = 0.0
    for k, dv in DEFAULT_SLIDERS.items():
        lo, hi = SLIDER_BOUNDS[k]
        span = max(hi - lo, 1e-4)
        acc += ((float(params[k]) - dv) / span) ** 2
    return weight * acc / len(DEFAULT_SLIDERS)


def fit_parametric_sliders(
    mannequin_path: Path,
    char_dir: Path,
    *,
    bank_dir: Path | None = None,
    initial_params: dict[str, float] | None = None,
    locked_keys: set[str] | None = None,
    n_views: int = 8,
    fit_res: int = 144,
) -> tuple[dict[str, float], float, float, dict[str, float]]:
    """Fit named physical sliders to multi-view orbit cutouts via staged coordinate descent."""
    views = _load_fit_views(char_dir, bank_dir=bank_dir, n_views=n_views, fit_res=fit_res)
    cur = clamp_sliders(initial_params or {})
    locked = set(locked_keys or set())

    with ParametricHumanoidServer(mannequin_path, subdiv=0) as srv:
        V0, F0 = srv.eval_mesh(cur, subdiv=0, low_poly_hands=True)
        iou_before, ious_before = _score_mesh_views(V0, F0, views, fit_res)
        best_iou = iou_before
        best_obj = iou_before - _regularization_penalty(cur)
        best_ious = ious_before

        # Two-pass staged coordinate descent: coarse (22% of range) -> fine (7% of range)
        for step_frac in (0.22, 0.075):
            for _stage_name, keys in FIT_STAGES:
                for k in keys:
                    if k in locked:
                        continue
                    lo, hi = SLIDER_BOUNDS[k]
                    step = (hi - lo) * step_frac
                    base_v = cur[k]
                    # Test 4 symmetric probes around current value (plus 0/default snap)
                    cands = [base_v - step, base_v + step, base_v - 0.5 * step, base_v + 0.5 * step]
                    best_k_v = base_v
                    best_k_obj = best_obj
                    best_k_iou = best_iou
                    best_k_ious = best_ious
                    for cv in cands:
                        cv = round(float(np.clip(cv, lo, hi)), 4)
                        if abs(cv - base_v) < 1e-4:
                            continue
                        trial = dict(cur)
                        trial[k] = cv
                        Vt, Ft = srv.eval_mesh(trial, subdiv=0, low_poly_hands=True)
                        t_iou, t_ious = _score_mesh_views(Vt, Ft, views, fit_res)
                        t_obj = t_iou - _regularization_penalty(trial)
                        if t_obj > best_k_obj + 1e-4:
                            best_k_obj = t_obj
                            best_k_iou = t_iou
                            best_k_ious = t_ious
                            best_k_v = cv
                    if abs(best_k_v - base_v) >= 1e-4:
                        cur[k] = best_k_v
                        best_obj = best_k_obj
                        best_iou = best_k_iou
                        best_ious = best_k_ious

    per_view = {
        f"f{f:02d}_{int(round(az))}deg": round(float(iou), 4)
        for (f, az, _, _), iou in zip(views, best_ious)
    }
    return cur, round(iou_before, 4), round(best_iou, 4), per_view


def render_parametric_fit_check(
    V: np.ndarray,
    F: np.ndarray,
    char_dir: Path,
    out_png: Path,
    *,
    bank_dir: Path | None = None,
    iou_before: float | None = None,
    iou_after: float | None = None,
    changed: dict[str, dict[str, float]] | None = None,
    tile_size: int = 320,
) -> None:
    """Render a 4-view silhouette overlay (Green=match, Red=cutout missing mesh, Blue=mesh excess)."""
    views = _load_fit_views(char_dir, bank_dir=bank_dir, n_views=4, fit_res=tile_size)
    tiles: list[Image.Image] = []
    for f, az, cam, target_mask in views:
        pred = rasterize_silhouette_mask(V, F, cam, tile_size)
        inter = int(np.count_nonzero(pred & target_mask))
        union = int(np.count_nonzero(pred | target_mask))
        iou = inter / max(union, 1)

        rgb = np.full((tile_size, tile_size, 3), 24, dtype=np.uint8)
        rgb[pred & target_mask] = [88, 210, 118]      # Green: exact silhouette match
        rgb[(~pred) & target_mask] = [235, 76, 76]    # Red: cutout outside parametric mesh
        rgb[pred & (~target_mask)] = [84, 152, 240]   # Blue: parametric mesh outside cutout

        im = Image.fromarray(rgb)
        d = ImageDraw.Draw(im)
        d.text((8, 8), f"az={int(round(az))}deg  IoU={iou:.3f}", fill=(255, 255, 255))
        tiles.append(im)

    bar_h = 54
    canvas = Image.new("RGB", (tile_size * len(tiles), tile_size + bar_h), (18, 20, 26))
    for i, t in enumerate(tiles):
        canvas.paste(t, (i * tile_size, 0))
    d = ImageDraw.Draw(canvas)
    hdr = f"{char_dir.name} parametric proxy"
    if iou_before is not None and iou_after is not None:
        hdr += f" | IoU {iou_before:.3f} -> {iou_after:.3f}"
    hdr += " | Green=match  Red=cutout-only  Blue=mesh-only"
    d.text((10, tile_size + 6), hdr, fill=(235, 240, 248))
    if changed:
        top_items = sorted(changed.items(), key=lambda kv: abs(kv[1]["delta"]), reverse=True)[:8]
        s_line = "Sliders: " + "  ".join(f"{k}={v['value']:.3f}" for k, v in top_items)
        d.text((10, tile_size + 28), s_line, fill=(180, 220, 195))
    out_png.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_png)


def generate_parametric_proxy(
    char_dir: Path,
    *,
    bank_dir: Path | None = None,
    params_path: Path | None = None,
    set_overrides: list[str] | None = None,
    fit: bool = True,
    subdiv: int = 1,
    n_views: int = 8,
    fit_res: int = 144,
) -> dict[str, Any]:
    """Generate a controlled parametric humanoid `proxy.glb` + `parametric_parts.json` + `proxy_params.json`."""
    t0 = time.monotonic()
    mannequin_path = char_dir / ORBIT_DIR / "guide" / "mannequin.json"
    if not mannequin_path.is_file():
        raise FileNotFoundError(
            f"mannequin.json not found at {mannequin_path}; run `puppet-studio mannequin build` first."
        )

    vdir = char_dir / ORBIT_DIR / VDTM_DIR
    vdir.mkdir(parents=True, exist_ok=True)
    default_params_file = vdir / "proxy_params.json"

    # Load starting sliders: explicit --params, or existing proxy_params.json when --no-fit, else defaults
    base_sliders = dict(DEFAULT_SLIDERS)
    src_params_file = params_path if params_path is not None else (default_params_file if (not fit and default_params_file.is_file()) else None)
    if src_params_file is not None and src_params_file.is_file():
        loaded = json.loads(src_params_file.read_text())
        base_sliders = clamp_sliders(loaded.get("sliders", loaded))

    explicit = parse_slider_overrides(set_overrides)
    base_sliders.update(explicit)

    b_dir = bank_dir or (char_dir / ORBIT_DIR / "bank")
    has_bank = (b_dir / "manifest.json").is_file() and (char_dir / ORBIT_DIR / "guide" / "cameras.json").is_file()

    iou_before: float | None = None
    iou_after: float | None = None
    per_view_iou: dict[str, float] = {}

    if fit and has_bank:
        sliders, iou_before, iou_after, per_view_iou = fit_parametric_sliders(
            mannequin_path,
            char_dir,
            bank_dir=b_dir,
            initial_params=base_sliders,
            locked_keys=set(explicit.keys()),
            n_views=n_views,
            fit_res=fit_res,
        )
    else:
        sliders = clamp_sliders(base_sliders)

    # Write final sliders JSON before invoking high-res Node export
    changed, diff_lines, edit_cmd = format_slider_diff(sliders, char_dir_str=str(char_dir))
    params_doc: dict[str, Any] = {
        "spec": "parametric-proxy-params/1",
        "mannequin": str(mannequin_path),
        "fitted": bool(fit and has_bank),
        "iou_before": iou_before,
        "iou_after": iou_after,
        "per_view_iou": per_view_iou,
        "sliders": sliders,
        "changed": changed,
        "edit_command": edit_cmd,
    }
    default_params_file.write_text(json.dumps(params_doc, indent=2) + "\n")

    # Export final high-res subdivided GLB + semantic part tags + canonical joints + analytic sockets
    node = shutil.which("node")
    if not node:
        raise RuntimeError("`node` not found on PATH; required for parametric humanoid generation.")
    proxy_glb = vdir / "proxy.glb"
    parts_json = vdir / "parametric_parts.json"
    proc = subprocess.run(
        [
            node,
            str(SCRIPT_PATH),
            "--mannequin",
            str(mannequin_path),
            "--params",
            str(default_params_file),
            "--out",
            str(proxy_glb),
            "--parts-out",
            str(parts_json),
            "--subdiv",
            str(int(subdiv)),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    build_info = json.loads(proc.stdout.strip().splitlines()[-1])

    # Load exact unwelded mesh (preserving 1:1 triangle order with parametric_parts.json)
    # and write identity `aligned_mesh.npz` + `aligned_mesh.json` (0.00 mm drift!).
    V_rest, F_rest = load_glb_trimesh(proxy_glb, weld_tol=0.0)
    align_info = {
        "mode": "parametric",
        "scale": 1.0,
        "yaw_deg": 0.0,
        "translation": [0.0, 0.0, 0.0],
        "drift_mm": 0.0,
        "iou_before": iou_before,
        "iou_after": iou_after,
    }
    np.savez(vdir / "aligned_mesh.npz", verts=V_rest.astype(np.float32), faces=F_rest.astype(np.int32))
    (vdir / "aligned_mesh.json").write_text(json.dumps(align_info, indent=2) + "\n")

    # Measure high-res IoU + render 4-view visual fit check when orbit bank is present
    fit_check_png = vdir / "parametric_fit_check.png"
    if has_bank:
        views = _load_fit_views(char_dir, bank_dir=b_dir, n_views=n_views, fit_res=fit_res)
        hi_iou, hi_ious = _score_mesh_views(V_rest, F_rest, views, fit_res)
        iou_after = round(hi_iou, 4)
        per_view_iou = {
            f"f{f:02d}_{int(round(az))}deg": round(float(v), 4)
            for (f, az, _, _), v in zip(views, hi_ious)
        }
        params_doc["iou_after"] = iou_after
        params_doc["per_view_iou"] = per_view_iou
        default_params_file.write_text(json.dumps(params_doc, indent=2) + "\n")
        align_info["iou_after"] = iou_after
        align_info["mean_iou"] = iou_after
        (vdir / "aligned_mesh.json").write_text(json.dumps(align_info, indent=2) + "\n")
        render_parametric_fit_check(
            V_rest,
            F_rest,
            char_dir,
            fit_check_png,
            bank_dir=b_dir,
            iou_before=iou_before,
            iou_after=iou_after,
            changed=changed,
        )

    elapsed = round(time.monotonic() - t0, 2)
    rec = {
        "status": "ok",
        "mode": "parametric",
        "proxy_glb": str(proxy_glb),
        "parts_json": str(parts_json),
        "params_json": str(default_params_file),
        "fit_check_png": str(fit_check_png) if fit_check_png.is_file() else None,
        "verts": int(build_info["verts"]),
        "tris": int(build_info["tris"]),
        "seconds": elapsed,
        "iou_before": iou_before,
        "iou_after": iou_after,
        "changed_count": len(changed),
        "changed": changed,
        "edit_command": edit_cmd,
    }
    (vdir / "proxy.json").write_text(json.dumps(rec, indent=2) + "\n")

    # Crisp human-readable readback on stderr so CLI users immediately see adjusted handles + edit line
    import sys
    print(f"\n[parametric-proxy] {char_dir.name}: {rec['verts']} verts, {rec['tris']} tris ({elapsed:.2f}s)", file=sys.stderr)
    if iou_before is not None and iou_after is not None:
        print(f"  Multi-view silhouette IoU: {iou_before:.4f} -> {iou_after:.4f} (8 calibrated orbit views)", file=sys.stderr)
    if diff_lines:
        print("  Adjusted sliders:", file=sys.stderr)
        for ln in diff_lines:
            print(ln, file=sys.stderr)
    else:
        print("  Adjusted sliders: (all at default)", file=sys.stderr)
    print(f"  Hand-edit line:\n    {edit_cmd}\n", file=sys.stderr)

    return rec


def extract_portrait_mask(image_path: Path) -> tuple[np.ndarray, np.ndarray, tuple[int, int, int, int]]:
    """Extract clean foreground RGB, boolean mask, and `(x0, y0, x1, y1)` bbox from a front portrait.

    Uses alpha when transparent; for opaque solid-backdrop portraits, flood-fills background from the
    image border (`bg` tolerance 14) and fills interior holes so dark garments (e.g. charcoal breeches
    on a dark-slate backdrop) stay solid foreground.
    """
    from scipy.ndimage import binary_fill_holes, label

    im = Image.open(image_path)
    use_alpha = False
    if im.mode in ("RGBA", "LA") or "transparency" in im.info:
        rgba = im.convert("RGBA")
        arr_rgba = np.asarray(rgba, dtype=np.uint8)
        rgb = arr_rgba[..., :3]
        alpha = arr_rgba[..., 3]
        if int((alpha < 20).sum()) > int(alpha.size * 0.05):
            fg = alpha >= 128
            use_alpha = True
    if not use_alpha:
        rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
        arr_f = rgb.astype(np.float32)
        bg = np.median(
            np.concatenate([arr_f[:20, :20].reshape(-1, 3), arr_f[:20, -20:].reshape(-1, 3)], axis=0),
            axis=0,
        )
        # Flood-fill only pixels matching backdrop AND connected to the outer border
        bg_cand = np.linalg.norm(arr_f - bg[None, None, :], axis=-1) <= 14.0
        bg_lab, _ = label(bg_cand)
        border_labels = set(
            np.concatenate([bg_lab[0, :], bg_lab[-1, :], bg_lab[:, 0], bg_lab[:, -1]]).tolist()
        )
        border_labels.discard(0)
        is_bg = np.isin(bg_lab, list(border_labels)) if border_labels else bg_cand
        fg = binary_fill_holes(~is_bg)

    labeled, n_cc = label(fg)
    if n_cc > 1:
        counts = np.bincount(labeled.ravel())
        counts[0] = 0
        fg = labeled == int(np.argmax(counts))
    ys, xs = np.nonzero(fg)
    if len(ys) == 0:
        raise ValueError(f"Empty foreground mask in portrait {image_path}")
    return rgb, fg, (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))


def _project_front_ortho_mask(
    V: np.ndarray,
    F: np.ndarray,
    img_w: int,
    img_h: int,
    bbox: tuple[int, int, int, int],
) -> np.ndarray:
    """Rasterize `V, F` straight-on (`az=0, pitch=0`) matched to `bbox` `(x0, y0, x1, y1)` in `(img_h, img_w)`."""
    from .mannequin import make_ortho_camera
    from .orbit_vdtm import rasterize_gbuffer

    x0, y0, x1, y1 = bbox
    fig_h_px = max(float(y1 - y0), 1.0)
    vmin = float(V[:, 1].min())
    vmax = float(V[:, 1].max())
    fh_m = max(vmax - vmin, 0.2)
    ortho = fh_m * (float(img_h) / fig_h_px)
    src_cy_norm = 0.5 * (y0 + y1) / float(img_h)
    fig_cy_m = 0.5 * (vmin + vmax)
    target_y = fig_cy_m + (src_cy_norm - 0.5) * ortho

    cam = make_ortho_camera(0.0, 0.0, np.array([0.0, target_y, 0.0], dtype=np.float64), ortho)
    _, tri, _ = rasterize_gbuffer(V, F, cam, img_h, cull_backface=True)
    mask_sq = tri >= 0

    src_cx = int(round(0.5 * (x0 + x1)))
    m_xs = np.nonzero(mask_sq)[1]
    if len(m_xs) == 0:
        return np.zeros((img_h, img_w), dtype=bool)
    mesh_cx = int(round(0.5 * (int(m_xs.min()) + int(m_xs.max()))))
    shift_x = src_cx - mesh_cx

    out = np.zeros((img_h, img_w), dtype=bool)
    src_x_start = max(0, -shift_x)
    src_x_end = min(img_h, img_w - shift_x)
    if src_x_end > src_x_start:
        out[:, src_x_start + shift_x : src_x_end + shift_x] = mask_sq[:, src_x_start:src_x_end]
    return out


def render_source_fit_check(
    V: np.ndarray,
    F: np.ndarray,
    source_path: Path,
    out_png: Path,
    *,
    iou_before: float | None = None,
    changed: list[str] | None = None,
) -> dict[str, Any]:
    """Render 2-panel diagnostic overlay of `source.png` vs straight-on front `rusty-human` mesh."""
    from scipy.ndimage import binary_erosion

    rgb, fg, bbox = extract_portrait_mask(source_path)
    img_h, img_w = fg.shape
    mesh_mask = _project_front_ortho_mask(V, F, img_w, img_h, bbox)

    inter = int(np.count_nonzero(fg & mesh_mask))
    union = int(np.count_nonzero(fg | mesh_mask))
    iou = round(inter / max(union, 1), 4)

    x0, y0, x1, y1 = bbox
    fig_h_px = max(float(y1 - y0), 1.0)
    band_defs = [
        ("head", 0.10),
        ("shoulders", 0.22),
        ("chest", 0.29),
        ("waist", 0.40),
        ("hips", 0.50),
        ("thighs", 0.60),
        ("knees", 0.71),
        ("boot_cuffs", 0.78),
        ("boots", 0.88),
    ]
    band_ratios: dict[str, float] = {}
    for bname, frac in band_defs:
        y = int(np.clip(round(y0 + frac * fig_h_px), 0, img_h - 1))
        sp = int(np.count_nonzero(fg[y]))
        mp = int(np.count_nonzero(mesh_mask[y]))
        band_ratios[bname] = round(mp / max(sp, 1), 3)

    ov = rgb.copy()
    edge = mesh_mask & (~binary_erosion(mesh_mask, iterations=max(2, img_h // 420)))
    ov[edge] = [0, 255, 255]

    diff = np.full((img_h, img_w, 3), [20, 23, 29], dtype=np.uint8)
    diff[fg & mesh_mask] = [70, 220, 110]
    diff[fg & (~mesh_mask)] = [245, 85, 85]
    diff[(~fg) & mesh_mask] = [80, 150, 255]

    footer_h = 56
    comp = Image.new("RGB", (img_w * 2, img_h + footer_h), (18, 21, 27))
    comp.paste(Image.fromarray(ov), (0, 0))
    comp.paste(Image.fromarray(diff), (img_w, 0))
    draw = ImageDraw.Draw(comp)
    iou_str = f"{iou_before:.4f} -> {iou:.4f}" if iou_before is not None else f"{iou:.4f}"
    band_str = "  ".join(
        f"{k}:{int(round(band_ratios[k] * 100))}%"
        for k in ("shoulders", "waist", "hips", "boot_cuffs")
    )
    draw.text(
        (16, img_h + 10),
        f"Front source.png vs rusty-human IoU: {iou_str} | Green=match Red=portrait wider Blue=mesh wider | {band_str}",
        fill=(228, 234, 242),
    )
    if changed:
        draw.text((16, img_h + 30), "Fitted: " + ", ".join(changed[:10]), fill=(155, 218, 208))
    comp.thumbnail((1440, 1080), Image.LANCZOS)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    comp.save(out_png)
    return {"front_source_iou": iou, "band_ratios": band_ratios, "source_fit_check_png": str(out_png)}


class _RustyHumanEvalServer:
    """Persistent Node/tsx process wrapping `rusty_human_proxy.ts --serve` for fast silhouette fitting."""

    def __init__(self, rh_dir: Path):
        import os

        node = shutil.which("node")
        if not node:
            raise RuntimeError("`node` not found on PATH; required for rusty-human fitting.")
        env = dict(os.environ)
        env["RUSTY_HUMAN_DIR"] = str(rh_dir)
        self._proc = subprocess.Popen(
            [node, "--import", "tsx", str(RUSTY_HUMAN_SCRIPT_PATH), "--serve"],
            cwd=str(rh_dir),
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )

    def eval_mesh(
        self,
        preset: str,
        params: dict[str, Any],
        pose: Any,
        *,
        quality: str = "low",
        surface: str = "styled",
    ) -> tuple[np.ndarray, np.ndarray]:
        import base64

        assert self._proc.stdin is not None and self._proc.stdout is not None
        req = {
            "preset": preset,
            "params": params,
            "pose": pose,
            "quality": quality,
            "surface": surface,
        }
        self._proc.stdin.write(json.dumps(req) + "\n")
        self._proc.stdin.flush()
        line = self._proc.stdout.readline()
        if not line:
            err = self._proc.stderr.read() if self._proc.stderr else ""
            raise RuntimeError(f"rusty_human_proxy --serve exited unexpectedly: {err}")
        resp = json.loads(line)
        if not resp.get("ok"):
            raise RuntimeError(f"rusty_human_proxy eval error: {resp.get('error')}")
        V = np.frombuffer(base64.b64decode(resp["verts_b64"]), dtype=np.float32).reshape(-1, 3).astype(np.float64)
        F = np.frombuffer(base64.b64decode(resp["faces_b64"]), dtype=np.uint32).reshape(-1, 3).astype(np.int32)
        return V, F

    def close(self) -> None:
        try:
            if self._proc.stdin:
                self._proc.stdin.write('{"cmd":"quit"}\n')
                self._proc.stdin.flush()
                self._proc.stdin.close()
        except Exception:
            pass
        try:
            self._proc.wait(timeout=3)
        except Exception:
            self._proc.kill()

    def __enter__(self) -> "_RustyHumanEvalServer":
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()


def fit_rusty_human_to_portrait(
    char_dir: Path,
    *,
    source_path: Path | None = None,
    write_config: bool = True,
    rusty_human_dir: Path | None = None,
) -> dict[str, Any]:
    """Optimize `orbit/rusty_human.json` pose, body proportions, and garment/boot volume directly to `source.png`."""
    import os
    import sys

    t0 = time.monotonic()
    char_dir = Path(char_dir)
    src_path = Path(source_path) if source_path is not None else (char_dir / "source.png")
    if not src_path.is_file():
        raise FileNotFoundError(f"Portrait source image not found at {src_path}")

    rh_dir = Path(rusty_human_dir or os.environ.get("RUSTY_HUMAN_DIR") or DEFAULT_RUSTY_HUMAN_DIR).resolve()
    cfg_path = char_dir / RUSTY_HUMAN_CONFIG_REL
    if cfg_path.is_file():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    else:
        cfg = {
            "schema": "puppet-rusty-human/1",
            "enabled": True,
            "preset": "mpfb-wayfarer",
            "quality": "medium",
            "mannequin_surface": "mannequin",
            "proxy_surface": "styled",
            "params": {},
            "pose": {"name": "Portrait", "portrait": {}},
        }
    cfg["enabled"] = True
    preset = str(cfg.get("preset") or "mpfb-wayfarer")
    surface = str(cfg.get("proxy_surface") or "styled")
    params: dict[str, Any] = dict(cfg.get("params") or {})
    raw_pose = cfg.get("pose")
    if isinstance(raw_pose, dict):
        pose: dict[str, Any] = json.loads(json.dumps(raw_pose))
        if not isinstance(pose.get("portrait"), dict):
            pose["portrait"] = {}
        pose.setdefault("name", "Portrait")
    else:
        pose = {"name": "Portrait", "portrait": {}}

    # Downsample source portrait mask to ~240px tall for fast, sharp IoU scoring
    _, full_fg, full_bbox = extract_portrait_mask(src_path)
    full_h, full_w = full_fg.shape
    fit_h = min(240, full_h)
    scale = fit_h / float(full_h)
    fit_w = max(64, int(round(full_w * scale)))
    fg_small = np.asarray(
        Image.fromarray((full_fg.astype(np.uint8) * 255), "L").resize((fit_w, fit_h), Image.NEAREST),
        dtype=np.uint8,
    ) >= 128
    ys, xs = np.nonzero(fg_small)
    small_bbox = (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))

    def _get(key: str) -> Any:
        if key.startswith("pose.portrait."):
            return pose["portrait"].get(key.split(".")[-1])
        return params.get(key)

    def _set(key: str, val: Any) -> None:
        if key.startswith("pose.portrait."):
            pose["portrait"][key.split(".")[-1]] = val
        else:
            params[key] = val

    changed_map: dict[str, tuple[Any, Any]] = {}
    with _RustyHumanEvalServer(rh_dir) as srv:
        def score_current() -> float:
            V, F = srv.eval_mesh(preset, params, pose, quality="low", surface=surface)
            m = _project_front_ortho_mask(V, F, fit_w, fit_h, small_bbox)
            inter = int(np.count_nonzero(fg_small & m))
            union = int(np.count_nonzero(fg_small | m))
            return inter / max(union, 1)

        iou_before = score_current()
        best_iou = iou_before

        # Pass 1: coarse pose lock (straighten bent elbows + arm/leg spread + limb lengths)
        # followed by body build & garment/boot volume, then Pass 2 refinement!
        coarse_grid: list[tuple[str, list[float]]] = [
            ("pose.portrait.elbowFlex", [-32.0, -24.0, -16.0, -8.0, 0.0]),
            ("pose.portrait.arms", [-20.0, -16.0, -13.0, -10.0, -7.0, -4.0]),
            ("pose.portrait.forearms", [-10.0, -6.0, -3.0, 0.0, 4.0, 8.0]),
            ("pose.portrait.armPitch", [-14.0, -8.0, -4.0, 0.0, 6.0]),
            ("pose.portrait.legs", [-8.0, -5.0, -2.0, 0.0, 3.0]),
            ("frame.armLength", [0.96, 1.00, 1.04, 1.08, 1.12]),
            ("frame.legLength", [0.94, 0.98, 1.02, 1.06]),
            ("frame.torsoLength", [0.95, 1.00, 1.05]),
            ("outfit.fullness", [0.40, 0.65, 0.90, 1.15, 1.40]),
            ("outfit.fit", [0.35, 0.55, 0.72, 0.88]),
            ("outfit.bootHeight", [0.72, 0.84, 0.96, 1.08]),
            ("outfit.bootCuffHeight", [0.18, 0.26, 0.34, 0.38]),
            ("outfit.bootFlare", [0.45, 0.70, 0.95, 1.15, 1.25]),
            ("body.fat", [0.16, 0.28, 0.40, 0.52]),
            ("body.muscle", [0.25, 0.40, 0.55]),
            ("body.shoulderWidth", [0.88, 0.96, 1.04, 1.12]),
            ("body.shoulderSlope", [0.35, 0.52, 0.68, 0.82]),
            ("body.chestWidth", [0.90, 0.98, 1.06, 1.14]),
            ("body.waistWidth", [0.84, 0.92, 1.00, 1.08]),
            ("body.hipWidth", [0.94, 1.02, 1.10, 1.15]),
            ("body.armGirth", [0.94, 1.02, 1.10, 1.15]),
            ("body.legGirth", [0.94, 1.02, 1.10, 1.15]),
            ("frame.headSize", [0.94, 1.00, 1.06, 1.12]),
            ("style.hairVolume", [0.20, 0.35, 0.50, 0.65]),
        ]

        def run_grid(grid: list[tuple[str, list[float]]], min_gain: float = 0.0005) -> None:
            nonlocal best_iou
            for key, vals in grid:
                orig = _get(key)
                best_val = orig
                local_best = best_iou
                for v in vals:
                    _set(key, v)
                    sc = score_current()
                    if sc > local_best + min_gain:
                        local_best = sc
                        best_val = v
                if best_val != orig:
                    _set(key, best_val)
                    best_iou = local_best
                    first_orig = changed_map[key][0] if key in changed_map else orig
                    changed_map[key] = (first_orig, best_val)
                else:
                    if orig is None:
                        if key.startswith("pose.portrait."):
                            pose["portrait"].pop(key.split(".")[-1], None)
                        else:
                            params.pop(key, None)
                    else:
                        _set(key, orig)

        run_grid(coarse_grid, min_gain=0.0005)

        # Pass 2: fine local polish around best pose & silhouette handles
        fine_specs = [
            ("pose.portrait.elbowFlex", 4.0, -40.0, 20.0),
            ("pose.portrait.arms", 1.5, -24.0, 6.0),
            ("pose.portrait.forearms", 2.0, -16.0, 16.0),
            ("pose.portrait.armPitch", 3.0, -25.0, 20.0),
            ("pose.portrait.legs", 1.5, -12.0, 12.0),
            ("outfit.fullness", 0.10, 0.0, 1.5),
            ("outfit.fit", 0.08, 0.0, 1.0),
            ("outfit.bootHeight", 0.05, 0.55, 1.22),
            ("outfit.bootFlare", 0.10, 0.0, 1.25),
            ("body.shoulderWidth", 0.03, 0.82, 1.18),
            ("body.waistWidth", 0.03, 0.82, 1.18),
            ("body.hipWidth", 0.03, 0.85, 1.15),
            ("body.armGirth", 0.03, 0.85, 1.15),
            ("body.legGirth", 0.03, 0.85, 1.15),
            ("body.fat", 0.05, 0.0, 1.0),
        ]
        fine_grid: list[tuple[str, list[float]]] = []
        for key, step, lo, hi in fine_specs:
            cur = _get(key)
            if cur is None:
                continue
            cur_f = float(cur)
            cands = sorted({round(max(lo, min(hi, cur_f + d * step)), 4) for d in (-2, -1, 1, 2)})
            fine_grid.append((key, cands))
        run_grid(fine_grid, min_gain=0.0003)

        # Evaluate final high-res diagnostic overlay
        V_fin, F_fin = srv.eval_mesh(preset, params, pose, quality=str(cfg.get("quality") or "medium"), surface=surface)

    changed_list = [f"{k}={v[1]}" for k, v in changed_map.items()]
    vdir = char_dir / ORBIT_DIR / VDTM_DIR
    check_info = render_source_fit_check(
        V_fin,
        F_fin,
        src_path,
        vdir / "source_fit_check.png",
        iou_before=iou_before,
        changed=changed_list,
    )

    cfg["params"] = params
    cfg["pose"] = pose
    cfg["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    if write_config:
        cfg_path.parent.mkdir(parents=True, exist_ok=True)
        cfg_path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")

    elapsed = round(time.monotonic() - t0, 2)
    print(
        f"\n[rusty-human-fit] {char_dir.name}: front source.png IoU {iou_before:.4f} -> "
        f"{check_info['front_source_iou']:.4f} ({len(changed_list)} handles adjusted in {elapsed:.1f}s)",
        file=sys.stderr,
    )
    for k, (old_v, new_v) in changed_map.items():
        print(f"  {k}: {old_v} -> {new_v}", file=sys.stderr)
    return {
        "status": "ok",
        "config_path": str(cfg_path),
        "iou_before": round(iou_before, 4),
        "front_source_iou": check_info["front_source_iou"],
        "band_ratios": check_info["band_ratios"],
        "source_fit_check_png": check_info["source_fit_check_png"],
        "changed": changed_list,
        "seconds": elapsed,
    }


def generate_rusty_human_proxy(
    char_dir: Path,
    *,
    preset: str | None = None,
    params_path: Path | None = None,
    set_overrides: list[str] | None = None,
    pose: str | None = None,
    quality: str | None = None,
    surface: str | None = None,
    solidify: bool = True,
    fit_source: bool = False,
    bank_dir: Path | None = None,
    rusty_human_dir: Path | None = None,
) -> dict[str, Any]:
    """Generate a VDTM proxy mesh & `parametric_parts.json` via the `rusty-human` (MPFB2) backend.

    When `orbit/rusty_human.json` has `"enabled": true`, automatically loads its `preset`, `quality`,
    `proxy_surface`, `params`, and `pose` unless overridden on the CLI. Pass `fit_source=True` to
    auto-fit body proportions, boot cuffs, garment fullness, and arm/elbow stance directly to
    `source.png` before building the proxy.

    Bakes 8-weight posed geometry via `snapshot(human, true)`, solidifies `DoubleSide` thin shells
    for single-sided backface culling, and emits exact canonical joints, 6 analytic sockets, and
    per-triangle part tags (`body`, `head`, `hand_r`, `hand_l`) compatible with `OrbitVDTMProxy`
    and `export_rvdtm` (zero wrist slicing, zero alignment drift).
    """
    import os
    import sys

    t0 = time.monotonic()
    char_dir = Path(char_dir)
    source_fit_rec: dict[str, Any] | None = None
    if fit_source and (char_dir / "source.png").is_file():
        source_fit_rec = fit_rusty_human_to_portrait(
            char_dir,
            write_config=True,
            rusty_human_dir=rusty_human_dir,
        )
    rh_cfg = load_rusty_human_config(char_dir)
    if params_path is None and rh_cfg is not None:
        params_path = char_dir / RUSTY_HUMAN_CONFIG_REL
    eff_preset = preset or (str(rh_cfg.get("preset")) if rh_cfg and rh_cfg.get("preset") else "mpfb-wayfarer")
    eff_quality = quality or (str(rh_cfg.get("quality")) if rh_cfg and rh_cfg.get("quality") else "medium")
    eff_surface = surface or (
        str(rh_cfg.get("proxy_surface") or rh_cfg.get("surface_mode"))
        if rh_cfg and (rh_cfg.get("proxy_surface") or rh_cfg.get("surface_mode"))
        else "styled"
    )
    eff_pose = pose if pose is not None else (None if (rh_cfg and rh_cfg.get("pose")) else "portrait")

    rh_dir = Path(rusty_human_dir or os.environ.get("RUSTY_HUMAN_DIR") or DEFAULT_RUSTY_HUMAN_DIR).resolve()
    if not (rh_dir / "src" / "core" / "index.ts").is_file():
        raise FileNotFoundError(
            f"rusty-human repo not found at {rh_dir}; set RUSTY_HUMAN_DIR or clone rusty-human there."
        )
    node = shutil.which("node")
    if not node:
        raise RuntimeError("`node` not found on PATH; required for rusty-human proxy generation.")

    vdir = char_dir / ORBIT_DIR / VDTM_DIR
    vdir.mkdir(parents=True, exist_ok=True)
    proxy_glb = vdir / "proxy.glb"
    parts_json = vdir / "parametric_parts.json"
    params_file = vdir / "proxy_params.json"
    mannequin_path = char_dir / ORBIT_DIR / "guide" / "mannequin.json"

    cmd = [
        node,
        "--import",
        "tsx",
        str(RUSTY_HUMAN_SCRIPT_PATH),
        "--preset",
        str(eff_preset),
        "--quality",
        str(eff_quality),
        "--surface",
        str(eff_surface),
        "--out",
        str(proxy_glb),
        "--parts-out",
        str(parts_json),
    ]
    if eff_pose is not None:
        cmd.extend(["--pose", str(eff_pose)])
    if mannequin_path.is_file() and rh_cfg is None:
        cmd.extend(["--mannequin", str(mannequin_path)])
    if params_path is not None and Path(params_path).is_file():
        cmd.extend(["--params", str(params_path)])
    if not solidify:
        cmd.append("--no-solidify")
    flat_sets: list[str] = []
    for item in set_overrides or []:
        for tok in str(item).split(","):
            tok = tok.strip()
            if tok:
                cmd.extend(["--set", tok])
                flat_sets.append(tok)

    env = dict(os.environ)
    env["RUSTY_HUMAN_DIR"] = str(rh_dir)
    proc = subprocess.run(cmd, cwd=str(rh_dir), env=env, check=True, capture_output=True, text=True)
    build_info = json.loads(proc.stdout.strip().splitlines()[-1])

    V_rest, F_rest = load_glb_trimesh(proxy_glb, weld_tol=0.0)
    b_dir = bank_dir or (char_dir / ORBIT_DIR / "bank")
    has_bank = (b_dir / "manifest.json").is_file() and (char_dir / ORBIT_DIR / "guide" / "cameras.json").is_file()

    mean_iou: float | None = None
    per_view_iou: dict[str, float] = {}
    fit_check_png = vdir / "parametric_fit_check.png"
    if has_bank:
        views = _load_fit_views(char_dir, bank_dir=b_dir, n_views=8, fit_res=144)
        hi_iou, hi_ious = _score_mesh_views(V_rest, F_rest, views, 144)
        mean_iou = round(hi_iou, 4)
        per_view_iou = {
            f"f{f:02d}_{int(round(az))}deg": round(float(v), 4)
            for (f, az, _, _), v in zip(views, hi_ious)
        }
        render_parametric_fit_check(
            V_rest,
            F_rest,
            char_dir,
            fit_check_png,
            bank_dir=b_dir,
            iou_before=mean_iou,
            iou_after=mean_iou,
            changed=None,
        )

    front_source_iou: float | None = None
    source_fit_png = vdir / "source_fit_check.png"
    src_img = char_dir / "source.png"
    if src_img.is_file():
        sf = render_source_fit_check(
            V_rest,
            F_rest,
            src_img,
            source_fit_png,
            iou_before=source_fit_rec["iou_before"] if source_fit_rec else None,
            changed=source_fit_rec["changed"] if source_fit_rec else None,
        )
        front_source_iou = sf["front_source_iou"]

    align_info = {
        "mode": "rusty-human",
        "preset": eff_preset,
        "quality": eff_quality,
        "surface": eff_surface,
        "scale": 1.0,
        "yaw_deg": 0.0,
        "translation": [0.0, 0.0, 0.0],
        "drift_mm": 0.0,
        "mean_iou": mean_iou,
        "front_source_iou": front_source_iou,
    }
    np.savez(vdir / "aligned_mesh.npz", verts=V_rest.astype(np.float32), faces=F_rest.astype(np.int32))
    (vdir / "aligned_mesh.json").write_text(json.dumps(align_info, indent=2) + "\n")

    set_str = " ".join(f"--set {s}" for s in flat_sets)
    pose_flag = f" --pose {eff_pose}" if eff_pose else ""
    edit_cmd = (
        f"puppet-studio orbit vdtm-proxy {char_dir} --parametric --backend rusty-human "
        f"--preset {eff_preset}{pose_flag} --quality {eff_quality} --surface {eff_surface}"
        + (f" {set_str}" if set_str else "")
    )
    parts_doc = json.loads(parts_json.read_text())
    params_doc = {
        "spec": "rusty-human-proxy-params/1",
        "backend": "rusty-human",
        "preset": eff_preset,
        "pose": parts_doc.get("pose", eff_pose or "portrait"),
        "quality": eff_quality,
        "surface": eff_surface,
        "mean_iou": mean_iou,
        "per_view_iou": per_view_iou,
        "params": parts_doc.get("sliders", {}),
        "overrides": flat_sets,
        "edit_command": edit_cmd,
    }
    params_file.write_text(json.dumps(params_doc, indent=2) + "\n")

    elapsed = round(time.monotonic() - t0, 2)
    rec = {
        "status": "ok",
        "mode": "rusty-human",
        "preset": eff_preset,
        "pose": parts_doc.get("pose", eff_pose or "portrait"),
        "quality": eff_quality,
        "surface": eff_surface,
        "proxy_glb": str(proxy_glb),
        "parts_json": str(parts_json),
        "params_json": str(params_file),
        "fit_check_png": str(fit_check_png) if fit_check_png.is_file() else None,
        "source_fit_check_png": str(source_fit_png) if source_fit_png.is_file() else None,
        "verts": int(build_info["verts"]),
        "tris": int(build_info["tris"]),
        "part_tris": build_info.get("part_tris"),
        "height_m": build_info.get("height_m"),
        "mean_iou": mean_iou,
        "front_source_iou": front_source_iou,
        "seconds": elapsed,
        "edit_command": edit_cmd,
    }
    (vdir / "proxy.json").write_text(json.dumps(rec, indent=2) + "\n")

    print(
        f"\n[rusty-human-proxy] {char_dir.name} ({eff_preset}, {eff_quality}/{eff_surface}): "
        f"{rec['verts']} verts, {rec['tris']} tris ({elapsed:.2f}s)",
        file=sys.stderr,
    )
    if mean_iou is not None:
        print(f"  8-view silhouette IoU: {mean_iou:.4f}", file=sys.stderr)
    print(f"  Hand-edit line:\n    {edit_cmd}\n", file=sys.stderr)
    return rec


def _compute_mesh_normals(V: np.ndarray, F: np.ndarray) -> np.ndarray:
    e1 = V[F[:, 1]] - V[F[:, 0]]
    e2 = V[F[:, 2]] - V[F[:, 0]]
    fn = np.cross(e1, e2)
    N = np.zeros_like(V, dtype=np.float64)
    for k in range(3):
        np.add.at(N, F[:, k], fn)
    return N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-8)


def _render_mesh_shaded_depth(
    V: np.ndarray,
    F: np.ndarray,
    N: np.ndarray,
    cam: dict[str, Any],
    size: int,
    *,
    backdrop: tuple[int, int, int] = (48, 52, 59),
    lighting: str = "even",
) -> tuple[np.ndarray, np.ndarray]:
    from . import orbit_guide as og
    from .orbit_vdtm import rasterize_gbuffer

    zb, tri, bary = rasterize_gbuffer(V, F, cam, size, cull_backface=True)
    ys, xs = np.nonzero(tri >= 0)
    shaded = np.tile(np.array(backdrop, dtype=np.float32), (size, size, 1))
    depth = np.zeros((size, size), dtype=np.uint8)
    if len(ys) > 0:
        faces = F[tri[ys, xs]]
        n = (N[faces] * bary[ys, xs][..., None]).sum(axis=1)
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-8)
        lum = np.asarray(og._shade_normals(
            n[:, 0].astype(np.float32), n[:, 1].astype(np.float32), n[:, 2].astype(np.float32), cam, lighting,
        ))
        shaded[ys, xs] = lum[:, None] * 255.0
        d_norm = np.clip((zb[ys, xs] + og.DEPTH_HALF_RANGE_M) / (2.0 * og.DEPTH_HALF_RANGE_M), 0.0, 1.0)
        depth[ys, xs] = np.rint(40.0 + 215.0 * d_norm).clip(40, 255).astype(np.uint8)
    return np.rint(shaded).clip(0, 255).astype(np.uint8), depth


def _build_rusty_human_mannequin_mesh(
    char_dir: Path,
    cfg: dict[str, Any],
    *,
    rusty_human_dir: Path | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any], Path]:
    import os

    rh_dir = Path(rusty_human_dir or os.environ.get("RUSTY_HUMAN_DIR") or DEFAULT_RUSTY_HUMAN_DIR).resolve()
    node = shutil.which("node")
    if not node:
        raise RuntimeError("`node` not found on PATH; required for rusty-human mannequin guide.")
    guide_dir = Path(char_dir) / ORBIT_DIR / "guide"
    guide_dir.mkdir(parents=True, exist_ok=True)
    mq_glb = guide_dir / "mannequin.glb"
    mq_parts = guide_dir / "mannequin_parts.json"
    cfg_path = Path(char_dir) / RUSTY_HUMAN_CONFIG_REL
    surface = str(cfg.get("mannequin_surface") or "mannequin")
    preset = str(cfg.get("preset") or "mpfb-wayfarer")

    cmd = [
        node,
        "--import",
        "tsx",
        str(RUSTY_HUMAN_SCRIPT_PATH),
        "--preset",
        preset,
        "--quality",
        "low",
        "--surface",
        surface,
        "--params",
        str(cfg_path),
        "--out",
        str(mq_glb),
        "--parts-out",
        str(mq_parts),
    ]
    env = dict(os.environ)
    env["RUSTY_HUMAN_DIR"] = str(rh_dir)
    subprocess.run(cmd, cwd=str(rh_dir), env=env, check=True, capture_output=True, text=True)
    V, F = load_glb_trimesh(mq_glb, weld_tol=0.0)
    N = _compute_mesh_normals(V, F)
    parts_doc = json.loads(mq_parts.read_text(encoding="utf-8"))
    return V, F, N, parts_doc, mq_glb


def build_rusty_human_mannequin(
    char_dir: Path,
    *,
    pitch_deg: float = 25.0,
    frames: int = 73,
    size: int = 1088,
    fill_frac: float = 0.84,
    rusty_human_dir: Path | None = None,
) -> dict[str, Any]:
    """Write `orbit/guide/mannequin.json`, `mannequin_gate.json`, and `mannequin_check.png` from `rusty-human`."""
    from . import mannequin as mq_mod

    char_dir = Path(char_dir)
    cfg = load_rusty_human_config(char_dir)
    if cfg is None:
        raise RuntimeError(f"Rusty Human is not enabled in {char_dir / RUSTY_HUMAN_CONFIG_REL}")

    V, F, N, parts_doc, mq_glb = _build_rusty_human_mannequin_mesh(char_dir, cfg, rusty_human_dir=rusty_human_dir)
    joints = parts_doc["joints"]
    height_m = float(V[:, 1].max() - V[:, 1].min())
    preset = str(cfg.get("preset") or "mpfb-wayfarer")
    surface = str(cfg.get("mannequin_surface") or "mannequin")

    doc = {
        "spec": "puppet-mannequin/1",
        "archetype": "humanoid",
        "source": f"rusty-human:{preset}",
        "surface": surface,
        "height_m": round(height_m, 4),
        "hands": "open",
        "framing": {
            "pitch_deg": float(pitch_deg),
            "frames": int(frames),
            "size": int(size),
            "path": "level",
            "lighting": "even",
            "fill_frac": float(fill_frac),
        },
        "joints": {k: [round(float(x), 5) for x in v] for k, v in joints.items()},
        "primitives": [],
    }
    guide_dir = char_dir / ORBIT_DIR / "guide"
    m_path = guide_dir / "mannequin.json"
    m_path.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")

    target = [0.0, round(0.5 * float(V[:, 1].min() + V[:, 1].max()), 6), 0.0]
    ortho_scale = round(height_m / max(float(fill_frac), 0.4), 6)

    # Render 4-view mannequin gate sheet (front, 3/4, side, back) + check clipping
    check_res = 256
    panels = []
    clipped = 0
    for az in (0.0, -45.0, -90.0, -180.0):
        cam = mq_mod.make_ortho_camera(az, float(pitch_deg), np.array(target, dtype=np.float64), ortho_scale)
        sh, dp = _render_mesh_shaded_depth(V, F, N, cam, check_res)
        fg = dp > 0
        clipped += int(fg[0, :].sum() + fg[-1, :].sum() + fg[:, 0].sum() + fg[:, -1].sum())
        panels.append(Image.fromarray(sh, "RGB"))
    strip = Image.new("RGB", (check_res * 4, check_res), (24, 26, 32))
    for i, p in enumerate(panels):
        strip.paste(p, (i * check_res, 0))
    strip.save(guide_dir / "mannequin_check.png")

    gate = {
        "gate": "pass" if clipped == 0 else "warn",
        "source": f"rusty-human:{preset}",
        "surface": surface,
        "verts": int(len(V)),
        "tris": int(len(F)),
        "clipped_pixels": int(clipped),
        "pitch_deg": float(pitch_deg),
        "height_m": round(height_m, 4),
    }
    (guide_dir / "mannequin_gate.json").write_text(json.dumps(gate, indent=2) + "\n", encoding="utf-8")
    return {
        "status": "ok",
        "mannequin": str(m_path),
        "mannequin_glb": str(mq_glb),
        "gate": gate,
    }


def render_rusty_human_guide(
    char_dir: Path,
    *,
    frames_override: int | None = None,
    size_override: int | None = None,
    pitch_deg: float | None = None,
    backdrop: tuple[int, int, int] = (48, 52, 59),
    encode_video: bool = True,
    front_painting: Path | None = None,
    rusty_human_dir: Path | None = None,
) -> dict[str, Any]:
    """Render full calibrated 73-frame `shaded.mp4`, `depth.mp4`, `cameras.json`, and `guide.json` from `rusty-human` mannequin mode."""
    import hashlib
    import math
    from . import mannequin as mq_mod
    from . import orbit_guide as og

    char_dir = Path(char_dir)
    cfg = load_rusty_human_config(char_dir)
    if cfg is None:
        raise RuntimeError(f"Rusty Human is not enabled in {char_dir / RUSTY_HUMAN_CONFIG_REL}")

    guide_dir = char_dir / ORBIT_DIR / "guide"
    m_path = guide_dir / "mannequin.json"
    prev_fr = {}
    if m_path.is_file():
        try:
            prev_fr = json.loads(m_path.read_text(encoding="utf-8")).get("framing") or {}
        except Exception:
            prev_fr = {}
    eff_pitch = float(pitch_deg if pitch_deg is not None else prev_fr.get("pitch_deg", 25.0))
    eff_frames = int(frames_override or prev_fr.get("frames", 73))
    eff_size = int(size_override or prev_fr.get("size", 1088))
    fill_frac = float(prev_fr.get("fill_frac", 0.84))

    build_rusty_human_mannequin(
        char_dir,
        pitch_deg=eff_pitch,
        frames=eff_frames,
        size=eff_size,
        fill_frac=fill_frac,
        rusty_human_dir=rusty_human_dir,
    )
    mq_glb = guide_dir / "mannequin.glb"
    V, F = load_glb_trimesh(mq_glb, weld_tol=0.0)
    N = _compute_mesh_normals(V, F)
    mq_doc = json.loads(m_path.read_text(encoding="utf-8"))
    joints = mq_doc["joints"]
    fig_h = float(V[:, 1].max() - V[:, 1].min())
    target = np.array([0.0, 0.5 * float(V[:, 1].min() + V[:, 1].max()), 0.0], dtype=np.float64)
    ortho_scale = fig_h / max(fill_frac, 0.4)

    shaded_dir = guide_dir / "shaded"
    depth_dir = guide_dir / "depth"
    shaded_dir.mkdir(parents=True, exist_ok=True)
    depth_dir.mkdir(parents=True, exist_ok=True)

    cams: list[dict[str, Any]] = []
    for f in range(eff_frames):
        u = f * 72.0 / max(1, eff_frames - 1)
        az = -5.0 * u
        el = eff_pitch
        cam = mq_mod.make_ortho_camera(az, el, target, ortho_scale)
        cam["frame"] = f
        sh, dp = _render_mesh_shaded_depth(V, F, N, cam, eff_size, backdrop=backdrop, lighting="even")
        Image.fromarray(sh, "RGB").save(shaded_dir / f"{f:03d}.png")
        Image.fromarray(dp, "L").save(depth_dir / f"{f:03d}.png")
        cams.append(cam)

    if encode_video:
        og._encode_lossless_mp4(shaded_dir, guide_dir / "shaded.mp4")
        og._encode_lossless_mp4(depth_dir, guide_dir / "depth.mp4")

    refs: dict[str, str] = {}
    front = front_painting or next(
        (p for p in (char_dir / "source.png", guide_dir / "ref_front.png") if p.is_file()),
        None,
    )
    if front is not None and front.is_file():
        refs["front"] = og.prepare_reference_painting(
            front,
            guide_dir / "ref_front.png",
            size=eff_size,
            backdrop=backdrop,
            match_depth=depth_dir / "000.png",
        ).name

    preset = str(cfg.get("preset") or "mpfb-wayfarer")
    surface = str(cfg.get("mannequin_surface") or "mannequin")
    cameras_doc = {
        "spec": "puppet-orbit-guide/1",
        "rig": "humanoid",
        "mannequin_source": f"rusty-human:{preset}",
        "mannequin_surface": surface,
        "archetype": "humanoid",
        "size": eff_size,
        "frames": eff_frames,
        "path": "level",
        "pitch_deg": eff_pitch,
        "lighting": "even",
        "hands": "open",
        "backdrop": list(backdrop),
        "figure_height_m": round(fig_h, 5),
        "target": [round(float(x), 6) for x in target],
        "ortho_scale": round(float(ortho_scale), 6),
        "joints_m": joints,
        "refs": refs,
        "cameras": cams,
    }
    (guide_dir / "cameras.json").write_text(json.dumps(cameras_doc, indent=2) + "\n", encoding="utf-8")
    mq_mod._write_guide_check(guide_dir, cameras_doc, {k: np.asarray(v, dtype=np.float64) for k, v in joints.items()}, cams)

    sha = hashlib.sha256((guide_dir / "cameras.json").read_bytes()).hexdigest()[:16]
    summary = {
        "status": "ok",
        "source": f"rusty-human:{preset}",
        "surface": surface,
        "guide_dir": str(guide_dir),
        "mannequin": str(m_path),
        "frames": eff_frames,
        "size": eff_size,
        "pitch_deg": eff_pitch,
        "path": "level",
        "lighting": "even",
        "hands": "open",
        "refs": refs,
        "guide_sha": sha,
    }
    (guide_dir / "guide.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary
