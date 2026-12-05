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


def generate_rusty_human_proxy(
    char_dir: Path,
    *,
    preset: str = "mpfb-wayfarer",
    params_path: Path | None = None,
    set_overrides: list[str] | None = None,
    pose: str = "portrait",
    quality: str = "medium",
    surface: str = "styled",
    solidify: bool = True,
    bank_dir: Path | None = None,
    rusty_human_dir: Path | None = None,
) -> dict[str, Any]:
    """Generate a VDTM proxy mesh & `parametric_parts.json` via the `rusty-human` (MPFB2) backend.

    Bakes 8-weight posed geometry via `snapshot(human, true)`, solidifies `DoubleSide` thin shells
    for single-sided backface culling, and emits exact canonical joints, 6 analytic sockets, and
    per-triangle part tags (`body`, `head`, `hand_r`, `hand_l`) compatible with `OrbitVDTMProxy`
    and `export_rvdtm` (zero wrist slicing, zero alignment drift).
    """
    import os
    import sys

    t0 = time.monotonic()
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
        str(preset),
        "--pose",
        str(pose),
        "--quality",
        str(quality),
        "--surface",
        str(surface),
        "--out",
        str(proxy_glb),
        "--parts-out",
        str(parts_json),
    ]
    if mannequin_path.is_file():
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

    align_info = {
        "mode": "rusty-human",
        "preset": preset,
        "quality": quality,
        "surface": surface,
        "scale": 1.0,
        "yaw_deg": 0.0,
        "translation": [0.0, 0.0, 0.0],
        "drift_mm": 0.0,
        "mean_iou": mean_iou,
    }
    np.savez(vdir / "aligned_mesh.npz", verts=V_rest.astype(np.float32), faces=F_rest.astype(np.int32))
    (vdir / "aligned_mesh.json").write_text(json.dumps(align_info, indent=2) + "\n")

    set_str = " ".join(f"--set {s}" for s in flat_sets)
    edit_cmd = (
        f"puppet-studio orbit vdtm-proxy {char_dir} --parametric --backend rusty-human "
        f"--preset {preset} --pose {pose} --quality {quality} --surface {surface}"
        + (f" {set_str}" if set_str else "")
    )
    parts_doc = json.loads(parts_json.read_text())
    params_doc = {
        "spec": "rusty-human-proxy-params/1",
        "backend": "rusty-human",
        "preset": preset,
        "pose": pose,
        "quality": quality,
        "surface": surface,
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
        "preset": preset,
        "pose": pose,
        "quality": quality,
        "surface": surface,
        "proxy_glb": str(proxy_glb),
        "parts_json": str(parts_json),
        "params_json": str(params_file),
        "fit_check_png": str(fit_check_png) if fit_check_png.is_file() else None,
        "verts": int(build_info["verts"]),
        "tris": int(build_info["tris"]),
        "part_tris": build_info.get("part_tris"),
        "height_m": build_info.get("height_m"),
        "mean_iou": mean_iou,
        "seconds": elapsed,
        "edit_command": edit_cmd,
    }
    (vdir / "proxy.json").write_text(json.dumps(rec, indent=2) + "\n")

    print(
        f"\n[rusty-human-proxy] {char_dir.name} ({preset}, {quality}/{surface}): "
        f"{rec['verts']} verts, {rec['tris']} tris ({elapsed:.2f}s)",
        file=sys.stderr,
    )
    if mean_iou is not None:
        print(f"  8-view silhouette IoU: {mean_iou:.4f}", file=sys.stderr)
    print(f"  Hand-edit line:\n    {edit_cmd}\n", file=sys.stderr)
    return rec
