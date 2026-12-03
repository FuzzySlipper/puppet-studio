"""Rig descriptions for Bone-Local VDTM (`orbit_vdtm.py`).

A rig says which bones a character has, how they hang together, where each bone's capsule sits
on the rest joints, how skin weights are found, and how its clips pose it. `humanoid` is the
original 14-bone biped and delegates to the code in `orbit_vdtm.py` and `orbit_bake.py`
unchanged. `winged_biped` is the same skeleton with capsule radii fitted to the mesh, for bulky
bodies whose wings and horns are not limbs. `quadruped` is a four-legged body of 23 bones: four per leg (upper, lower, foot, paw), a
two-link tail, a jaw, and the head kept at bone index 3, which the face layer keys on.

Non-humanoid characters have no 2D puppet stage, so this module also draws their orbit guide
mannequin, paints a reference over it, and cuts the orbit frames into a bank of plain cutouts.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import shutil
from typing import Any

import numpy as np
from PIL import Image
from scipy import sparse
from scipy.sparse.linalg import spsolve

RIG_IDS = ("humanoid", "winged_biped", "quadruped")


def _rot_x(deg: float) -> np.ndarray:
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)


def _rot_y(deg: float) -> np.ndarray:
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def _smooth(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return t * t * (3.0 - 2.0 * t)


def _bump(u: float, start: float, peak: float, end: float) -> float:
    """0 at `start`, 1 at `peak`, 0 at `end`, eased both ways."""
    if u <= start or u >= end:
        return 0.0
    return _smooth((u - start) / (peak - start)) if u < peak else _smooth((end - u) / (end - peak))


def rigid_to_dual_quats(R: np.ndarray, t: np.ndarray, parents: tuple[int, ...]) -> tuple[np.ndarray, np.ndarray]:
    """Per-bone rest-to-posed `(R, t)` as dual quaternions `(qr, qd)`, hemispheres aligned parent to child."""
    from .orbit_vdtm import _mat_to_quat

    n = len(R)
    qr = np.empty((n, 4), dtype=np.float64)
    qd = np.empty((n, 4), dtype=np.float64)
    for i in range(n):
        w, x, y, z = q = _mat_to_quat(R[i])
        tx, ty, tz = t[i]
        qr[i] = q
        qd[i] = (
            0.5 * (-tx * x - ty * y - tz * z),
            0.5 * (tx * w + ty * z - tz * y),
            0.5 * (-tx * z + ty * w + tz * x),
            0.5 * (tx * y - ty * x + tz * w),
        )
    for bi, par in enumerate(parents):
        if par >= 0 and float(np.dot(qr[bi], qr[par])) < 0.0:
            qr[bi] = -qr[bi]
            qd[bi] = -qd[bi]
    return qr, qd


def segment_distances(V: np.ndarray, segs: list[tuple[np.ndarray, np.ndarray, float]]) -> np.ndarray:
    """Distance in metres from every vertex to every bone segment, `(verts, bones)`."""
    out = np.empty((len(V), len(segs)), dtype=np.float64)
    for bi, (a, b, _) in enumerate(segs):
        ab = b - a
        t = np.clip(((V - a) @ ab) / max(float(ab @ ab), 1e-8), 0.0, 1.0)
        out[:, bi] = np.linalg.norm(V - (a + t[:, None] * ab), axis=1)
    return out


def fit_radii(
    V: np.ndarray,
    segs: list[tuple[np.ndarray, np.ndarray, float]],
    *,
    quantile: float = 0.6,
    lo: float = 0.7,
    hi: float = 2.6,
    rounds: int = 2,
) -> list[tuple[np.ndarray, np.ndarray, float]]:
    """Resize each capsule to the mesh it actually sits in.

    A mannequin's radii describe a lean figure. On a bulky torso they leave most of the surface
    several radii from any bone, which the weight prior then treats as far-away geometry. Each
    bone takes the `quantile` distance of the vertices nearest to it, kept within `lo..hi` of
    its mannequin radius so wings and capes cannot inflate a capsule to swallow them.
    """
    dist = segment_distances(V, segs)
    fitted = [r for _, _, r in segs]
    for _ in range(rounds):
        owner = np.argmin(dist / np.maximum(np.asarray(fitted), 1e-4)[None, :], axis=1)
        for bi, (_, _, base) in enumerate(segs):
            mine = dist[owner == bi, bi]
            if len(mine) >= 12:
                fitted[bi] = float(np.clip(np.quantile(mine, quantile), lo * base, hi * base))
    return [(a, b, r) for (a, b, _), r in zip(segs, fitted)]


def capsule_skin_weights(
    V: np.ndarray,
    F: np.ndarray,
    segs: list[tuple[np.ndarray, np.ndarray, float]],
    *,
    extra_distance: np.ndarray | None = None,
    rigid_bone: int | None = None,
    smooth_strength: float = 0.95,
    max_influences: int = 4,
) -> tuple[np.ndarray, np.ndarray]:
    """Skin weights from capsule distance, smoothed along the mesh, for any bone layout.

    `extra_distance` adds metres to chosen vertex/bone pairs before normalising (a wing kept off
    the arms). Vertices that end up mostly on `rigid_bone` are pulled fully onto it, so a head
    keeps its shape.
    """
    radii = np.maximum(np.array([r for _, _, r in segs], dtype=np.float64), 0.04)
    dist = segment_distances(V, segs)
    if extra_distance is not None:
        dist = dist + extra_distance
    dists = dist / radii[None, :]
    min_d = dists.min(axis=1, keepdims=True)
    prior = np.exp(-4.2 * np.maximum(0.0, dists - min_d))
    prior /= np.maximum(prior.sum(axis=1, keepdims=True), 1e-8)

    e0 = np.concatenate([F[:, 0], F[:, 1], F[:, 2], F[:, 1], F[:, 2], F[:, 0]])
    e1 = np.concatenate([F[:, 1], F[:, 2], F[:, 0], F[:, 0], F[:, 1], F[:, 2]])
    edge_len = np.linalg.norm(V[e0] - V[e1], axis=1)
    edge_w = np.where(edge_len < 0.08, 1.0, 0.1) / np.maximum(edge_len, 2e-3)
    A = sparse.coo_matrix((edge_w, (e0, e1)), shape=(len(V), len(V))).tocsr()
    deg = np.asarray(A.sum(axis=1)).ravel()
    L = sparse.diags(deg) - A
    c = (1.0 / np.maximum(min_d.ravel() ** 2 + 0.12, 0.12)) * (deg / np.maximum(float(np.mean(deg)), 1e-4))
    # A vertex no edge reaches would make the system singular.
    W = spsolve((smooth_strength * L + sparse.diags(c + 1e-9)).tocsc(), prior * (c + 1e-9)[:, None])
    W = np.clip(np.asarray(W), 0.0, None)
    W /= np.maximum(W.sum(axis=1, keepdims=True), 1e-8)

    if rigid_bone is not None:
        pull = np.clip((W[:, rigid_bone] - 0.6) / 0.25, 0.0, 1.0)
        pull = pull * pull * (3.0 - 2.0 * pull)
        W *= (1.0 - pull)[:, None]
        W[:, rigid_bone] += pull

    k = min(max_influences, len(segs))
    order = np.argsort(-W, axis=1)[:, :k]
    top = np.take_along_axis(W, order, axis=1)
    top = np.where(top > 0.01, top, 0.0)
    top /= np.maximum(top.sum(axis=1, keepdims=True), 1e-8)
    return order.astype(np.int32), top.astype(np.float32)


class HumanoidRig:
    """The original 14-bone biped; every method defers to the humanoid code it was written as."""

    id = "humanoid"
    head_bone = "head"
    supports_weapon = True
    regions: dict[str, tuple[str, ...]] = {
        "head": ("head",),
        "torso": ("pelvis", "spine1", "spine2"),
        "arm_r": ("upperarm_r", "forearm_r"),
        "arm_l": ("upperarm_l", "forearm_l"),
        "leg_r": ("thigh_r", "shin_r", "foot_r"),
        "leg_l": ("thigh_l", "shin_l", "foot_l"),
    }
    orbit_stance = (
        "The figure stands perfectly still in the exact stance of <Video 1>, feet planted apart, "
        "arms held clear of the torso"
    )

    @property
    def bones(self) -> tuple[str, ...]:
        from .orbit_vdtm import VDTM_BONES

        return VDTM_BONES

    @property
    def parents(self) -> tuple[int, ...]:
        from .orbit_vdtm import VDTM_BONE_PARENTS

        return VDTM_BONE_PARENTS

    @property
    def clips(self) -> dict[str, dict[str, Any]]:
        from .orbit_bake import CLIP_DEFAULTS

        return CLIP_DEFAULTS

    def segments(self, joints: dict[str, np.ndarray], V: np.ndarray | None = None) -> dict[str, tuple[np.ndarray, np.ndarray, float]]:
        from .orbit_vdtm import _vdtm_bone_segments

        return _vdtm_bone_segments(joints)

    def rest_pivots(self, joints: dict[str, Any]) -> np.ndarray:
        from .orbit_vdtm import _rvdtm_rest_pivots

        return _rvdtm_rest_pivots(joints)

    def skin_weights(self, V: np.ndarray, F: np.ndarray, joints: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        from .orbit_vdtm import compute_laplacian_skin_weights

        return compute_laplacian_skin_weights(V, F, joints)

    def head_split(self, V: np.ndarray, F: np.ndarray, bone_ids: np.ndarray, joints: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        """`(head_tri_mask, body_tri_mask)`; the body keeps a 2 cm collar so a swapped head seats inside it."""
        head_bi = self.bones.index(self.head_bone)
        neck_y = float(joints["neck"][1])
        is_head = (bone_ids[:, 0] == head_bi) & (V[:, 1] > neck_y + 0.005)
        strict = (bone_ids[:, 0] == head_bi) & (V[:, 1] > neck_y + 0.025)
        return is_head[F].sum(axis=1) >= 1, strict[F].sum(axis=1) < 3

    def sample_pose(self, joints: dict[str, np.ndarray], clip: str, u: float, weapon_hand: str | None = None) -> Any:
        from .orbit_bake import pose_skeleton_3d, sample_clip_pose

        params = sample_clip_pose(clip, u)
        if weapon_hand is not None:
            params["weapon_hand"] = weapon_hand
        return pose_skeleton_3d(joints, params)

    def rest_pose(self, joints: dict[str, np.ndarray]) -> Any:
        parts = ("torso", "head", "upperarm_r", "forearm_r", "upperarm_l", "forearm_l", "thigh_r", "shin_r", "thigh_l", "shin_l")
        return (dict(joints), {p: np.eye(3) for p in parts}, {})

    def bone_dual_quats(self, joints: dict[str, np.ndarray], pose_state: Any) -> tuple[np.ndarray, np.ndarray]:
        from .orbit_vdtm import _pose_to_dual_quats

        return _pose_to_dual_quats(joints, pose_state)

    def weapon_socket(self, pose_state: Any) -> dict[str, Any] | None:
        return pose_state[2] or None

    def ground_anchor(self, joints: dict[str, np.ndarray]) -> np.ndarray:
        return np.array([
            0.5 * (joints["r_ankle"][0] + joints["l_ankle"][0]),
            0.0,
            0.5 * (joints["r_ankle"][2] + joints["l_ankle"][2]),
        ], dtype=np.float64)

    def sockets(self, joints: dict[str, np.ndarray]) -> list[dict[str, Any]]:
        bones = self.bones
        l_grip = joints["l_wrist"] + 0.30 * (joints["l_wrist"] - joints["l_elbow"])
        r_grip = joints["r_wrist"] + 0.30 * (joints["r_wrist"] - joints["r_elbow"])
        pelvis = 0.5 * (joints["r_hip"] + joints["l_hip"])
        back_pos = pelvis + 0.72 * (joints["neck"] - pelvis) + np.array([0.0, 0.0, -0.115], dtype=np.float64)
        up = [0.0, 1.0, 0.0]
        return [
            {"name": "weapon_l", "bone_index": bones.index("forearm_l"), "rest_pos": [float(x) for x in l_grip], "rest_dir": up},
            {"name": "weapon_r", "bone_index": bones.index("forearm_r"), "rest_pos": [float(x) for x in r_grip], "rest_dir": up},
            {"name": "head_attach", "bone_index": bones.index("head"), "rest_pos": [float(x) for x in joints["head"]], "rest_dir": up},
            {"name": "shoulder_r", "bone_index": bones.index("upperarm_r"), "rest_pos": [float(x) for x in joints["r_shoulder"]], "rest_dir": up},
            {"name": "shoulder_l", "bone_index": bones.index("upperarm_l"), "rest_pos": [float(x) for x in joints["l_shoulder"]], "rest_dir": up},
            {"name": "back_attach", "bone_index": bones.index("spine2"), "rest_pos": [float(x) for x in back_pos], "rest_dir": up},
        ]

    def align_height(self, joints: dict[str, np.ndarray]) -> float:
        from .orbit_guide import FIGURE_HEIGHT_M

        return FIGURE_HEIGHT_M

    def fit_joints(self, V: np.ndarray, guide_joints: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        """Snap upright humanoid guide joints onto the actual aligned proxy mesh landmarks.

        Each region (head/neck, left/right arms, legs/boots) only snaps when the mesh shows
        clean anatomical separation and the delta stays within a sane envelope of the guide;
        otherwise that region keeps its guide joint so robed/caped figures stay unaffected.
        """
        return fit_humanoid_joints_to_mesh(V, guide_joints)


def fit_humanoid_joints_to_mesh(V: np.ndarray, guide: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Fit upright humanoid guide joints to the actual aligned proxy mesh silhouette & limb centerlines."""
    out = {k: np.array(v, dtype=np.float64) for k, v in guide.items()}
    if len(V) < 64:
        return out

    ymin = float(np.percentile(V[:, 1], 0.2))
    ymax = float(np.percentile(V[:, 1], 99.9))
    H = max(ymax - ymin, 0.4)
    g_ymin = min(float(guide["r_toe"][1]), float(guide["l_toe"][1]))
    g_head_top = float(guide["head"][1] + 0.55 * (guide["head"][1] - guide["neck"][1]))
    g_H = max(g_head_top - g_ymin, 0.4)
    h_scale = H / g_H

    def y_scaled(k: str) -> float:
        return ymin + (float(guide[k][1]) - g_ymin) * h_scale

    def accept(k: str, cand: np.ndarray, max_dist: float = 0.16, max_dy: float = 0.14) -> None:
        delta = cand - guide[k]
        if abs(float(delta[1])) <= max_dy and float(np.linalg.norm(delta)) <= max_dist:
            out[k] = cand.astype(np.float64)

    x_mid = 0.5 * float(guide["r_hip"][0] + guide["l_hip"][0])
    z_mid = 0.5 * float(guide["r_hip"][2] + guide["l_hip"][2])

    # --- 1. Neck & Head ---
    neck_cands = []
    for y in np.linspace(ymin + 0.78 * H, ymin + 0.93 * H, 48):
        sl = V[(np.abs(V[:, 1] - y) < 0.014) & (np.abs(V[:, 0] - x_mid) < 0.16) & (V[:, 2] > z_mid - 0.18)]
        if len(sl) >= 8:
            w = float(sl[:, 0].max() - sl[:, 0].min())
            neck_cands.append((w, y, float(sl[:, 0].mean()), float(sl[:, 2].mean())))
    if neck_cands:
        nw, y_neck_narrow, ncx, ncz = min(neck_cands, key=lambda t: t[0])
        if nw < 0.23:
            neck_y = float(np.clip(y_neck_narrow - 0.032, ymin + 0.78 * H, ymax - 0.105 * H))
            accept("neck", np.array([ncx, neck_y, ncz], dtype=np.float64), max_dist=0.14, max_dy=0.13)
            hv = V[(V[:, 1] >= y_neck_narrow) & (np.abs(V[:, 0] - ncx) < 0.18)]
            if len(hv) >= 12:
                head_pt = np.array([float(hv[:, 0].mean()), float(hv[:, 1].mean()), float(hv[:, 2].mean())], dtype=np.float64)
            else:
                head_pt = np.array([ncx, neck_y + 0.50 * (ymax - neck_y), ncz], dtype=np.float64)
            accept("head", head_pt, max_dist=0.14, max_dy=0.12)

    # --- 2. Shoulders, Elbows, Wrists (only when arms have clear air gaps from torso) ---
    neck_y = float(out["neck"][1])
    neck_z = float(out["neck"][2])
    sh_top_y = None
    for y in np.linspace(neck_y, ymin + 0.72 * H, 35):
        sl = V[(np.abs(V[:, 1] - y) < 0.015) & (V[:, 2] > neck_z - 0.16)]
        if len(sl) >= 12:
            hw = 0.5 * float(sl[:, 0].max() - sl[:, 0].min())
            if hw >= 0.19:
                sh_top_y = y
                break

    for side, sgn in (("r", -1.0), ("l", 1.0)):
        arm_slices = []
        y_hi = (sh_top_y - 0.04) if sh_top_y is not None else (neck_y - 0.08)
        for y in np.linspace(y_hi, ymin + 0.34 * H, 70):
            # Exclude trailing back capes (z < neck_z - 0.16)
            sl_side = V[
                (np.abs(V[:, 1] - y) < 0.015)
                & ((V[:, 0] - x_mid) * sgn > 0.01)
                & (V[:, 2] > neck_z - 0.16)
            ]
            if len(sl_side) < 10:
                continue
            xs = np.sort((sl_side[:, 0] - x_mid) * sgn)
            gaps = np.diff(xs)
            if len(gaps) == 0:
                continue
            gi = int(np.argmax(gaps))
            if gaps[gi] >= 0.024 and 0.09 <= xs[gi] <= 0.25:
                split_x = xs[gi] + 0.5 * gaps[gi]
                arm_sl = sl_side[((sl_side[:, 0] - x_mid) * sgn) > split_x]
                if len(arm_sl) >= 6:
                    w = float(arm_sl[:, 0].max() - arm_sl[:, 0].min())
                    if w < 0.22:
                        arm_slices.append((y, arm_sl.mean(0), w, len(arm_sl)))

        if len(arm_slices) >= 8 and sh_top_y is not None:
            tip_y = min(t[0] for t in arm_slices)
            sh_y = float(np.clip(sh_top_y - 0.052, neck_y - 0.14, neck_y - 0.06))
            sh_sl = V[
                (np.abs(V[:, 1] - sh_y) < 0.025)
                & ((V[:, 0] - x_mid) * sgn > 0.12)
                & (V[:, 2] > neck_z - 0.16)
            ]
            if len(sh_sl) >= 8:
                sh_outer = float(np.percentile((sh_sl[:, 0] - x_mid) * sgn, 94))
                sh_x = x_mid + sgn * max(0.16, sh_outer - 0.024)
                sh_z = float(sh_sl[:, 2].mean())
                accept(f"{side}_shoulder", np.array([sh_x, sh_y, sh_z], dtype=np.float64), max_dist=0.14, max_dy=0.12)

            w_cands = [t for t in arm_slices if tip_y + 0.09 <= t[0] <= tip_y + 0.175]
            if w_cands:
                _, w_pt, _, _ = min(w_cands, key=lambda t: t[2])
                accept(f"{side}_wrist", w_pt, max_dist=0.15, max_dy=0.13)

            el_target_y = 0.49 * float(out[f"{side}_shoulder"][1]) + 0.51 * float(out[f"{side}_wrist"][1])
            el_row = min(arm_slices, key=lambda t: abs(t[0] - el_target_y))
            if abs(el_row[0] - el_target_y) < 0.07:
                accept(f"{side}_elbow", el_row[1], max_dist=0.14, max_dy=0.12)

    # --- 3. Pelvis / Hips / Knees / Ankles / Boots (only when legs separate cleanly, not floor-length robes) ---
    leg_gaps = 0
    for y in np.linspace(ymin + 0.10 * H, ymin + 0.34 * H, 12):
        mid = V[(np.abs(V[:, 1] - y) < 0.015) & (np.abs(V[:, 0] - x_mid) < 0.22)]
        if len(mid) >= 10:
            xs = np.sort(mid[:, 0])
            gaps = np.diff(xs)
            if len(gaps) and gaps.max() >= 0.03:
                gi = int(np.argmax(gaps))
                if xs[gi] < x_mid + 0.04 and xs[gi + 1] > x_mid - 0.04:
                    leg_gaps += 1

    if leg_gaps >= 8:
        crotch_y = None
        for y in np.linspace(ymin + 0.55 * H, ymin + 0.34 * H, 45):
            mid = V[(np.abs(V[:, 1] - y) < 0.015) & (np.abs(V[:, 0] - x_mid) < 0.22)]
            if len(mid) >= 10:
                xs = np.sort(mid[:, 0])
                gaps = np.diff(xs)
                if len(gaps) and gaps.max() >= 0.018:
                    gi = int(np.argmax(gaps))
                    if xs[gi] < x_mid + 0.04 and xs[gi + 1] > x_mid - 0.04:
                        crotch_y = y
                        break
        hip_y = float(np.clip(max(y_scaled("l_hip"), (crotch_y + 0.14) if crotch_y else 0.0), ymin + 0.48 * H, ymin + 0.56 * H))
        ank_y = ymin + 0.085
        kn_y = 0.5 * (hip_y + ank_y)

        for side, sgn in (("r", -1.0), ("l", 1.0)):
            th_y = max(ymin + 0.34 * H, hip_y - 0.12)
            th_sl = V[(np.abs(V[:, 1] - th_y) < 0.035) & ((V[:, 0] - x_mid) * sgn > 0.01) & ((V[:, 0] - x_mid) * sgn < 0.25)]
            if len(th_sl) >= 8:
                accept(f"{side}_hip", np.array([float(th_sl[:, 0].mean()), hip_y, float(th_sl[:, 2].mean())], dtype=np.float64), max_dist=0.10, max_dy=0.08)
            kn_sl = V[(np.abs(V[:, 1] - kn_y) < 0.035) & ((V[:, 0] - x_mid) * sgn > 0.01) & ((V[:, 0] - x_mid) * sgn < 0.26)]
            if len(kn_sl) >= 8:
                accept(f"{side}_knee", np.array([float(kn_sl[:, 0].mean()), kn_y, float(kn_sl[:, 2].mean())], dtype=np.float64), max_dist=0.10, max_dy=0.08)
            # Anchor ankle Z on the lower shin/heel column (just above the instep flare) so boot vamps
            # don't pull the ankle joint forward or unevenly between left and right feet.
            ank_sl = V[(V[:, 1] >= ymin + 0.075) & (V[:, 1] <= ymin + 0.135) & ((V[:, 0] - x_mid) * sgn > 0.01) & ((V[:, 0] - x_mid) * sgn < 0.28)]
            if len(ank_sl) >= 8:
                accept(f"{side}_ankle", np.array([float(ank_sl[:, 0].mean()), ank_y, float(ank_sl[:, 2].mean())], dtype=np.float64), max_dist=0.10, max_dy=0.06)
            foot_sl = V[(V[:, 1] < ymin + 0.075) & ((V[:, 0] - x_mid) * sgn > 0.01) & ((V[:, 0] - x_mid) * sgn < 0.32)]
            if len(foot_sl) >= 8:
                z_th = float(np.percentile(foot_sl[:, 2], 88))
                toe_pts = foot_sl[foot_sl[:, 2] >= z_th]
                accept(f"{side}_toe", np.array([float(toe_pts[:, 0].mean()), ymin + 0.022, float(toe_pts[:, 2].mean())], dtype=np.float64), max_dist=0.12, max_dy=0.06)

        # Bilateral foot symmetry for neutral standing poses: keep left/right ankles & toes level in Y/Z
        # and prevent noisy single-boot mesh bumps from twisting one foot bone sideways.
        ra, la = out["r_ankle"], out["l_ankle"]
        rt, lt = out["r_toe"], out["l_toe"]
        if abs(float(ra[2] - la[2])) <= 0.05 and abs(float(rt[2] - lt[2])) <= 0.05:
            ank_z = 0.5 * float(ra[2] + la[2])
            ank_y_sym = 0.5 * float(ra[1] + la[1])
            toe_z = 0.5 * float(rt[2] + lt[2])
            toe_y_sym = 0.5 * float(rt[1] + lt[1])
            ra[1], la[1] = ank_y_sym, ank_y_sym
            ra[2], la[2] = ank_z, ank_z
            rt[1], lt[1] = toe_y_sym, toe_y_sym
            rt[2], lt[2] = toe_z, toe_z
            # If the guide asks for straight parallel feet, keep fitted toe X aligned with ankle X
            # when the raw mesh toes only drift slightly (< 3.5 cm) due to boot sculpting noise.
            if abs(float(guide["r_toe"][0] - guide["r_ankle"][0])) < 0.015 and abs(float(guide["l_toe"][0] - guide["l_ankle"][0])) < 0.015:
                if abs(float(rt[0] - ra[0])) < 0.035:
                    rt[0] = ra[0]
                if abs(float(lt[0] - la[0])) < 0.035:
                    lt[0] = la[0]

    return out


class WingedBipedRig(HumanoidRig):
    """Humanoid bones on a bulky winged body: capsules fitted to the mesh, wings carried by the upper spine."""

    id = "winged_biped"
    orbit_stance = (
        "The creature crouches perfectly still in the exact stance of <Video 1>, knees bent and feet planted wide, "
        "arms held out wide and low, both wings spread open behind its shoulders"
    )

    def fit_joints(self, V: np.ndarray, guide_joints: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        return {k: np.array(v, dtype=np.float64) for k, v in guide_joints.items()}

    def segments(self, joints: dict[str, np.ndarray], V: np.ndarray | None = None) -> dict[str, tuple[np.ndarray, np.ndarray, float]]:
        base = super().segments(joints)
        if V is None:
            return base
        return dict(zip(base, fit_radii(V, list(base.values()))))

    def skin_weights(self, V: np.ndarray, F: np.ndarray, joints: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        bones = self.bones
        segs = self.segments(joints, V)
        seg_list = [segs[b] for b in bones]
        dist = segment_distances(V, seg_list)
        radii = np.array([r for _, _, r in seg_list])
        # A wing is what still stands clear of every fitted capsule, above the hips and behind or
        # outside the shoulders. It belongs to the upper spine, never to an arm or the head.
        shoulder_y = 0.5 * float(joints["r_shoulder"][1] + joints["l_shoulder"][1])
        hip_y = 0.5 * float(joints["r_hip"][1] + joints["l_hip"][1])
        span = max(shoulder_y - hip_y, 1e-3)
        half_width = 0.5 * abs(float(joints["l_shoulder"][0] - joints["r_shoulder"][0]))
        clear = (dist / radii[None, :]).min(axis=1) > 1.6
        wing = clear & (V[:, 1] > hip_y + 0.35 * span) & (
            (V[:, 2] < float(joints["neck"][2]) - 0.25 * span) | (np.abs(V[:, 0] - float(joints["neck"][0])) > 1.9 * half_width)
        )
        extra = np.zeros_like(dist)
        keep = bones.index("spine2")
        for bi in range(len(bones)):
            if bi != keep:
                extra[wing, bi] = 4.0 * span
        return capsule_skin_weights(V, F, seg_list, extra_distance=extra, rigid_bone=bones.index(self.head_bone))


# The first fourteen keep the order of the original two-segment layout; the foot and paw of each
# leg follow, every bone after its parent.
QUADRUPED_BONES = (
    "hips", "chest", "neck", "head", "tail",
    "foreleg_upper_r", "foreleg_lower_r", "foreleg_upper_l", "foreleg_lower_l",
    "hindleg_upper_r", "hindleg_lower_r", "hindleg_upper_l", "hindleg_lower_l",
    "tail_tip",
    "foreleg_foot_r", "foreleg_paw_r", "foreleg_foot_l", "foreleg_paw_l",
    "hindleg_foot_r", "hindleg_paw_r", "hindleg_foot_l", "hindleg_paw_l",
    "jaw",
)
QUADRUPED_PARENTS = (-1, 0, 1, 2, 0, 1, 5, 1, 7, 0, 9, 0, 11, 4, 6, 14, 8, 16, 10, 18, 12, 20, 3)

# Metres, +Z forward, +Y up, +X the creature's left. A large wolf standing square.
# A foreleg runs shoulder, elbow, wrist, knuckle, paw; a hind leg hip, knee (the stifle, forward
# under the flank), hock (the backward joint), knuckle, paw. The knuckle is where the paw hinges;
# the paw joint is the middle of the pad on the ground.
QUADRUPED_JOINTS: dict[str, tuple[float, float, float]] = {
    "hips": (0.0, 0.70, -0.42),
    "spine_mid": (0.0, 0.72, -0.02),
    "chest": (0.0, 0.72, 0.36),
    "neck": (0.0, 0.80, 0.46),
    "head": (0.0, 1.00, 0.66),
    "snout": (0.0, 0.93, 0.96),
    "tail_base": (0.0, 0.74, -0.56),
    "tail_mid": (0.0, 0.56, -0.80),
    "tail_tip": (0.0, 0.40, -1.00),
}
for _side, _sx in (("r", -1.0), ("l", 1.0)):
    QUADRUPED_JOINTS.update({
        f"f_shoulder_{_side}": (0.15 * _sx, 0.66, 0.36),
        f"f_elbow_{_side}": (0.16 * _sx, 0.40, 0.24),
        f"f_wrist_{_side}": (0.16 * _sx, 0.18, 0.313),
        f"f_knuckle_{_side}": (0.16 * _sx, 0.08, 0.347),
        f"f_paw_{_side}": (0.16 * _sx, 0.04, 0.36),
        f"h_hip_{_side}": (0.14 * _sx, 0.66, -0.44),
        f"h_knee_{_side}": (0.155 * _sx, 0.44, -0.36),
        f"h_hock_{_side}": (0.16 * _sx, 0.24, -0.58),
        f"h_knuckle_{_side}": (0.16 * _sx, 0.09, -0.50),
        f"h_paw_{_side}": (0.16 * _sx, 0.04, -0.46),
    })
QUADRUPED_CLIPS: dict[str, dict[str, Any]] = {
    "walk": {"frames": 16, "fps": 12, "loop": True},
    "idle": {"frames": 16, "fps": 12, "loop": True},
    "attack": {"frames": 18, "fps": 16, "loop": False},
    "recoil": {"frames": 14, "fps": 14, "loop": False},
    "death": {"frames": 20, "fps": 12, "loop": False},
}
# The lower jaw, measured on the head-to-snout line: how far along it and how far below it, both
# as fractions of that line's length. Taken from the dire wolf, whose muzzle is 31 cm long: the
# mouth's corner is 47% along and 5.7 cm below, the chin 97% along and 9 cm below, and the lips
# part between 4.5 and 5.7 cm below.
_JAW_HINGE = (0.47, 0.185)
_JAW_TIP = (0.97, 0.30)
_JAW_LIP_BAND = (0.145, 0.185)
# Degrees the lifted paw's toes drop at mid-swing.
_PAW_SWING_DROP_DEG = 32.0
# Radians the foot tips toward the ground per unit the leg shortens (a leg at half its rest reach
# is 0.5). A hind foot folds far down as the hock drops; a fore pastern barely moves.
_HIND_FOOT_FLATTEN = 1.2
_FORE_FOOT_FLATTEN = 0.3
# The foot's angle from straight down is kept inside this, in radians.
_FOOT_ANGLE_RANGE = (-0.35, 1.35)
# (bone prefix, joint prefix, side, body bone, phase in the walk cycle); a lateral-sequence walk.
_QUAD_LEGS = (
    ("hindleg", "h", "l", "hips", 0.00),
    ("foreleg", "f", "l", "chest", 0.25),
    ("hindleg", "h", "r", "hips", 0.50),
    ("foreleg", "f", "r", "chest", 0.75),
)


class QuadrupedRig:
    id = "quadruped"
    bones = QUADRUPED_BONES
    parents = QUADRUPED_PARENTS
    head_bone = "head"
    supports_weapon = False
    clips = QUADRUPED_CLIPS
    regions: dict[str, tuple[str, ...]] = {
        "head": ("head", "neck", "jaw"),
        "torso": ("hips", "chest"),
        "tail": ("tail", "tail_tip"),
        **{
            f"{leg}_{side}": tuple(f"{leg}_{part}_{side}" for part in ("upper", "lower", "foot", "paw"))
            for leg in ("foreleg", "hindleg") for side in ("r", "l")
        },
    }
    orbit_stance = (
        "The creature stands perfectly still on all four legs in the exact stance of <Video 1>, "
        "four paws planted square on the ground, head held forward, tail hanging low behind"
    )

    def default_joints(self) -> dict[str, np.ndarray]:
        return self.complete_joints(QUADRUPED_JOINTS)

    @staticmethod
    def _muzzle_frame(j: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray, float]:
        """The head-to-snout direction, the direction straight below it, and its length."""
        along = j["snout"] - j["head"]
        length = max(float(np.linalg.norm(along)), 1e-6)
        along = along / length
        return along, np.array([0.0, -along[2], along[1]]), length

    @staticmethod
    def _leg_joints(joint: str, side: str) -> tuple[str, str, str, str, str]:
        """Joint names down one leg: root, first bend, second bend, knuckle, paw."""
        if joint == "f":
            return f"f_shoulder_{side}", f"f_elbow_{side}", f"f_wrist_{side}", f"f_knuckle_{side}", f"f_paw_{side}"
        return f"h_hip_{side}", f"h_knee_{side}", f"h_hock_{side}", f"h_knuckle_{side}", f"h_paw_{side}"

    def complete_joints(self, joints: dict[str, Any]) -> dict[str, np.ndarray]:
        """Joints for the four-bone legs from a bank drawn on the two-segment mannequin.

        That mannequin had one bend per leg: the elbow in front, and behind a joint it called the
        knee that sat where a hock does, higher than a real one. The paintings follow the mannequin
        they were made on, so the bends stay where it drew them and the missing joints are placed
        along its straight segments. A bank that already has them is returned as it is."""
        j = {k: np.asarray(v, dtype=np.float64) for k, v in joints.items()}
        if "jaw_hinge" not in j:
            along, below, length = self._muzzle_frame(j)
            j["jaw_hinge"] = j["head"] + length * (_JAW_HINGE[0] * along + _JAW_HINGE[1] * below)
            j["jaw_tip"] = j["head"] + length * (_JAW_TIP[0] * along + _JAW_TIP[1] * below)
        for side in ("r", "l"):
            if f"f_wrist_{side}" not in j:
                elbow, paw = j[f"f_elbow_{side}"], j[f"f_paw_{side}"]
                j[f"f_wrist_{side}"] = elbow + 0.61 * (paw - elbow)
                j[f"f_knuckle_{side}"] = elbow + 0.89 * (paw - elbow)
            if f"h_hock_{side}" not in j:
                hip, hock, paw = j[f"h_hip_{side}"], j[f"h_knee_{side}"], j[f"h_paw_{side}"]
                along = hock - hip
                j[f"h_hock_{side}"] = hock
                # The stifle sits ahead of the hip-to-hock line by about half that line's length.
                j[f"h_knee_{side}"] = hip + 0.64 * along + np.array([0.0, 0.0, 0.53 * float(np.linalg.norm(along))])
                j[f"h_knuckle_{side}"] = hock + 0.82 * (paw - hock)
        return j

    def segments(self, joints: dict[str, np.ndarray], V: np.ndarray | None = None) -> dict[str, tuple[np.ndarray, np.ndarray, float]]:
        j = self.complete_joints(joints)
        back = j["hips"] + 0.25 * (j["hips"] - j["spine_mid"])
        front = j["chest"] + 0.2 * (j["chest"] - j["spine_mid"])
        segs = {
            "hips": (back, j["spine_mid"], 0.19),
            "chest": (j["spine_mid"], front, 0.21),
            "neck": (j["neck"], j["head"], 0.11),
            "head": (j["head"], j["snout"], 0.10),
            "tail": (j["tail_base"], j["tail_mid"], 0.05),
            "tail_tip": (j["tail_mid"], j["tail_tip"], 0.04),
            "jaw": (j["jaw_hinge"], j["jaw_tip"], 0.035),
        }
        for leg, joint, side, _, _ in _QUAD_LEGS:
            root, bend1, bend2, knuckle, paw = (j[name] for name in self._leg_joints(joint, side))
            segs[f"{leg}_upper_{side}"] = (root, bend1, 0.085 if joint == "h" else 0.075)
            segs[f"{leg}_lower_{side}"] = (bend1, bend2, 0.055 if joint == "h" else 0.05)
            segs[f"{leg}_foot_{side}"] = (bend2, knuckle, 0.04)
            # The pad lies along the ground under and ahead of the paw joint.
            segs[f"{leg}_paw_{side}"] = (paw + np.array([0.0, 0.0, -0.02]), paw + np.array([0.0, 0.0, 0.08]), 0.045)
        ordered = {b: segs[b] for b in self.bones}
        if V is None:
            return ordered
        return dict(zip(ordered, fit_radii(V, list(ordered.values()))))

    def _pivot_joints(self) -> dict[str, str]:
        piv = {
            "hips": "hips", "chest": "spine_mid", "neck": "neck", "head": "head",
            "tail": "tail_base", "tail_tip": "tail_mid", "jaw": "jaw_hinge",
        }
        for leg, joint, side, _, _ in _QUAD_LEGS:
            root, bend1, bend2, knuckle, _ = self._leg_joints(joint, side)
            piv.update({
                f"{leg}_upper_{side}": root, f"{leg}_lower_{side}": bend1,
                f"{leg}_foot_{side}": bend2, f"{leg}_paw_{side}": knuckle,
            })
        return piv

    def rest_pivots(self, joints: dict[str, Any]) -> np.ndarray:
        piv = self._pivot_joints()
        j = self.complete_joints(joints)
        return np.stack([j[piv[b]] for b in self.bones], axis=0)

    def jaw_mask(self, V: np.ndarray, joints: dict[str, np.ndarray]) -> np.ndarray:
        """How much of each vertex is lower jaw, 0 to 1: the part of the muzzle that lies below the
        line where the lips part, from the mouth's corner forward. It fades in over the lip band
        and over a few centimetres ahead of the corner, so the skin there stretches when the jaw
        drops and nothing tears. On a mesh whose mouth is modelled shut the same band is where
        the surface gives."""
        j = self.complete_joints(joints)
        along, below, length = self._muzzle_frame(j)
        rel = V - j["head"]
        s = (rel @ along) / length
        b = (rel @ below) / length

        def ramp(x: np.ndarray, lo: float, hi: float) -> np.ndarray:
            t = np.clip((x - lo) / (hi - lo), 0.0, 1.0)
            return t * t * (3.0 - 2.0 * t)

        mask = ramp(b, *_JAW_LIP_BAND) * ramp(s, _JAW_HINGE[0] - 0.07, _JAW_HINGE[0] + 0.07)
        inside = (s < 1.3) & (b < 0.6) & (np.abs(rel[:, 0]) < 0.5 * length)
        return np.where(inside, mask, 0.0)

    def skin_weights(self, V: np.ndarray, F: np.ndarray, joints: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        segs = self.segments(joints, V)
        jaw = self.bones.index("jaw")
        body = [b for b in self.bones if b != "jaw"]
        # The jaw takes no part in the capsule solve: the head is first found whole and rigid, and
        # the jaw is then cut out of it along the lips.
        ids, w = capsule_skin_weights(V, F, [segs[b] for b in body], rigid_bone=body.index(self.head_bone))
        dense = np.zeros((len(V), len(self.bones)), dtype=np.float64)
        np.add.at(dense, (np.arange(len(V))[:, None], np.array([self.bones.index(b) for b in body])[ids]), w)
        head = self.bones.index(self.head_bone)
        moved = self.jaw_mask(V, joints) * dense[:, head]
        dense[:, head] -= moved
        dense[:, jaw] += moved
        order = np.argsort(-dense, axis=1)[:, : ids.shape[1]]
        top = np.take_along_axis(dense, order, axis=1)
        top /= np.maximum(top.sum(axis=1, keepdims=True), 1e-8)
        return order.astype(np.int32), top.astype(np.float32)

    def head_split(self, V: np.ndarray, F: np.ndarray, bone_ids: np.ndarray, joints: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        is_head = np.isin(bone_ids[:, 0], (self.bones.index(self.head_bone), self.bones.index("jaw")))
        count = is_head[F].sum(axis=1)
        return count >= 1, count < 3

    def rest_pose(self, joints: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        n = len(self.bones)
        return {"R": np.broadcast_to(np.eye(3), (n, 3, 3)).copy(), "t": np.zeros((n, 3))}

    def sample_pose(self, joints: dict[str, np.ndarray], clip: str, u: float, weapon_hand: str | None = None) -> dict[str, np.ndarray]:
        if clip not in self.clips:
            raise ValueError(f"Unknown quadruped clip {clip!r}; expected one of {tuple(self.clips)}")
        two_pi = 2.0 * math.pi
        off = np.zeros(3)
        body_pitch = hips_yaw = chest_yaw = neck_pitch = neck_yaw = head_pitch = head_yaw = 0.0
        tail_yaw = tail_pitch = 0.0
        jaw_open = 0.0  # degrees the lower jaw drops from where it was painted; negative closes it
        stride = lift = 0.0
        if clip == "walk":
            stride, lift = 0.30, 0.07
            off[1] = -0.012 + 0.012 * math.cos(2.0 * two_pi * u)
            hips_yaw = -3.0 * math.sin(two_pi * u)
            chest_yaw = 3.0 * math.sin(two_pi * u)
            neck_pitch = 2.0 * math.sin(2.0 * two_pi * u + 0.5)
            tail_yaw = 8.0 * math.sin(two_pi * u)
        elif clip == "idle":
            breath = math.sin(two_pi * u)
            off[1] = 0.006 * breath
            neck_pitch = 1.5 * breath
            head_yaw = 4.0 * math.sin(two_pi * u + 0.8)
            tail_yaw = 10.0 * math.sin(two_pi * u)
            jaw_open = 1.5 + 1.5 * breath
        elif clip == "attack":
            windup, strike = _bump(u, 0.0, 0.25, 0.40), _bump(u, 0.28, 0.46, 0.85)
            off[2] = -0.10 * windup + 0.26 * strike
            off[1] = -0.07 * windup - 0.02 * strike
            body_pitch = -5.0 * windup + 7.0 * strike
            neck_pitch = 12.0 * windup - 16.0 * strike
            head_pitch = -8.0 * windup + 14.0 * strike
            tail_pitch = -22.0 * strike
            # The mouth gapes as the head goes out and snaps shut as the lunge lands.
            jaw_open = 38.0 * _bump(u, 0.12, 0.38, 0.47) - 3.0 * _bump(u, 0.44, 0.50, 0.70)
        elif clip == "death":
            # Legs buckle under planted paws and the body settles on its belly, head last.
            drop, slump = _smooth(u / 0.55), _smooth((u - 0.25) / 0.6)
            off[1] = -0.40 * drop
            off[2] = 0.05 * math.sin(math.pi * min(1.0, u / 0.55))
            body_pitch = 9.0 * math.sin(math.pi * min(1.0, u / 0.7))
            neck_pitch = 38.0 * slump
            head_pitch = 14.0 * slump
            neck_yaw = 10.0 * slump
            tail_pitch = 25.0 * drop
            jaw_open = 9.0 * slump
        else:
            hit = _bump(u, 0.0, 0.2, 0.9)
            # As far back as the forelegs, nearly straight at rest, can follow with planted paws.
            off[2] = -0.11 * hit
            off[1] = -0.04 * hit
            body_pitch = -4.5 * hit
            neck_yaw = 14.0 * hit
            head_pitch = -10.0 * hit
            tail_pitch = 12.0 * hit
            jaw_open = 12.0 * _bump(u, 0.0, 0.15, 0.6)

        rest = self.rest_pivots(joints)
        idx = {b: i for i, b in enumerate(self.bones)}
        n = len(self.bones)
        R = np.empty((n, 3, 3))
        P = np.empty((n, 3))
        R[idx["hips"]] = _rot_y(hips_yaw) @ _rot_x(body_pitch)
        P[idx["hips"]] = rest[idx["hips"]] + off
        local = {
            "chest": _rot_y(chest_yaw - hips_yaw),
            "neck": _rot_x(neck_pitch) @ _rot_y(neck_yaw),
            "head": _rot_x(head_pitch) @ _rot_y(head_yaw),
            "tail": _rot_y(tail_yaw) @ _rot_x(tail_pitch),
            "tail_tip": _rot_y(0.8 * tail_yaw),
            "jaw": _rot_x(jaw_open),
        }
        for name in ("chest", "neck", "head", "tail", "tail_tip", "jaw"):
            bi, par = idx[name], self.parents[idx[name]]
            R[bi] = R[par] @ local[name]
            P[bi] = P[par] + R[par] @ (rest[bi] - rest[par])

        j = self.complete_joints(joints)
        for leg, joint, side, body, phase in _QUAD_LEGS:
            ui, li, fi, pi = (idx[f"{leg}_{part}_{side}"] for part in ("upper", "lower", "foot", "paw"))
            bi = idx[body]
            root_r, bend1_r, bend2_r, knuckle_r, paw_r = (j[name] for name in self._leg_joints(joint, side))
            target = paw_r.copy()
            flick = 0.0
            if stride > 0.0:
                duty = 0.62
                ul = (u + phase) % 1.0
                if ul < duty:
                    target[2] += stride * (0.5 - ul / duty)
                else:
                    sw = (ul - duty) / (1.0 - duty)
                    target[2] += stride * (_smooth(sw) - 0.5)
                    target[1] += lift * math.sin(math.pi * sw)
                    flick = math.sin(math.pi * sw)
            root = P[bi] + R[bi] @ (rest[ui] - rest[bi])
            # The paw is placed first: flat on its target while it bears weight, toes dropped while
            # it swings. The foot above it leans with the leg and flattens as the leg shortens, and
            # the two long bones then reach from the body to the top of the foot.
            R_paw = _rot_x(_PAW_SWING_DROP_DEG * flick)
            knuckle = target - R_paw @ (paw_r - knuckle_r)
            reach_rest, reach = knuckle_r - root_r, knuckle - root
            swing = self._angle(reach) - self._angle(reach_rest)
            shorten = max(0.0, 1.0 - math.hypot(reach[1], reach[2]) / max(math.hypot(reach_rest[1], reach_rest[2]), 1e-6))
            foot_rest = self._angle(knuckle_r - bend2_r)
            foot_now = foot_rest + 0.5 * swing + (_HIND_FOOT_FLATTEN if joint == "h" else _FORE_FOOT_FLATTEN) * shorten
            foot_now = min(max(foot_now, _FOOT_ANGLE_RANGE[0]), _FOOT_ANGLE_RANGE[1])
            # If the long bones cannot span from the body to the top of the foot at that angle,
            # take the nearest foot angle at which they can (or the one that misses by least).
            span = (math.hypot(*(bend1_r - root_r)[1:]), math.hypot(*(bend2_r - bend1_r)[1:]))
            foot_vec = knuckle_r - bend2_r

            def miss(a: float) -> float:
                top = knuckle - _rot_x(-math.degrees(a - foot_rest)) @ foot_vec - root
                d = math.hypot(top[1], top[2])
                return max(0.0, d - (span[0] + span[1] - 1e-3), abs(span[0] - span[1]) + 1e-3 - d)

            if miss(foot_now) > 0.0:
                tries = np.linspace(_FOOT_ANGLE_RANGE[0], _FOOT_ANGLE_RANGE[1], 69)
                foot_now = float(min(tries, key=lambda a: (round(miss(float(a)), 6), abs(float(a) - foot_now))))
            R_foot = _rot_x(-math.degrees(foot_now - foot_rest))
            R[ui], R[li], bend1 = self._leg_ik(root_r, bend1_r, bend2_r, root, knuckle - R_foot @ (knuckle_r - bend2_r))
            # Positions run down the chain from the body, so the leg stays joined when the reach is
            # out of range and the paw has to leave its target.
            P[ui], P[li] = root, bend1
            P[fi] = bend1 + R[li] @ (bend2_r - bend1_r)
            R[fi] = R_foot
            P[pi] = P[fi] + R_foot @ (knuckle_r - bend2_r)
            R[pi] = R_paw
        t = P - np.einsum("bij,bj->bi", R, rest)
        return {"R": R, "t": t}

    @staticmethod
    def _angle(v: np.ndarray) -> float:
        """A leg vector's angle in the fore-aft plane: 0 is straight down, positive swings forward."""
        return math.atan2(float(v[2]), -float(v[1]))

    @staticmethod
    def _leg_ik(root_rest: np.ndarray, knee_rest: np.ndarray, paw_rest: np.ndarray, root: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Two-bone IK in the fore-aft plane: world rotations of the upper and lower bone and the posed knee."""
        angle = QuadrupedRig._angle
        upper, lower = knee_rest - root_rest, paw_rest - knee_rest
        l1 = math.hypot(upper[1], upper[2])
        l2 = math.hypot(lower[1], lower[2])
        a1_rest, a2_rest = angle(upper), angle(lower)
        reach = target - root
        d = min(max(math.hypot(reach[1], reach[2]), abs(l1 - l2) + 1e-4), l1 + l2 - 1e-4)
        phi = angle(reach)
        bend = math.acos(max(-1.0, min(1.0, (l1 * l1 + d * d - l2 * l2) / (2.0 * l1 * d))))
        # Bend the same way the rest leg bends.
        a1 = phi + math.copysign(bend, a1_rest - angle(paw_rest - root_rest) or 1.0)
        R_upper = _rot_x(-math.degrees(a1 - a1_rest))
        knee = root + R_upper @ upper
        aim = root + np.array([0.0, -d * math.cos(phi), d * math.sin(phi)]) - knee
        aim[0] = 0.0
        R_lower = _rot_x(-math.degrees(angle(aim) - a2_rest))
        return R_upper, R_lower, knee

    def bone_dual_quats(self, joints: dict[str, np.ndarray], pose_state: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        return rigid_to_dual_quats(pose_state["R"], pose_state["t"], self.parents)

    def weapon_socket(self, pose_state: Any) -> dict[str, Any] | None:
        return None

    def ground_anchor(self, joints: dict[str, np.ndarray]) -> np.ndarray:
        paws = [np.asarray(v, dtype=np.float64) for k, v in joints.items() if "_paw_" in k]
        c = np.mean(paws, axis=0)
        return np.array([c[0], 0.0, c[2]], dtype=np.float64)

    def sockets(self, joints: dict[str, np.ndarray]) -> list[dict[str, Any]]:
        head = self.bones.index("head")
        return [
            {"name": "head_attach", "bone_index": head, "rest_pos": [float(x) for x in joints["head"]], "rest_dir": [0.0, 1.0, 0.0]},
            {"name": "bite", "bone_index": head, "rest_pos": [float(x) for x in joints["snout"]], "rest_dir": [0.0, 0.0, 1.0]},
        ]

    def align_height(self, joints: dict[str, np.ndarray]) -> float:
        prims = quadruped_primitives(joints)
        lo, hi = _prim_bounds(prims)
        return float(hi[1] - lo[1])


_RIGS: dict[str, Any] = {r.id: r for r in (HumanoidRig(), WingedBipedRig(), QuadrupedRig())}


def get_rig(rig_id: str | None) -> Any:
    rid = rig_id or "humanoid"
    if rid not in _RIGS:
        raise ValueError(f"Unknown rig {rid!r}; expected one of {RIG_IDS}")
    return _RIGS[rid]


def rig_for_bones(bone_names: list[str] | tuple[str, ...]) -> Any:
    """The rig an exported asset was built on, from its bone list (humanoid when it matches none)."""
    names = tuple(bone_names)
    for rig in _RIGS.values():
        # Cloth bones are appended after a rig's own, so its bones are a prefix of the asset's.
        if names[: len(rig.bones)] == tuple(rig.bones) and rig.id != "winged_biped":
            return rig
    return _RIGS["humanoid"]


def rig_id_for_proxy(manifest: dict[str, Any], proxy_glb: Path | None = None) -> str:
    """`proxy.json` beside the mesh wins, so an existing bank can be re-rigged; then the bank; then humanoid."""
    if proxy_glb is not None:
        side = Path(proxy_glb).with_name("proxy.json")
        if side.exists():
            rid = json.loads(side.read_text()).get("rig")
            if rid:
                return str(rid)
    return str(manifest.get("rig") or "humanoid")


def set_proxy_rig(char_dir: Path, rig_id: str) -> dict[str, Any]:
    """Record `rig_id` for a character's proxy and drop the cached alignment's weights with it."""
    from .orbit import ORBIT_DIR
    from .orbit_vdtm import VDTM_DIR

    get_rig(rig_id)
    path = char_dir / ORBIT_DIR / VDTM_DIR / "proxy.json"
    rec = json.loads(path.read_text()) if path.exists() else {}
    rec["rig"] = rig_id
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rec, indent=2) + "\n")
    return {"status": "ok", "rig": rig_id, "proxy_json": str(path)}


# --- Quadruped guide mannequin, reference painting and cutout bank ----------------------------

def quadruped_primitives(joints: dict[str, np.ndarray]) -> list[dict[str, Any]]:
    """Capsules and ellipsoids in `orbit_guide.render_frame_analytic`'s format."""
    j = QuadrupedRig().complete_joints(joints)
    prims: list[dict[str, Any]] = []

    def cap(part: str, a: np.ndarray, b: np.ndarray, r0: float, r1: float) -> None:
        prims.append({"kind": "capsule", "part": part, "a": np.asarray(a, dtype=np.float64), "b": np.asarray(b, dtype=np.float64), "r0": r0, "r1": r1})

    def ell(part: str, c: np.ndarray, radii: tuple[float, float, float]) -> None:
        prims.append({"kind": "ellipsoid", "part": part, "center": np.asarray(c, dtype=np.float64), "radii": np.array(radii, dtype=np.float64)})

    cap("torso", j["hips"], j["spine_mid"], 0.17, 0.19)
    cap("torso", j["spine_mid"], j["chest"], 0.19, 0.21)
    cap("torso", j["neck"], j["head"], 0.12, 0.09)
    ell("head", j["head"], (0.10, 0.10, 0.12))
    cap("head", j["head"], j["snout"], 0.075, 0.045)
    for sgn in (-1.0, 1.0):
        ear = j["head"] + np.array([sgn * 0.07, 0.09, -0.03])
        cap("head", ear, ear + np.array([sgn * 0.02, 0.09, -0.01]), 0.035, 0.012)
    cap("torso", j["tail_base"], j["tail_mid"], 0.05, 0.04)
    cap("torso", j["tail_mid"], j["tail_tip"], 0.04, 0.02)
    for leg, joint, side, _, _ in _QUAD_LEGS:
        root, bend1, bend2, knuckle, paw = (j[name] for name in QuadrupedRig._leg_joints(joint, side))
        upper, lower = ("upperarm", "forearm") if joint == "f" else ("thigh", "shin")
        cap(f"{upper}_{side}", root, bend1, 0.095 if joint == "h" else 0.075, 0.065 if joint == "h" else 0.06)
        cap(f"{lower}_{side}", bend1, bend2, 0.06 if joint == "h" else 0.055, 0.042)
        cap(f"{lower}_{side}", bend2, knuckle, 0.04, 0.036)
        ell(f"{lower}_{side}", paw + np.array([0.0, 0.0, 0.03]), (0.055, 0.04, 0.075))
    return prims


def _prim_bounds(prims: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray]:
    lo = np.full(3, np.inf)
    hi = np.full(3, -np.inf)
    for p in prims:
        if p["kind"] == "ellipsoid":
            lo, hi = np.minimum(lo, p["center"] - p["radii"]), np.maximum(hi, p["center"] + p["radii"])
        else:
            for end, r in ((p["a"], p["r0"]), (p["b"], p["r1"])):
                lo, hi = np.minimum(lo, end - r), np.maximum(hi, end + r)
    return lo, hi


def winged_biped_guide() -> tuple[dict[str, np.ndarray], list[dict[str, Any]]]:
    """A crouched biped with spread wings: the `lineup-front` skeleton bent at the knees and
    hunched, plus a fan of wing bones and a membrane behind each shoulder.

    A crouched winged creature orbited on a standing wingless mannequin leaves the video model
    to invent the stance and the wings again in every frame, and the views stop agreeing."""
    from . import orbit_guide as og
    from .templates import load_template

    template = load_template("lineup-front")
    j, scale = og.skeleton_to_metres(template)
    drop = 0.22
    hunch = np.array([0.0, -drop - 0.06, 0.10])
    for name in ("r_hip", "l_hip"):
        j[name] = j[name] + np.array([0.0, -drop, -0.04])
    for side, sgn in (("r", -1.0), ("l", 1.0)):
        hip, ankle = j[f"{side}_hip"], j[f"{side}_ankle"]
        j[f"{side}_knee"] = 0.5 * (hip + ankle) + np.array([sgn * 0.07, 0.03, 0.20])
        sh = j[f"{side}_shoulder"] + hunch
        j[f"{side}_shoulder"] = sh
        j[f"{side}_elbow"] = sh + np.array([sgn * 0.24, -0.14, 0.06])
        j[f"{side}_wrist"] = sh + np.array([sgn * 0.36, -0.32, 0.20])
    j["neck"] = j["neck"] + hunch
    j["head"] = j["head"] + hunch + np.array([0.0, -0.02, 0.05])

    prims = og.build_primitives(j, template.get("widths", {}), scale, hands="fists")
    shoulder_y = 0.5 * float(j["r_shoulder"][1] + j["l_shoulder"][1])
    for side, sgn in (("r", -1.0), ("l", 1.0)):
        root = np.array([sgn * 0.10, shoulder_y + 0.02, float(j["neck"][2]) - 0.16])
        # A bat wing, not a fan: an arm up to the wrist, three fingers spreading from it, and a
        # membrane of overlapping lobes whose lower edge scallops between the finger tips. The
        # video model copies this outline closely, so a plain disc comes back as a disc.
        wrist = root + np.array([sgn * 0.38, 0.42, -0.10])
        tips = (
            root + np.array([sgn * 0.95, 0.30, -0.14]),
            root + np.array([sgn * 0.88, -0.10, -0.12]),
            root + np.array([sgn * 0.55, -0.34, -0.10]),
        )
        prims.append({"kind": "capsule", "part": "torso", "a": root, "b": wrist, "r0": 0.04, "r1": 0.028})
        for tip in tips:
            prims.append({"kind": "capsule", "part": "torso", "a": wrist, "b": tip, "r0": 0.026, "r1": 0.01})
        for centre, radii in (
            ((0.62, 0.24, -0.12), (0.34, 0.20)),
            ((0.60, -0.02, -0.12), (0.30, 0.20)),
            ((0.36, -0.10, -0.10), (0.22, 0.24)),
        ):
            prims.append({
                "kind": "ellipsoid", "part": "torso",
                "center": root + np.array([sgn * centre[0], centre[1], centre[2]]),
                "radii": np.array([radii[0], radii[1], 0.02]),
            })
        j[f"wing_root_{side}"] = root
        j[f"wing_tip_{side}"] = tips[1]
    return j, prims


def _rig_guide_parts(rig: Any) -> tuple[dict[str, np.ndarray], list[dict[str, Any]]]:
    if rig.id == "quadruped":
        joints = rig.default_joints()
        return joints, quadruped_primitives(joints)
    if rig.id == "winged_biped":
        return winged_biped_guide()
    raise ValueError(f"Rig {rig.id!r} draws its guide from a template; use `orbit guide --template`.")


def compose_rig_orbit_prompt(rig: Any, subject: str, *, pitch_deg: float, style_desc: str = "") -> str:
    view = f"a fixed elevated {pitch_deg:.0f}-degree overhead angle" if pitch_deg >= 8.0 else "eye level"
    style = f" {style_desc}." if style_desc else " crisp dark ink outlines, opaque matte gouache illustration style."
    return (
        "<Video 1> is a guide to the camera path, viewpoint, timing and studio lighting. "
        f"The camera orbits smoothly once 360 degrees around one stationary figure from {view}, "
        "at an even speed and fixed distance: starting at the front view, passing round the right side at one quarter, "
        "directly behind at halfway, round the left side at three quarters, and returning smoothly to the opening front view. "
        f"<Picture 1> is the approved appearance of {subject}. "
        f"Keep that exact head, proportions, markings, colours and 2D painted style consistently in every view including the back and sides.{style} "
        f"{rig.orbit_stance}. The entire figure stays inside the frame. Plain flat solid bright green backdrop, "
        "evenly lit from all directions with soft neutral ambient lighting, with no floor, no cast shadow, and no props. "
        "Only the camera moves. The figure does not turn, shift, breathe or sway."
    )


def build_rig_guide(
    char_dir: Path,
    rig_id: str,
    *,
    source: Path | None = None,
    subject: str | None = None,
    pitch_deg: float = 25.0,
    size: int | None = None,
    frames: int | None = None,
    lighting: str = "even",
    prompt: str | None = None,
    encode_video: bool = True,
) -> dict[str, Any]:
    """Write `<char>/orbit/guide/` and `orbit/prompt.txt` for a rig that carries its own skeleton,
    in the layout `orbit run` and `OrbitVDTMProxy` read."""
    from . import orbit_guide as og
    from .orbit import ORBIT_DIR

    rig = get_rig(rig_id)
    joints, prims = _rig_guide_parts(rig)
    size = int(size or og.DEFAULT_SIZE)
    frames = int(frames or og.DEFAULT_FRAMES)
    record_path = char_dir / "reference.json"
    record = json.loads(record_path.read_text()) if record_path.exists() else {}
    source = source or (char_dir / "source.png")
    if not source.exists():
        raise ValueError(f"{char_dir}: no reference painting; pass --source or run `orbit reference` first.")
    subject = subject or record.get("subject")
    if not subject and not prompt:
        raise ValueError(f"{char_dir}: pass --subject (what the creature is) or --prompt.")

    orbit_dir = char_dir / ORBIT_DIR
    guide_dir = orbit_dir / "guide"
    for sub in ("shaded", "depth"):
        (guide_dir / sub).mkdir(parents=True, exist_ok=True)

    lo, hi = _prim_bounds(prims)
    target = np.array([0.0, 0.5 * (lo[1] + hi[1]), 0.5 * (lo[2] + hi[2])], dtype=np.float64)
    # A quadruped is longer than it is tall, so every side of the orbit must fit, not only its height.
    reach = float(np.linalg.norm(np.maximum(hi - target, target - lo)[[0, 2]]))
    ortho_scale = max(float(hi[1] - lo[1]), 2.0 * reach) / og.FIGURE_FILL_FRAC

    cams: list[dict[str, Any]] = []
    for f in range(frames):
        cam = og.make_ortho_camera(-360.0 * f / max(1, frames - 1), float(pitch_deg), target, ortho_scale)
        cam["frame"] = f
        shaded, depth_u8, _, _ = og.render_frame_analytic(prims, cam, size, lighting=lighting)
        Image.fromarray(shaded, "RGB").save(guide_dir / "shaded" / f"{f:03d}.png")
        Image.fromarray(depth_u8, "L").save(guide_dir / "depth" / f"{f:03d}.png")
        cams.append(cam)
    if encode_video:
        og._encode_lossless_mp4(guide_dir / "shaded", guide_dir / "shaded.mp4")
        og._encode_lossless_mp4(guide_dir / "depth", guide_dir / "depth.mp4")
    og.prepare_reference_painting(
        source, guide_dir / "ref_front.png", size=size, match_depth=guide_dir / "depth" / "000.png",
    )

    doc = {
        "spec": "puppet-orbit-guide/1",
        "rig": rig.id,
        "template_id": None,
        "size": size,
        "frames": frames,
        "path": "level",
        "pitch_deg": pitch_deg,
        "lighting": lighting,
        "hands": "open",
        "backdrop": list(og.DEFAULT_BACKDROP),
        "figure_height_m": round(float(hi[1] - lo[1]), 5),
        "target": [round(float(x), 6) for x in target],
        "ortho_scale": round(ortho_scale, 6),
        "joints_m": {k: [round(float(x), 5) for x in v] for k, v in joints.items()},
        "refs": {"front": "ref_front.png"},
        "cameras": cams,
    }
    (guide_dir / "cameras.json").write_text(json.dumps(doc, indent=2) + "\n")
    text = prompt or compose_rig_orbit_prompt(rig, subject, pitch_deg=pitch_deg, style_desc=str(record.get("style_suffix", "")))
    (orbit_dir / "prompt.txt").write_text(text.strip() + "\n")
    summary = {
        "status": "ok",
        "rig": rig.id,
        "guide_dir": str(guide_dir),
        "frames": frames,
        "size": size,
        "pitch_deg": pitch_deg,
        "ortho_scale": round(ortho_scale, 4),
        "guide_sha": hashlib.sha256((guide_dir / "cameras.json").read_bytes()).hexdigest()[:16],
        "prompt_file": str(orbit_dir / "prompt.txt"),
    }
    (guide_dir / "guide.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def paint_rig_reference(
    char_dir: Path,
    rig_id: str,
    host: str,
    *,
    subject: str,
    style: str = "retro-dark-fantasy",
    seeds: tuple[int, ...] = (2001, 2002, 2003),
    az_deg: float = -40.0,
    pitch_deg: float = 10.0,
    size: int = 1024,
    denoise: float | None = None,
    name: str | None = None,
) -> dict[str, Any]:
    """Paint reference drafts of a creature over its rig mannequin seen three-quarters on.

    The mannequin fixes the stance and proportions the orbit guide will ask for; the style's
    img2img repaints it. Drafts land in `candidates/`; `pick_rig_reference` makes one `source.png`.
    """
    from . import comfy
    from . import orbit_guide as og
    from .generate import load_style

    rig = get_rig(rig_id)
    joints, prims = _rig_guide_parts(rig)
    st = load_style(style)
    lo, hi = _prim_bounds(prims)
    target = 0.5 * (lo + hi)
    cam = og.make_ortho_camera(az_deg, pitch_deg, target, float(np.linalg.norm(hi - lo)) / og.FIGURE_FILL_FRAC)
    shaded, _, _, _ = og.render_frame_analytic(prims, cam, size, lighting="even")
    (char_dir / "candidates").mkdir(parents=True, exist_ok=True)
    mannequin = char_dir / "mannequin.png"
    Image.fromarray(shaded, "RGB").save(mannequin)

    prompt = (
        f"{st['prefix']} {subject}, full-body creature standing on all four legs, seen three-quarters from the front, "
        "head toward the viewer, all four legs and the tail clearly visible and apart, "
        "isolated on a plain flat solid pure bright green background (#00FF00), no floor shadow, no text, no border "
        f"{st['suffix']}"
    )
    use_denoise = float(denoise if denoise is not None else st["denoise"])
    remote = comfy.upload(host, mannequin)
    drafts: dict[str, str] = {}
    for seed in seeds:
        out = char_dir / "candidates" / f"seed-{seed}.png"
        comfy.run(host, comfy.img2img_graph(st, remote, prompt, int(seed), use_denoise), out)
        drafts[str(seed)] = str(out.relative_to(char_dir))
    record = {
        "spec": "puppet-rig-reference/1",
        "name": name or char_dir.name,
        "rig": rig.id,
        "style": st,
        "style_suffix": st["suffix"],
        "subject": subject,
        "prompt": prompt,
        "view": {"az_deg": az_deg, "pitch_deg": pitch_deg, "size": size},
        "denoise": use_denoise,
        "host": host,
        "candidates": drafts,
        "picked": None,
    }
    (char_dir / "reference.json").write_text(json.dumps(record, indent=2) + "\n")
    return {"status": "ok", "rig": rig.id, "drafts": drafts, "record": str(char_dir / "reference.json")}


def pick_rig_reference(char_dir: Path, seed: int) -> dict[str, Any]:
    path = char_dir / "reference.json"
    record = json.loads(path.read_text())
    rel = record["candidates"].get(str(seed))
    if rel is None:
        raise ValueError(f"{char_dir}: no reference draft with seed {seed}; have {sorted(record['candidates'])}")
    shutil.copy2(char_dir / rel, char_dir / "source.png")
    record["picked"] = int(seed)
    path.write_text(json.dumps(record, indent=2) + "\n")
    return {"status": "ok", "picked": int(seed), "source": str(char_dir / "source.png")}


def build_cutout_bank(char_dir: Path, *, step: int = 3) -> dict[str, Any]:
    """Cut the orbit frames into `<char>/orbit/bank/cutouts/` with the manifest VDTM reads.

    The humanoid bank also segments every frame into puppet parts for the 2D rigs; a rig with no
    2D stage needs only the keyed frames.
    """
    from .orbit import FACING_NAMES, ORBIT_DIR, cutout_orbit_frame

    orbit_dir = char_dir / ORBIT_DIR
    run_path = orbit_dir / "run.json"
    run_rec = json.loads(run_path.read_text()) if run_path.exists() else {}
    guide_dir = Path(run_rec["guide_dir"]) if run_rec.get("guide_dir") else orbit_dir / "guide"
    cam_doc = json.loads((guide_dir / "cameras.json").read_text())
    cam_by_f = {int(c["frame"]): c for c in cam_doc["cameras"]}
    frame_files = sorted((orbit_dir / "frames").glob("*.png"))
    if not frame_files:
        raise FileNotFoundError(f"No orbit frames in {orbit_dir / 'frames'}; run `puppet-studio orbit run` first.")

    n_total = len(frame_files)
    canonical = [round(i * (n_total - 1) / 8) for i in range(8)] if n_total >= 8 else list(range(n_total))
    sampled = sorted(set(range(0, max(1, n_total - 1), max(1, step))) | set(canonical))
    sampled = [f for f in sampled if f < n_total and f in cam_by_f]

    bank_dir = orbit_dir / "bank"
    if bank_dir.exists():
        shutil.rmtree(bank_dir)
    (bank_dir / "cutouts").mkdir(parents=True)
    for f in sampled:
        cutout_orbit_frame(Image.open(frame_files[f])).save(bank_dir / "cutouts" / f"f{f:02d}.png")
    manifest = {
        "spec": "puppet-orbit-bank/1",
        "rig": cam_doc.get("rig", "humanoid"),
        "guide_dir": str(guide_dir.resolve()),
        "size": int(cam_doc["size"]),
        "pitch_deg": float(cam_doc["pitch_deg"]),
        "target": cam_doc["target"],
        "ortho_scale": float(cam_doc["ortho_scale"]),
        "joints_m": cam_doc["joints_m"],
        "sample_frames": sampled,
        "facing_frames": {FACING_NAMES[i]: canonical[i] for i in range(min(8, len(canonical)))},
        "frame_iou": {},
        "parts": {},
    }
    (bank_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return {"status": "ok", "rig": manifest["rig"], "bank_dir": str(bank_dir), "angles": len(sampled), "facing_frames": manifest["facing_frames"]}


# --- Second pass: repaint the orbit on the proxy's own shape -----------------------------------

def render_proxy_guide(char_dir: Path, *, encode_video: bool = True) -> dict[str, Any]:
    """Redraw a character's orbit guide from its own aligned proxy mesh, on the same cameras.

    The first guide is a capsule mannequin, and the video model follows a guide's outline
    closely. So the first orbit's paintings have the mannequin's limbs, the proxy has the
    limbs the 3D model made of them, and the two disagree by centimetres: hands painted on the
    thigh, mesh with no paint. A guide that is the proxy gives paintings that fit the proxy."""
    from . import orbit_guide as og
    from .orbit import ORBIT_DIR
    from .orbit_vdtm import VDTM_DIR, OrbitVDTMProxy, rasterize_gbuffer

    orbit_dir = char_dir / ORBIT_DIR
    guide_dir = orbit_dir / "guide"
    vdir = orbit_dir / VDTM_DIR
    cam_doc = json.loads((guide_dir / "cameras.json").read_text())
    size = int(cam_doc["size"])
    proxy = OrbitVDTMProxy(orbit_dir / "bank", vdir / "proxy.glb", tex_res=256, depth_res=256, cache_align=vdir / "aligned_mesh.npz")
    V, F, N = proxy.V_rest, proxy.F, proxy.N_rest
    backdrop = np.array(cam_doc.get("backdrop", og.DEFAULT_BACKDROP), dtype=np.float32)
    lighting = str(cam_doc.get("lighting", "even"))
    for sub in ("shaded", "depth"):
        (guide_dir / sub).mkdir(parents=True, exist_ok=True)
    for cam in cam_doc["cameras"]:
        f = int(cam["frame"])
        zb, tri, bary = rasterize_gbuffer(V, F, cam, size, cull_backface=True)
        ys, xs = np.nonzero(tri >= 0)
        faces = F[tri[ys, xs]]
        n = (N[faces] * bary[ys, xs][..., None]).sum(axis=1)
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-8)
        lum = np.asarray(og._shade_normals(
            n[:, 0].astype(np.float32), n[:, 1].astype(np.float32), n[:, 2].astype(np.float32), cam, lighting,
        ))
        shaded = np.tile(backdrop, (size, size, 1))
        shaded[ys, xs] = lum[:, None] * 255.0
        depth = np.zeros((size, size), dtype=np.uint8)
        d_norm = np.clip((zb[ys, xs] + og.DEPTH_HALF_RANGE_M) / (2.0 * og.DEPTH_HALF_RANGE_M), 0.0, 1.0)
        depth[ys, xs] = np.rint(40.0 + 215.0 * d_norm).clip(40, 255).astype(np.uint8)
        Image.fromarray(np.rint(shaded).clip(0, 255).astype(np.uint8), "RGB").save(guide_dir / "shaded" / f"{f:03d}.png")
        Image.fromarray(depth, "L").save(guide_dir / "depth" / f"{f:03d}.png")
    if encode_video:
        og._encode_lossless_mp4(guide_dir / "shaded", guide_dir / "shaded.mp4")
        og._encode_lossless_mp4(guide_dir / "depth", guide_dir / "depth.mp4")
    # Re-frame ref_front.png onto the proxy's exact depth/000.png bounds so Pass 2 does not start with a head-height jump.
    bd_tuple = tuple(int(c) for c in cam_doc.get("backdrop", og.DEFAULT_BACKDROP))
    src_front = char_dir / "source.png"
    if not src_front.is_file():
        src_front = guide_dir / "ref_front.png"
    if src_front.is_file() and (guide_dir / "depth" / "000.png").is_file():
        og.prepare_reference_painting(
            src_front, guide_dir / "ref_front.png", size=size, backdrop=bd_tuple,
            match_depth=guide_dir / "depth" / "000.png",
        )
    cam_doc["guide_shape"] = "proxy"
    (guide_dir / "cameras.json").write_text(json.dumps(cam_doc, indent=2) + "\n")
    return {"guide_dir": str(guide_dir), "frames": len(cam_doc["cameras"]), "fit": float(proxy.align_info.get("mean_iou", 0.0))}


def refine_orbit_on_proxy(
    char_dir: Path,
    host: str | None,
    *,
    seed: int | None = None,
    run_orbit: Any = None,
) -> dict[str, Any]:
    """The second pass: redraw the guide from the proxy, run the orbit again on it and cut a new bank.

    The proxy is kept. The paintings are the ones replaced, so the figure may drift from its first
    orbit; what it gains is paintings and mesh that agree. The first pass's bank, guide videos and
    alignment are kept once in `orbit/pass1/` (`restore_first_pass` puts them back). `run_orbit` is
    `orbit.run_orbit` unless a test passes its own."""
    from . import orbit as orbit_mod
    from .orbit import ORBIT_DIR
    from .orbit_vdtm import VDTM_DIR, OrbitVDTMProxy

    orbit_dir = char_dir / ORBIT_DIR
    guide_dir, bank_dir, vdir = orbit_dir / "guide", orbit_dir / "bank", orbit_dir / VDTM_DIR
    for need in (guide_dir / "cameras.json", bank_dir / "manifest.json", vdir / "proxy.glb"):
        if not need.exists():
            raise FileNotFoundError(f"{need} is missing: the second pass needs a first orbit, bank and proxy")
    run_rec = json.loads((orbit_dir / "run.json").read_text()) if (orbit_dir / "run.json").exists() else {}

    guide = render_proxy_guide(char_dir)
    fit_before = guide["fit"]
    pass1 = orbit_dir / "pass1"
    if not pass1.exists():
        (pass1 / "guide").mkdir(parents=True)
        shutil.copytree(bank_dir, pass1 / "bank")
        for name in ("run.json", "prompt.txt"):
            if (orbit_dir / name).exists():
                shutil.copy2(orbit_dir / name, pass1 / name)
        for name in ("aligned_mesh.npz", "aligned_mesh.json"):
            if (vdir / name).exists():
                shutil.copy2(vdir / name, pass1 / name)

    kwargs: dict[str, Any] = {"seed": int(seed if seed is not None else run_rec.get("seed", 610113050))}
    if "depth_strength" in run_rec:
        kwargs["depth_strength"] = float(run_rec["depth_strength"])
    if run_rec.get("prompt"):
        # Ask for exactly what the first pass asked for; only the guide's shape is new.
        kwargs["prompt_text"] = str(run_rec["prompt"])
    run = (run_orbit or orbit_mod.run_orbit)(char_dir, host, **kwargs)

    cam_doc = json.loads((guide_dir / "cameras.json").read_text())
    step = max(1, int(round((int(cam_doc["frames"]) - 1) / 24.0)))
    if cam_doc.get("rig"):
        build_cutout_bank(char_dir, step=step)
    else:
        orbit_mod.build_bank(char_dir, step=step)

    # The proxy is placed against the paintings, so it is placed again on the new ones.
    for name in ("aligned_mesh.npz", "aligned_mesh.json"):
        (vdir / name).unlink(missing_ok=True)
    proxy = OrbitVDTMProxy(bank_dir, vdir / "proxy.glb", tex_res=256, depth_res=256, cache_align=vdir / "aligned_mesh.npz")
    rec = {
        "status": "ok",
        "pass": 2,
        "guide_shape": "proxy",
        "seed": kwargs["seed"],
        "fit_before": round(float(fit_before), 4),
        "fit_after": round(float(proxy.align_info.get("mean_iou", 0.0)), 4),
        "orbit_seconds": run.get("seconds") if isinstance(run, dict) else None,
        "first_pass_kept_in": str(pass1),
    }
    (orbit_dir / "refine.json").write_text(json.dumps(rec, indent=2) + "\n")
    return rec


def restore_first_pass(char_dir: Path) -> dict[str, Any]:
    """Put back the first pass's bank and alignment that `refine_orbit_on_proxy` set aside.

    The capsule guide itself is not kept; the orbit-guide stage draws it again."""
    from .orbit import ORBIT_DIR
    from .orbit_vdtm import VDTM_DIR

    orbit_dir = char_dir / ORBIT_DIR
    pass1 = orbit_dir / "pass1"
    if not (pass1 / "bank" / "manifest.json").exists():
        raise FileNotFoundError(f"{pass1} holds no first pass to restore")
    shutil.rmtree(orbit_dir / "bank", ignore_errors=True)
    shutil.move(str(pass1 / "bank"), str(orbit_dir / "bank"))
    for name in ("run.json", "prompt.txt"):
        if (pass1 / name).exists():
            shutil.move(str(pass1 / name), str(orbit_dir / name))
    for name in ("aligned_mesh.npz", "aligned_mesh.json"):
        (orbit_dir / VDTM_DIR / name).unlink(missing_ok=True)
        if (pass1 / name).exists():
            shutil.move(str(pass1 / name), str(orbit_dir / VDTM_DIR / name))
    shutil.rmtree(pass1, ignore_errors=True)
    (orbit_dir / "refine.json").unlink(missing_ok=True)
    return {"status": "ok", "restored": "first pass", "bank_dir": str(orbit_dir / "bank")}

