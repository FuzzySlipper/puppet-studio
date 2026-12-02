#!/usr/bin/env python3
"""VDTM topological Laplacian heat-diffusion skinning for 24-bone humanoid scaffolds.

Solves `(smooth_strength * L + diag(c)) W = diag(c) P` on a watertight voxel-remeshed proxy
(in Blender Z-up, -Y forward frame) using `scipy.sparse.linalg.spsolve`, then transfers smooth
top-4 bone weights to the full-resolution scaffold mesh with zero unweighted vertices.
"""
from __future__ import annotations

import argparse
import json
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree

BONE_RADII = {
    "Hips": 0.145,
    "Spine02": 0.140,
    "Spine01": 0.140,
    "Spine": 0.140,
    "neck": 0.075,
    "Head": 0.135,
    "LeftShoulder": 0.085,
    "RightShoulder": 0.085,
    "LeftArm": 0.062,
    "RightArm": 0.062,
    "LeftForeArm": 0.052,
    "RightForeArm": 0.052,
    "LeftHand": 0.055,
    "RightHand": 0.055,
    "LeftUpLeg": 0.088,
    "RightUpLeg": 0.088,
    "LeftLeg": 0.068,
    "RightLeg": 0.068,
    "LeftFoot": 0.058,
    "RightFoot": 0.058,
    "LeftToeBase": 0.048,
    "RightToeBase": 0.048,
}


def compute_laplacian_weights(
    V: np.ndarray,
    F: np.ndarray,
    bone_names: list[str],
    bone_heads: np.ndarray,
    bone_tails: np.ndarray,
    *,
    smooth_strength: float = 0.85,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Solve topological Laplacian heat-diffusion skinning on welded manifold proxy `(V, F)` (Z-up)."""
    n_v = len(V)
    n_b = len(bone_names)
    bidx = {name: i for i, name in enumerate(bone_names)}

    neck_z = float(bone_heads[bidx["neck"], 2]) if "neck" in bidx else float(np.percentile(V[:, 2], 82))
    head_z = float(bone_heads[bidx["Head"], 2]) if "Head" in bidx else neck_z + 0.08
    neck_x = float(bone_heads[bidx["neck"], 0]) if "neck" in bidx else 0.0
    neck_y = float(bone_heads[bidx["neck"], 1]) if "neck" in bidx else 0.0
    sh_z = float(bone_heads[bidx["LeftArm"], 2]) if "LeftArm" in bidx else neck_z - 0.06
    l_arm_x = float(bone_heads[bidx["LeftArm"], 0]) if "LeftArm" in bidx else 0.16
    r_arm_x = float(bone_heads[bidx["RightArm"], 0]) if "RightArm" in bidx else -0.16
    hip_z = float(bone_heads[bidx["Hips"], 2]) if "Hips" in bidx else float(np.percentile(V[:, 2], 52))

    in_head_col = (np.abs(V[:, 0] - neck_x) < 0.24) & (np.abs(V[:, 1] - neck_y) < 0.26)
    in_head_or_antler = (in_head_col & (V[:, 2] > neck_z + 0.04)) | (V[:, 2] > head_z + 0.05)

    dists = np.empty((n_v, n_b), dtype=np.float64)
    for bi, bname in enumerate(bone_names):
        a = bone_heads[bi].astype(np.float64).copy()
        b = bone_tails[bi].astype(np.float64).copy()
        ab = b - a
        seg_len = float(np.linalg.norm(ab))
        u = ab / max(seg_len, 1e-8)
        rad = BONE_RADII.get(bname, 0.075)

        if bname in ("LeftArm", "RightArm"):
            a = a + 0.10 * ab
            b = b - 0.05 * ab
        elif bname in ("LeftForeArm", "RightForeArm"):
            a = a + 0.04 * ab
            b = b - min(0.018, 0.08 * seg_len) * u
        elif bname in ("LeftHand", "RightHand"):
            a = a + min(0.008, 0.06 * seg_len) * u
            b = b + 0.05 * u
        elif bname == "Head":
            a = a + 0.02 * u
        elif bname == "Spine":
            b = b - np.array([0.0, 0.0, 0.035])

        ab_eff = b - a
        ab2 = max(float(np.dot(ab_eff, ab_eff)), 1e-8)
        t = np.clip(((V - a[None, :]) @ ab_eff) / ab2, 0.0, 1.0)
        closest = a[None, :] + t[:, None] * ab_eff[None, :]
        d = np.linalg.norm(V - closest, axis=1)

        if bname == "Head":
            d = np.where(V[:, 2] < neck_z - 0.02, d + 0.45, d)
        else:
            d = np.where(in_head_or_antler, d + 0.70, d)

        if bname.startswith("Left") and bname != "LeftShoulder":
            d = np.where(V[:, 0] < -0.01, d + 0.60, d)
        elif bname.startswith("Right") and bname != "RightShoulder":
            d = np.where(V[:, 0] > 0.01, d + 0.60, d)

        if bname in ("LeftForeArm", "LeftHand"):
            d = np.where((V[:, 0] < l_arm_x + 0.03) & (V[:, 2] < sh_z - 0.05), d + 0.35, d)
        elif bname in ("RightForeArm", "RightHand"):
            d = np.where((V[:, 0] > r_arm_x - 0.03) & (V[:, 2] < sh_z - 0.05), d + 0.35, d)
        elif bname in ("Hips", "Spine02", "Spine01", "LeftUpLeg", "RightUpLeg", "LeftLeg", "RightLeg"):
            out_l = (V[:, 0] > l_arm_x + 0.08) & (V[:, 2] > hip_z - 0.35)
            out_r = (V[:, 0] < r_arm_x - 0.08) & (V[:, 2] > hip_z - 0.35)
            d = np.where(out_l | out_r, d + 0.40, d)

        dists[:, bi] = d / max(rad, 0.035)

    min_d = dists.min(axis=1, keepdims=True)
    prior = np.exp(-4.5 * np.maximum(0.0, dists - min_d))
    prior /= np.maximum(prior.sum(axis=1, keepdims=True), 1e-8)

    e0 = np.concatenate([F[:, 0], F[:, 1], F[:, 2], F[:, 1], F[:, 2], F[:, 0]])
    e1 = np.concatenate([F[:, 1], F[:, 2], F[:, 0], F[:, 0], F[:, 1], F[:, 2]])
    edge_len = np.linalg.norm(V[e0] - V[e1], axis=1)
    edge_w = np.where(edge_len < 0.06, 1.0 / np.maximum(edge_len, 2e-3), 0.1 / np.maximum(edge_len, 2e-3))
    A = sparse.coo_matrix((edge_w, (e0, e1)), shape=(n_v, n_v)).tocsr()
    deg = np.asarray(A.sum(axis=1)).ravel()
    L = sparse.diags(deg) - A

    mean_deg = max(float(np.mean(deg)), 1e-4)
    # Clamp minimum degree scale > 0 so even isolated vertices keep M strictly diagonally dominant (SPD)
    c = (1.0 / np.maximum(min_d.ravel() ** 2 + 0.10, 0.10)) * np.maximum(deg / mean_deg, 0.05)

    dom0 = np.argmin(dists, axis=1)
    for boost_name, mult in (("Head", 4.0), ("LeftHand", 2.0), ("RightHand", 2.0)):
        if boost_name in bidx:
            c = np.where(dom0 == bidx[boost_name], c * mult, c)

    M = smooth_strength * L + sparse.diags(c)
    W = spsolve(M.tocsc(), prior * c[:, None])
    if not np.all(np.isfinite(W)):
        raise RuntimeError("laplacian_skin: non-finite weights returned by spsolve")
    W = np.clip(W, 0.0, None)
    W /= np.maximum(W.sum(axis=1, keepdims=True), 1e-8)

    if "Head" in bidx:
        head_bi = bidx["Head"]
        dom = np.argmax(W, axis=1)
        head_zone = in_head_or_antler & ((dom == head_bi) | (V[:, 2] > head_z + 0.03) | (W[:, head_bi] > 0.35))
        t_rigid = np.clip((V[:, 2] - (neck_z + 0.02)) / 0.045, 0.0, 1.0)
        t_rigid = t_rigid * t_rigid * (3.0 - 2.0 * t_rigid)
        blend = np.where(head_zone, t_rigid, 0.0)
        if np.any(blend > 1e-4):
            W_rigid = np.zeros_like(W)
            W_rigid[:, head_bi] = 1.0
            W = (1.0 - blend[:, None]) * W + blend[:, None] * W_rigid
            W /= np.maximum(W.sum(axis=1, keepdims=True), 1e-8)

    stats: dict[str, int] = {}
    for side in ("Left", "Right"):
        hn, fn = f"{side}Hand", f"{side}ForeArm"
        if hn in bidx and fn in bidx:
            hbi, fbi = bidx[hn], bidx[fn]
            stats[f"{side}_hand_proxy_verts"] = int((np.argmax(W, axis=1) == hbi).sum())
            stats[f"{side}_wrist_blend_verts"] = int(((W[:, hbi] > 0.05) & (W[:, fbi] > 0.05)).sum())
    return W, dom0, stats


def transfer_weights_to_mesh(
    V_proxy: np.ndarray,
    W_proxy: np.ndarray,
    V_mesh: np.ndarray,
    *,
    k: int = 6,
    max_influences: int = 4,
) -> tuple[np.ndarray, np.ndarray]:
    """Transfer smooth weights from voxel proxy to high-res mesh via inverse-distance kNN."""
    tree = cKDTree(V_proxy)
    d, idx = tree.query(V_mesh, k=min(k, len(V_proxy)), workers=-1)
    if d.ndim == 1:
        d, idx = d[:, None], idx[:, None]
    w_idw = 1.0 / np.maximum(d, 1e-4) ** 2
    w_idw /= w_idw.sum(axis=1, keepdims=True)
    W_mesh = np.einsum("nk,nkb->nb", w_idw, W_proxy[idx])
    k_eff = min(max_influences, W_mesh.shape[1])
    order = np.argsort(-W_mesh, axis=1)[:, :k_eff]
    top_w = np.take_along_axis(W_mesh, order, axis=1)
    top_w = np.where(top_w > 0.01, top_w, 0.0)
    top_w /= np.maximum(top_w.sum(axis=1, keepdims=True), 1e-8)
    return order.astype(np.int32), top_w.astype(np.float32)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("input_npz")
    ap.add_argument("output_npz")
    ap.add_argument("--smooth", type=float, default=0.85)
    args = ap.parse_args()

    data = np.load(args.input_npz, allow_pickle=True)
    V_proxy = data["proxy_verts"].astype(np.float64)
    F_proxy = data["proxy_faces"].astype(np.int32)
    V_mesh = data["mesh_verts"].astype(np.float64)
    bone_names = [str(x) for x in data["bone_names"].tolist()]
    bone_heads = data["bone_heads"].astype(np.float64)
    bone_tails = data["bone_tails"].astype(np.float64)

    W_proxy, _, stats = compute_laplacian_weights(
        V_proxy, F_proxy, bone_names, bone_heads, bone_tails, smooth_strength=args.smooth
    )
    bone_ids, bone_weights = transfer_weights_to_mesh(V_proxy, W_proxy, V_mesh)

    dom_mesh = bone_ids[:, 0]
    for side in ("Left", "Right"):
        if f"{side}Hand" in bone_names and f"{side}ForeArm" in bone_names:
            hi, fi = bone_names.index(f"{side}Hand"), bone_names.index(f"{side}ForeArm")
            stats[f"{side}_hand_mesh_verts"] = int((dom_mesh == hi).sum())
            has_h = np.any((bone_ids == hi) & (bone_weights > 0.05), axis=1)
            has_f = np.any((bone_ids == fi) & (bone_weights > 0.05), axis=1)
            stats[f"{side}_wrist_blend_mesh_verts"] = int((has_h & has_f).sum())

    np.savez_compressed(args.output_npz, bone_ids=bone_ids, bone_weights=bone_weights, stats_json=json.dumps(stats))
    print("laplacian_skin:", json.dumps(stats))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
