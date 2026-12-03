"""Focused checks for the parametric hand-slot pipeline (`hand_parts.py`)."""

from __future__ import annotations

import numpy as np

from puppet_studio.hand_parts import (
    bake_hand_vertex_gradient,
    build_hand_mesh,
    compute_wrist_anchors,
    pack_hand_parts_binary,
    sample_skin_palette,
    slice_mesh_at_wrist_planes,
    split_hand_triangles,
    wrist_frame,
)

WRIST_MARGIN_M = -0.068


def _make_forearm_cylinder(elbow: np.ndarray, wrist: np.ndarray, radius: float = 0.032) -> tuple[np.ndarray, np.ndarray]:
    """Build a triangulated cylinder extending 12 cm past the wrist so triangles cross the cut plane."""
    axis = wrist - elbow
    axis = axis / np.linalg.norm(axis)
    ref = np.array([0.0, 0.0, 1.0]) if abs(axis[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    u = np.cross(axis, ref)
    u /= np.linalg.norm(u)
    v = np.cross(axis, u)

    n_rings = 9
    n_seg = 12
    ts = np.linspace(-0.18, 0.14, n_rings)
    verts = []
    for t in ts:
        c = wrist + axis * t
        for k in range(n_seg):
            ang = 2.0 * np.pi * k / n_seg
            verts.append(c + radius * (np.cos(ang) * u + np.sin(ang) * v))
    V = np.asarray(verts, dtype=np.float64)
    faces = []
    for r in range(n_rings - 1):
        for k in range(n_seg):
            k1 = (k + 1) % n_seg
            a = r * n_seg + k
            b = r * n_seg + k1
            c = (r + 1) * n_seg + k
            d = (r + 1) * n_seg + k1
            faces.append([a, b, d])
            faces.append([a, d, c])
    return V, np.asarray(faces, dtype=np.int32)


def test_planar_wrist_slice_removes_straddling_triangles_and_centers_anchors():
    bones = ("pelvis", "spine1", "spine2", "head", "upperarm_r", "forearm_r", "upperarm_l", "forearm_l")
    rj = {
        "r_elbow": [-0.30, 1.15, 0.0],
        "r_wrist": [-0.38, 0.88, 0.03],
        "l_elbow": [0.30, 1.15, 0.0],
        "l_wrist": [0.38, 0.88, 0.03],
    }
    vr, fr = _make_forearm_cylinder(np.array(rj["r_elbow"]), np.array(rj["r_wrist"]))
    vl, fl = _make_forearm_cylinder(np.array(rj["l_elbow"]), np.array(rj["l_wrist"]))
    V = np.vstack([vr, vl])
    F = np.vstack([fr, fl + len(vr)])
    N = np.tile(np.array([[0.0, 0.0, 1.0]]), (len(V), 1))
    b_ids = np.zeros((len(V), 4), dtype=np.int32)
    b_ids[: len(vr), 0] = 5  # forearm_r
    b_ids[len(vr) :, 0] = 7  # forearm_l
    b_wts = np.zeros((len(V), 4), dtype=np.float64)
    b_wts[:, 0] = 1.0
    fb = np.tile(np.array([[0.65, 0.44, 0.34]]), (len(V), 1))

    body_mask = np.ones(len(F), dtype=bool)
    head_mask = np.zeros(len(F), dtype=bool)
    V2, N2, F2, bi2, bw2, fb2, bm2, hm2 = slice_mesh_at_wrist_planes(
        V, N, F, b_ids, b_wts, fb, body_mask, head_mask, rj, bones
    )
    assert bool(bm2.all()) and not bool(hm2.any())
    assert len(F2) > len(F)  # Straddling triangles were split along the cut planes

    hr_m, hl_m, h_bones = split_hand_triangles(V2, F2, bi2, bw2, rj, bones)
    assert h_bones["bone_r"] == 5 and h_bones["bone_l"] == 7
    assert hr_m.any() and hl_m.any()

    # Every vertex of a right-hand triangle should lie on or past the exact cut plane
    el_r, wr_r = np.array(rj["r_elbow"]), np.array(rj["r_wrist"])
    along_r, _, _ = wrist_frame(el_r, wr_r, -1.0)
    proj_hr = (V2[np.unique(F2[hr_m])] - wr_r[None, :]) @ along_r
    assert float(proj_hr.min()) >= WRIST_MARGIN_M - 1e-4

    bc_m = (~hr_m) & (~hl_m)
    anchors = compute_wrist_anchors(V2, F2, bc_m, hr_m, hl_m, rj)
    assert set(anchors.keys()) == {"r", "l"}
    # Bilateral symmetry of hand width/length
    assert abs(anchors["r"]["hand_width"] - anchors["l"]["hand_width"]) < 1e-6
    assert abs(anchors["r"]["hand_len"] - anchors["l"]["hand_len"]) < 1e-6
    # Cut-ring centroid sits right on the cut plane
    expected_c_r = wr_r + along_r * WRIST_MARGIN_M
    assert float(np.linalg.norm(anchors["r"]["center"] - expected_c_r)) < 0.006


def test_parametric_hand_packing_and_skin_gradient_bake():
    rj = {
        "r_elbow": [-0.30, 1.15, 0.0],
        "r_wrist": [-0.38, 0.88, 0.03],
        "l_elbow": [0.30, 1.15, 0.0],
        "l_wrist": [0.38, 0.88, 0.03],
    }
    blob, meta = pack_hand_parts_binary(
        [("fist", "r", 5), ("fist", "l", 7), ("open", "r", 5), ("open", "l", 7)],
        rest_joints=rj,
        height_m=1.76,
    )
    assert meta["stride"] == 28
    assert set(meta["parts"].keys()) == {"fist_r", "fist_l", "open_r", "open_l"}
    for name, info in meta["parts"].items():
        assert info["vertex_count"] > 4000
        assert info["vtx"]["length"] == info["vertex_count"] * 28
        assert info["idx"]["length"] == info["index_count"] * 2
    assert len(blob) > 400_000

    # Verify 3-stop procedural skin gradient bake multiplies back cleanly with midtone
    pal = {"shadow": [0.40, 0.24, 0.18], "mid": [0.68, 0.46, 0.36], "lit": [0.88, 0.68, 0.54]}
    V, N, F, shade, mat_ids = build_hand_mesh("fist", elbow=np.array(rj["r_elbow"]), wrist=np.array(rj["r_wrist"]), side="r")
    assert len(V) == len(N) == len(shade) == len(mat_ids)
    baked = bake_hand_vertex_gradient(N, shade, pal)
    assert baked.shape == shade.shape
    # Lit normals should be brighter than shadow normals
    key = np.array([0.28, 0.72, 0.64], dtype=np.float32)
    key /= np.linalg.norm(key)
    dots = N @ key
    assert float(baked[dots > 0.6].mean()) > float(baked[dots < -0.4].mean())

    # Fallback palette sampling works cleanly with synthetic skin vertices
    bones = ("pelvis", "forearm_r", "forearm_l")
    bi = np.zeros((10, 4), dtype=np.int32)
    bi[:, 0] = 1
    bw = np.zeros((10, 4), dtype=np.float64)
    bw[:, 0] = 1.0
    pts = np.tile(np.array(rj["r_wrist"]), (10, 1))
    cols = np.linspace([0.38, 0.22, 0.16], [0.86, 0.66, 0.52], 10)
    sampled = sample_skin_palette(pts, cols, bi, bw, rj, bones)
    assert set(sampled.keys()) == {"shadow", "mid", "lit"}
    assert sum(sampled["shadow"]) < sum(sampled["mid"]) < sum(sampled["lit"])
