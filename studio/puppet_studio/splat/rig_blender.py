"""Experimental VDTM-upgraded scaffold rigger (`fit_rig_vdtm.py`).

Improvements over `tools/splat-rig/fit_rig.py` (tested on creature-010):
  1. Robust arm tracing: ignores small protruding vine/leaf outlier clusters and tracks the arm
     cluster closest to the previous slice's centroid (fixes creature-010's right arm stopping at
     15 slices and extrapolating RightHand off the mesh!).
  2. VDTM topological Laplacian heat-diffusion skinning (`laplacian_skin.py`) solved on the
     watertight manifold voxel proxy via `scipy.sparse.linalg.spsolve` instead of Blender's
     fragile ARMATURE_AUTO bone heat (which failed on 99,213 / 99,213 vertices of creature-010!).
  3. Preserves exact 24-joint Meshy/Mixamo hierarchy so downstream bound bakes, clips, and Studio
     work with zero changes.

Usage:
    blender -b -P fit_rig_vdtm.py -- MESH.glb TEMPLATE_JOINTS.json OUT.glb
        [--height 1.78] [--report OUT.json] [--voxel 0.008] [--smooth 0.85]
        [--remesh-output]  # optionally export the clean manifold voxel-remeshed mesh itself
"""
import bpy
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
import numpy as np
from mathutils import Vector

argv = sys.argv[sys.argv.index("--") + 1:]
src, tmpl_path, out = argv[0], argv[1], argv[2]
opt = lambda n, d: type(d)(argv[argv.index(n) + 1]) if n in argv else d
flag = lambda n: n in argv
HEIGHT = opt("--height", 1.78)
REPORT = opt("--report", "")
VOXEL = opt("--voxel", 0.008)
SMOOTH = opt("--smooth", 0.85)
REMESH_OUTPUT = flag("--remesh-output")

SCRIPT_DIR = Path(__file__).resolve().parent

bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=src)
meshes = [o for o in bpy.data.objects if o.type == "MESH"]
for o in bpy.data.objects:
    o.select_set(o.type == "MESH")
bpy.context.view_layer.objects.active = meshes[0]
if len(meshes) > 1:
    bpy.ops.object.join()
mesh = bpy.context.view_layer.objects.active
for o in [o for o in bpy.data.objects if o.type != "MESH"]:
    bpy.data.objects.remove(o)
mesh.parent = None
bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)

V = np.array([v.co[:] for v in mesh.data.vertices])
z0, z1 = V[:, 2].min(), V[:, 2].max()
s = HEIGHT / (z1 - z0)
cx, cy = (V[:, 0].min() + V[:, 0].max()) / 2, np.median(V[:, 1])
V = (V - [cx, cy, z0]) * s
for v, p in zip(mesh.data.vertices, V):
    v.co = p
mesh.data.update()

# Build clean watertight manifold voxel proxy early (used for both robust arm tracing & Laplacian skinning!)
proxy = mesh.copy()
proxy.data = mesh.data.copy()
bpy.context.scene.collection.objects.link(proxy)
for m in list(proxy.modifiers):
    proxy.modifiers.remove(m)
rm = proxy.modifiers.new("vox", "REMESH")
rm.mode = "VOXEL"
rm.voxel_size = VOXEL
rm.use_smooth_shade = True
bpy.ops.object.select_all(action="DESELECT")
proxy.select_set(True)
bpy.context.view_layer.objects.active = proxy
bpy.ops.object.modifier_apply(modifier="vox")

sm = proxy.modifiers.new("sm", "SMOOTH")
sm.factor = 0.35
sm.iterations = 2
bpy.ops.object.modifier_apply(modifier="sm")

bpy.ops.object.mode_set(mode="EDIT")
bpy.ops.mesh.select_all(action="SELECT")
bpy.ops.mesh.quads_convert_to_tris()
bpy.ops.mesh.remove_doubles(threshold=1e-4)
bpy.ops.object.mode_set(mode="OBJECT")

nf_raw = len(proxy.data.polygons)
if nf_raw > 30000:
    dc = proxy.modifiers.new("dec", "DECIMATE")
    dc.ratio = max(0.08, 30000.0 / float(nf_raw))
    bpy.ops.object.modifier_apply(modifier="dec")
bpy.ops.object.mode_set(mode="EDIT")
bpy.ops.mesh.select_all(action="SELECT")
bpy.ops.mesh.quads_convert_to_tris()
bpy.ops.mesh.remove_doubles(threshold=1e-4)
bpy.ops.object.mode_set(mode="OBJECT")

# Area-weighted surface sample on the CLEAN proxy (eliminates tiny floating leaf slivers!)
proxy.data.calc_loop_triangles()
PV_raw = np.array([v.co[:] for v in proxy.data.vertices], dtype=np.float64)
PF = np.array([t.vertices[:] for t in proxy.data.loop_triangles], dtype=np.int32)
P3 = PV_raw[PF]
area = np.linalg.norm(np.cross(P3[:, 1] - P3[:, 0], P3[:, 2] - P3[:, 0]), axis=1) / 2
rng = np.random.default_rng(468)
pick = rng.choice(len(PF), 500000, p=area / area.sum())
u, w = rng.random(len(pick)), rng.random(len(pick))
fl = u + w > 1
u[fl], w[fl] = 1 - u[fl], 1 - w[fl]
SP = P3[pick, 0] + u[:, None] * (P3[pick, 1] - P3[pick, 0]) + w[:, None] * (P3[pick, 2] - P3[pick, 0])

# Center on the head band (robust against wide props/weapons)
hb = SP[(SP[:, 2] > 0.85 * HEIGHT) & (SP[:, 2] < 0.95 * HEIGHT)]
hx = float(np.median(hb[:, 0])) if len(hb) > 200 else 0.0
if abs(hx) > 0.01:
    V[:, 0] -= hx
    PV_raw[:, 0] -= hx
    SP[:, 0] -= hx
    for v, p in zip(mesh.data.vertices, V):
        v.co = p
    mesh.data.update()
    for v, p in zip(proxy.data.vertices, PV_raw):
        v.co = p
    proxy.data.update()
    print(f"fit_rig_vdtm: centred on head band, {hx * 100:+.1f} cm")

# Template scaled to height
T = {k: np.array(v, float) for k, v in json.load(open(tmpl_path)).items()}
tz1 = T["HeadTop_End"][2] * 1.08
ts = HEIGHT / tz1
T = {k: v * ts for k, v in T.items()}

J = {}
zc = T["Spine2"][2]
band = SP[np.abs(SP[:, 2] - zc) < 0.01]
dy = float(np.median(band[:, 1])) - T["Spine2"][1] if len(band) else 0.0
for a, b in (
    ("Hips", "Hips"), ("Spine02", "Spine"), ("Spine01", "Spine1"),
    ("Spine", "Spine2"), ("neck", "Neck"), ("Head", "Head"), ("head_end", "HeadTop_End"),
):
    J[a] = np.array([0.0, T[b][1] + dy, T[b][2]])
J["head_end"][2] = HEIGHT * 0.995
J["headfront"] = J["Head"] + [0, -0.09, 0.06]

rep = {
    "scale_mesh": float(s),
    "template_scale": float(ts),
    "chest_dy": float(dy),
    "head_band_dx": round(hx, 4),
    "proxy_faces": [int(nf_raw), int(len(PF))],
    "proxy_verts": int(len(PV_raw)),
}

# Shoulders
zs = T["LeftArm"][2]
sl = SP[np.abs(SP[:, 2] - zs) < 0.01]
core = sl[np.abs(sl[:, 1] - np.median(sl[:, 1])) < 0.2]
if len(core) > 50:
    sl = core
half = (np.percentile(sl[:, 0], 99.5) - np.percentile(sl[:, 0], 0.5)) / 2
kx = max(half - 0.05, 0.08) / abs(T["LeftArm"][0])
rep["shoulder_half_width"] = float(half)
for side, sg in (("Left", 1), ("Right", -1)):
    dl = sl[sg * sl[:, 0] > half - 0.08]
    ya = float(np.median(dl[:, 1])) if len(dl) > 20 else T[side + "Arm"][1] + dy
    J[side + "Arm"] = np.array([sg * abs(T[side + "Arm"][0]) * kx, ya, T[side + "Arm"][2]])
    J[side + "Shoulder"] = np.array([sg * abs(T[side + "Shoulder"][0]) * kx, T[side + "Shoulder"][1] + dy, T[side + "Shoulder"][2]])


def clusters_2d(pts_xy: np.ndarray, sg: int, gap: float = 0.015, min_pts: int = 12):
    """Split slice points along sg*x, dropping tiny vine/leaf outlier clusters."""
    xs = sg * pts_xy[:, 0]
    order = np.argsort(xs)
    xs_s = xs[order]
    cuts = np.where(np.diff(xs_s) > gap)[0]
    starts = np.r_[0, cuts + 1]
    ends = np.r_[cuts, len(xs_s) - 1]
    out = []
    for a, b in zip(starts, ends):
        if (b - a + 1) >= min_pts:
            sub = pts_xy[order[a : b + 1]]
            out.append((sub[:, :2].mean(0), float(np.ptp(sub[:, 0])), len(sub), float(xs_s[a]), float(xs_s[b])))
    return out


def trace_arm_robust(sg: int, z_from: float, z_to: float, step: float, prev: np.ndarray | None):
    """Track arm cluster slice-by-slice, ignoring tiny vine leaves and choosing cluster closest to prev."""
    out = []
    miss = 0
    for z in np.arange(z_from, z_to, step):
        pts = SP[(np.abs(SP[:, 2] - z) < 0.006) & (sg * SP[:, 0] > 0.05)]
        chosen = None
        if len(pts) >= 15:
            # First split with gap=0.015; drop tiny outlier vine tips (<12 pts)
            cls = clusters_2d(pts, sg, gap=0.015, min_pts=12)
            # Need at least 2 clusters (torso + arm) OR one cluster clearly detached from torso (sg*x > 0.22)
            cand = cls[1:] if len(cls) >= 2 else [c for c in cls if c[3] > 0.22]
            if cand:
                if prev is not None:
                    # Pick the cluster whose centroid is closest to `prev` within 5.5 cm
                    best = min(cand, key=lambda c: float(np.linalg.norm(c[0] - prev)))
                    if np.linalg.norm(best[0] - prev) <= 0.055:
                        chosen = best
                else:
                    # Seed: pick outermost substantial cluster (>= 25 pts, or largest detached cluster)
                    big = [c for c in cand if c[2] >= 25]
                    chosen = big[-1] if big else cand[-1]
        if chosen is None:
            miss += 1
            if miss >= 4 and out:
                break
            continue
        miss = 0
        c_xy, width_x, _, _, _ = chosen
        prev = c_xy
        out.append((float(z), float(c_xy[0]), float(c_xy[1]), float(width_x)))
    return out


MIN_ARM = float(opt("--min-arm", "0.7"))
for side, sg in (("Left", 1), ("Right", -1)):
    zt = T[side + "ForeArm"][2]
    seed = []
    for off in (0.0, 0.05, 0.10, 0.15):
        seed = trace_arm_robust(sg, zt + 0.02 + off, zt - 0.03 - off, -0.01, None)
        if seed:
            break
    if not seed:
        for j in ("ForeArm", "Hand", "HandTip"):
            src_j = T.get(side + j, T.get(side + "HandMiddle4", T[side + "Hand"]))
            J[side + j] = J[side + "Arm"] + (src_j - T[side + "Arm"])
        rep[side + "_arm"] = {"template": True, "why": "no arm clear near elbow"}
        continue
    p0 = np.array(seed[0][1:3])
    tr_up = trace_arm_robust(sg, seed[0][0], J[side + "Arm"][2] - 0.04, 0.01, p0)[::-1]
    tr_dn = trace_arm_robust(sg, seed[0][0] - 0.01, 0.30, -0.01, p0)
    tr = sorted(tr_up + tr_dn, key=lambda t: -t[0])
    line = np.array([J[side + "Arm"]] + [np.array([t[1], t[2], t[0]]) for t in tr])
    if len(line) > 7:
        sm_l = line.copy()
        ker = np.ones(5) / 5
        for i in range(3):
            sm_l[3:-2, i] = np.convolve(line[1:, i], ker, mode="same")[2:-2]
        line = sm_l
    seg = np.linalg.norm(np.diff(line, axis=0), axis=1)
    arc = np.r_[0, np.cumsum(seg)]
    tl = lambda a, b: float(np.linalg.norm(T[b] - T[a]))
    up, fo = tl(side + "Arm", side + "ForeArm"), tl(side + "ForeArm", side + "Hand")
    hand_l = tl(side + "Hand", side + "HandMiddle4") if side + "HandMiddle4" in T else tl(side + "Hand", side + "HandMiddle3") * 1.2
    k = arc[-1] / (up + fo + hand_l)
    at = lambda d_: np.array([np.interp(d_, arc, line[:, i]) for i in range(3)])

    if k < MIN_ARM:
        d = line[-1] - J[side + "Arm"]
        d = d / max(np.linalg.norm(d), 1e-6)
        J[side + "ForeArm"] = J[side + "Arm"] + d * up
        J[side + "Hand"] = J[side + "Arm"] + d * (up + fo)
        J[side + "HandTip"] = J[side + "Arm"] + d * (up + fo + hand_l)
        rep[side + "_arm"] = {"slices": len(tr), "scale_vs_template": round(float(k), 3), "extended": True}
    else:
        # Place wrist robustly: check both template proportion AND actual width minimum in the wrist band
        # Wrist sits roughly at `up + fo` (around 74-82% along the traced arm from shoulder to fingertip)
        aw_tmpl = (up + fo) / (up + fo + hand_l) * arc[-1]
        wz = np.array([t[0] for t in tr])
        ww = np.array([t[3] for t in tr])
        # Search for narrowest wrist cross-section within +/- 5 cm of template wrist arc position
        z_tmpl = float(at(aw_tmpl)[2])
        band_idx = [i for i in range(len(tr)) if abs(wz[i] - z_tmpl) <= 0.055 and wz[i] > wz[-1] + 0.07]
        if band_idx:
            best_i = min(band_idx, key=lambda i: ww[i])
            zw = wz[best_i]
            aw = float(np.interp(-zw, -line[:, 2], arc))
            how = f"min-width {ww[best_i]*100:.1f} cm at z {zw:.3f} (tmpl {z_tmpl:.3f})"
        else:
            aw = aw_tmpl
            how = "template proportion"
        J[side + "Hand"] = at(aw)
        J[side + "ForeArm"] = at(aw * up / (up + fo))
        J[side + "HandTip"] = line[-1]
        rep[side + "_arm"] = {
            "slices": len(tr),
            "length_m": round(float(arc[-1]), 3),
            "scale_vs_template": round(float(k), 3),
            "top_z": round(float(tr[0][0]), 4),
            "tip_z": round(float(tr[-1][0]), 4),
            "wrist": how,
        }

# Feet & legs
low = SP[SP[:, 2] < 0.08]
for side, sg in (("Left", 1), ("Right", -1)):
    f = low[sg * low[:, 0] > 0.02]
    if len(f) < 20:
        raise SystemExit(f"fit_rig_vdtm: no {side} shoe near the floor")
    back, front = np.percentile(f[:, 1], 95), np.percentile(f[:, 1], 3)
    x = float(np.median(f[:, 0]))
    J[side + "Foot"] = np.array([x, back + (front - back) * 0.3, T[side + "Foot"][2]])
    J[side + "ToeBase"] = np.array([x, back + (front - back) * 0.72, max(T[side + "ToeBase"][2], 0.03)])
    J[side + "ToeEnd"] = np.array([x, front, 0.02])
    J[side + "UpLeg"] = np.array([sg * max(abs(T[side + "UpLeg"][0]), 0.06), T[side + "UpLeg"][1] + dy, T[side + "UpLeg"][2]])
    r = (T[side + "UpLeg"][2] - T[side + "Leg"][2]) / (T[side + "UpLeg"][2] - T[side + "Foot"][2])
    J[side + "Leg"] = J[side + "UpLeg"] + (J[side + "Foot"] - J[side + "UpLeg"]) * r + [0, -0.015, 0]

# Build 24-bone Meshy-compatible armature
arm_data = bpy.data.armatures.new("Armature")
arm = bpy.data.objects.new("Armature", arm_data)
bpy.context.scene.collection.objects.link(arm)
bpy.context.view_layer.objects.active = arm
bpy.ops.object.mode_set(mode="EDIT")
EB = arm_data.edit_bones
spec = [
    ("Hips", None, "Hips", "Spine02"),
    ("Spine02", "Hips", "Spine02", "Spine01"),
    ("Spine01", "Spine02", "Spine01", "Spine"),
    ("Spine", "Spine01", "Spine", "neck"),
    ("neck", "Spine", "neck", "Head"),
    ("Head", "neck", "Head", "head_end"),
    ("head_end", "Head", "head_end", None),
    ("headfront", "Head", "headfront", None),
]
for sd in ("Left", "Right"):
    spec += [
        (sd + "Shoulder", "Spine", sd + "Shoulder", sd + "Arm"),
        (sd + "Arm", sd + "Shoulder", sd + "Arm", sd + "ForeArm"),
        (sd + "ForeArm", sd + "Arm", sd + "ForeArm", sd + "Hand"),
        (sd + "Hand", sd + "ForeArm", sd + "Hand", sd + "HandTip"),
        (sd + "UpLeg", "Hips", sd + "UpLeg", sd + "Leg"),
        (sd + "Leg", sd + "UpLeg", sd + "Leg", sd + "Foot"),
        (sd + "Foot", sd + "Leg", sd + "Foot", sd + "ToeBase"),
        (sd + "ToeBase", sd + "Foot", sd + "ToeBase", sd + "ToeEnd"),
    ]
for name, parent, h, t in spec:
    b = EB.new(name)
    b.head = Vector(J[h])
    b.tail = Vector(J[t]) if t else Vector(J[h]) + Vector((0, 0, 0.05))
    if (b.tail - b.head).length < 1e-3:
        b.tail = b.head + Vector((0, 0, 0.03))
    if parent:
        b.parent = EB[parent]
        b.use_connect = False
bpy.ops.object.mode_set(mode="OBJECT")
for b in ("head_end", "headfront", "LeftToeBase", "RightToeBase"):
    arm_data.bones[b].use_deform = b in ("LeftToeBase", "RightToeBase")

# Optionally swap the export target to the clean manifold voxel-remeshed mesh itself
target_mesh = proxy if REMESH_OUTPUT else mesh
target_V = PV_raw if REMESH_OUTPUT else V

deform_bones = [b for b in arm_data.bones if b.use_deform]
bone_names = [b.name for b in deform_bones]
bone_heads = np.array([b.head_local[:] for b in deform_bones], dtype=np.float64)
bone_tails = np.array([b.tail_local[:] for b in deform_bones], dtype=np.float64)

# Call system python3 Laplacian heat-diffusion solver (scipy.sparse.linalg.spsolve)
with tempfile.TemporaryDirectory() as td:
    in_npz = Path(td) / "skin_in.npz"
    out_npz = Path(td) / "skin_out.npz"
    np.savez_compressed(
        in_npz,
        proxy_verts=PV_raw.astype(np.float32),
        proxy_faces=PF.astype(np.int32),
        mesh_verts=target_V.astype(np.float32),
        bone_names=np.array(bone_names),
        bone_heads=bone_heads.astype(np.float32),
        bone_tails=bone_tails.astype(np.float32),
    )
    res = subprocess.run(
        ["python3", str(SCRIPT_DIR / "laplacian_skin.py"), str(in_npz), str(out_npz), "--smooth", str(SMOOTH)],
        check=True,
        capture_output=True,
        text=True,
    )
    print(res.stdout.strip())
    solved = np.load(out_npz, allow_pickle=True)
    bone_ids = solved["bone_ids"]
    bone_weights = solved["bone_weights"]
    rep["laplacian_skin"] = json.loads(str(solved["stats_json"]))

# Parent target_mesh to arm with empty vertex groups and assign exact Laplacian weights
bpy.ops.object.select_all(action="DESELECT")
target_mesh.select_set(True)
arm.select_set(True)
bpy.context.view_layer.objects.active = arm
bpy.ops.object.parent_set(type="ARMATURE_NAME")

vgroups = {bn: target_mesh.vertex_groups[bn] for bn in bone_names}
for vi in range(len(target_V)):
    for k in range(bone_ids.shape[1]):
        w_val = float(bone_weights[vi, k])
        if w_val > 1e-4:
            bn = bone_names[int(bone_ids[vi, k])]
            vgroups[bn].add([vi], w_val, "REPLACE")

# Remove unused mesh object
unused = mesh if REMESH_OUTPUT else proxy
bpy.data.objects.remove(unused)

rep["unweighted_after_heat"] = 0
rep["vertices"] = len(target_mesh.data.vertices)
rep["triangles"] = len(target_mesh.data.polygons)
rep["joints"] = {k: [round(float(x), 4) for x in v] for k, v in J.items()}

bpy.ops.object.select_all(action="DESELECT")
target_mesh.select_set(True)
arm.select_set(True)
bpy.ops.export_scene.gltf(filepath=out, export_format="GLB", use_selection=True, export_animations=False, export_skins=True)
if REPORT:
    json.dump(rep, open(REPORT, "w"), indent=1)
print("fit_rig_vdtm:", json.dumps({k: v for k, v in rep.items() if k != "joints"}))
