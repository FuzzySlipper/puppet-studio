"""Compile a character folder (`character.json`, `pose.json`, `parts/parts_meta.json`)
into a declarative `puppet-spec/1` JSON consumed by `puppet-studio-core compile`.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from PIL import Image

from . import PART_NAMES, PART_Z
from .skeleton import rest_turns
from .segment import UNDERLAY, lerp


FACINGS = ("right", "left", "viewer")


def _smoothstep(a: float, b: float, x: float) -> float:
    t = max(0.0, min(1.0, (x - a) / (b - a)))
    return t * t * (3.0 - 2.0 * t)


def _ease_out(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return 1.0 - (1.0 - t) ** 3


def _grid_mesh(w: float, h: float, cols: int, rows: int, ox: float = 0.0, oy: float = 0.0) -> dict[str, Any]:
    """Build a uniform Catchlight `ClmMesh` centered at (0, 0) in local Y-up space."""
    verts: list[float] = []
    uvs: list[float] = []
    indices: list[int] = []
    for r in range(rows):
        v = r / (rows - 1)
        y = h * (0.5 - v)  # v=0 top (+h/2), v=1 bottom (-h/2)
        for c in range(cols):
            u = c / (cols - 1)
            x = w * (u - 0.5)
            verts.extend([round(x, 4), round(y, 4)])
            uvs.extend([round(u, 6), round(v, 6)])
    for r in range(rows - 1):
        for c in range(cols - 1):
            a = r * cols + c
            b = a + 1
            d = (r + 1) * cols + c
            e = d + 1
            indices.extend([a, d, b, b, d, e])
    return {
        "verts": verts,
        "uvs": uvs,
        "indices": {"U16": indices},
        "origin": [round(ox, 4), round(oy, 4)],
    }


def _grid_mesh_bounds(x0: float, y0: float, x1: float, y1: float, cols: int, rows: int) -> dict[str, Any]:
    """Build a Catchlight `ClmMesh` spanning explicit world-aligned bounds [x0..x1] x [y0..y1]."""
    verts: list[float] = []
    uvs: list[float] = []
    indices: list[int] = []
    for r in range(rows):
        v = r / (rows - 1)
        y = y1 - v * (y1 - y0)  # top to bottom
        for c in range(cols):
            u = c / (cols - 1)
            x = x0 + u * (x1 - x0)
            verts.extend([round(x, 4), round(y, 4)])
            uvs.extend([round(u, 6), round(v, 6)])
    for r in range(rows - 1):
        for c in range(cols - 1):
            a = r * cols + c
            b = a + 1
            d = (r + 1) * cols + c
            e = d + 1
            indices.extend([a, d, b, b, d, e])
    return {
        "verts": verts,
        "uvs": uvs,
        "indices": {"U16": indices},
        "origin": [0.0, 0.0],
    }


def _default_transform(tx: float = 0.0, ty: float = 0.0, rz: float = 0.0, sx: float = 1.0, sy: float = 1.0) -> dict[str, Any]:
    return {
        "translation": [round(tx, 4), round(ty, 4), 0.0],
        "rotation": [0.0, 0.0, round(rz, 5)],
        "scale": [round(sx, 5), round(sy, 5)],
    }


def _scalar_binding_1d(param: str, node: str, variant: str, values: list[float], keys: list[float] | None = None) -> dict[str, Any]:
    if keys is None:
        keys = [i / max(1, len(values) - 1) for i in range(len(values))]
    return {
        "params": [param],
        "key_positions": [keys],
        "node": node,
        "interpolate_mode": "Linear",
        "values": {
            variant: {
                "cells": [{"x": i, "y": 0, "value": round(v, 5)} for i, v in enumerate(values)]
            }
        },
    }


def _deform_binding_1d(param: str, node: str, cells_deltas: list[list[float]], keys: list[float] | None = None) -> dict[str, Any]:
    if keys is None:
        keys = [i / max(1, len(cells_deltas) - 1) for i in range(len(cells_deltas))]
    return {
        "params": [param],
        "key_positions": [keys],
        "node": node,
        "interpolate_mode": "Linear",
        "values": {
            "Deform": {
                "cells": [
                    {"x": i, "y": 0, "value": [round(v, 4) for v in deltas]}
                    for i, deltas in enumerate(cells_deltas)
                ]
            }
        },
    }


def _combat_reel_curve(idx: int) -> dict[str, float]:
    if idx < 18:
        u = idx / 18.0
        return {"breath": math.sin(2.0 * math.pi * u), "sway": 0.7 * math.sin(2.0 * math.pi * u)}
    elif idx < 32:
        u = (idx - 18) / 14.0
        if u < 0.35:
            t = _ease_out(u / 0.35)
            return {"windup": t, "breath": 0.4 * t}
        elif u < 0.58:
            t = _ease_out((u - 0.35) / 0.23)
            return {"windup": 1.0 - t, "attack": t}
        elif u < 0.74:
            return {"attack": 1.0}
        else:
            t = _smoothstep(0.74, 1.0, u)
            return {"attack": 1.0 - t}
    else:
        u = (idx - 32) / 16.0
        if u < 0.18:
            t = _ease_out(u / 0.18)
            return {"recoil": t}
        elif u < 0.42:
            return {"recoil": 1.0 - 0.15 * ((u - 0.18) / 0.24)}
        else:
            t = _smoothstep(0.42, 1.0, u)
            return {"recoil": 0.85 * (1.0 - t)}


WALK_FRAMES = 16  # one walk cycle, looping


def _build_clips(fps: int = 12, walk: bool = False) -> list[dict[str, Any]]:
    """Build standard Catchlight `catchlight.animations` clips:
    `combat_reel` (48f full showcase), `idle` (18f loop), `attack` (14f), `recoil` (16f),
    and for a walker `walk` (one 16-frame cycle).
    """
    params = ["breath", "sway", "windup", "attack", "recoil", "walk"]

    def make_clip(name: str, frame_poses: list[dict[str, float]]) -> dict[str, Any]:
        lanes = []
        for p in params:
            kfs = [
                {"frame": i, "value": round(fp.get(p, 0.0), 5)}
                for i, fp in enumerate(frame_poses)
            ]
            if any(abs(k["value"]) > 1e-5 for k in kfs):
                lanes.append({"param": p, "interpolation": "Linear", "keyframes": kfs})
        return {
            "name": name,
            "timestep": round(1.0 / fps, 6),
            "length": len(frame_poses),
            "lanes": lanes,
        }

    reel = [_combat_reel_curve(i) for i in range(48)]
    clips = [
        make_clip("combat_reel", reel),
        make_clip("idle", reel[0:18]),
        make_clip("attack", reel[18:32]),
        make_clip("recoil", reel[32:48]),
    ]
    if walk:
        clips.append(make_clip("walk", [{"walk": i / WALK_FRAMES} for i in range(WALK_FRAMES)]))
    return clips


def offset_part_node(base_node: dict[str, Any], base_rect: dict[str, Any], rect: dict[str, Any], node_id: str, tex_id: str, z: float) -> dict[str, Any]:
    """A copy of a part node for another image on the same pivot: an underlay or a wardrobe layer.
    It sits where its crop sits relative to the base part's crop, with the base mesh scaled to it."""
    node = json.loads(json.dumps(base_node))
    node["id"] = node["name"] = node_id
    node["z_order"] = z
    # The base node sits at its crop's centre relative to its pivot; move by the difference in centres (Y-up).
    dx = (rect["x"] + rect["w"] / 2.0) - (base_rect["x"] + base_rect["w"] / 2.0)
    dy = -((rect["y"] + rect["h"] / 2.0) - (base_rect["y"] + base_rect["h"] / 2.0))
    t = base_node["transform"]["translation"]
    node["transform"]["translation"] = [round(t[0] + dx, 4), round(t[1] + dy, 4), t[2]]
    part = node["kind"]["Part"]
    verts = part["mesh"]["verts"]
    sx, sy = rect["w"] / base_rect["w"], rect["h"] / base_rect["h"]
    part["mesh"]["verts"] = [round(verts[i] * (sx if i % 2 == 0 else sy), 4) for i in range(len(verts))]
    part["albedo"] = tex_id
    part["tint"] = [1.0, 1.0, 1.0]
    return node


def _two_bone(hip: tuple[float, float], target: tuple[float, float], l1: float, l2: float,
              bend: float) -> tuple[float, float]:
    """The knee for a leg from `hip` reaching `target` (world, y up), bent to the side `bend`
    says (the sign of the rest knee's turn); a target out of reach straightens the leg toward it."""
    dx, dy = target[0] - hip[0], target[1] - hip[1]
    d = math.hypot(dx, dy)
    if d < 1e-6:
        return hip[0], hip[1] - l1
    if d >= l1 + l2 or d <= abs(l1 - l2):
        return hip[0] + dx / d * l1, hip[1] + dy / d * l1
    a = (l1 * l1 - l2 * l2 + d * d) / (2 * d)
    h = math.sqrt(max(l1 * l1 - a * a, 0.0))
    mx, my = hip[0] + dx / d * a, hip[1] + dy / d * a
    side = 1.0 if bend >= 0 else -1.0
    return mx - side * dy / d * h, my + side * dx / d * h


def _angle(a: tuple[float, float], b: tuple[float, float]) -> float:
    return math.atan2(b[1] - a[1], b[0] - a[0])


def _wrap(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))


def _walk_skeleton(char_cfg: dict[str, Any]) -> dict[str, Any] | None:
    """The skeleton a walker's walk cycle is written on, seen from the rig's facing; None for a
    rig whose template doesn't walk (template "motion": "walk")."""
    if not char_cfg.get("template"):
        return None
    from .skeleton import facing
    from .templates import load_template

    template = load_template(char_cfg["template"])
    if template.get("motion") != "walk" or "skeleton" not in template:
        return None
    yaw = char_cfg.get("view_yaw")
    return template["skeleton"] if yaw is None else facing(template["skeleton"], float(yaw))


def _leg_rig(legs, j, img_to_world, part_center_world, parts_meta, rest_pose, motion, body_moves,
             make_group_node, make_part_node, z_of, tint):
    """Nodes and bindings for legs cut into parts: a pivot at each hip (on the root, moved with
    the body) and knee, turned into the rest pose (`rest_pose` thigh/shin directions), and
    turned back as the body moves so the feet stay where they stand. Returns the nodes, the
    bindings and how far to lift the figure so its lowest foot stays on the painted ground."""
    nodes, bindings = [], []
    geometry = {}
    for side in legs:
        hip, knee, ankle = (img_to_world(j[f"{side}_{n}"]) for n in ("hip", "knee", "ankle"))
        l1, l2 = math.dist(hip, knee), math.dist(knee, ankle)
        thigh_turn = _wrap(rest_pose[f"thigh_{side}"] - _angle(hip, knee)) if f"thigh_{side}" in rest_pose else 0.0
        thigh_dir = _angle(hip, knee) + thigh_turn
        rest_knee = (hip[0] + l1 * math.cos(thigh_dir), hip[1] + l1 * math.sin(thigh_dir))
        shin_dir = rest_pose.get(f"shin_{side}", _angle(knee, ankle) + thigh_turn)
        shin_turn = _wrap(shin_dir - _angle(knee, ankle) - thigh_turn)
        rest_ankle = (rest_knee[0] + l2 * math.cos(shin_dir), rest_knee[1] + l2 * math.sin(shin_dir))
        geometry[side] = (hip, knee, ankle, l1, l2, thigh_turn, shin_turn, rest_knee, rest_ankle)
    painted_low = min(geometry[s][2][1] for s in legs)
    rest_low = min(geometry[s][8][1] for s in legs)
    lift = round(painted_low - rest_low, 3)

    for side in legs:
        hip, knee, ankle, l1, l2, thigh_turn, shin_turn, rest_knee, rest_ankle = geometry[side]
        pivot, shin_pivot = f"leg_{side}_pivot", f"shin_{side}_pivot"
        thigh_c, shin_c = part_center_world(parts_meta[f"thigh_{side}"]), part_center_world(parts_meta[f"shin_{side}"])
        nodes += [
            make_group_node(pivot, "root", hip[0], hip[1], rz=thigh_turn),
            make_part_node(f"thigh_{side}", pivot, f"tex_thigh_{side}", float(parts_meta[f"thigh_{side}"]["w"]),
                           float(parts_meta[f"thigh_{side}"]["h"]), thigh_c[0] - hip[0], thigh_c[1] - hip[1],
                           z_of(f"thigh_{side}", PART_Z[f"thigh_{side}"]), part_tint=tint),
            make_group_node(shin_pivot, pivot, knee[0] - hip[0], knee[1] - hip[1], rz=shin_turn),
            make_part_node(f"shin_{side}", shin_pivot, f"tex_shin_{side}", float(parts_meta[f"shin_{side}"]["w"]),
                           float(parts_meta[f"shin_{side}"]["h"]), shin_c[0] - knee[0], shin_c[1] - knee[1],
                           z_of(f"shin_{side}", PART_Z[f"shin_{side}"]), part_tint=tint, rows=6),
        ]
        rest_thigh = _angle(hip, rest_knee)
        rest_bend = _wrap(_angle(rest_knee, rest_ankle) - rest_thigh)
        for param, fns in motion.items():
            moves, thigh_turns, shin_turns = [], [], []
            for fn in fns:
                dx, dy = body_moves(fn, hip) if fn else (0.0, 0.0)
                moved = (hip[0] + dx, hip[1] + dy)
                k = _two_bone(moved, rest_ankle, l1, l2, -rest_bend)
                thigh = _wrap(_angle(moved, k) - rest_thigh)
                bend = _wrap(_angle(k, rest_ankle) - _angle(moved, k))
                moves.append((round(dx, 4), round(dy, 4)))
                thigh_turns.append(round(thigh, 5))
                shin_turns.append(round(_wrap(bend - rest_bend), 5))
            if not any(m != (0.0, 0.0) for m in moves):
                continue
            bindings += [
                _scalar_binding_1d(param, pivot, "TransformTX", [m[0] for m in moves]),
                _scalar_binding_1d(param, pivot, "TransformTY", [m[1] for m in moves]),
                _scalar_binding_1d(param, pivot, "TransformRZ", thigh_turns),
                _scalar_binding_1d(param, shin_pivot, "TransformRZ", shin_turns),
            ]
    return nodes, bindings, lift


def build_puppet_spec(
    char_dir: Path,
    char_cfg: dict[str, Any],
    pose_json: dict[str, Any],
    parts_meta: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Assemble a complete declarative `puppet-spec/1` document from character config + pose + parts."""
    W, H = pose_json["size"]
    j = {k: list(v) for k, v in pose_json["joints"].items()}

    # Apply any live human pivot nudges stored in character.json!
    for k, pt in char_cfg.get("pivot_overrides", {}).items():
        j[k] = [float(pt[0]), float(pt[1])]

    def img_to_world(pt: list[float]) -> tuple[float, float]:
        return (pt[0] - W / 2.0, H - pt[1])

    def part_center_world(pm: dict[str, Any]) -> tuple[float, float]:
        return img_to_world([pm["x"] + pm["w"] / 2.0, pm["y"] + pm["h"] / 2.0])

    archetype = char_cfg.get("archetype", "melee")
    # Painted wide, posed narrow: character.json `rest_pose` says which way each arm bone points
    # at rest (from the template skeleton); the pivots turn the measured arms to it.
    rest = rest_turns(char_cfg["rest_pose"], j) if char_cfg.get("rest_pose") else {}
    tint = char_cfg.get("tint", [1.0, 1.0, 1.0])
    z_ov = char_cfg.get("z_order", {})

    def z_of(name: str, default: float) -> float:
        return float(z_ov.get(name, default))

    head_ov = char_cfg.get("head_override")
    parts_dir = char_dir / "parts"
    textures: list[dict[str, Any]] = []
    for pname in ["body_legs", "head", "upperarm_r", "forearm_r", "upperarm_l", "forearm_l"]:
        if pname == "head" and head_ov:
            continue
        textures.append({"id": f"tex_{pname}", "file": f"{pname}.png", "alpha": "Straight"})
    # Legs cut into parts (a template with "legs": "parts"), else part of body_legs.
    legs = [side for side in ("r", "l") if not parts_meta.get(f"thigh_{side}", {"empty": True})["empty"]]
    for side in legs:
        for pname in (f"thigh_{side}", f"shin_{side}"):
            textures.append({"id": f"tex_{pname}", "file": f"{pname}.png", "alpha": "Straight"})

    # Head override (swappable head PNG copied/referenced in parts/)
    head_w, head_h = float(parts_meta["head"]["w"]), float(parts_meta["head"]["h"])
    head_tex_id = "tex_head"
    if head_ov:
        hpath = (char_dir / head_ov["file"]).resolve()
        with Image.open(hpath) as him:
            scale = float(head_ov.get("scale", 1.0))
            head_w = him.size[0] * scale
            head_h = him.size[1] * scale
        head_tex_id = "tex_head_override"
        textures.append({"id": head_tex_id, "file": str(hpath), "alpha": "Straight"})

    # Weapon socket (optional)
    weapon_cfg = char_cfg.get("weapon")
    weapon_w = weapon_h = 0.0
    if weapon_cfg:
        wpath = (char_dir / weapon_cfg["file"]).resolve()
        with Image.open(wpath) as wim:
            wscale = float(weapon_cfg.get("scale", 1.0))
            weapon_w = wim.size[0] * wscale
            weapon_h = wim.size[1] * wscale
        textures.append({"id": "tex_weapon_l", "file": str(wpath), "alpha": "Straight"})

    # Compute joint pivots in Catchlight Y-up world coordinates
    neck_w = img_to_world(j["neck"])
    r_sho_w = img_to_world(lerp(j["r_shoulder"], j["r_elbow"], 0.14))
    r_elb_w = img_to_world(j["r_elbow"])
    l_sho_w = img_to_world(lerp(j["l_shoulder"], j["l_elbow"], 0.14))
    l_elb_w = img_to_world(j["l_elbow"])
    # The weapon hand's fist: an explicit `l_fist` joint, else the grip `measure`
    # found on the painting, else a guess along the forearm.
    measured_grip = pose_json.get("grip", {}).get("l")
    l_fist_pt = j.get("l_fist") or (measured_grip["point"] if measured_grip else None) or lerp(j["l_elbow"], j["l_wrist"], 1.18)
    l_fist_w = img_to_world(l_fist_pt)

    hip_y = img_to_world(lerp(j["r_hip"], j["l_hip"], 0.5))[1]
    ankle_y = max(img_to_world(j["r_ankle"])[1], img_to_world(j["l_ankle"])[1])

    # Build 5x9 MeshGroup cage spanning the full character height (pinned at ankles!).
    cage_cols, cage_rows = 5, 9
    cage_x0, cage_x1 = -W * 0.55, W * 0.55
    cage_y0, cage_y1 = -40.0, float(H) + 60.0
    cage_mesh = _grid_mesh_bounds(cage_x0, cage_y0, cage_x1, cage_y1, cage_cols, cage_rows)

    def make_part_node(
        nid: str,
        parent: str,
        tex_id: str,
        w: float,
        h: float,
        tx: float,
        ty: float,
        z: float,
        cols: int = 4,
        rows: int = 4,
        part_tint: list[float] | None = None,
    ) -> dict[str, Any]:
        return {
            "id": nid,
            "parent": parent,
            "name": nid,
            "enabled": True,
            "z_order": z,
            "transform": _default_transform(tx, ty),
            "lock_to_root": False,
            "kind": {
                "Part": {
                    "mesh": _grid_mesh(w, h, cols, rows),
                    "albedo": tex_id,
                    "opacity": 1.0,
                    "blend_mode": "Normal",
                    "tint": part_tint if part_tint is not None else [1.0, 1.0, 1.0],
                    "screen_tint": [0.0, 0.0, 0.0],
                    "masks": [],
                    "mask_threshold": 0.5,
                    "slots": [],
                }
            },
        }

    def make_group_node(nid: str, parent: str, tx: float, ty: float, rz: float = 0.0) -> dict[str, Any]:
        return {
            "id": nid,
            "parent": parent,
            "name": nid,
            "enabled": True,
            "z_order": 0.0,
            "transform": _default_transform(tx, ty, rz),
            "lock_to_root": False,
            "kind": "Group",
        }

    body_c = part_center_world(parts_meta["body_legs"])
    head_c = part_center_world(parts_meta["head"])
    ua_r_c = part_center_world(parts_meta["upperarm_r"])
    fa_r_c = part_center_world(parts_meta["forearm_r"])
    ua_l_c = part_center_world(parts_meta["upperarm_l"])
    fa_l_c = part_center_world(parts_meta["forearm_l"])

    nodes: list[dict[str, Any]] = [
        {
            "id": "root",
            "parent": None,
            "name": "Root",
            "enabled": True,
            "z_order": 0.0,
            "transform": _default_transform(),
            "lock_to_root": False,
            "kind": "Group",
        },
        {
            "id": "body_cage",
            "parent": "root",
            "name": "body_cage",
            "enabled": True,
            "z_order": 0.0,
            "transform": _default_transform(),
            "lock_to_root": False,
            "kind": {
                "MeshGroup": {
                    "mesh": cage_mesh,
                    "translate_children": True,
                }
            },
        },
        make_part_node(
            "body_legs",
            "body_cage",
            "tex_body_legs",
            float(parts_meta["body_legs"]["w"]),
            float(parts_meta["body_legs"]["h"]),
            body_c[0],
            body_c[1],
            z_of("body_legs", PART_Z["body_legs"]),
            cols=7,
            rows=13,
            part_tint=tint,
        ),
        make_group_node("head_pivot", "body_cage", neck_w[0], neck_w[1]),
        make_part_node(
            "head",
            "head_pivot",
            head_tex_id,
            head_w,
            head_h,
            float(head_ov["ox"]) if head_ov else (head_c[0] - neck_w[0]),
            float(head_ov["oy"]) if head_ov else (head_c[1] - neck_w[1]),
            z_of("head", PART_Z["head"]),
            cols=4,
            rows=4,
            part_tint=[1.0, 1.0, 1.0],
        ),
        make_group_node("arm_r_pivot", "body_cage", r_sho_w[0], r_sho_w[1], rz=float(rest.get("arm_r", 0.0))),
        make_part_node(
            "upperarm_r",
            "arm_r_pivot",
            "tex_upperarm_r",
            float(parts_meta["upperarm_r"]["w"]),
            float(parts_meta["upperarm_r"]["h"]),
            ua_r_c[0] - r_sho_w[0],
            ua_r_c[1] - r_sho_w[1],
            z_of("upperarm_r", PART_Z["upperarm_r"]),
            part_tint=tint,
        ),
        make_group_node("forearm_r_pivot", "arm_r_pivot", r_elb_w[0] - r_sho_w[0], r_elb_w[1] - r_sho_w[1],
                        rz=float(rest.get("forearm_r", 0.0))),
        make_part_node(
            "forearm_r",
            "forearm_r_pivot",
            "tex_forearm_r",
            float(parts_meta["forearm_r"]["w"]),
            float(parts_meta["forearm_r"]["h"]),
            fa_r_c[0] - r_elb_w[0],
            fa_r_c[1] - r_elb_w[1],
            z_of("forearm_r", PART_Z["forearm_r"]),
            part_tint=tint,
        ),
        make_group_node("arm_l_pivot", "body_cage", l_sho_w[0], l_sho_w[1], rz=float(rest.get("arm_l", 0.0))),
        make_part_node(
            "upperarm_l",
            "arm_l_pivot",
            "tex_upperarm_l",
            float(parts_meta["upperarm_l"]["w"]),
            float(parts_meta["upperarm_l"]["h"]),
            ua_l_c[0] - l_sho_w[0],
            ua_l_c[1] - l_sho_w[1],
            z_of("upperarm_l", PART_Z["upperarm_l"]),
            part_tint=tint,
        ),
        make_group_node("forearm_l_pivot", "arm_l_pivot", l_elb_w[0] - l_sho_w[0], l_elb_w[1] - l_sho_w[1],
                        rz=float(rest.get("forearm_l", 0.0))),
        make_part_node(
            "forearm_l",
            "forearm_l_pivot",
            "tex_forearm_l",
            float(parts_meta["forearm_l"]["w"]),
            float(parts_meta["forearm_l"]["h"]),
            fa_l_c[0] - l_elb_w[0],
            fa_l_c[1] - l_elb_w[1],
            z_of("forearm_l", PART_Z["forearm_l"]),  # wraps hilt in front of weapon_l!
            part_tint=tint,
        ),
    ]

    if weapon_cfg:
        gx = float(weapon_cfg.get("grip_x", 0.5))
        gy = float(weapon_cfg.get("grip_y", 0.78))
        # character.json's rest_rot wins; else the measured knuckle line; else a default lean.
        if "rest_rot" in weapon_cfg:
            w_rest = float(weapon_cfg["rest_rot"])
        elif measured_grip:
            w_rest = float(measured_grip["rest_rot"])
        else:
            w_rest = -0.48
        grip_tx = weapon_w * (0.5 - gx) + float(weapon_cfg.get("offset_x", 0.0))
        grip_ty = weapon_h * (gy - 0.5) + float(weapon_cfg.get("offset_y", 0.0))
        nodes.append(
            make_group_node(
                "weapon_pivot",
                "forearm_l_pivot",
                l_fist_w[0] - l_elb_w[0],
                l_fist_w[1] - l_elb_w[1],
                rz=w_rest,
            )
        )
        nodes.append(
            make_part_node(
                "weapon_l",
                "weapon_pivot",
                "tex_weapon_l",
                weapon_w,
                weapon_h,
                grip_tx,
                grip_ty,
                z_of("weapon_l", 3.0),  # behind clenched forearm_l fist!
                cols=3,
                rows=4,
                part_tint=[1.0, 1.0, 1.0],
            )
        )

    params = [
        {"id": "breath", "name": "breath", "min": -1.0, "max": 1.0, "default": 0.0},
        {"id": "sway", "name": "sway", "min": -1.0, "max": 1.0, "default": 0.0},
        {"id": "windup", "name": "windup", "min": 0.0, "max": 1.0, "default": 0.0},
        {"id": "attack", "name": "attack", "min": 0.0, "max": 1.0, "default": 0.0},
        {"id": "recoil", "name": "recoil", "min": 0.0, "max": 1.0, "default": 0.0},
    ]
    walk = _walk_skeleton(char_cfg)
    if walk is not None:
        params.append({"id": "walk", "name": "walk", "min": 0.0, "max": 1.0, "default": 0.0})

    # Build MeshGroup cage deform cells (feet pinned below ankle_y!).
    cage_verts = cage_mesh["verts"]
    n_cage = len(cage_verts) // 2
    scale_amp = max(80.0, neck_w[1] - hip_y) / 300.0

    def cage_delta(fn) -> list[float]:
        out: list[float] = []
        for vi in range(n_cage):
            vx, vy = cage_verts[vi * 2], cage_verts[vi * 2 + 1]
            wb = _smoothstep(ankle_y + 20.0, hip_y + 20.0, vy)
            wu = _smoothstep(hip_y - 30.0, neck_w[1], vy)
            dx, dy = fn(vx, vy, wb, wu)
            out.extend([dx, dy])
        return out

    # Which way the figure faces decides which way it moves (see docs/views.md). "right" and
    # "left" lunge sideways in the picture (a left-facing figure's motion is the right-facing one
    # mirrored); "viewer" (a first-person lineup foe) looms toward the camera instead.
    facing = char_cfg.get("facing", "right")
    if facing not in FACINGS:
        raise ValueError(f"character.json facing is one of {', '.join(FACINGS)}, not '{facing}'")
    mirror = -1.0 if facing == "left" else 1.0

    zero_cage = [0.0] * (n_cage * 2)
    # The body's motion: for each parameter key, how a point of the body moves.
    motion = {
        "breath": [lambda vx, vy, wb, wu: (-vx * 0.014 * wu, -8.5 * wu * scale_amp), None,
                   lambda vx, vy, wb, wu: (vx * 0.022 * wu, 11.0 * wu * scale_amp)],
        "sway": [lambda vx, vy, wb, wu: (-16.0 * wb * scale_amp, 0.0), None,
                 lambda vx, vy, wb, wu: (16.0 * wb * scale_amp, 0.0)],
    }
    if facing == "viewer":
        # Draw up and back, then drop the shoulders toward the camera; the root's scale does the rest.
        motion["windup"] = [None, lambda vx, vy, wb, wu: (0.0, 8.0 * wu * scale_amp)]
        motion["attack"] = [None, lambda vx, vy, wb, wu: (0.0, -12.0 * wu * scale_amp)]
        motion["recoil"] = [None, lambda vx, vy, wb, wu: (0.0, 10.0 * wu * scale_amp)]
    else:
        motion["windup"] = [None, lambda vx, vy, wb, wu: (mirror * (-34.0 * wb - 10.0 * wu) * scale_amp, -16.0 * wb * scale_amp)]
        motion["attack"] = [None, lambda vx, vy, wb, wu: (mirror * (44.0 * wb + 14.0 * wu) * scale_amp,
                                                          (-10.0 * wb + 8.0 * wu) * scale_amp)]
        motion["recoil"] = [None, lambda vx, vy, wb, wu: (mirror * (-44.0 * wb - 12.0 * wu) * scale_amp, -24.0 * wb * scale_amp)]
    br_lo, _, br_hi = [cage_delta(f) if f else zero_cage for f in motion["breath"]]
    sw_lo, _, sw_hi = [cage_delta(f) if f else zero_cage for f in motion["sway"]]
    wu_hi = cage_delta(motion["windup"][1])
    at_hi = cage_delta(motion["attack"][1])
    rc_hi = cage_delta(motion["recoil"][1])

    def body_moves(fn, point: tuple[float, float]) -> tuple[float, float]:
        """How far the body's motion `fn` moves a point of the body (world coordinates)."""
        vx, vy = point
        return fn(vx, vy, _smoothstep(ankle_y + 20.0, hip_y + 20.0, vy), _smoothstep(hip_y - 30.0, neck_w[1], vy))

    def rz(param: str, node: str, values: list[float]) -> dict[str, Any]:
        """A rotation binding, mirrored for a left-facing figure."""
        return _scalar_binding_1d(param, node, "TransformRZ", [mirror * v for v in values])

    caster = archetype == "caster"
    bindings: list[dict[str, Any]] = [
        _deform_binding_1d("breath", "body_cage", [br_lo, zero_cage, br_hi]),
        _deform_binding_1d("sway", "body_cage", [sw_lo, zero_cage, sw_hi]),
        _deform_binding_1d("windup", "body_cage", [zero_cage, wu_hi]),
        _deform_binding_1d("attack", "body_cage", [zero_cage, at_hi]),
        _deform_binding_1d("recoil", "body_cage", [zero_cage, rc_hi]),
        # Head & arms rotation bindings (melee vs caster archetypes)
        rz("breath", "head_pivot", [0.035, 0.0, -0.035]),
        rz("sway", "head_pivot", [0.05, 0.0, -0.05]),
        rz("windup", "head_pivot", [0.0, 0.10]),
        rz("attack", "head_pivot", [0.0, 0.07 if caster else -0.12]),
        rz("recoil", "head_pivot", [0.0, 0.24]),
        rz("breath", "arm_l_pivot", [-0.04, 0.0, 0.05]),
        rz("sway", "arm_l_pivot", [-0.05, 0.0, 0.05]),
        rz("windup", "arm_l_pivot", [0.0, 0.55]),
        rz("attack", "arm_l_pivot", [0.0, 0.42 if caster else -0.38]),
        rz("recoil", "arm_l_pivot", [0.0, 0.25]),
        rz("breath", "forearm_l_pivot", [0.03, 0.0, -0.03]),
        rz("windup", "forearm_l_pivot", [0.0, 0.50]),
        rz("attack", "forearm_l_pivot", [0.0, 0.28 if caster else -0.45]),
        rz("recoil", "forearm_l_pivot", [0.0, 0.35]),
        rz("breath", "arm_r_pivot", [0.04, 0.0, -0.05]),
        rz("sway", "arm_r_pivot", [-0.06, 0.0, 0.06]),
        rz("windup", "arm_r_pivot", [0.0, -0.32]),
        rz("attack", "arm_r_pivot", [0.0, -0.52 if caster else -0.42]),
        rz("recoil", "arm_r_pivot", [0.0, -0.30]),
        rz("windup", "forearm_r_pivot", [0.0, 0.55]),
        rz("attack", "forearm_r_pivot", [0.0, -0.95 if caster else -0.35]),
        rz("recoil", "forearm_r_pivot", [0.0, -0.55]),
    ]

    if weapon_cfg:
        bindings.extend(
            [
                rz("windup", "weapon_pivot", [0.0, 0.25]),
                rz("attack", "weapon_pivot", [0.0, -0.20 if caster else -0.55]),
            ]
        )
    if facing == "viewer":
        # Loom toward the camera: scale the whole figure (scale is multiplicative, so wind-up and
        # attack blend), with the root moved to keep the feet planted.
        for param, s_hi in (("windup", 0.97), ("attack", 1.10), ("recoil", 0.94)):
            bindings.append(_scalar_binding_1d(param, "root", "TransformSX", [1.0, s_hi]))
            bindings.append(_scalar_binding_1d(param, "root", "TransformSY", [1.0, s_hi]))
            bindings.append(_scalar_binding_1d(param, "root", "TransformTY", [0.0, round(ankle_y * (1.0 - s_hi), 3)]))

    if legs:
        leg_nodes, leg_bindings, lift = _leg_rig(
            legs, j, img_to_world, part_center_world, parts_meta, char_cfg.get("rest_pose", {}),
            motion, body_moves, make_group_node, make_part_node, z_of, tint)
        nodes.extend(leg_nodes)
        bindings.extend(leg_bindings)
        if lift:
            # Legs posed into the rest stance can stand taller or shorter than painted: lift the
            # whole figure so its lowest foot stays on the painted ground.
            nodes[0]["transform"] = _default_transform(0.0, lift)

    if walk is not None:
        # One walk cycle written on the skeleton, seen from this rig's facing: every limb pivot
        # turns with it and the body bobs (walk 0..1 is one cycle; its ends are the same pose).
        from .skeleton import walk_turns

        turns = walk_turns(walk)
        pivots = {"arm_r": "arm_r_pivot", "forearm_r": "forearm_r_pivot", "arm_l": "arm_l_pivot", "forearm_l": "forearm_l_pivot",
                  "thigh_r": "leg_r_pivot", "shin_r": "shin_r_pivot", "thigh_l": "leg_l_pivot", "shin_l": "shin_l_pivot"}
        present = {n["id"] for n in nodes}
        for bone, node in pivots.items():
            if node in present:
                bindings.append(_scalar_binding_1d("walk", node, "TransformRZ", turns[bone]))
                # Foreshortening: a limb swinging toward the camera looks shorter. The pivot's scale
                # works in the painting's axes, so it shortens a limb painted upright (the walkers'
                # rest pose hangs arms and legs down) along its length.
                if any(abs(v - 1.0) > 1e-3 for v in turns[f"{bone}:length"]):
                    bindings.append(_scalar_binding_1d("walk", node, "TransformSY", turns[f"{bone}:length"]))
        bindings.append(_scalar_binding_1d("walk", "root", "TransformTY", [-b for b in turns["bob"]]))

    # Underlays (segment.backfill_parts): each on its part's pivot, behind what hides it at rest.
    by_id = {n["id"]: n for n in nodes}
    for pname in PART_NAMES + [f"{part}_{side}" for side in legs for part in ("thigh", "shin")]:
        under = parts_meta.get(f"{pname}{UNDERLAY}")
        if not under or (pname == "head" and head_ov):
            continue
        node_id = f"{pname}{UNDERLAY}"
        nodes.append(offset_part_node(by_id[pname], parts_meta[pname], under, node_id, f"tex_{node_id}", float(under["z"])))
        textures.append({"id": f"tex_{node_id}", "file": under["file"], "alpha": "Straight"})

    return {
        "spec": "puppet-spec/1",
        "name": char_cfg.get("name", char_dir.name),
        "textures": textures,
        "structure": {
            "nodes": nodes,
            "params": params,
            "bindings": bindings,
            "welds": [],
        },
        "animations": _build_clips(int(char_cfg.get("fps", 12)), walk=walk is not None),
    }
