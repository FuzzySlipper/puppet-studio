#!/usr/bin/env python3
"""Experimental VDTM-initialized 3DGS trainer (`train_loop_splat_vdtm.py`).

Minimal, controlled fork of `rusty-dagger/authoring/tools/people/splat/gsplat/train_loop_splat.py`
adding only:
  1. Surface-aligned normal quaternion & flattened-disc initial scale loading when `quats` is
     present in `init_points.npz` (disable with `--no-normal-init` for ablation).
  2. Lightweight mid-run validation PSNR snapshots at `--eval-steps` (e.g. `5000,7500,10000`)
     so we can measure convergence curves and test shorter step budgets.
"""
import argparse
import json
import math
import os
import random
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from gsplat import rasterization, MCMCStrategy

C0 = 0.28209479177387814


def ssim(x, y, ws=11):
    c = torch.arange(ws, device=x.device) - ws // 2
    g = torch.exp(-(c ** 2) / (2 * 1.5 ** 2))
    g = g / g.sum()
    w = (g[:, None] * g[None, :]).expand(x.shape[1], 1, ws, ws)
    f = lambda t: F.conv2d(t, w, padding=ws // 2, groups=t.shape[1])
    mx, my = f(x), f(y)
    sx, sy, sxy = f(x * x) - mx ** 2, f(y * y) - my ** 2, f(x * y) - mx * my
    C1, C2 = 0.01 ** 2, 0.03 ** 2
    return (((2 * mx * my + C1) * (2 * sxy + C2)) / ((mx ** 2 + my ** 2 + C1) * (sx + sy + C2))).mean()


def rodrigues(v):
    theta = v.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    k = v / theta
    K = torch.zeros(v.shape[0], 3, 3, device=v.device)
    K[:, 0, 1], K[:, 0, 2], K[:, 1, 0] = -k[:, 2], k[:, 1], k[:, 2]
    K[:, 1, 2], K[:, 2, 0], K[:, 2, 1] = -k[:, 0], -k[:, 1], k[:, 0]
    s, c = torch.sin(theta)[..., None], torch.cos(theta)[..., None]
    return torch.eye(3, device=v.device) + s * K + (1 - c) * (K @ K)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("out")
    ap.add_argument("--steps", type=int, default=15000)
    ap.add_argument("--cap", type=int, default=400000)
    ap.add_argument("--anchor-weight", type=float, default=4.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--freeze-poses", action="store_true")
    ap.add_argument("--pose-lr", type=float, default=2e-5)
    ap.add_argument("--opacity-reg", type=float, default=0.0)
    ap.add_argument("--scale-reg", type=float, default=0.01)
    ap.add_argument("--shell", help="unsigned distance grid of scaffold surface")
    ap.add_argument("--shell-reach", type=float, default=0.015)
    ap.add_argument("--no-normal-init", action="store_true")
    ap.add_argument("--eval-steps", default="5000,7500,10000")
    a = ap.parse_args()

    eval_steps = {int(x) for x in a.eval_steps.split(",") if x.strip()}
    os.makedirs(a.out, exist_ok=True)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    random.seed(a.seed)

    meta = json.load(open(a.data + "/views.json"))
    roles = [v["role"] for v in meta["views"]]
    grey = torch.tensor(np.array(meta["views"][0].get("background", [122, 122, 122])) / 255, dtype=torch.float32, device="cuda")
    cams = np.load(a.data + "/cameras.npz")
    base_view = torch.from_numpy(cams["viewmats"]).float().cuda()
    base_K = torch.from_numpy(cams["Ks"]).float().cuda()

    files = sorted(os.listdir(a.data + "/images"), key=lambda f: (len(f), f))
    rgba = np.stack([np.asarray(Image.open(f"{a.data}/images/{f}").convert("RGBA"), np.uint8) for f in files])
    H, W = rgba.shape[1:3]
    images = torch.from_numpy(rgba)

    ignore = {}
    if os.path.isdir(a.data + "/ignore"):
        for f in os.listdir(a.data + "/ignore"):
            if f in files:
                ignore[files.index(f)] = torch.from_numpy(np.asarray(Image.open(f"{a.data}/ignore/{f}").convert("L")) > 127)
        print(f"ignore masks on {len(ignore)} views", flush=True)

    n = len(files)
    anchors = [i for i, r in enumerate(roles) if r == "anchor"]
    rings = [i for i, r in enumerate(roles) if r == "ring"]
    held = [i for i, r in enumerate(roles) if r == "heldout"]
    exact = [i for i, r in enumerate(roles) if r == "exact"]

    weights = [a.anchor_weight if roles[i] == "anchor" else 1.0 for i in anchors + rings]
    vweight = [float(meta["views"][i].get("weight", 1.0)) if i < len(meta["views"]) else 1.0 for i in range(n)]
    vscale = [float(meta["views"][i].get("loss_scale", 1.0)) if i < len(meta["views"]) else 1.0 for i in range(n)]
    weights = [w * vweight[i] for i, w in zip(anchors + rings, weights)]
    if rings:
        weights = [w * len(rings) / max(len(anchors), 1) / 4 if roles[i] == "anchor" else w for i, w in zip(anchors + rings, weights)]
    train = anchors + rings

    init = np.load(a.data + "/init_points.npz")
    p = torch.from_numpy(init["points"]).float().cuda()
    col = torch.from_numpy(init["colors"]).float().cuda()
    N = p.shape[0]
    spacing = float(init["spacing"])

    use_normal_init = ("quats" in init) and (not a.no_normal_init)
    if use_normal_init:
        q0 = torch.from_numpy(init["quats"]).float().cuda()
        q0 = F.normalize(q0, dim=-1)
        # Flattened surface-aligned discs: tangential xy = 0.75 * spacing, normal z = 0.25 * spacing
        s0 = torch.empty((N, 3), device="cuda")
        s0[:, 0] = math.log(spacing * 0.75)
        s0[:, 1] = math.log(spacing * 0.75)
        s0[:, 2] = math.log(spacing * 0.25)
        print(f"normal-aligned disc init: N={N}, spacing={spacing:.5f}", flush=True)
    else:
        q0 = torch.cat([torch.ones(N, 1, device="cuda"), torch.zeros(N, 3, device="cuda")], 1)
        s0 = torch.log(torch.full((N, 3), spacing * 0.6, device="cuda"))

    params = torch.nn.ParameterDict({
        "means": torch.nn.Parameter(p.clone()),
        "scales": torch.nn.Parameter(s0),
        "quats": torch.nn.Parameter(q0),
        "opacities": torch.nn.Parameter(torch.logit(torch.full((N,), 0.6, device="cuda"))),
        "sh0": torch.nn.Parameter(((col - 0.5) / C0).unsqueeze(1)),
    })
    pose = torch.nn.ParameterDict({
        "rot": torch.nn.Parameter(torch.zeros(n, 3, device="cuda")),
        "trans": torch.nn.Parameter(torch.zeros(n, 3, device="cuda")),
        "logf": torch.nn.Parameter(torch.zeros(n, 1, device="cuda")),
    })
    movable = torch.zeros(n, 1, device="cuda")
    for i in anchors + held:
        if i != 0 and not (a.freeze_poses and roles[i] == "anchor"):
            movable[i] = 1
    scene_scale = float((p.max(0).values - p.min(0).values).norm() / 2)
    lrs = {"means": 1.6e-4 * scene_scale, "scales": 5e-3, "quats": 1e-3, "opacities": 5e-2, "sh0": 2.5e-3}
    opts = {k: torch.optim.Adam([{"params": [params[k]], "name": k}], lr=lrs[k], eps=1e-15) for k in params}
    pose_opt = torch.optim.Adam(pose.parameters(), lr=a.pose_lr)
    mean_sched = torch.optim.lr_scheduler.ExponentialLR(opts["means"], gamma=0.01 ** (1.0 / a.steps))
    strategy = MCMCStrategy(cap_max=a.cap, refine_start_iter=300, refine_stop_iter=int(a.steps * 0.8), refine_every=100)
    strategy.check_sanity(params, opts)
    state = strategy.initialize_state()

    shell = None
    if a.shell:
        sh = np.load(a.shell)
        dist = torch.from_numpy(sh["dist"].astype(np.float32)).cuda()
        gz, gy, gx = torch.gradient(dist, spacing=float(sh["voxel"]))
        grad = F.normalize(torch.stack([gx, gy, gz]), dim=0)
        shell = (
            torch.cat([dist[None], grad])[None],
            torch.from_numpy(sh["origin"]).float().cuda(),
            float(sh["voxel"]),
            torch.tensor(dist.shape[::-1], device="cuda").float(),
        )
        print(f"shell {tuple(dist.shape)} voxel {float(sh['voxel']):.4f} reach {a.shell_reach}", flush=True)

    def shell_at(pts):
        vol, origin, voxel, dims = shell
        g = ((pts - origin) / voxel / (dims - 1) * 2 - 1).clamp(-1, 1)
        v = F.grid_sample(vol, g[None, None, None], mode="bilinear", padding_mode="border", align_corners=True)[0, :, 0, 0]
        return v[0], v[1:].T

    def hold_in_shell():
        with torch.no_grad():
            d, g = shell_at(params["means"])
            params["means"].sub_(g * (d - a.shell_reach).clamp(min=0)[:, None])

    def camera(i):
        R = rodrigues(pose["rot"][i : i + 1] * movable[i] + 1e-9)
        delta = torch.eye(4, device="cuda")[None].repeat(1, 1, 1)
        delta[:, :3, :3] = R
        delta[:, :3, 3] = pose["trans"][i : i + 1] * movable[i]
        view = delta @ base_view[i : i + 1]
        K = base_K[i : i + 1].clone()
        s = torch.exp(pose["logf"][i] * movable[i])
        K = torch.cat([K[:, :2, :2] * s, K[:, :2, 2:]], 2)
        K = torch.cat([K, base_K[i : i + 1, 2:]], 1)
        return view, K

    def scales():
        return torch.exp(params["scales"])

    def render(view, K, bg):
        out = rasterization(
            params["means"],
            F.normalize(params["quats"], dim=-1),
            scales(),
            torch.sigmoid(params["opacities"]),
            params["sh0"],
            view,
            K,
            W,
            H,
            sh_degree=0,
            packed=False,
            near_plane=0.01,
            far_plane=50.0,
            backgrounds=bg[None],
            render_mode="RGB",
        )
        return out[0][0].permute(2, 0, 1), out[1][0].permute(2, 0, 1), out[2]

    def target(i, bg):
        t = images[i].cuda().float().div(255).permute(2, 0, 1)
        return t[:3] * t[3:] + bg[:, None, None] * (1 - t[3:]), t[3:]

    def psnr(x, y, mask=None):
        e = (x - y) ** 2
        e = e.mean() if mask is None else (e * mask).sum() / (mask.sum() * 3).clamp_min(1)
        return round(float(-10 * math.log10(float(e) + 1e-12)), 3)

    t0 = time.time()
    curve = []
    for step in range(a.steps):
        i = random.choices(train, weights)[0]
        bg = torch.rand(3, device="cuda")
        view, K = camera(i)
        r, alpha, info = render(view, K, bg)
        t, m = target(i, bg)
        if i in ignore:
            keep = (~ignore[i]).cuda().float()[None]
            r = r * keep + t * (1 - keep)
            alpha = alpha * keep + m * (1 - keep)
        if vscale[i] < 1.0:
            k = max(1, round(1 / vscale[i]))
            r, t, alpha, m = (F.avg_pool2d(x[None], k)[0] for x in (r, t, alpha, m))
        loss = 0.8 * (r - t).abs().mean() + 0.2 * (1 - ssim(r[None], t[None])) + 0.1 * (alpha - m).abs().mean()
        opacity = torch.sigmoid(params["opacities"])
        loss = loss + a.opacity_reg * opacity.mean() + a.scale_reg * torch.exp(params["scales"]).mean()

        strategy.step_pre_backward(params, opts, state, step, info)
        loss.backward()
        for k, o in opts.items():
            o.step()
            o.zero_grad(set_to_none=True)
        if step > 200:
            pose_opt.step()
        pose_opt.zero_grad(set_to_none=True)
        mean_sched.step()
        strategy.step_post_backward(params, opts, state, step, info, lr=mean_sched.get_last_lr()[0])
        if shell is not None:
            hold_in_shell()

        if step % 1000 == 0:
            print(f"step {step} loss {loss.item():.4f} gs {len(params['means'])} {time.time() - t0:.0f}s", flush=True)

        if (step + 1) in eval_steps and (step + 1) < a.steps:
            with torch.no_grad():
                a_psnrs, a_spsnrs = [], []
                for vi in anchors[::max(1, len(anchors) // 8)]:
                    vw, K_ = camera(vi)
                    rr, aa, _ = render(vw, K_, grey)
                    tt, mm = target(vi, grey)
                    un = ((mm + aa) > 0.1).float()
                    a_psnrs.append(psnr(rr, tt))
                    a_spsnrs.append(psnr(rr, tt, un))
                e_psnrs, e_spsnrs = [], []
                for vi in (exact[:8] if exact else held[:8]):
                    vw, K_ = camera(vi)
                    rr, aa, _ = render(vw, K_, grey)
                    tt, mm = target(vi, grey)
                    un = ((mm + aa) > 0.1).float()
                    e_psnrs.append(psnr(rr, tt))
                    e_spsnrs.append(psnr(rr, tt, un))
                snap = {
                    "step": step + 1,
                    "seconds": round(time.time() - t0, 1),
                    "anchor_psnr": round(float(np.mean(a_psnrs)), 3),
                    "anchor_subj": round(float(np.mean(a_spsnrs)), 3),
                    "val_psnr": round(float(np.mean(e_psnrs)), 3) if e_psnrs else None,
                    "val_subj": round(float(np.mean(e_spsnrs)), 3) if e_spsnrs else None,
                }
                curve.append(snap)
                print("EVAL", json.dumps(snap), flush=True)

    if shell is not None:
        for _ in range(4):
            hold_in_shell()

    for k in params:
        params[k].requires_grad_(False)
    opacity = torch.sigmoid(params["opacities"])
    score = {
        "gaussians": len(params["means"]),
        "seconds": round(time.time() - t0, 1),
        "normal_init": use_normal_init,
        "curve": curve,
        "opacity": {
            "median": round(float(opacity.median()), 4),
            "over_0.5": int((opacity > 0.5).sum()),
            "over_0.02": int((opacity > 0.02).sum()),
        },
    }
    if shell is not None:
        d = shell_at(params["means"])[0]
        score["shell"] = {
            "reach": a.shell_reach,
            "median": round(float(d.median()), 5),
            "p99": round(float(d.quantile(0.99)), 5),
            "max": round(float(d.max()), 5),
        }

    for i in held:
        fit = torch.optim.Adam([pose["rot"], pose["trans"], pose["logf"]], lr=2e-3)
        for _ in range(400):
            view, K = camera(i)
            bg = torch.rand(3, device="cuda")
            r, alpha, _ = render(view, K, bg)
            t, m = target(i, bg)
            l = (r - t).abs().mean() + 0.5 * (alpha - m).abs().mean()
            l.backward()
            fit.step()
            fit.zero_grad(set_to_none=True)

    with torch.no_grad():
        for i in anchors + held + exact:
            view, K = camera(i)
            r, alpha, _ = render(view, K, grey)
            t, m = target(i, grey)
            union = ((m + alpha) > 0.1).float()
            score.setdefault("views", []).append({
                "name": meta["views"][i]["name"],
                "role": roles[i],
                "psnr": psnr(r, t),
                "subject_psnr": psnr(r, t, union),
            })
        for role in ("anchor", "heldout", "exact"):
            vals = [v for v in score["views"] if v["role"] == role]
            if vals:
                score[role] = {
                    "psnr": round(float(np.mean([v["psnr"] for v in vals])), 3),
                    "subject_psnr": round(float(np.mean([v["subject_psnr"] for v in vals])), 3),
                }
        print("SCORE", json.dumps({k: score[k] for k in ("anchor", "heldout", "exact", "opacity") if k in score}), flush=True)
        json.dump(score, open(a.out + "/score.json", "w"), indent=1)
        vm, ks = [], []
        for i in range(n):
            view, K = camera(i)
            vm.append(view[0].cpu().numpy())
            ks.append(K[0].cpu().numpy())
        np.savez_compressed(a.out + "/poses.npz", viewmats=np.array(vm), Ks=np.array(ks))
        rgb = (params["sh0"][:, 0] * C0 + 0.5).clamp(0, 1)
        np.savez_compressed(
            a.out + "/splat.npz",
            means=params["means"].cpu().numpy(),
            scales=torch.log(scales()).cpu().numpy(),
            quats=F.normalize(params["quats"], dim=-1).cpu().numpy(),
            opacities=params["opacities"].cpu().numpy(),
            rgb=rgb.cpu().numpy(),
        )
    print("saved", a.out, flush=True)


if __name__ == "__main__":
    main()
