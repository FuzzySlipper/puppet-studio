//! GPU `.rvdtm` subcommands for `puppet-studio-core`:
//! `vdtm-inspect`, `vdtm-render`, `vdtm-bake`, `vdtm-bench`, and `vdtm-batch`.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result, bail};
use image::{ImageBuffer, Rgba, RgbaImage, imageops::FilterType};
use rvdtm::{
    CameraParams, FaceControl, RvdtmAsset, RvdtmGpuAsset, RvdtmPose, RvdtmRenderer, RvdtmWeaponGpu,
    blend_poses_with_parents,
};
use serde::{Deserialize, Serialize};

const FACING_NAMES: [&str; 8] = ["s", "sw", "w", "nw", "n", "ne", "e", "se"];
const FACING_YAWS: [f32; 8] = [0.0, -45.0, -90.0, -135.0, 180.0, 135.0, 90.0, 45.0];

fn load_weapon_gpu(
    renderer: &RvdtmRenderer,
    path: &Path,
    grip_uv: [f32; 2],
) -> Result<RvdtmWeaponGpu> {
    let mut img = image::open(path)
        .with_context(|| format!("failed to open weapon PNG {}", path.display()))?
        .into_rgba8();
    let (raw_w, raw_h) = img.dimensions();
    // Auto-key opaque chroma-green weapon canvases (e.g. generated `weapon-seed-*.png`)
    let corner = *img.get_pixel(0, 0);
    let corner_green = corner[3] > 240 && i32::from(corner[1]) > i32::from(corner[0].max(corner[2])) + 30;
    let mut eff_grip = grip_uv;
    if corner_green {
        for px in img.pixels_mut() {
            let r = i32::from(px[0]);
            let g = i32::from(px[1]);
            let b = i32::from(px[2]);
            let exc = g - r.max(b);
            if exc > 22 && g > 45 {
                px[3] = 0;
            } else if exc > 10 {
                let alpha_f = (1.0 - ((exc - 10) as f32) / 14.0).clamp(0.0, 1.0);
                px[3] = ((f32::from(px[3]) * alpha_f).round() as u8).min(px[3]);
                px[1] = px[0].max(px[2]).saturating_add(4);
            }
        }
        // Tight-crop around keyed blade and adjust normalized grip UV identically to `load_weapon_sprite`
        let (mut x0, mut y0, mut x1, mut y1) = (raw_w, raw_h, 0u32, 0u32);
        for (x, y, px) in img.enumerate_pixels() {
            if px[3] > 20 {
                x0 = x0.min(x);
                y0 = y0.min(y);
                x1 = x1.max(x + 1);
                y1 = y1.max(y + 1);
            }
        }
        if x1 > x0 && y1 > y0 {
            let cw = x1 - x0;
            let ch = y1 - y0;
            img = image::imageops::crop_imm(&img, x0, y0, cw, ch).to_image();
            eff_grip = [
                (grip_uv[0] * (raw_w as f32) - (x0 as f32)) / (cw as f32),
                (grip_uv[1] * (raw_h as f32) - (y0 as f32)) / (ch as f32),
            ];
        }
    }
    let (w, h) = img.dimensions();
    Ok(renderer.upload_weapon_rgba(w, h, img.as_raw(), eff_grip))
}

fn eval_pose(
    asset: &RvdtmAsset,
    clip: Option<&str>,
    time_sec: f32,
    blend_clip: Option<&str>,
    blend_time: f32,
    blend_weight: f32,
) -> RvdtmPose {
    let base = clip.map_or_else(
        || RvdtmPose::rest_n(asset.bone_names.len()),
        |c| asset.sample_clip(c, time_sec),
    );
    if let Some(bc) = blend_clip
        && blend_weight > 0.0
    {
        let other = asset.sample_clip(bc, blend_time);
        blend_poses_with_parents(&base, &other, blend_weight, &asset.bone_parents)
    } else {
        base
    }
}

pub fn cmd_vdtm_inspect(model: &Path) -> Result<()> {
    let disk_bytes = fs::metadata(model)
        .with_context(|| format!("stat {}", model.display()))?
        .len();
    let asset = RvdtmAsset::load(model)
        .with_context(|| format!("failed to load {}", model.display()))?;
    let vram = asset.vram_breakdown();

    #[derive(Serialize)]
    struct ClipInfo {
        name: String,
        fps: f32,
        looping: bool,
        frames: usize,
        has_weapon: bool,
    }

    #[derive(Serialize)]
    struct FaceInfo {
        size: [u32; 2],
        grid: [u32; 2],
        center: [f32; 3],
        ortho_scale: f32,
        split_v: f32,
        cell_names: Vec<String>,
    }

    #[derive(Serialize)]
    struct InspectOut {
        name: String,
        disk_bytes: u64,
        disk_mb: f64,
        vram_bytes: usize,
        vram_mb: f64,
        vram_breakdown: rvdtm::VramBreakdown,
        vertices: usize,
        triangles: usize,
        body_only_tris: u32,
        collar_tris: u32,
        head_only_tris: u32,
        views: usize,
        tex_size: [u32; 2],
        depth_size: [u32; 2],
        default_pitch_deg: f32,
        ortho_scale: f32,
        sockets: Vec<String>,
        clips: Vec<ClipInfo>,
        #[serde(skip_serializing_if = "Option::is_none")]
        face: Option<FaceInfo>,
    }

    let total_tris = u32::try_from(asset.indices.len() / 3).unwrap_or(0);
    let body_only_tris = asset.body_only_indices / 3;
    let collar_tris = (asset.collar_end_index - asset.body_only_indices) / 3;
    let head_only_tris = total_tris.saturating_sub(asset.collar_end_index / 3);

    let out = InspectOut {
        name: asset.name.clone(),
        disk_bytes,
        disk_mb: ((disk_bytes as f64) / (1024.0 * 1024.0) * 1000.0).round() / 1000.0,
        vram_bytes: vram.total_bytes,
        vram_mb: ((vram.total_bytes as f64) / (1024.0 * 1024.0) * 1000.0).round() / 1000.0,
        vram_breakdown: vram,
        vertices: asset.vertices.len(),
        triangles: asset.indices.len() / 3,
        body_only_tris,
        collar_tris,
        head_only_tris,
        views: asset.views.len(),
        tex_size: [asset.tex_width, asset.tex_height],
        depth_size: [asset.depth_width, asset.depth_height],
        default_pitch_deg: asset.pitch_deg,
        ortho_scale: asset.ortho_scale,
        sockets: asset.sockets.iter().map(|s| s.name.clone()).collect(),
        clips: asset
            .clips
            .iter()
            .map(|c| ClipInfo {
                name: c.name.clone(),
                fps: c.fps,
                looping: c.looping,
                frames: c.frames.len(),
                has_weapon: c.frames.iter().any(|f| f.weapon.is_some()),
            })
            .collect(),
        face: asset.face.as_ref().map(|f| FaceInfo {
            size: [f.width, f.height],
            grid: f.grid,
            center: f.center,
            ortho_scale: f.ortho_scale,
            split_v: f.split_v,
            cell_names: f.cell_names.clone(),
        }),
    };
    println!("{}", serde_json::to_string_pretty(&out)?);
    Ok(())
}

#[allow(clippy::too_many_arguments, reason = "CLI options forwarded directly from clap")]
pub fn cmd_vdtm_render(
    model: &Path,
    out: &Path,
    head: Option<&Path>,
    weapon: Option<&Path>,
    weapon_grip: [f32; 2],
    clip: Option<&str>,
    time_sec: f32,
    blend_clip: Option<&str>,
    blend_time: f32,
    blend_weight: f32,
    az_deg: f32,
    pitch_deg: Option<f32>,
    size: u32,
    ortho_pad: f32,
    sharpness: f32,
    head_sharpness: f32,
    lock_body: bool,
    no_trim: bool,
    face_eye: u32,
    face_mouth: u32,
    no_face: bool,
) -> Result<()> {
    let asset = RvdtmAsset::load(model)?;
    let head_asset = head.map(RvdtmAsset::load).transpose()?;
    let renderer = RvdtmRenderer::new_headless(wgpu::TextureFormat::Rgba8Unorm)?;
    let gpu_body = renderer.upload_asset(&asset)?;
    let gpu_head = head_asset
        .as_ref()
        .map(|h| renderer.upload_asset(h))
        .transpose()?;
    let gpu_weapon = weapon
        .map(|wp| load_weapon_gpu(&renderer, wp, weapon_grip))
        .transpose()?;

    let mut cam = CameraParams::from_asset(&asset, az_deg, pitch_deg, ortho_pad);
    cam.sharpness = sharpness;
    cam.head_sharpness = head_sharpness;
    cam.lock_body = lock_body;
    cam.trim_overshoot = !no_trim;
    let pose = eval_pose(&asset, clip, time_sec, blend_clip, blend_time, blend_weight);
    let target = renderer.create_offscreen_target(size, size);
    let face_ctl = if no_face {
        FaceControl::off()
    } else {
        FaceControl::cells(face_eye, face_mouth)
    };
    let rgba = renderer.render_to_rgba_with_face(
        &target,
        &gpu_body,
        gpu_head.as_ref(),
        gpu_weapon.as_ref(),
        &cam,
        &pose,
        face_ctl,
    )?;

    if let Some(parent) = out.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    let img: RgbaImage = ImageBuffer::from_raw(size, size, rgba)
        .context("GPU output RGBA buffer dimension mismatch")?;
    img.save(out)
        .with_context(|| format!("failed to write {}", out.display()))?;
    let (fx, fy) = cam.project_px([0.0, 0.0, 0.0], size, size);
    let rep = serde_json::json!({
        "status": "ok",
        "out": out.display().to_string(),
        "adapter": renderer.adapter_name(),
        "size": [size, size],
        "anchor_px": [((fx * 100.0).round() / 100.0), ((fy * 100.0).round() / 100.0)],
        "vram_mb": ((asset.vram_breakdown().total_bytes as f64) / (1024.0 * 1024.0) * 1000.0).round() / 1000.0,
    });
    println!("{}", serde_json::to_string(&rep)?);
    Ok(())
}

#[allow(clippy::too_many_arguments, reason = "CLI options forwarded directly from clap")]
pub fn cmd_vdtm_bake(
    model: &Path,
    clip: &str,
    facing: &str,
    out_dir: &Path,
    head: Option<&Path>,
    weapon: Option<&Path>,
    weapon_grip: [f32; 2],
    pitch_deg: Option<f32>,
    height: u32,
    frames_override: Option<u32>,
    ortho_pad: f32,
    per_facing_root: Option<&Path>,
) -> Result<()> {
    let asset = RvdtmAsset::load(model)?;
    let clip_def = asset
        .clip(clip)
        .with_context(|| format!("clip '{clip}' not found in {}", model.display()))?;
    let n_frames = frames_override.unwrap_or_else(|| u32::try_from(clip_def.frames.len()).unwrap_or(12)).max(1);
    let use_fps = clip_def.fps.max(1.0);
    let dur_s = (clip_def.frames.len().max(1) as f32) / use_fps;

    let facings_list: Vec<(&str, f32)> = if facing == "all8" {
        FACING_NAMES.into_iter().zip(FACING_YAWS).collect()
    } else if let Some(idx) = FACING_NAMES.iter().position(|&f| f == facing) {
        vec![(FACING_NAMES[idx], FACING_YAWS[idx])]
    } else {
        bail!("--facing must be 'all8' or one of {FACING_NAMES:?}, not '{facing}'");
    };

    let head_asset = head.map(RvdtmAsset::load).transpose()?;
    let renderer = RvdtmRenderer::new_headless(wgpu::TextureFormat::Rgba8Unorm)?;
    let gpu_body = renderer.upload_asset(&asset)?;
    let gpu_head = head_asset
        .as_ref()
        .map(|h| renderer.upload_asset(h))
        .transpose()?;
    let gpu_weapon = weapon
        .map(|wp| load_weapon_gpu(&renderer, wp, weapon_grip))
        .transpose()?;

    let render_sz = (height * 2).max(320);
    let target = renderer.create_offscreen_target(render_sz, render_sz);
    let t0 = Instant::now();

    let mut raw_frames: Vec<(&str, u32, RgbaImage, (f32, f32))> = Vec::with_capacity(facings_list.len() * (n_frames as usize));
    for &(fname, az) in &facings_list {
        let cam = CameraParams::from_asset(&asset, az, pitch_deg, ortho_pad);
        let anchor = cam.project_px([0.0, 0.0, 0.0], render_sz, render_sz);
        for fi in 0..n_frames {
            let t_sec = if clip_def.looping {
                (fi as f32) / (n_frames as f32) * dur_s
            } else if n_frames <= 1 {
                0.0
            } else {
                (fi as f32) / ((n_frames - 1) as f32) * ((clip_def.frames.len().saturating_sub(1) as f32) / use_fps)
            };
            let pose = clip_def.sample_with_parents(t_sec, &asset.bone_parents);
            let rgba = renderer.render_to_rgba(
                &target,
                &gpu_body,
                gpu_head.as_ref(),
                gpu_weapon.as_ref(),
                &cam,
                &pose,
            )?;
            let img: RgbaImage = ImageBuffer::from_raw(render_sz, render_sz, rgba)
                .context("GPU output RGBA buffer dimension mismatch")?;
            raw_frames.push((fname, fi, img, anchor));
        }
    }
    let render_s = (t0.elapsed().as_secs_f64() * 1000.0).round() / 1000.0;

    // Union tight bounding box across all baked frames
    let mut x0 = render_sz;
    let mut y0 = render_sz;
    let mut x1 = 0u32;
    let mut y1 = 0u32;
    for (_, _, img, _) in &raw_frames {
        for (x, y, px) in img.enumerate_pixels() {
            if px[3] > 8 {
                x0 = x0.min(x);
                y0 = y0.min(y);
                x1 = x1.max(x + 1);
                y1 = y1.max(y + 1);
            }
        }
    }
    if x1 <= x0 || y1 <= y0 {
        bail!("GPU bake produced empty transparent frames");
    }
    let pad = 4u32;
    x0 = x0.saturating_sub(pad);
    y0 = y0.saturating_sub(pad);
    x1 = (x1 + pad).min(render_sz);
    y1 = (y1 + pad).min(render_sz);

    let uw = (x1 - x0).max(1);
    let uh = (y1 - y0).max(1);
    let scale = (height as f32) / (uh as f32);
    let fw = ((uw as f32) * scale).round().max(1.0) as u32;
    let fh = height.max(1);

    if out_dir.exists() {
        fs::remove_dir_all(out_dir)?;
    }
    let frames_dir = out_dir.join("frames");
    fs::create_dir_all(&frames_dir)?;

    let cols = if facing == "all8" {
        n_frames
    } else {
        8u32.min(u32::try_from(raw_frames.len()).unwrap_or(1)).max(1)
    };
    let rows = (u32::try_from(raw_frames.len()).unwrap_or(1)).div_ceil(cols);
    let mut sheet = RgbaImage::from_pixel(cols * fw, rows * fh, Rgba([0, 0, 0, 0]));
    let mut m_frames = Vec::with_capacity(raw_frames.len());
    let mut per_facing: BTreeMap<&str, Vec<(RgbaImage, f64, f64)>> = BTreeMap::new();

    for (idx, (fname, _, img, (fx, fy))) in raw_frames.iter().enumerate() {
        let cropped = image::imageops::crop_imm(img, x0, y0, uw, uh).to_image();
        let resized = image::imageops::resize(&cropped, fw, fh, FilterType::Lanczos3);
        resized.save(frames_dir.join(format!("f_{idx:04}.png")))?;
        let idx_u32 = u32::try_from(idx).unwrap_or(0);
        let col = idx_u32 % cols;
        let row = idx_u32 / cols;
        image::imageops::overlay(&mut sheet, &resized, i64::from(col * fw), i64::from(row * fh));

        let ax_n = f64::from((((fx - (x0 as f32)) * scale) / (fw as f32)).clamp(0.0, 1.0));
        let ay_n = f64::from((((fy - (y0 as f32)) * scale) / (fh as f32)).clamp(0.0, 1.0));
        let ax_r = (ax_n * 100_000.0).round() / 100_000.0;
        let ay_r = (ay_n * 100_000.0).round() / 100_000.0;
        m_frames.push(serde_json::json!({
            "image": "sheet.png",
            "frame": { "x": col * fw, "y": row * fh, "w": fw, "h": fh },
            "spriteSourceSize": { "x": 0, "y": 0, "w": fw, "h": fh },
            "sourceSize": { "w": fw, "h": fh },
            "anchor": { "x": ax_r, "y": ay_r },
            "empty": false
        }));
        per_facing.entry(fname).or_default().push((resized, ax_r, ay_r));
    }

    sheet.save(out_dir.join("sheet.png"))?;
    let manifest = serde_json::json!({
        "spec": "puppet-orbit-vdtm/1",
        "backend": "wgpu",
        "adapter": renderer.adapter_name(),
        "clip": clip,
        "facing": facing,
        "fps": use_fps,
        "loop": clip_def.looping,
        "pitch_deg": pitch_deg.unwrap_or(asset.pitch_deg),
        "frame_size": [fw, fh],
        "render_seconds": render_s,
        "frames": m_frames,
    });
    fs::write(
        out_dir.join("sheet-manifest.json"),
        format!("{}\n", serde_json::to_string_pretty(&manifest)?),
    )?;

    let mut per_facing_dirs = Vec::new();
    if facing == "all8"
        && let Some(root) = per_facing_root
    {
        for (fname, items) in per_facing {
            let fdir = root.join(format!("vdtm_{clip}_{fname}"));
            if fdir.exists() {
                fs::remove_dir_all(&fdir)?;
            }
            fs::create_dir_all(&fdir)?;
            let f_cols = 8u32.min(u32::try_from(items.len()).unwrap_or(1)).max(1);
            let f_rows = u32::try_from(items.len()).unwrap_or(1).div_ceil(f_cols);
            let mut f_sheet = RgbaImage::from_pixel(f_cols * fw, f_rows * fh, Rgba([0, 0, 0, 0]));
            let mut f_frames = Vec::with_capacity(items.len());
            for (j, (img, ax_r, ay_r)) in items.iter().enumerate() {
                let ju = u32::try_from(j).unwrap_or(0);
                let c = ju % f_cols;
                let r = ju / f_cols;
                image::imageops::overlay(&mut f_sheet, img, i64::from(c * fw), i64::from(r * fh));
                f_frames.push(serde_json::json!({
                    "image": "sheet.png",
                    "frame": { "x": c * fw, "y": r * fh, "w": fw, "h": fh },
                    "spriteSourceSize": { "x": 0, "y": 0, "w": fw, "h": fh },
                    "sourceSize": { "w": fw, "h": fh },
                    "anchor": { "x": ax_r, "y": ay_r },
                    "empty": false
                }));
            }
            f_sheet.save(fdir.join("sheet.png"))?;
            let f_man = serde_json::json!({
                "spec": "puppet-orbit-vdtm/1",
                "backend": "wgpu",
                "clip": format!("vdtm_{clip}_{fname}"),
                "fps": use_fps,
                "loop": clip_def.looping,
                "frame_size": [fw, fh],
                "frames": f_frames,
            });
            fs::write(
                fdir.join("sheet-manifest.json"),
                format!("{}\n", serde_json::to_string_pretty(&f_man)?),
            )?;
            per_facing_dirs.push(fdir.display().to_string());
        }
    }

    let rep = serde_json::json!({
        "status": "ok",
        "backend": "wgpu",
        "adapter": renderer.adapter_name(),
        "out_dir": out_dir.display().to_string(),
        "sheet": out_dir.join("sheet.png").display().to_string(),
        "frame_size": [fw, fh],
        "frame_count": raw_frames.len(),
        "render_seconds": render_s,
        "vram_mb": ((asset.vram_breakdown().total_bytes as f64) / (1024.0 * 1024.0) * 1000.0).round() / 1000.0,
        "per_facing_dirs": per_facing_dirs,
    });
    println!("{}", serde_json::to_string(&rep)?);
    Ok(())
}

pub fn cmd_vdtm_bench(
    model: &Path,
    head: Option<&Path>,
    weapon: Option<&Path>,
    weapon_grip: [f32; 2],
    frames: u32,
    size: u32,
    with_readback: bool,
) -> Result<()> {
    let asset = RvdtmAsset::load(model)?;
    let head_asset = head.map(RvdtmAsset::load).transpose()?;
    let renderer = RvdtmRenderer::new_headless(wgpu::TextureFormat::Rgba8Unorm)?;
    let gpu_body = renderer.upload_asset(&asset)?;
    let gpu_head = head_asset
        .as_ref()
        .map(|h| renderer.upload_asset(h))
        .transpose()?;
    let gpu_weapon = weapon
        .map(|wp| load_weapon_gpu(&renderer, wp, weapon_grip))
        .transpose()?;

    let target = renderer.create_offscreen_target(size, size);
    let clip_a = asset.clips.first().map(|c| c.name.as_str());
    let clip_b = asset.clips.get(1).map(|c| c.name.as_str());

    // Warmup
    for i in 0..20u32 {
        let u = (i as f32) / 20.0;
        let cam = CameraParams::from_asset(&asset, u * 360.0, Some(25.0), 1.18);
        let pose = eval_pose(&asset, clip_a, u, clip_b, u * 0.8, 0.35);
        renderer.render_to_target(
            &target,
            &gpu_body,
            gpu_head.as_ref(),
            gpu_weapon.as_ref(),
            &cam,
            &pose,
        );
    }
    renderer.wait_idle();

    let n = frames.max(1);
    let t0 = Instant::now();
    for i in 0..n {
        let u = (i as f32) / (n as f32);
        let az = u * 720.0;
        let pitch = 15.0 + 35.0 * (u * std::f32::consts::TAU).sin().abs();
        let cam = CameraParams::from_asset(&asset, az, Some(pitch), 1.18);
        let pose = eval_pose(&asset, clip_a, u * 2.0, clip_b, u * 1.5, (u * 4.0) % 1.0);
        if with_readback {
            let _ = renderer.render_to_rgba(
                &target,
                &gpu_body,
                gpu_head.as_ref(),
                gpu_weapon.as_ref(),
                &cam,
                &pose,
            )?;
        } else {
            renderer.render_to_target(
                &target,
                &gpu_body,
                gpu_head.as_ref(),
                gpu_weapon.as_ref(),
                &cam,
                &pose,
            );
        }
    }
    renderer.wait_idle();
    let elapsed_s = t0.elapsed().as_secs_f64();
    let fps = f64::from(n) / elapsed_s.max(1e-9);
    let ms_per_frame = (elapsed_s * 1000.0) / f64::from(n);

    let vram_body = asset.vram_breakdown().total_bytes;
    let vram_head = head_asset
        .as_ref()
        .map_or(0, |h| h.vram_breakdown().total_bytes);

    let rep = serde_json::json!({
        "status": "ok",
        "adapter": renderer.adapter_name(),
        "model": asset.name,
        "head_swap": head_asset.as_ref().map(|h| h.name.as_str()),
        "weapon": weapon.is_some(),
        "size": [size, size],
        "frames": n,
        "with_readback": with_readback,
        "total_ms": (elapsed_s * 1000.0 * 100.0).round() / 100.0,
        "ms_per_frame": (ms_per_frame * 1000.0).round() / 1000.0,
        "fps": (fps * 10.0).round() / 10.0,
        "vram_body_mb": ((vram_body as f64) / (1024.0 * 1024.0) * 1000.0).round() / 1000.0,
        "vram_head_mb": ((vram_head as f64) / (1024.0 * 1024.0) * 1000.0).round() / 1000.0,
        "vertices": asset.vertices.len(),
        "triangles": asset.indices.len() / 3,
        "views": asset.views.len(),
    });
    println!("{}", serde_json::to_string_pretty(&rep)?);
    Ok(())
}

#[derive(Debug, Deserialize)]
struct BatchSpec {
    size: u32,
    assets: BTreeMap<String, PathBuf>,
    #[serde(default)]
    weapons: BTreeMap<String, BatchWeapon>,
    shots: Vec<BatchShot>,
}

#[derive(Debug, Deserialize)]
struct BatchWeapon {
    path: PathBuf,
    #[serde(default = "default_grip")]
    grip_uv: [f32; 2],
}

const fn default_grip() -> [f32; 2] {
    [0.5, 0.85]
}

#[derive(Debug, Deserialize)]
struct BatchShot {
    out: PathBuf,
    body: String,
    #[serde(default)]
    head: Option<String>,
    #[serde(default)]
    weapon: Option<String>,
    #[serde(default)]
    clip: Option<String>,
    #[serde(default)]
    time: f32,
    #[serde(default)]
    blend_clip: Option<String>,
    #[serde(default)]
    blend_time: f32,
    #[serde(default)]
    blend_weight: f32,
    #[serde(default)]
    az: f32,
    #[serde(default)]
    pitch: Option<f32>,
    #[serde(default = "default_pad")]
    ortho_pad: f32,
    #[serde(default = "default_sharp")]
    sharpness: f32,
}

const fn default_pad() -> f32 {
    1.18
}

const fn default_sharp() -> f32 {
    10.0
}

pub fn cmd_vdtm_batch(spec_path: &Path) -> Result<()> {
    let spec: BatchSpec = serde_json::from_slice(
        &fs::read(spec_path).with_context(|| format!("read {}", spec_path.display()))?,
    )?;
    let renderer = RvdtmRenderer::new_headless(wgpu::TextureFormat::Rgba8Unorm)?;
    let mut cpu_assets: BTreeMap<String, RvdtmAsset> = BTreeMap::new();
    let mut gpu_assets: BTreeMap<String, RvdtmGpuAsset> = BTreeMap::new();
    for (k, p) in &spec.assets {
        let a = RvdtmAsset::load(p).with_context(|| format!("load asset '{k}' {}", p.display()))?;
        let g = renderer.upload_asset(&a)?;
        cpu_assets.insert(k.clone(), a);
        gpu_assets.insert(k.clone(), g);
    }
    let mut gpu_weapons: BTreeMap<String, RvdtmWeaponGpu> = BTreeMap::new();
    for (k, w) in &spec.weapons {
        gpu_weapons.insert(k.clone(), load_weapon_gpu(&renderer, &w.path, w.grip_uv)?);
    }

    let target = renderer.create_offscreen_target(spec.size, spec.size);
    let t0 = Instant::now();
    let mut anchors: Vec<[f32; 2]> = Vec::with_capacity(spec.shots.len());

    for shot in &spec.shots {
        let cpu_body = cpu_assets
            .get(&shot.body)
            .with_context(|| format!("unknown batch body asset '{}'", shot.body))?;
        let gpu_body = gpu_assets
            .get(&shot.body)
            .with_context(|| format!("missing GPU body '{}'", shot.body))?;
        let gpu_head = match &shot.head {
            Some(hk) => Some(
                gpu_assets
                    .get(hk)
                    .with_context(|| format!("unknown batch head asset '{hk}'"))?,
            ),
            None => None,
        };
        let gpu_wp = match &shot.weapon {
            Some(wk) => Some(
                gpu_weapons
                    .get(wk)
                    .with_context(|| format!("unknown batch weapon '{wk}'"))?,
            ),
            None => None,
        };
        let mut cam = CameraParams::from_asset(cpu_body, shot.az, shot.pitch, shot.ortho_pad);
        cam.sharpness = shot.sharpness;
        let pose = eval_pose(
            cpu_body,
            shot.clip.as_deref(),
            shot.time,
            shot.blend_clip.as_deref(),
            shot.blend_time,
            shot.blend_weight,
        );
        let rgba = renderer.render_to_rgba(&target, gpu_body, gpu_head, gpu_wp, &cam, &pose)?;
        if let Some(parent) = shot.out.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)?;
        }
        let img: RgbaImage = ImageBuffer::from_raw(spec.size, spec.size, rgba)
            .context("GPU output RGBA buffer dimension mismatch")?;
        img.save(&shot.out)?;
        let (fx, fy) = cam.project_px([0.0, 0.0, 0.0], spec.size, spec.size);
        anchors.push([(fx * 100.0).round() / 100.0, (fy * 100.0).round() / 100.0]);
    }
    let elapsed_s = (t0.elapsed().as_secs_f64() * 1000.0).round() / 1000.0;
    let rep = serde_json::json!({
        "status": "ok",
        "adapter": renderer.adapter_name(),
        "shots": spec.shots.len(),
        "seconds": elapsed_s,
        "anchors_px": anchors,
    });
    println!("{}", serde_json::to_string(&rep)?);
    Ok(())
}
