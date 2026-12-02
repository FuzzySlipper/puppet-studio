//! `puppet-studio-core` — single-shot declarative `.clm` compiler, structural &
//! geometry auditor (`--folds`, viewport bounds), native transparent GPU
//! sprite-sheet baker (TexturePacker JSON-Hash + world `(0,0)` anchor + clamped
//! edge extrusion), and static bone/mesh `inspect` renderer.
//!
//! Built on Catchlight (`catchlight-core`, `catchlight-wgpu`,
//! `catchlight-extension-animations`) with compiler/audit/bake patterns adapted
//! from `rig-c`.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

mod vdtm_cmd;

use anyhow::{Context, Result, bail};
use catchlight_core::formats::clm::{
    ClmFile, ClmStructure, ClmTexture, TextureAlpha, TextureEncoding,
};
use catchlight_core::geometry::EvaluatedGeometry;
use catchlight_core::{
    Model, ModelFormat, ModelNodeKind, NodeId, ParamId, Pose, Puppet, TexId, load_model,
};
use catchlight_extension_animations::{AnimationPlayer, Animations, Clip, LiveInputs, Rig};
use catchlight_wgpu::{Framing, PrepareOptions, RenderCache, RenderContext, collect};
use clap::{Parser, Subcommand};
use glam::Vec2;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

#[derive(Debug, Parser)]
#[command(
    name = "puppet-studio-core",
    about = "Declarative .clm compiler, geometry auditor, transparent GPU sprite-sheet baker, and inspector"
)]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Debug, Subcommand)]
enum Cmd {
    /// Compile a declarative puppet-spec/1 JSON + part PNGs into a validated .clm.
    Compile {
        /// Path to declarative spec JSON (`puppet-spec/1`).
        #[arg(long)]
        spec: PathBuf,
        /// Directory containing referenced PNG textures.
        #[arg(long)]
        images: PathBuf,
        /// Output `.clm` file path.
        #[arg(long)]
        out: PathBuf,
        /// Optional JSON build report path.
        #[arg(long)]
        report: Option<PathBuf>,
        /// Optional world viewport rect (`x0,y0,w,h`) to check for out-of-frame clipping.
        #[arg(long, allow_hyphen_values = true)]
        rect: Option<String>,
        /// Emit `.clm` even if triangle folds are detected (still recorded in report).
        #[arg(long)]
        allow_folds: bool,
    },
    /// Bake a `.clm` clip to transparent RGBA8 sprite sheet(s) + TexturePacker JSON-Hash + audits.
    Bake {
        /// Input `.clm` model path.
        model: PathBuf,
        /// Animation clip name stored in the `.clm` (`catchlight.animations`).
        #[arg(long)]
        animation: Option<String>,
        /// World viewport rect (`x0,y0,w,h`), Y-up.
        #[arg(long, allow_hyphen_values = true)]
        rect: String,
        /// Output pixels per world unit (e.g. 0.45714286 for 384x576 over 840x1260).
        #[arg(long)]
        scale: f32,
        /// Output directory for `sheet.png`, `sheet.json`, `sheet-manifest.json`, and `bake-audit.json`.
        #[arg(long)]
        out_dir: PathBuf,
        /// Clamped-edge gutter padding in pixels around each trimmed frame (default 2).
        #[arg(long, default_value_t = 2)]
        padding: u32,
        /// Maximum sprite sheet page dimension (default 2048).
        #[arg(long, default_value_t = 2048)]
        max_page: u32,
        /// Round sheet page edges up to powers of two.
        #[arg(long)]
        pot: bool,
        /// Also save individual transparent `frames/f_XXXX.png` images.
        #[arg(long)]
        frames: bool,
        /// Optional namespace prefix for TexturePacker frame keys.
        #[arg(long)]
        namespace: Option<String>,
        /// `param=value` held for every frame, for params the clip doesn't animate
        /// (a wardrobe's outfit or head choice).
        #[arg(long = "set")]
        sets: Vec<String>,
    },
    /// Render a static diagnostic overlay (mesh edges, node pivots, bone links, world origin).
    Inspect {
        /// Input `.clm` model path.
        model: PathBuf,
        /// Optional animation clip name.
        #[arg(long)]
        animation: Option<String>,
        /// Frame index inside the clip (default 0).
        #[arg(long, default_value_t = 0)]
        frame: u32,
        /// World viewport rect (`x0,y0,w,h`), Y-up.
        #[arg(long, allow_hyphen_values = true)]
        rect: String,
        /// Output pixels per world unit.
        #[arg(long)]
        scale: f32,
        /// Output PNG path.
        #[arg(long)]
        out: PathBuf,
    },
    /// Render a single transparent RGBA8 frame (optional param overrides or clip frame).
    RenderFrame {
        /// Input `.clm` model path.
        model: PathBuf,
        /// Optional animation clip name.
        #[arg(long)]
        animation: Option<String>,
        /// Frame index inside the clip (default 0).
        #[arg(long, default_value_t = 0)]
        frame: u32,
        /// Optional `param=value` overrides.
        #[arg(long = "set", allow_hyphen_values = true)]
        sets: Vec<String>,
        /// World viewport rect (`x0,y0,w,h`), Y-up.
        #[arg(long, allow_hyphen_values = true)]
        rect: String,
        /// Output pixels per world unit.
        #[arg(long)]
        scale: f32,
        /// Output PNG path.
        #[arg(long)]
        out: PathBuf,
    },
    /// Inspect a compact binary `.rvdtm` character asset (geometry, views, clips, exact VRAM).
    VdtmInspect {
        /// Path to `.rvdtm` binary asset.
        model: PathBuf,
    },
    /// Render one live GPU Bone-Local VDTM frame from a `.rvdtm` asset (supports clip cross-fade, arbitrary pitch/az, modular swaps & 3D weapon).
    VdtmRender {
        /// Path to base/body `.rvdtm` binary asset.
        model: PathBuf,
        /// Output transparent RGBA8 PNG path.
        #[arg(long)]
        out: PathBuf,
        /// Optional modular head/helmet `.rvdtm` swapped into the shared hardware Z-buffer.
        #[arg(long)]
        head: Option<PathBuf>,
        /// Optional 2D weapon sprite PNG mounted on the live 3D weapon socket.
        #[arg(long)]
        weapon: Option<PathBuf>,
        /// Weapon grip U coordinate (0..1, default 0.5).
        #[arg(long, default_value_t = 0.5)]
        weapon_grip_u: f32,
        /// Weapon grip V coordinate (0..1 from top, default 0.85).
        #[arg(long, default_value_t = 0.85)]
        weapon_grip_v: f32,
        /// Primary skeletal clip name (omit for rest pose).
        #[arg(long)]
        clip: Option<String>,
        /// Elapsed seconds inside `--clip`.
        #[arg(long, default_value_t = 0.0)]
        time: f32,
        /// Optional secondary clip for smooth real-time dual-quaternion cross-fading.
        #[arg(long)]
        blend_clip: Option<String>,
        /// Elapsed seconds inside `--blend-clip`.
        #[arg(long, default_value_t = 0.0)]
        blend_time: f32,
        /// Cross-fade blend weight toward `--blend-clip` (`0.0..1.0`).
        #[arg(long, default_value_t = 0.0)]
        blend_weight: f32,
        /// Camera azimuth in degrees (`0`=front/S, `90`=W, `180`=N, `-45`=SE).
        #[arg(long, default_value_t = 0.0, allow_hyphen_values = true)]
        az: f32,
        /// Optional camera elevation pitch in degrees (`0`=first-person lineup, `25`=overhead, `35..60`=tactical).
        #[arg(long, allow_hyphen_values = true)]
        pitch: Option<f32>,
        /// Square output pixel resolution (default 320).
        #[arg(long, default_value_t = 320)]
        size: u32,
        /// Orthographic framing padding multiplier (default 1.18).
        #[arg(long, default_value_t = 1.18)]
        ortho_pad: f32,
        /// View-selection cosine sharpness exponent (default 10.0).
        #[arg(long, default_value_t = 10.0)]
        sharpness: f32,
        /// Optional straight-on face fusion eye/brow cell index (default 0).
        #[arg(long, default_value_t = 0)]
        face_eye: u32,
        /// Optional straight-on face fusion mouth viseme cell index (default 0).
        #[arg(long, default_value_t = 0)]
        face_mouth: u32,
        /// Disable embedded straight-on face fusion for pure VDTM comparison.
        #[arg(long)]
        no_face: bool,
    },
    /// GPU-accelerated offline sprite-sheet baker reading directly from a `.rvdtm` binary asset.
    VdtmBake {
        /// Path to base/body `.rvdtm` binary asset.
        model: PathBuf,
        /// Embedded clip name to bake (e.g. `walk`, `attack`, `idle`, `slash`).
        #[arg(long)]
        clip: String,
        /// `all8` or one facing (`s`, `sw`, `w`, `nw`, `n`, `ne`, `e`, `se`).
        #[arg(long, default_value = "all8")]
        facing: String,
        /// Output directory for `sheet.png`, `sheet-manifest.json`, and `frames/`.
        #[arg(long)]
        out_dir: PathBuf,
        /// Optional modular head/helmet `.rvdtm`.
        #[arg(long)]
        head: Option<PathBuf>,
        /// Optional 2D weapon sprite PNG.
        #[arg(long)]
        weapon: Option<PathBuf>,
        /// Weapon grip U coordinate (default 0.5).
        #[arg(long, default_value_t = 0.5)]
        weapon_grip_u: f32,
        /// Weapon grip V coordinate (default 0.85).
        #[arg(long, default_value_t = 0.85)]
        weapon_grip_v: f32,
        /// Optional camera pitch override in degrees.
        #[arg(long, allow_hyphen_values = true)]
        pitch: Option<f32>,
        /// Target sprite frame height in pixels (default 160).
        #[arg(long, default_value_t = 160)]
        height: u32,
        /// Override number of frames sampled from the clip.
        #[arg(long)]
        frames: Option<u32>,
        /// Orthographic framing padding multiplier (default 1.18).
        #[arg(long, default_value_t = 1.18)]
        ortho_pad: f32,
        /// Optional parent directory where per-facing `vdtm_<clip>_<dir>/` sheets are also emitted when `--facing all8`.
        #[arg(long)]
        per_facing_root: Option<PathBuf>,
    },
    /// Benchmark real hardware GPU throughput (FPS & VRAM) of a `.rvdtm` asset.
    VdtmBench {
        /// Path to base/body `.rvdtm` binary asset.
        model: PathBuf,
        /// Optional modular head/helmet `.rvdtm`.
        #[arg(long)]
        head: Option<PathBuf>,
        /// Optional 2D weapon sprite PNG.
        #[arg(long)]
        weapon: Option<PathBuf>,
        /// Weapon grip U coordinate (default 0.5).
        #[arg(long, default_value_t = 0.5)]
        weapon_grip_u: f32,
        /// Weapon grip V coordinate (default 0.85).
        #[arg(long, default_value_t = 0.85)]
        weapon_grip_v: f32,
        /// Number of frames to benchmark (default 1000).
        #[arg(long, default_value_t = 1000)]
        frames: u32,
        /// Render resolution (default 320).
        #[arg(long, default_value_t = 320)]
        size: u32,
        /// Also include CPU texture readback in timing (measures offline GPU bake throughput).
        #[arg(long)]
        with_readback: bool,
    },
    /// Batch-render a JSON sequence of live GPU VDTM shots sharing resident VRAM assets.
    VdtmBatch {
        /// Path to JSON batch spec (`size`, `assets`, `weapons`, `shots`).
        #[arg(long)]
        spec: PathBuf,
    },
}

#[derive(Debug, Deserialize)]
struct PuppetSpec {
    #[serde(default)]
    spec: String,
    #[serde(default)]
    name: String,
    textures: Vec<SpecTexture>,
    structure: ClmStructure,
    #[serde(default)]
    animations: Vec<Clip>,
}

#[derive(Debug, Deserialize)]
struct SpecTexture {
    id: TexId,
    file: String,
    #[serde(default = "default_straight")]
    alpha: TextureAlpha,
}

const fn default_straight() -> TextureAlpha {
    TextureAlpha::Straight
}

#[derive(Debug, Clone, Copy)]
struct WorldRect {
    x0: f32,
    y0: f32,
    w: f32,
    h: f32,
}

impl WorldRect {
    fn parse(s: &str) -> Result<Self> {
        let parts: Vec<f32> = s
            .split(',')
            .map(|p| p.trim().parse::<f32>())
            .collect::<std::result::Result<Vec<_>, _>>()
            .with_context(|| format!("invalid --rect '{s}': expected x0,y0,w,h"))?;
        if parts.len() != 4 || parts.iter().any(|v| !v.is_finite()) || parts[2] <= 0.0 || parts[3] <= 0.0 {
            bail!("invalid --rect '{s}': expected finite x0,y0,w,h with w>0, h>0");
        }
        Ok(Self {
            x0: parts[0],
            y0: parts[1],
            w: parts[2],
            h: parts[3],
        })
    }

    fn center(self) -> Vec2 {
        Vec2::new(self.x0 + self.w * 0.5, self.y0 + self.h * 0.5)
    }

    fn pixel_size(self, scale: f32) -> Result<(u32, u32)> {
        if !scale.is_finite() || scale <= 0.0 {
            bail!("--scale must be finite and > 0");
        }
        let pw = (self.w * scale).round();
        let ph = (self.h * scale).round();
        if pw < 1.0 || ph < 1.0 || pw > 8192.0 || ph > 8192.0 {
            bail!("computed pixel size {pw}x{ph} is out of range 1..=8192");
        }
        Ok((pw as u32, ph as u32))
    }

    fn world_to_pixel(self, p: Vec2, pw: u32, ph: u32) -> [f32; 2] {
        let u = (p.x - self.x0) / self.w;
        let v = (self.y0 + self.h - p.y) / self.h;
        [u * (pw as f32), v * (ph as f32)]
    }

    fn anchor(self) -> [f64; 2] {
        [
            f64::from(-self.x0) / f64::from(self.w),
            f64::from(self.y0 + self.h) / f64::from(self.h),
        ]
    }
}

#[derive(Debug, Clone, Serialize)]
struct FoldRecord {
    clip: String,
    frame: u32,
    node: String,
    folded_triangles: usize,
    total_triangles: usize,
    world_box: [f32; 4],
}

#[derive(Debug, Clone, Serialize)]
struct OutsideRecord {
    node: String,
    frames: Vec<u32>,
}

#[derive(Debug, Serialize)]
struct BuildReport {
    spec: &'static str,
    name: String,
    passed: Vec<String>,
    failed: Vec<String>,
    warnings: Vec<String>,
    clips: Vec<String>,
    folds: Vec<FoldRecord>,
    outside: Vec<OutsideRecord>,
    sha256: Option<String>,
}

fn sha256_hex(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(64);
    for b in Sha256::digest(bytes) {
        out.push_str(&format!("{b:02x}"));
    }
    out
}

fn signed_area_2d(a: Vec2, b: Vec2, c: Vec2) -> f32 {
    (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x)
}

/// Rest signed area orientation for every triangle of every Part/MeshGroup.
fn collect_rest_orientations(model: &Model) -> Result<BTreeMap<NodeId, Vec<f32>>> {
    let mut puppet = Puppet::new(model);
    puppet.set_motion_responses_enabled(false);
    puppet.tick(model, 0.0);
    let geom = EvaluatedGeometry::new(model, &puppet)
        .map_err(|e| anyhow::anyhow!("rest geometry evaluation failed: {e}"))?;
    let mut map = BTreeMap::new();
    for id in model.nodes_in_order() {
        let Some(node) = model.node(&id) else {
            continue;
        };
        if !matches!(node.kind, ModelNodeKind::Part(_) | ModelNodeKind::MeshGroup(_)) {
            continue;
        }
        let mesh = geom
            .mesh(&id)
            .map_err(|e| anyhow::anyhow!("rest mesh {id}: {e}"))?;
        let verts: Vec<Vec2> = mesh.vertices().map(|v| Vec2::new(v.world.x, v.world.y)).collect();
        let mut areas = Vec::with_capacity(mesh.triangle_count());
        for (_, t) in mesh.triangles() {
            let a = verts.get(t[0] as usize).copied().unwrap_or(Vec2::ZERO);
            let b = verts.get(t[1] as usize).copied().unwrap_or(Vec2::ZERO);
            let c = verts.get(t[2] as usize).copied().unwrap_or(Vec2::ZERO);
            areas.push(signed_area_2d(a, b, c));
        }
        map.insert(id, areas);
    }
    Ok(map)
}

/// Audit one evaluated puppet frame: finite check, triangle folds vs rest, and viewport clip.
fn audit_frame(
    model: &Model,
    puppet: &Puppet,
    rest_areas: &BTreeMap<NodeId, Vec<f32>>,
    clip_name: &str,
    frame_idx: u32,
    rect: Option<WorldRect>,
    folds_out: &mut Vec<FoldRecord>,
    outside_map: &mut BTreeMap<String, BTreeSet<u32>>,
) -> Result<()> {
    let geom = EvaluatedGeometry::new(model, puppet)
        .map_err(|e| anyhow::anyhow!("geometry eval failed at {clip_name}[{frame_idx}]: {e}"))?;

    for id in model.nodes_in_order() {
        let Some(node) = model.node(&id) else {
            continue;
        };
        if !matches!(node.kind, ModelNodeKind::Part(_) | ModelNodeKind::MeshGroup(_)) {
            continue;
        }
        let mesh = geom
            .mesh(&id)
            .map_err(|e| anyhow::anyhow!("mesh {id} at {clip_name}[{frame_idx}]: {e}"))?;

        let mut verts = Vec::with_capacity(mesh.vertex_count());
        let mut part_outside = false;
        for v in mesh.vertices() {
            if !v.world.is_finite() {
                bail!(
                    "non-finite world vertex {} on node '{id}' at {clip_name}[{frame_idx}]",
                    v.index
                );
            }
            let p = Vec2::new(v.world.x, v.world.y);
            if let Some(r) = rect
                && matches!(node.kind, ModelNodeKind::Part(_))
                && (p.x < r.x0 || p.x > r.x0 + r.w || p.y < r.y0 || p.y > r.y0 + r.h)
            {
                part_outside = true;
            }
            verts.push(p);
        }
        if part_outside {
            outside_map
                .entry(id.as_str().to_owned())
                .or_default()
                .insert(frame_idx);
        }

        if let Some(base_areas) = rest_areas.get(&id) {
            let mut folded_count = 0usize;
            let mut min_x = f32::INFINITY;
            let mut min_y = f32::INFINITY;
            let mut max_x = f32::NEG_INFINITY;
            let mut max_y = f32::NEG_INFINITY;
            for (ti, t) in mesh.triangles() {
                let Some(&rest_a) = base_areas.get(ti) else {
                    continue;
                };
                if rest_a.abs() < 1e-4 {
                    continue;
                }
                let a = verts.get(t[0] as usize).copied().unwrap_or(Vec2::ZERO);
                let b = verts.get(t[1] as usize).copied().unwrap_or(Vec2::ZERO);
                let c = verts.get(t[2] as usize).copied().unwrap_or(Vec2::ZERO);
                let posed_a = signed_area_2d(a, b, c);
                if posed_a * rest_a < -1e-4 {
                    folded_count += 1;
                    for pt in [a, b, c] {
                        min_x = min_x.min(pt.x);
                        min_y = min_y.min(pt.y);
                        max_x = max_x.max(pt.x);
                        max_y = max_y.max(pt.y);
                    }
                }
            }
            if folded_count > 0 {
                folds_out.push(FoldRecord {
                    clip: clip_name.to_owned(),
                    frame: frame_idx,
                    node: id.as_str().to_owned(),
                    folded_triangles: folded_count,
                    total_triangles: mesh.triangle_count(),
                    world_box: [min_x, min_y, max_x, max_y],
                });
            }
        }
    }
    Ok(())
}

fn step_clip_to_frame(model: &Model, clip: &Clip, target_frame: u32) -> Result<Puppet> {
    let mut puppet = Puppet::new(model);
    puppet.set_motion_responses_enabled(true);
    for lane in &clip.lanes {
        if let Some(param) = lane.param() {
            puppet.set_param_value(param, lane.value_at(0.0));
        }
    }
    let mut player = AnimationPlayer::default();
    player.set_clips(vec![clip.clone()]);
    if !player.play(&clip.name) {
        bail!("failed to start clip '{}'", clip.name);
    }
    let inputs = LiveInputs::default();
    player.advance_with(&mut puppet, 0.0, Rig::of(model), &inputs);
    puppet.tick(model, 0.0);
    for _ in 0..target_frame {
        player.advance_with(&mut puppet, clip.timestep, Rig::of(model), &inputs);
        puppet.tick(model, clip.timestep);
    }
    Ok(puppet)
}

fn cmd_compile(
    spec_path: &Path,
    images_dir: &Path,
    out_path: &Path,
    report_path: Option<&Path>,
    rect_arg: Option<&str>,
    allow_folds: bool,
) -> Result<()> {
    let spec_bytes =
        fs::read(spec_path).with_context(|| format!("reading spec {}", spec_path.display()))?;
    let spec: PuppetSpec = serde_json::from_slice(&spec_bytes)
        .with_context(|| format!("parsing spec {}", spec_path.display()))?;
    if !spec.spec.is_empty() && spec.spec != "puppet-spec/1" {
        bail!("unsupported spec version '{}', expected 'puppet-spec/1'", spec.spec);
    }
    let rect = rect_arg.map(WorldRect::parse).transpose()?;

    let mut textures = Vec::with_capacity(spec.textures.len());
    for t in &spec.textures {
        let p = images_dir.join(&t.file);
        let data = fs::read(&p).with_context(|| format!("reading texture {}", p.display()))?;
        textures.push(ClmTexture {
            id: t.id.clone(),
            encoding: TextureEncoding::Png,
            alpha: t.alpha,
            data,
        });
    }

    let clm_file = ClmFile {
        doc: spec.structure,
        textures,
        extensions: Vec::new(),
        unknown_sections: Vec::new(),
    };
    let raw_bytes = clm_file.encode().context("encoding initial .clm container")?;
    let mut model = Model::from_clm_bytes(&raw_bytes).context("Catchlight Model validation failed")?;

    let mut passed = vec!["PS01_MODEL_VALID".to_owned()];
    let mut failed = Vec::new();
    let mut warnings = Vec::new();

    if !spec.animations.is_empty() {
        let anims = model
            .extension_or_default::<Animations>()
            .map_err(|e| anyhow::anyhow!("installing animations extension: {e}"))?;
        for clip in &spec.animations {
            anims.insert(clip.clone());
        }
    }

    for w in model.check() {
        warnings.push(format!("{w:?}"));
    }

    // PS02: Verify UVs finite and within [0, 1] (tiny epsilon tolerance for rounding).
    let mut uv_ok = true;
    for id in model.nodes_in_order() {
        if let Some(node) = model.node(&id)
            && let ModelNodeKind::Part(part) = &node.kind
        {
            for (vi, uv) in part.mesh().uvs.iter().enumerate() {
                if !uv.is_finite() || *uv < -1e-4 || *uv > 1.0 + 1e-4 {
                    failed.push(format!("PS02_MESH_UVS_UNIT: {id}[{vi}] uv={uv}"));
                    uv_ok = false;
                    break;
                }
            }
        }
    }
    if uv_ok {
        passed.push("PS02_MESH_UVS_UNIT".to_owned());
    }

    // PS03 & PS04: Step rest pose + every animation clip frame, check finite + triangle folds + viewport bounds.
    let rest_areas = collect_rest_orientations(&model)?;
    let mut folds = Vec::new();
    let mut outside_map: BTreeMap<String, BTreeSet<u32>> = BTreeMap::new();
    let mut clip_names = Vec::new();

    {
        let mut puppet = Puppet::new(&model);
        puppet.tick(&model, 0.0);
        audit_frame(
            &model,
            &puppet,
            &rest_areas,
            "rest",
            0,
            rect,
            &mut folds,
            &mut outside_map,
        )?;
    }

    for clip in &spec.animations {
        clip_names.push(clip.name.clone());
        let mut puppet = Puppet::new(&model);
        puppet.set_motion_responses_enabled(true);
        for lane in &clip.lanes {
            if let Some(param) = lane.param() {
                puppet.set_param_value(param, lane.value_at(0.0));
            }
        }
        let mut player = AnimationPlayer::default();
        player.set_clips(vec![clip.clone()]);
        if !player.play(&clip.name) {
            failed.push(format!("PS03_NO_NAN_ON_STEP: failed to start clip '{}'", clip.name));
            continue;
        }
        let inputs = LiveInputs::default();
        let total = clip.length.max(1);
        for fi in 0..total {
            if fi == 0 {
                player.advance_with(&mut puppet, 0.0, Rig::of(&model), &inputs);
                puppet.tick(&model, 0.0);
            } else {
                player.advance_with(&mut puppet, clip.timestep, Rig::of(&model), &inputs);
                puppet.tick(&model, clip.timestep);
            }
            audit_frame(
                &model,
                &puppet,
                &rest_areas,
                &clip.name,
                fi,
                rect,
                &mut folds,
                &mut outside_map,
            )?;
        }
    }
    passed.push("PS03_NO_NAN_ON_STEP".to_owned());

    if folds.is_empty() {
        passed.push("PS04_ZERO_TRIANGLE_FOLDS".to_owned());
    } else if allow_folds {
        warnings.push(format!("PS04_TRIANGLE_FOLDS_ALLOWED: {} folded frame-node entries", folds.len()));
    } else {
        failed.push(format!("PS04_ZERO_TRIANGLE_FOLDS: {} folded frame-node entries", folds.len()));
    }

    let outside: Vec<OutsideRecord> = outside_map
        .into_iter()
        .map(|(node, frames)| OutsideRecord {
            node,
            frames: frames.into_iter().collect(),
        })
        .collect();
    if !outside.is_empty() {
        warnings.push(format!(
            "PS05_VIEWPORT_BOUNDS: {} part(s) clip outside viewport",
            outside.len()
        ));
    } else if rect.is_some() {
        passed.push("PS05_VIEWPORT_BOUNDS".to_owned());
    }

    let mut sha = None;
    if failed.is_empty() {
        let final_bytes = model.to_clm_bytes().context("encoding final .clm")?;
        if let Some(parent) = out_path.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::write(out_path, &final_bytes)
            .with_context(|| format!("writing {}", out_path.display()))?;
        sha = Some(sha256_hex(&final_bytes));
        passed.push("PS06_DETERMINISTIC_EMIT".to_owned());
    }

    let report = BuildReport {
        spec: "puppet-build-report/1",
        name: if spec.name.is_empty() {
            out_path
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("puppet")
                .to_owned()
        } else {
            spec.name
        },
        passed,
        failed: failed.clone(),
        warnings,
        clips: clip_names,
        folds,
        outside,
        sha256: sha,
    };

    if let Some(rp) = report_path {
        if let Some(parent) = rp.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::write(rp, serde_json::to_vec_pretty(&report)?)?;
    }
    println!("{}", serde_json::to_string(&report)?);
    if !failed.is_empty() {
        bail!("compile failed assertions: {}", failed.join("; "));
    }
    Ok(())
}

fn load_clm(path: &Path) -> Result<(Model, String)> {
    let bytes = fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    let sha = sha256_hex(&bytes);
    let model = load_model(&bytes, ModelFormat::Clm)
        .map_err(|e| anyhow::anyhow!("loading {}: {e}", path.display()))?;
    Ok((model, sha))
}

fn render_puppet_rgba(
    ctx: &mut RenderContext,
    cache: &mut RenderCache,
    model: &Model,
    puppet: &Puppet,
    rect: WorldRect,
    pw: u32,
    ph: u32,
    clear: wgpu::Color,
    unpremultiply: bool,
) -> Result<Vec<u8>> {
    cache
        .refresh(&mut ctx.renderer, model, puppet)
        .map_err(|e| anyhow::anyhow!("gpu refresh: {e}"))?;
    let list = collect(cache, puppet);
    let framing = Framing {
        center: rect.center(),
        height: rect.h,
    };
    let mut pixels = ctx
        .render_rgba(&list, framing, pw, ph, Some(clear))
        .map_err(|e| anyhow::anyhow!("gpu render: {e}"))?;
    if unpremultiply {
        catchlight_core::texture::unpremultiply_linear_from_srgb_inplace(&mut pixels);
    }
    Ok(pixels)
}

fn write_png(path: &Path, pixels: &[u8], w: u32, h: u32) -> Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let mut out = Vec::new();
    image::write_buffer_with_format(
        &mut std::io::Cursor::new(&mut out),
        pixels,
        w,
        h,
        image::ColorType::Rgba8,
        image::ImageFormat::Png,
    )?;
    fs::write(path, out)?;
    Ok(())
}

struct TrimmedFrame {
    index: u32,
    time: f64,
    empty: bool,
    src_x: u32,
    src_y: u32,
    w: u32,
    h: u32,
    pixels: Vec<u8>,
}

fn trim_alpha(pixels: &[u8], pw: u32, ph: u32, index: u32, time: f64) -> TrimmedFrame {
    let mut min_x = pw;
    let mut min_y = ph;
    let mut max_x = 0u32;
    let mut max_y = 0u32;
    let mut any = false;
    for y in 0..ph {
        for x in 0..pw {
            let a = pixels[((y * pw + x) * 4 + 3) as usize];
            if a > 0 {
                any = true;
                min_x = min_x.min(x);
                min_y = min_y.min(y);
                max_x = max_x.max(x);
                max_y = max_y.max(y);
            }
        }
    }
    if !any {
        return TrimmedFrame {
            index,
            time,
            empty: true,
            src_x: 0,
            src_y: 0,
            w: 1,
            h: 1,
            pixels: vec![0, 0, 0, 0],
        };
    }
    let w = max_x - min_x + 1;
    let h = max_y - min_y + 1;
    let mut cropped = vec![0u8; (w * h * 4) as usize];
    for row in 0..h {
        let src_off = (((min_y + row) * pw + min_x) * 4) as usize;
        let dst_off = (row * w * 4) as usize;
        let row_bytes = (w * 4) as usize;
        cropped[dst_off..dst_off + row_bytes].copy_from_slice(&pixels[src_off..src_off + row_bytes]);
    }
    TrimmedFrame {
        index,
        time,
        empty: false,
        src_x: min_x,
        src_y: min_y,
        w,
        h,
        pixels: cropped,
    }
}

struct PlacedFrame {
    frame_idx: usize,
    page: usize,
    x: u32,
    y: u32,
}

fn next_pot(v: u32) -> u32 {
    v.max(1).next_power_of_two()
}

fn pack_shelf(
    frames: &[TrimmedFrame],
    padding: u32,
    max_page: u32,
    pot: bool,
) -> Result<(Vec<(u32, u32)>, Vec<PlacedFrame>)> {
    let mut order: Vec<usize> = (0..frames.len()).collect();
    order.sort_by(|&a, &b| frames[b].h.cmp(&frames[a].h).then(frames[b].w.cmp(&frames[a].w)));

    let mut placed = Vec::with_capacity(frames.len());
    let mut page_dims: Vec<(u32, u32)> = Vec::new();

    let mut page = 0usize;
    let mut cur_x = padding;
    let mut cur_y = padding;
    let mut shelf_h = 0u32;
    let mut used_w = 0u32;
    let mut used_h = 0u32;

    for idx in order {
        let f = &frames[idx];
        let need_w = f.w + padding * 2;
        let need_h = f.h + padding * 2;
        if need_w > max_page || need_h > max_page {
            bail!(
                "frame {} ({}x{} + padding) exceeds max_page {}",
                f.index,
                f.w,
                f.h,
                max_page
            );
        }
        if cur_x + f.w + padding > max_page {
            cur_x = padding;
            cur_y += shelf_h + padding * 2;
            shelf_h = 0;
        }
        if cur_y + f.h + padding > max_page {
            let pw = if pot { next_pot(used_w) } else { used_w.max(1) };
            let ph = if pot { next_pot(used_h) } else { used_h.max(1) };
            page_dims.push((pw.min(max_page), ph.min(max_page)));
            page += 1;
            cur_x = padding;
            cur_y = padding;
            shelf_h = 0;
            used_w = 0;
            used_h = 0;
        }
        placed.push(PlacedFrame {
            frame_idx: idx,
            page,
            x: cur_x,
            y: cur_y,
        });
        shelf_h = shelf_h.max(f.h);
        used_w = used_w.max(cur_x + f.w + padding);
        used_h = used_h.max(cur_y + f.h + padding);
        cur_x += f.w + padding * 2;
    }
    let pw = if pot { next_pot(used_w) } else { used_w.max(1) };
    let ph = if pot { next_pot(used_h) } else { used_h.max(1) };
    page_dims.push((pw.min(max_page), ph.min(max_page)));

    placed.sort_by_key(|p| frames[p.frame_idx].index);
    Ok((page_dims, placed))
}

fn blit_with_extrusion(
    atlas: &mut [u8],
    atlas_w: u32,
    atlas_h: u32,
    f: &TrimmedFrame,
    dx: u32,
    dy: u32,
    pad: u32,
) {
    let x_start = dx.saturating_sub(pad);
    let y_start = dy.saturating_sub(pad);
    let x_end = (dx + f.w + pad).min(atlas_w);
    let y_end = (dy + f.h + pad).min(atlas_h);
    for ay in y_start..y_end {
        let sy = ay.saturating_sub(dy).min(f.h - 1);
        for ax in x_start..x_end {
            let sx = ax.saturating_sub(dx).min(f.w - 1);
            let s_off = ((sy * f.w + sx) * 4) as usize;
            let d_off = ((ay * atlas_w + ax) * 4) as usize;
            atlas[d_off..d_off + 4].copy_from_slice(&f.pixels[s_off..s_off + 4]);
        }
    }
}

#[allow(clippy::too_many_arguments, reason = "CLI command parameters are independent")]
fn cmd_bake(
    model_path: &Path,
    animation: Option<&str>,
    rect_str: &str,
    scale: f32,
    out_dir: &Path,
    padding: u32,
    max_page: u32,
    pot: bool,
    save_frames: bool,
    namespace: Option<&str>,
    sets: &[String],
) -> Result<()> {
    let (model, model_sha) = load_clm(model_path)?;
    let held = parse_sets(sets)?;
    let rect = WorldRect::parse(rect_str)?;
    let (pw, ph) = rect.pixel_size(scale)?;

    let clip_opt = if let Some(name) = animation {
        let anims = model
            .extension::<Animations>()
            .map_err(|e| anyhow::anyhow!("model has no animations extension: {e}"))?;
        let clip = anims
            .clip(name)
            .ok_or_else(|| anyhow::anyhow!("unknown animation clip '{name}'"))?;
        Some(clip)
    } else {
        None
    };

    let rest_areas = collect_rest_orientations(&model)?;
    let mut folds = Vec::new();
    let mut outside_map: BTreeMap<String, BTreeSet<u32>> = BTreeMap::new();

    let mut ctx = pollster::block_on(RenderContext::new(pw, ph))
        .map_err(|e| anyhow::anyhow!("gpu init: {e}"))?;
    let mut cache = RenderCache::prepare(&mut ctx.renderer, &model, PrepareOptions::default())
        .map_err(|e| anyhow::anyhow!("gpu prepare: {e}"))?;

    let transparent = wgpu::Color {
        r: 0.0,
        g: 0.0,
        b: 0.0,
        a: 0.0,
    };

    fs::create_dir_all(out_dir)?;
    let frames_dir = out_dir.join("frames");
    if save_frames {
        fs::create_dir_all(&frames_dir)?;
    }

    let mut trimmed = Vec::new();
    let mut fps = 12.0f64;
    let clip_label = clip_opt
        .as_ref()
        .map_or_else(|| "rest".to_owned(), |c| c.name.clone());

    if let Some(clip) = &clip_opt {
        if clip.timestep > 0.0 {
            fps = 1.0 / f64::from(clip.timestep);
        }
        let mut puppet = Puppet::new(&model);
        puppet.set_motion_responses_enabled(true);
        for lane in &clip.lanes {
            if let Some(param) = lane.param() {
                puppet.set_param_value(param, lane.value_at(0.0));
            }
        }
        for (param, value) in &held {
            puppet.set_param_value(param, *value);
        }
        let mut player = AnimationPlayer::default();
        player.set_clips(vec![clip.clone()]);
        if !player.play(&clip.name) {
            bail!("failed to start clip '{}'", clip.name);
        }
        let inputs = LiveInputs::default();
        let count = clip.length.max(1);
        for fi in 0..count {
            if fi == 0 {
                player.advance_with(&mut puppet, 0.0, Rig::of(&model), &inputs);
                puppet.tick(&model, 0.0);
            } else {
                player.advance_with(&mut puppet, clip.timestep, Rig::of(&model), &inputs);
                puppet.tick(&model, clip.timestep);
            }
            audit_frame(
                &model,
                &puppet,
                &rest_areas,
                &clip.name,
                fi,
                Some(rect),
                &mut folds,
                &mut outside_map,
            )?;
            let rgba = render_puppet_rgba(
                &mut ctx,
                &mut cache,
                &model,
                &puppet,
                rect,
                pw,
                ph,
                transparent,
                true,
            )?;
            if save_frames {
                write_png(&frames_dir.join(format!("f_{fi:04}.png")), &rgba, pw, ph)?;
            }
            trimmed.push(trim_alpha(
                &rgba,
                pw,
                ph,
                fi,
                f64::from(fi) * f64::from(clip.timestep),
            ));
        }
    } else {
        let mut puppet = Puppet::new(&model);
        for (param, value) in &held {
            puppet.set_param_value(param, *value);
        }
        puppet.tick(&model, 0.0);
        audit_frame(
            &model,
            &puppet,
            &rest_areas,
            "rest",
            0,
            Some(rect),
            &mut folds,
            &mut outside_map,
        )?;
        let rgba = render_puppet_rgba(
            &mut ctx,
            &mut cache,
            &model,
            &puppet,
            rect,
            pw,
            ph,
            transparent,
            true,
        )?;
        if save_frames {
            write_png(&frames_dir.join("f_0000.png"), &rgba, pw, ph)?;
        }
        trimmed.push(trim_alpha(&rgba, pw, ph, 0, 0.0));
    }

    let (page_dims, placed) = pack_shelf(&trimmed, padding, max_page, pot)?;
    let anchor = rect.anchor();
    let ns = namespace.map_or_else(
        || {
            let stem = model_path
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("puppet");
            format!("{stem}/{clip_label}")
        },
        ToOwned::to_owned,
    );

    let mut pages_meta = Vec::new();
    let mut manifest_frames = Vec::new();

    for (pi, &(aw, ah)) in page_dims.iter().enumerate() {
        let img_name = if pi == 0 {
            "sheet.png".to_owned()
        } else {
            format!("sheet{}.png", pi + 1)
        };
        let tbl_name = if pi == 0 {
            "sheet.json".to_owned()
        } else {
            format!("sheet{}.json", pi + 1)
        };
        let mut atlas = vec![0u8; (aw * ah * 4) as usize];
        let mut tp_frames = serde_json::Map::new();
        let mut used_px = 0u64;
        let mut page_keys = Vec::new();

        for p in placed.iter().filter(|p| p.page == pi) {
            let f = &trimmed[p.frame_idx];
            blit_with_extrusion(&mut atlas, aw, ah, f, p.x, p.y, padding);
            used_px += u64::from(f.w + padding * 2) * u64::from(f.h + padding * 2);
            let key = format!("{ns}/f{:04}", f.index);
            page_keys.push(key.clone());
            tp_frames.insert(
                key.clone(),
                serde_json::json!({
                    "frame": { "x": p.x, "y": p.y, "w": f.w, "h": f.h },
                    "rotated": false,
                    "trimmed": true,
                    "spriteSourceSize": { "x": f.src_x, "y": f.src_y, "w": f.w, "h": f.h },
                    "sourceSize": { "w": pw, "h": ph },
                    "anchor": { "x": anchor[0], "y": anchor[1] }
                }),
            );
            manifest_frames.push(serde_json::json!({
                "index": f.index,
                "key": key,
                "time": f.time,
                "page": pi,
                "image": img_name,
                "table": tbl_name,
                "empty": f.empty,
                "frame": { "x": p.x, "y": p.y, "w": f.w, "h": f.h },
                "spriteSourceSize": { "x": f.src_x, "y": f.src_y, "w": f.w, "h": f.h },
                "sourceSize": { "w": pw, "h": ph },
                "anchor": { "x": anchor[0], "y": anchor[1] }
            }));
        }

        write_png(&out_dir.join(&img_name), &atlas, aw, ah)?;
        let tp_doc = serde_json::json!({
            "frames": tp_frames,
            "meta": {
                "app": "puppet-studio-core",
                "format": "RGBA8888",
                "image": img_name,
                "size": { "w": aw, "h": ah },
                "scale": "1"
            }
        });
        fs::write(out_dir.join(&tbl_name), serde_json::to_vec_pretty(&tp_doc)?)?;
        let occ = (used_px as f64) / (f64::from(aw) * f64::from(ah)).max(1.0);
        pages_meta.push(serde_json::json!({
            "index": pi,
            "image": img_name,
            "table": tbl_name,
            "width": aw,
            "height": ah,
            "occupancy": (occ * 1_000_000.0).round() / 1_000_000.0,
            "frames": page_keys,
        }));
    }

    let outside: Vec<OutsideRecord> = outside_map
        .into_iter()
        .map(|(node, frames)| OutsideRecord {
            node,
            frames: frames.into_iter().collect(),
        })
        .collect();

    let manifest = serde_json::json!({
        "spec": "puppet-sheet/1",
        "format": "json-hash",
        "namespace": ns,
        "source": { "file": model_path.file_name().and_then(|s| s.to_str()).unwrap_or("model.clm"), "sha256": model_sha },
        "animation": clip_label,
        "fps": fps,
        "frameCount": trimmed.len(),
        "alphaMode": "straight",
        "padding": padding,
        "extrusion": "clamp-edge",
        "sourceSize": { "w": pw, "h": ph },
        "viewport": { "x": rect.x0, "y": rect.y0, "width": rect.w, "height": rect.h, "scale": scale },
        "pivot": { "world": [0.0, 0.0], "anchor": { "x": anchor[0], "y": anchor[1] } },
        "pinned": { "outside": outside },
        "folds": folds,
        "pages": pages_meta,
        "frames": manifest_frames,
    });
    fs::write(
        out_dir.join("sheet-manifest.json"),
        serde_json::to_vec_pretty(&manifest)?,
    )?;

    let summary = serde_json::json!({
        "frames": trimmed.len(),
        "pages": page_dims.len(),
        "folds": folds.len(),
        "outside": outside,
        "out_dir": out_dir,
    });
    println!("{}", serde_json::to_string(&summary)?);
    Ok(())
}

fn put_px(buf: &mut [u8], w: u32, h: u32, x: i32, y: i32, col: [u8; 4]) {
    if x < 0 || y < 0 || x >= w as i32 || y >= h as i32 {
        return;
    }
    let off = ((y as u32 * w + x as u32) * 4) as usize;
    let a = f32::from(col[3]) / 255.0;
    for c in 0..3 {
        let dst = f32::from(buf[off + c]);
        let src = f32::from(col[c]);
        buf[off + c] = (src * a + dst * (1.0 - a)).round().clamp(0.0, 255.0) as u8;
    }
    buf[off + 3] = 255;
}

fn draw_line(buf: &mut [u8], w: u32, h: u32, a: [f32; 2], b: [f32; 2], col: [u8; 4]) {
    let dx = b[0] - a[0];
    let dy = b[1] - a[1];
    let steps = dx.abs().max(dy.abs()).ceil().max(1.0) as i32;
    for i in 0..=steps {
        let t = (i as f32) / (steps as f32);
        let x = (a[0] + dx * t).round() as i32;
        let y = (a[1] + dy * t).round() as i32;
        put_px(buf, w, h, x, y, col);
    }
}

fn draw_circle(buf: &mut [u8], w: u32, h: u32, c: [f32; 2], r: i32, col: [u8; 4]) {
    let cx = c[0].round() as i32;
    let cy = c[1].round() as i32;
    for dy in -r..=r {
        for dx in -r..=r {
            if dx * dx + dy * dy <= r * r {
                put_px(buf, w, h, cx + dx, cy + dy, col);
            }
        }
    }
}

fn cmd_inspect(
    model_path: &Path,
    animation: Option<&str>,
    frame: u32,
    rect_str: &str,
    scale: f32,
    out_path: &Path,
) -> Result<()> {
    let (model, _) = load_clm(model_path)?;
    let rect = WorldRect::parse(rect_str)?;
    let (pw, ph) = rect.pixel_size(scale)?;

    let puppet = if let Some(name) = animation {
        let anims = model
            .extension::<Animations>()
            .map_err(|e| anyhow::anyhow!("model has no animations extension: {e}"))?;
        let clip = anims
            .clip(name)
            .ok_or_else(|| anyhow::anyhow!("unknown animation clip '{name}'"))?;
        step_clip_to_frame(&model, &clip, frame)?
    } else {
        let mut p = Puppet::new(&model);
        p.tick(&model, 0.0);
        p
    };

    let mut ctx = pollster::block_on(RenderContext::new(pw, ph))
        .map_err(|e| anyhow::anyhow!("gpu init: {e}"))?;
    let mut cache = RenderCache::prepare(&mut ctx.renderer, &model, PrepareOptions::default())
        .map_err(|e| anyhow::anyhow!("gpu prepare: {e}"))?;

    let transparent = wgpu::Color {
        r: 0.0,
        g: 0.0,
        b: 0.0,
        a: 0.0,
    };
    let fg = render_puppet_rgba(
        &mut ctx,
        &mut cache,
        &model,
        &puppet,
        rect,
        pw,
        ph,
        transparent,
        true,
    )?;

    // Composite over clean dark slate background.
    let mut pixels = vec![0u8; (pw * ph * 4) as usize];
    let bg = [34u8, 38u8, 46u8];
    for i in 0..(pw * ph) as usize {
        let o = i * 4;
        let a = f32::from(fg[o + 3]) / 255.0;
        for c in 0..3 {
            pixels[o + c] =
                (f32::from(fg[o + c]) * a + f32::from(bg[c]) * (1.0 - a)).round().clamp(0.0, 255.0)
                    as u8;
        }
        pixels[o + 3] = 255;
    }

    // Draw mesh wireframes (cyan for Parts, amber for MeshGroups).
    let geom = EvaluatedGeometry::new(&model, &puppet)
        .map_err(|e| anyhow::anyhow!("inspect geometry: {e}"))?;
    for id in model.nodes_in_order() {
        let Some(node) = model.node(&id) else {
            continue;
        };
        let color = match node.kind {
            ModelNodeKind::Part(_) => [80, 220, 255, 110],
            ModelNodeKind::MeshGroup(_) => [255, 196, 80, 175],
            _ => continue,
        };
        let Ok(mesh) = geom.mesh(&id) else {
            continue;
        };
        let pts: Vec<[f32; 2]> = mesh
            .vertices()
            .map(|v| rect.world_to_pixel(Vec2::new(v.world.x, v.world.y), pw, ph))
            .collect();
        let mut edges = BTreeSet::new();
        for (_, t) in mesh.triangles() {
            for (a, b) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
                edges.insert((a.min(b), a.max(b)));
            }
        }
        for (a, b) in edges {
            if let (Some(&pa), Some(&pb)) = (pts.get(a as usize), pts.get(b as usize)) {
                draw_line(&mut pixels, pw, ph, pa, pb, color);
            }
        }
    }

    // Draw parent->child bone lines and node pivots.
    let mut node_px: BTreeMap<NodeId, [f32; 2]> = BTreeMap::new();
    for id in model.nodes_in_order() {
        if let Some(idx) = puppet.node_idx(&id) {
            let m = puppet.transforms().get(idx);
            let wp = m.transform_point3(glam::Vec3::ZERO);
            node_px.insert(id, rect.world_to_pixel(Vec2::new(wp.x, wp.y), pw, ph));
        }
    }
    for id in model.nodes_in_order() {
        let Some(node) = model.node(&id) else {
            continue;
        };
        if let Some(parent) = node.parent()
            && let (Some(&pp), Some(&cp)) = (node_px.get(parent), node_px.get(&id))
        {
            draw_line(&mut pixels, pw, ph, pp, cp, [120, 180, 255, 200]);
        }
    }
    for (id, &pt) in &node_px {
        let Some(node) = model.node(id) else {
            continue;
        };
        let col = match node.kind {
            ModelNodeKind::Group => [255, 140, 40, 255],
            ModelNodeKind::MeshGroup(_) => [255, 220, 60, 255],
            _ => [180, 235, 255, 220],
        };
        draw_circle(&mut pixels, pw, ph, pt, 4, [20, 22, 28, 240]);
        draw_circle(&mut pixels, pw, ph, pt, 3, col);
    }

    // World origin (0,0) anchor crosshair in green.
    let org = rect.world_to_pixel(Vec2::ZERO, pw, ph);
    draw_line(
        &mut pixels,
        pw,
        ph,
        [org[0] - 8.0, org[1]],
        [org[0] + 8.0, org[1]],
        [90, 255, 140, 255],
    );
    draw_line(
        &mut pixels,
        pw,
        ph,
        [org[0], org[1] - 8.0],
        [org[0], org[1] + 8.0],
        [90, 255, 140, 255],
    );

    write_png(out_path, &pixels, pw, ph)?;
    Ok(())
}

/// `param=value` pairs from `--set`.
fn parse_sets(sets: &[String]) -> Result<Vec<(ParamId, f32)>> {
    sets.iter()
        .map(|kv| {
            let (k, v) = kv
                .split_once('=')
                .ok_or_else(|| anyhow::anyhow!("invalid --set '{kv}': expected param=value"))?;
            let pid = ParamId::new(k).map_err(|e| anyhow::anyhow!("bad param id '{k}': {e}"))?;
            let val: f32 = v
                .parse()
                .with_context(|| format!("bad float value in --set '{kv}'"))?;
            Ok((pid, val))
        })
        .collect()
}

fn cmd_render_frame(
    model_path: &Path,
    animation: Option<&str>,
    frame: u32,
    sets: &[String],
    rect_str: &str,
    scale: f32,
    out_path: &Path,
) -> Result<()> {
    let (model, _) = load_clm(model_path)?;
    let rect = WorldRect::parse(rect_str)?;
    let (pw, ph) = rect.pixel_size(scale)?;

    let mut puppet = if let Some(name) = animation {
        let anims = model
            .extension::<Animations>()
            .map_err(|e| anyhow::anyhow!("model has no animations extension: {e}"))?;
        let clip = anims
            .clip(name)
            .ok_or_else(|| anyhow::anyhow!("unknown animation clip '{name}'"))?;
        step_clip_to_frame(&model, &clip, frame)?
    } else {
        let mut p = Puppet::new(&model);
        let mut pose = Pose::new();
        for kv in sets {
            let (k, v) = kv
                .split_once('=')
                .ok_or_else(|| anyhow::anyhow!("invalid --set '{kv}': expected param=value"))?;
            let pid = ParamId::new(k).map_err(|e| anyhow::anyhow!("bad param id '{k}': {e}"))?;
            let val: f32 = v
                .parse()
                .with_context(|| format!("bad float value in --set '{kv}'"))?;
            pose.set(pid, val);
        }
        p.apply_pose(&pose);
        p.tick(&model, 0.0);
        p
    };
    let _ = &mut puppet;

    let mut ctx = pollster::block_on(RenderContext::new(pw, ph))
        .map_err(|e| anyhow::anyhow!("gpu init: {e}"))?;
    let mut cache = RenderCache::prepare(&mut ctx.renderer, &model, PrepareOptions::default())
        .map_err(|e| anyhow::anyhow!("gpu prepare: {e}"))?;

    let transparent = wgpu::Color {
        r: 0.0,
        g: 0.0,
        b: 0.0,
        a: 0.0,
    };
    let rgba = render_puppet_rgba(
        &mut ctx,
        &mut cache,
        &model,
        &puppet,
        rect,
        pw,
        ph,
        transparent,
        true,
    )?;
    write_png(out_path, &rgba, pw, ph)?;
    Ok(())
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.cmd {
        Cmd::Compile {
            spec,
            images,
            out,
            report,
            rect,
            allow_folds,
        } => cmd_compile(&spec, &images, &out, report.as_deref(), rect.as_deref(), allow_folds),
        Cmd::Bake {
            model,
            animation,
            rect,
            scale,
            out_dir,
            padding,
            max_page,
            pot,
            frames,
            namespace,
            sets,
        } => cmd_bake(
            &model,
            animation.as_deref(),
            &rect,
            scale,
            &out_dir,
            padding,
            max_page,
            pot,
            frames,
            namespace.as_deref(),
            &sets,
        ),
        Cmd::Inspect {
            model,
            animation,
            frame,
            rect,
            scale,
            out,
        } => cmd_inspect(&model, animation.as_deref(), frame, &rect, scale, &out),
        Cmd::RenderFrame {
            model,
            animation,
            frame,
            sets,
            rect,
            scale,
            out,
        } => cmd_render_frame(&model, animation.as_deref(), frame, &sets, &rect, scale, &out),
        Cmd::VdtmInspect { model } => vdtm_cmd::cmd_vdtm_inspect(&model),
        Cmd::VdtmRender {
            model,
            out,
            head,
            weapon,
            weapon_grip_u,
            weapon_grip_v,
            clip,
            time,
            blend_clip,
            blend_time,
            blend_weight,
            az,
            pitch,
            size,
            ortho_pad,
            sharpness,
            face_eye,
            face_mouth,
            no_face,
        } => vdtm_cmd::cmd_vdtm_render(
            &model,
            &out,
            head.as_deref(),
            weapon.as_deref(),
            [weapon_grip_u, weapon_grip_v],
            clip.as_deref(),
            time,
            blend_clip.as_deref(),
            blend_time,
            blend_weight,
            az,
            pitch,
            size,
            ortho_pad,
            sharpness,
            face_eye,
            face_mouth,
            no_face,
        ),
        Cmd::VdtmBake {
            model,
            clip,
            facing,
            out_dir,
            head,
            weapon,
            weapon_grip_u,
            weapon_grip_v,
            pitch,
            height,
            frames,
            ortho_pad,
            per_facing_root,
        } => vdtm_cmd::cmd_vdtm_bake(
            &model,
            &clip,
            &facing,
            &out_dir,
            head.as_deref(),
            weapon.as_deref(),
            [weapon_grip_u, weapon_grip_v],
            pitch,
            height,
            frames,
            ortho_pad,
            per_facing_root.as_deref(),
        ),
        Cmd::VdtmBench {
            model,
            head,
            weapon,
            weapon_grip_u,
            weapon_grip_v,
            frames,
            size,
            with_readback,
        } => vdtm_cmd::cmd_vdtm_bench(
            &model,
            head.as_deref(),
            weapon.as_deref(),
            [weapon_grip_u, weapon_grip_v],
            frames,
            size,
            with_readback,
        ),
        Cmd::VdtmBatch { spec } => vdtm_cmd::cmd_vdtm_batch(&spec),
    }
}
