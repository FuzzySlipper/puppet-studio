//! `puppet-studio-core`: Native GPU VDTM inspector, renderer, offline baker, and batch runner.

mod vdtm_cmd;

use std::path::PathBuf;

use anyhow::Result;
use clap::{Parser, Subcommand};

#[derive(Debug, Parser)]
#[command(
    name = "puppet-studio-core",
    version,
    about = "Native GPU Bone-Local VDTM (.rvdtm) renderer, inspector, baker, and batch tool"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Debug, Subcommand)]
enum Commands {
    /// Inspect a compact binary `.rvdtm` character asset (geometry, views, clips, exact VRAM).
    VdtmInspect {
        /// Path to `.rvdtm` binary asset.
        model: PathBuf,
    },
    /// Render one live GPU Bone-Local VDTM frame from a `.rvdtm` asset.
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
        /// Optional camera elevation pitch in degrees.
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
        /// View sharpness on the head bone (default 800: one painting at a time; 0 shades the head like the body).
        #[arg(long, default_value_t = rvdtm::HEAD_SHARPNESS)]
        head_sharpness: f32,
        /// The whole figure takes one painting at a time, not only the head.
        #[arg(long)]
        lock_body: bool,
        /// Keep mesh that overshoots a painting's outline even when facing that painted view.
        #[arg(long)]
        no_trim: bool,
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
        /// Embedded clip name to bake (e.g. `walk`, `attack`, `idle`).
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

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Commands::VdtmInspect { model } => vdtm_cmd::cmd_vdtm_inspect(&model),
        Commands::VdtmRender {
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
            head_sharpness,
            lock_body,
            no_trim,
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
            head_sharpness,
            lock_body,
            no_trim,
            face_eye,
            face_mouth,
            no_face,
        ),
        Commands::VdtmBake {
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
        Commands::VdtmBench {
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
        Commands::VdtmBatch { spec } => vdtm_cmd::cmd_vdtm_batch(&spec),
    }
}
