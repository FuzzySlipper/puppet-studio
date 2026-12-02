//! Compact, self-contained binary `.rvdtm` v1 container format.
//!
//! File layout (little-endian):
//! - `magic[8]` = `b"RVDTM\x00\x01\x00"` (version 1.0)
//! - `header_json_len: u32`
//! - `bin_blob_len: u32`
//! - `header_json[header_json_len]` — UTF-8 JSON [`RvdtmHeader`] describing mesh slices,
//!   calibrated views, skeleton, sockets, clips, and `(offset, length)` byte chunks in `bin_blob`.
//! - `bin_blob[bin_blob_len]` — 4-byte aligned binary buffers:
//!   - `vertices`: raw `RvdtmVertex[]` (32 bytes/vert)
//!   - `indices`: raw `u16[]` sorted into `[0..body_only_indices)` body-only,
//!     `[body_only_indices..collar_end_index)` collar overlap, `[collar_end_index..index_count)` head-only
//!   - `view_color_pngs`: lossless RGBA8 PNG per calibrated view (inpainted RGB + crisp alpha)
//!   - `view_depth_pngs`: lossless 16-bit grayscale PNG (`Luma16`) per calibrated view
//!   - `clip_frames`: raw `f32` frames (`14 * 8` dual-quat floats + optional `13` socket floats)

use std::collections::BTreeMap;
use std::fs;
use std::io::Cursor;
use std::path::Path;

use bytemuck::{Pod, Zeroable};
use glam::Vec3;
use image::{ColorType, ImageEncoder, ImageFormat, codecs::png::PngEncoder};
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Binary magic header (`RVDTM`, version 1.0).
pub const MAGIC: [u8; 8] = *b"RVDTM\x00\x01\x00";

/// Number of canonical humanoid body bones (3-segment spine, rigid head, 2 arms, 2 legs, 2 planted ankles).
pub const BONE_COUNT: usize = 14;

/// Maximum number of bones supported by the WGSL shader uniform array (body + cloth/hair chains).
pub const MAX_BONES: usize = 32;

/// Maximum number of calibrated orbit views supported by the WGSL shader uniform array.
pub const MAX_VIEWS: usize = 32;

/// Canonical 14-bone parent indices (`-1` for root `pelvis`), matching `orbit_vdtm.VDTM_BONE_PARENTS`.
pub const BONE_PARENTS: [i8; BONE_COUNT] = [-1, 0, 1, 2, 2, 4, 2, 6, 0, 8, 9, 0, 11, 12];

/// Canonical 14-bone order matching `puppet_studio.orbit_vdtm.VDTM_BONES`.
pub const DEFAULT_BONE_NAMES: [&str; BONE_COUNT] = [
    "pelvis",
    "spine1",
    "spine2",
    "head",
    "upperarm_r",
    "forearm_r",
    "upperarm_l",
    "forearm_l",
    "thigh_r",
    "shin_r",
    "foot_r",
    "thigh_l",
    "shin_l",
    "foot_l",
];

#[derive(Debug, Error)]
pub enum RvdtmError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("invalid .rvdtm magic or unsupported version")]
    BadMagic,
    #[error("truncated .rvdtm file: {0}")]
    Truncated(&'static str),
    #[error("invalid .rvdtm header JSON: {0}")]
    HeaderJson(#[from] serde_json::Error),
    #[error("invalid .rvdtm chunk range ({label}): offset={offset}, len={len}, blob={blob_len}")]
    BadChunk {
        label: &'static str,
        offset: usize,
        len: usize,
        blob_len: usize,
    },
    #[error("image codec error: {0}")]
    Image(#[from] image::ImageError),
    #[error("invalid .rvdtm data: {0}")]
    Invalid(String),
}

/// Packed 32-byte GPU vertex for Dual Quaternion Skinning + Bone-Local VDTM.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct RvdtmVertex {
    pub pos_rest: [f32; 3],
    pub norm_rest: [f32; 3],
    pub bone_ids: [u8; 4],
    pub bone_weights: [u8; 4],
}

/// Unit dual quaternion (`qr = [w, x, y, z]`, `qd = [dw, dx, dy, dz]`).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct DualQuat {
    pub qr: [f32; 4],
    pub qd: [f32; 4],
}

impl Default for DualQuat {
    fn default() -> Self {
        Self::identity()
    }
}

impl DualQuat {
    #[must_use]
    pub const fn identity() -> Self {
        Self {
            qr: [1.0, 0.0, 0.0, 0.0],
            qd: [0.0, 0.0, 0.0, 0.0],
        }
    }

    /// Hemisphere-aligned Dual Quaternion Linear Blending (DLB) between `a` and `b`.
    #[must_use]
    pub fn lerp(a: Self, b: Self, t: f32) -> Self {
        let t = t.clamp(0.0, 1.0);
        let dot = a.qr[0] * b.qr[0]
            + a.qr[1] * b.qr[1]
            + a.qr[2] * b.qr[2]
            + a.qr[3] * b.qr[3];
        let sgn = if dot < 0.0 { -1.0 } else { 1.0 };
        let mut qr = [0.0_f32; 4];
        let mut qd = [0.0_f32; 4];
        for i in 0..4 {
            qr[i] = a.qr[i] * (1.0 - t) + b.qr[i] * (sgn * t);
            qd[i] = a.qd[i] * (1.0 - t) + b.qd[i] * (sgn * t);
        }
        let len = (qr[0] * qr[0] + qr[1] * qr[1] + qr[2] * qr[2] + qr[3] * qr[3])
            .sqrt()
            .max(1e-8);
        let inv = 1.0 / len;
        for i in 0..4 {
            qr[i] *= inv;
            qd[i] *= inv;
        }
        Self { qr, qd }
    }
}

/// Live 3D weapon / shield socket pose in character space (matching `orbit_bake.pose_skeleton_3d`).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct SocketPose {
    pub grip: [f32; 3],
    pub dir: [f32; 3],
    pub side: [f32; 3],
    pub flat: [f32; 3],
    pub len: f32,
}

impl SocketPose {
    #[must_use]
    pub fn lerp(a: Self, b: Self, t: f32) -> Self {
        let t = t.clamp(0.0, 1.0);
        let lerp_v = |u: [f32; 3], v: [f32; 3]| -> Vec3 {
            Vec3::from_array(u).lerp(Vec3::from_array(v), t)
        };
        let dir = lerp_v(a.dir, b.dir).normalize_or_zero();
        let flat = lerp_v(a.flat, b.flat).normalize_or_zero();
        let side = lerp_v(a.side, b.side).normalize_or_zero();
        Self {
            grip: lerp_v(a.grip, b.grip).to_array(),
            dir: if dir.length_squared() > 1e-6 {
                dir.to_array()
            } else {
                a.dir
            },
            side: if side.length_squared() > 1e-6 {
                side.to_array()
            } else {
                a.side
            },
            flat: if flat.length_squared() > 1e-6 {
                flat.to_array()
            } else {
                a.flat
            },
            len: a.len * (1.0 - t) + b.len * t,
        }
    }
}

/// Evaluated variable-bone runtime pose plus optional 3D weapon socket state.
#[derive(Clone, Debug, PartialEq)]
pub struct RvdtmPose {
    pub bones: Vec<DualQuat>,
    pub weapon: Option<SocketPose>,
}

impl Default for RvdtmPose {
    fn default() -> Self {
        Self::rest()
    }
}

impl RvdtmPose {
    #[must_use]
    pub fn rest() -> Self {
        Self::rest_n(BONE_COUNT)
    }

    #[must_use]
    pub fn rest_n(bone_count: usize) -> Self {
        Self {
            bones: vec![DualQuat::identity(); bone_count.clamp(1, MAX_BONES)],
            weapon: None,
        }
    }

    /// Align every child bone's dual-quaternion hemisphere to its parent along `parents`
    /// so vertices never hit a 180-degree sign discontinuity during overhead arm swings.
    pub fn align_hierarchy(&mut self, parents: &[i8]) {
        let n = self.bones.len();
        for bi in 0..n {
            let par = parents
                .get(bi)
                .copied()
                .or_else(|| BONE_PARENTS.get(bi).copied())
                .unwrap_or(-1);
            if par >= 0 && (par as usize) < n {
                let p = self.bones[par as usize].qr;
                let c = self.bones[bi].qr;
                let dot = p[0] * c[0] + p[1] * c[1] + p[2] * c[2] + p[3] * c[3];
                if dot < 0.0 {
                    for k in 0..4 {
                        self.bones[bi].qr[k] = -self.bones[bi].qr[k];
                        self.bones[bi].qd[k] = -self.bones[bi].qd[k];
                    }
                }
            }
        }
    }
}

/// Smoothly cross-fade two poses (plus optional weapon socket) at weight `t in [0, 1]`,
/// aligning bone dual-quaternion hemispheres along `parents`.
#[must_use]
pub fn blend_poses_with_parents(a: &RvdtmPose, b: &RvdtmPose, t: f32, parents: &[i8]) -> RvdtmPose {
    let t = t.clamp(0.0, 1.0);
    let n = a.bones.len().max(b.bones.len()).clamp(1, MAX_BONES);
    let mut bones = Vec::with_capacity(n);
    for i in 0..n {
        let ba = a.bones.get(i).copied().unwrap_or_else(DualQuat::identity);
        let bb = b.bones.get(i).copied().unwrap_or_else(DualQuat::identity);
        bones.push(DualQuat::lerp(ba, bb, t));
    }
    let weapon = match (a.weapon, b.weapon) {
        (Some(wa), Some(wb)) => Some(SocketPose::lerp(wa, wb, t)),
        (Some(wa), None) => Some(wa),
        (None, Some(wb)) => Some(wb),
        (None, None) => None,
    };
    let mut out = RvdtmPose { bones, weapon };
    out.align_hierarchy(parents);
    out
}

/// Smoothly cross-fade two poses using canonical 14-bone parent hierarchy.
#[must_use]
pub fn blend_poses(a: &RvdtmPose, b: &RvdtmPose, t: f32) -> RvdtmPose {
    blend_poses_with_parents(a, b, t, &BONE_PARENTS)
}

/// Byte slice reference inside the `.rvdtm` binary blob.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChunkRef {
    pub offset: u32,
    pub length: u32,
}

/// Calibrated orbit camera metadata for one view layer.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RvdtmView {
    pub frame: u32,
    pub yaw_deg: f32,
    pub location: [f32; 3],
    pub target: [f32; 3],
    pub right: [f32; 3],
    pub up: [f32; 3],
    pub v_to_cam: [f32; 3],
    pub ortho_scale: f32,
    /// Normalized `[u_min, v_min]` of the tight crop box inside the original square orbit frame.
    pub uv_min: [f32; 2],
    /// Normalized `[u_max, v_max]` of the tight crop box inside the original square orbit frame.
    pub uv_max: [f32; 2],
}

/// Named 3D attachment socket definition bound to one bone.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RvdtmSocket {
    pub name: String,
    pub bone_index: u8,
    pub rest_pos: [f32; 3],
    pub rest_dir: [f32; 3],
}

/// Header metadata for one embedded 3D skeletal animation clip.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RvdtmClipMeta {
    pub name: String,
    pub fps: f32,
    pub looping: bool,
    pub frame_count: u32,
    pub has_weapon: bool,
    pub chunk: ChunkRef,
}

/// Decoded 3D skeletal clip stored inside an [`RvdtmAsset`].
#[derive(Clone, Debug, PartialEq)]
pub struct RvdtmClip {
    pub name: String,
    pub fps: f32,
    pub looping: bool,
    pub frames: Vec<RvdtmPose>,
}

impl RvdtmClip {
    /// Sample this clip at elapsed `time_sec` using smooth hemisphere-aligned DLB interpolation.
    #[must_use]
    pub fn sample(&self, time_sec: f32) -> RvdtmPose {
        self.sample_with_parents(time_sec, &BONE_PARENTS)
    }

    /// Sample this clip at elapsed `time_sec`, aligning bone dual-quaternion hemispheres along `parents`.
    #[must_use]
    pub fn sample_with_parents(&self, time_sec: f32, parents: &[i8]) -> RvdtmPose {
        let n = self.frames.len();
        if n == 0 {
            return RvdtmPose::rest_n(parents.len().max(BONE_COUNT));
        }
        if n == 1 {
            return self.frames[0].clone();
        }
        let fps = self.fps.max(1e-3);
        let raw_f = time_sec * fps;
        if self.looping {
            let nf = n as f32;
            let wrapped = raw_f.rem_euclid(nf);
            let i0 = (wrapped.floor() as usize) % n;
            let i1 = (i0 + 1) % n;
            let frac = wrapped - wrapped.floor();
            blend_poses_with_parents(&self.frames[i0], &self.frames[i1], frac, parents)
        } else {
            let max_f = (n - 1) as f32;
            let clamped = raw_f.clamp(0.0, max_f);
            let i0 = (clamped.floor() as usize).min(n - 1);
            let i1 = (i0 + 1).min(n - 1);
            let frac = clamped - clamped.floor();
            blend_poses_with_parents(&self.frames[i0], &self.frames[i1], frac, parents)
        }
    }
}

/// Optional straight-on animated face/expression atlas metadata embedded in `.rvdtm`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RvdtmFaceMeta {
    pub center: [f32; 3],
    pub ortho_scale: f32,
    pub split_v: f32,
    pub grid: [u32; 2],
    #[serde(default)]
    pub cell_names: Vec<String>,
    pub width: u32,
    pub height: u32,
    pub chunk: ChunkRef,
}

/// Decoded straight-on animated face atlas (RGBA8) projected onto the head bone in rest space.
#[derive(Clone, Debug, PartialEq)]
pub struct RvdtmFace {
    pub center: [f32; 3],
    pub ortho_scale: f32,
    pub split_v: f32,
    pub grid: [u32; 2],
    pub cell_names: Vec<String>,
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
}

/// JSON header embedded at the front of every `.rvdtm` v1 file.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RvdtmHeader {
    pub version: u32,
    pub name: String,
    pub target: [f32; 3],
    pub ortho_scale: f32,
    pub pitch_deg: f32,
    pub z_min: f32,
    pub z_max: f32,
    pub bone_names: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub bone_parents: Vec<i8>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub bone_rest_pivots: Vec<[f32; 3]>,
    pub rest_joints: BTreeMap<String, [f32; 3]>,
    pub vertex_count: u32,
    pub index_count: u32,
    /// Indices `[0..body_only_indices)` belong exclusively to the body;
    /// `[0..collar_end_index)` is the body draw slice (body + 2 cm collar overlap);
    /// `[body_only_indices..index_count)` is the modular head draw slice (collar overlap + head).
    pub body_only_indices: u32,
    pub collar_end_index: u32,
    pub tex_width: u32,
    pub tex_height: u32,
    pub depth_width: u32,
    pub depth_height: u32,
    pub views: Vec<RvdtmView>,
    pub sockets: Vec<RvdtmSocket>,
    pub clips: Vec<RvdtmClipMeta>,
    pub vertices_chunk: ChunkRef,
    pub indices_chunk: ChunkRef,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fallback_rgb_chunk: Option<ChunkRef>,
    pub view_color_chunks: Vec<ChunkRef>,
    pub view_depth_chunks: Vec<ChunkRef>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub face: Option<RvdtmFaceMeta>,
}

/// Detailed GPU VRAM footprint breakdown for one `.rvdtm` character asset.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct VramBreakdown {
    pub vertex_bytes: usize,
    pub index_bytes: usize,
    pub color_array_bytes: usize,
    pub depth_array_bytes: usize,
    #[serde(default)]
    pub face_atlas_bytes: usize,
    pub uniform_bytes: usize,
    pub total_bytes: usize,
}

/// Fully decoded in-memory `.rvdtm` character asset ready for GPU upload or inspection.
#[derive(Clone, Debug)]
pub struct RvdtmAsset {
    pub name: String,
    pub target: [f32; 3],
    pub ortho_scale: f32,
    pub pitch_deg: f32,
    pub z_min: f32,
    pub z_max: f32,
    pub bone_names: Vec<String>,
    pub bone_parents: Vec<i8>,
    pub bone_rest_pivots: Vec<[f32; 3]>,
    pub rest_joints: BTreeMap<String, [f32; 3]>,
    pub vertices: Vec<RvdtmVertex>,
    pub indices: Vec<u16>,
    /// Optional per-vertex baked fallback RGBA8 (`[r, g, b, 255]`, empty when absent in legacy v1 assets).
    pub fallback_rgba: Vec<[u8; 4]>,
    pub body_only_indices: u32,
    pub collar_end_index: u32,
    pub tex_width: u32,
    pub tex_height: u32,
    pub depth_width: u32,
    pub depth_height: u32,
    pub views: Vec<RvdtmView>,
    /// Uncompressed RGBA8 view pixels (`views.len()` slices, each `tex_width * tex_height * 4` bytes).
    pub view_colors_rgba: Vec<Vec<u8>>,
    /// Uncompressed 16-bit rest-depth pixels (`views.len()` slices, each `depth_width * depth_height` u16s).
    pub view_depths_u16: Vec<Vec<u16>>,
    pub sockets: Vec<RvdtmSocket>,
    pub clips: Vec<RvdtmClip>,
    pub face: Option<RvdtmFace>,
}

impl RvdtmAsset {
    /// Load and validate a `.rvdtm` asset from disk.
    pub fn load(path: impl AsRef<Path>) -> Result<Self, RvdtmError> {
        let bytes = fs::read(path)?;
        Self::from_bytes(&bytes)
    }

    /// Encode and write this `.rvdtm` asset to disk.
    pub fn save(&self, path: impl AsRef<Path>) -> Result<usize, RvdtmError> {
        let bytes = self.to_bytes()?;
        if let Some(parent) = path.as_ref().parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)?;
        }
        fs::write(path, &bytes)?;
        Ok(bytes.len())
    }

    /// Exact GPU VRAM footprint when uploaded via [`crate::RvdtmGpuAsset`].
    #[must_use]
    pub const fn vram_breakdown(&self) -> VramBreakdown {
        let vertex_bytes =
            self.vertices.len() * (size_of::<RvdtmVertex>() + size_of::<[u8; 4]>());
        let index_bytes = self.indices.len() * size_of::<u16>();
        let layers = self.views.len();
        let color_array_bytes = layers * (self.tex_width as usize) * (self.tex_height as usize) * 4;
        let depth_array_bytes =
            layers * (self.depth_width as usize) * (self.depth_height as usize) * 2;
        let face_atlas_bytes = match &self.face {
            Some(f) => (f.width as usize) * (f.height as usize) * 4,
            None => 0,
        };
        // AssetUniforms: 16 bytes meta + 32 bytes face calib + 32 * 80 bytes views = 2608 bytes
        let uniform_bytes = 2608;
        let total_bytes = vertex_bytes
            + index_bytes
            + color_array_bytes
            + depth_array_bytes
            + face_atlas_bytes
            + uniform_bytes;
        VramBreakdown {
            vertex_bytes,
            index_bytes,
            color_array_bytes,
            depth_array_bytes,
            face_atlas_bytes,
            uniform_bytes,
            total_bytes,
        }
    }

    /// Find an embedded skeletal clip by name.
    #[must_use]
    pub fn clip(&self, name: &str) -> Option<&RvdtmClip> {
        self.clips.iter().find(|c| c.name == name)
    }

    /// Effective parent hierarchy for this asset's skeleton (falls back to canonical 14-bone hierarchy).
    #[must_use]
    pub fn effective_bone_parents(&self) -> Vec<i8> {
        let n = self.bone_names.len().clamp(1, MAX_BONES);
        if self.bone_parents.len() == n {
            return self.bone_parents.clone();
        }
        (0..n)
            .map(|i| BONE_PARENTS.get(i).copied().unwrap_or(-1))
            .collect()
    }

    /// Sample a named clip at `time_sec`, falling back to rest pose if clip is absent.
    #[must_use]
    pub fn sample_clip(&self, name: &str, time_sec: f32) -> RvdtmPose {
        let parents = self.effective_bone_parents();
        self.clip(name)
            .map_or_else(|| RvdtmPose::rest_n(parents.len()), |c| c.sample_with_parents(time_sec, &parents))
    }

    /// Parse a binary `.rvdtm` v1 buffer.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, RvdtmError> {
        if bytes.len() < 16 {
            return Err(RvdtmError::Truncated("file shorter than 16-byte header"));
        }
        if bytes[0..8] != MAGIC {
            return Err(RvdtmError::BadMagic);
        }
        let header_len =
            u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize;
        let blob_len =
            u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]) as usize;
        let header_end = 16usize
            .checked_add(header_len)
            .ok_or(RvdtmError::Truncated("header length overflow"))?;
        let blob_end = header_end
            .checked_add(blob_len)
            .ok_or(RvdtmError::Truncated("blob length overflow"))?;
        if bytes.len() < blob_end {
            return Err(RvdtmError::Truncated("file shorter than declared header + blob"));
        }

        let header: RvdtmHeader = serde_json::from_slice(&bytes[16..header_end])?;
        if header.version != 1 {
            return Err(RvdtmError::Invalid(format!(
                "unsupported rvdtm header version {}",
                header.version
            )));
        }
        if header.views.is_empty() || header.views.len() > MAX_VIEWS {
            return Err(RvdtmError::Invalid(format!(
                "view count {} outside 1..={MAX_VIEWS}",
                header.views.len()
            )));
        }
        if header.view_color_chunks.len() != header.views.len()
            || header.view_depth_chunks.len() != header.views.len()
        {
            return Err(RvdtmError::Invalid(
                "view_color_chunks/view_depth_chunks length mismatch".to_owned(),
            ));
        }
        if header.body_only_indices > header.collar_end_index
            || header.collar_end_index > header.index_count
        {
            return Err(RvdtmError::Invalid(
                "invalid body/collar index slice boundaries".to_owned(),
            ));
        }

        let blob = &bytes[header_end..blob_end];

        // Decode vertices
        let v_bytes = slice_chunk(blob, header.vertices_chunk, "vertices")?;
        let v_stride = size_of::<RvdtmVertex>();
        if v_bytes.len() != (header.vertex_count as usize) * v_stride {
            return Err(RvdtmError::Invalid(format!(
                "vertex chunk size {} != {} * {v_stride}",
                v_bytes.len(),
                header.vertex_count
            )));
        }
        let mut vertices = Vec::with_capacity(header.vertex_count as usize);
        for chunk in v_bytes.chunks_exact(v_stride) {
            let v: RvdtmVertex = bytemuck::pod_read_unaligned(chunk);
            vertices.push(v);
        }

        // Decode indices
        let i_bytes = slice_chunk(blob, header.indices_chunk, "indices")?;
        if i_bytes.len() != (header.index_count as usize) * 2 {
            return Err(RvdtmError::Invalid(format!(
                "index chunk size {} != {} * 2",
                i_bytes.len(),
                header.index_count
            )));
        }
        let mut indices = Vec::with_capacity(header.index_count as usize);
        for &pair in i_bytes.as_chunks::<2>().0 {
            let idx = u16::from_le_bytes(pair);
            if u32::from(idx) >= header.vertex_count {
                return Err(RvdtmError::Invalid(format!(
                    "index {idx} out of range (vertex_count={})",
                    header.vertex_count
                )));
            }
            indices.push(idx);
        }

        // Decode optional per-vertex baked fallback RGBA8
        let fallback_rgba = match header.fallback_rgb_chunk {
            Some(fb_ref) => {
                let fb_bytes = slice_chunk(blob, fb_ref, "fallback_rgb")?;
                let expected = (header.vertex_count as usize) * 4;
                if fb_bytes.len() != expected {
                    return Err(RvdtmError::Invalid(format!(
                        "fallback_rgb chunk size {} != {} * 4",
                        fb_bytes.len(),
                        header.vertex_count
                    )));
                }
                fb_bytes.as_chunks::<4>().0.to_vec()
            }
            None => Vec::new(),
        };

        // Decode per-view RGBA8 color PNGs
        let mut view_colors_rgba = Vec::with_capacity(header.views.len());
        for &c_ref in &header.view_color_chunks {
            let png = slice_chunk(blob, c_ref, "view_color_png")?;
            let img = image::load_from_memory_with_format(png, ImageFormat::Png)?.into_rgba8();
            if img.width() != header.tex_width || img.height() != header.tex_height {
                return Err(RvdtmError::Invalid(format!(
                    "view color dimensions {}x{} != {}x{}",
                    img.width(),
                    img.height(),
                    header.tex_width,
                    header.tex_height
                )));
            }
            view_colors_rgba.push(img.into_raw());
        }

        // Decode per-view R16Unorm depth PNGs
        let mut view_depths_u16 = Vec::with_capacity(header.views.len());
        for &d_ref in &header.view_depth_chunks {
            let png = slice_chunk(blob, d_ref, "view_depth_png")?;
            let img = image::load_from_memory_with_format(png, ImageFormat::Png)?.into_luma16();
            if img.width() != header.depth_width || img.height() != header.depth_height {
                return Err(RvdtmError::Invalid(format!(
                    "view depth dimensions {}x{} != {}x{}",
                    img.width(),
                    img.height(),
                    header.depth_width,
                    header.depth_height
                )));
            }
            view_depths_u16.push(img.into_raw());
        }

        // Resolve variable bone count (defaulting to canonical 14 when absent in legacy headers)
        let bone_count = if header.bone_names.is_empty() {
            BONE_COUNT
        } else {
            header.bone_names.len()
        };
        if bone_count == 0 || bone_count > MAX_BONES {
            return Err(RvdtmError::Invalid(format!(
                "bone count {bone_count} outside 1..={MAX_BONES}"
            )));
        }
        let bone_parents: Vec<i8> = if header.bone_parents.is_empty() {
            (0..bone_count)
                .map(|i| BONE_PARENTS.get(i).copied().unwrap_or(-1))
                .collect()
        } else if header.bone_parents.len() == bone_count {
            header.bone_parents.clone()
        } else {
            return Err(RvdtmError::Invalid(format!(
                "bone_parents length {} != bone_names length {bone_count}",
                header.bone_parents.len()
            )));
        };

        // Decode embedded skeletal clips
        let mut clips = Vec::with_capacity(header.clips.len());
        for cm in &header.clips {
            let c_bytes = slice_chunk(blob, cm.chunk, "clip_frames")?;
            let floats_per_frame = bone_count * 8 + if cm.has_weapon { 13 } else { 0 };
            let expected = (cm.frame_count as usize) * floats_per_frame * 4;
            if c_bytes.len() != expected {
                return Err(RvdtmError::Invalid(format!(
                    "clip '{}' byte len {} != expected {expected}",
                    cm.name,
                    c_bytes.len()
                )));
            }
            let mut frames = Vec::with_capacity(cm.frame_count as usize);
            for frame_slice in c_bytes.chunks_exact(floats_per_frame * 4) {
                let mut fvals = Vec::with_capacity(floats_per_frame);
                for &f4 in frame_slice.as_chunks::<4>().0 {
                    fvals.push(f32::from_le_bytes(f4));
                }
                let mut bones = vec![DualQuat::identity(); bone_count];
                for (bi, bone) in bones.iter_mut().enumerate() {
                    let o = bi * 8;
                    *bone = DualQuat {
                        qr: [fvals[o], fvals[o + 1], fvals[o + 2], fvals[o + 3]],
                        qd: [fvals[o + 4], fvals[o + 5], fvals[o + 6], fvals[o + 7]],
                    };
                }
                let weapon = if cm.has_weapon {
                    let o = bone_count * 8;
                    Some(SocketPose {
                        grip: [fvals[o], fvals[o + 1], fvals[o + 2]],
                        dir: [fvals[o + 3], fvals[o + 4], fvals[o + 5]],
                        side: [fvals[o + 6], fvals[o + 7], fvals[o + 8]],
                        flat: [fvals[o + 9], fvals[o + 10], fvals[o + 11]],
                        len: fvals[o + 12],
                    })
                } else {
                    None
                };
                let mut pose = RvdtmPose { bones, weapon };
                pose.align_hierarchy(&bone_parents);
                frames.push(pose);
            }
            clips.push(RvdtmClip {
                name: cm.name.clone(),
                fps: cm.fps,
                looping: cm.looping,
                frames,
            });
        }

        // Decode optional straight-on face fusion atlas
        let face = match header.face {
            Some(fm) => {
                let f_bytes = slice_chunk(blob, fm.chunk, "face_atlas")?;
                let img = image::load_from_memory_with_format(f_bytes, ImageFormat::Png)?.to_rgba8();
                if img.width() != fm.width || img.height() != fm.height {
                    return Err(RvdtmError::Invalid(format!(
                        "face atlas dimensions {}x{} != {}x{}",
                        img.width(),
                        img.height(),
                        fm.width,
                        fm.height
                    )));
                }
                Some(RvdtmFace {
                    center: fm.center,
                    ortho_scale: fm.ortho_scale,
                    split_v: fm.split_v,
                    grid: fm.grid,
                    cell_names: fm.cell_names,
                    width: fm.width,
                    height: fm.height,
                    rgba: img.into_raw(),
                })
            }
            None => None,
        };

        Ok(Self {
            name: header.name,
            target: header.target,
            ortho_scale: header.ortho_scale,
            pitch_deg: header.pitch_deg,
            z_min: header.z_min,
            z_max: header.z_max,
            bone_names: header.bone_names,
            bone_parents,
            bone_rest_pivots: header.bone_rest_pivots,
            rest_joints: header.rest_joints,
            vertices,
            indices,
            fallback_rgba,
            body_only_indices: header.body_only_indices,
            collar_end_index: header.collar_end_index,
            tex_width: header.tex_width,
            tex_height: header.tex_height,
            depth_width: header.depth_width,
            depth_height: header.depth_height,
            views: header.views,
            view_colors_rgba,
            view_depths_u16,
            sockets: header.sockets,
            clips,
            face,
        })
    }

    /// Encode this asset into a compact, self-contained `.rvdtm` v1 binary buffer.
    pub fn to_bytes(&self) -> Result<Vec<u8>, RvdtmError> {
        if self.views.is_empty() || self.views.len() > MAX_VIEWS {
            return Err(RvdtmError::Invalid(format!(
                "view count {} outside 1..={MAX_VIEWS}",
                self.views.len()
            )));
        }
        let mut blob: Vec<u8> = Vec::new();

        let vertices_chunk = append_aligned(&mut blob, bytemuck::cast_slice(&self.vertices))?;
        let mut idx_raw = Vec::with_capacity(self.indices.len() * 2);
        for &idx in &self.indices {
            idx_raw.extend_from_slice(&idx.to_le_bytes());
        }
        let indices_chunk = append_aligned(&mut blob, &idx_raw)?;
        let fallback_rgb_chunk = if self.fallback_rgba.is_empty() {
            None
        } else {
            if self.fallback_rgba.len() != self.vertices.len() {
                return Err(RvdtmError::Invalid(format!(
                    "fallback_rgba length {} != vertex count {}",
                    self.fallback_rgba.len(),
                    self.vertices.len()
                )));
            }
            Some(append_aligned(
                &mut blob,
                bytemuck::cast_slice(&self.fallback_rgba),
            )?)
        };

        let mut view_color_chunks = Vec::with_capacity(self.view_colors_rgba.len());
        for rgba in &self.view_colors_rgba {
            let mut png = Vec::new();
            PngEncoder::new(Cursor::new(&mut png)).write_image(
                rgba,
                self.tex_width,
                self.tex_height,
                ColorType::Rgba8.into(),
            )?;
            view_color_chunks.push(append_aligned(&mut blob, &png)?);
        }

        let mut view_depth_chunks = Vec::with_capacity(self.view_depths_u16.len());
        for depth in &self.view_depths_u16 {
            let mut png = Vec::new();
            PngEncoder::new(Cursor::new(&mut png)).write_image(
                bytemuck::cast_slice(depth),
                self.depth_width,
                self.depth_height,
                ColorType::L16.into(),
            )?;
            view_depth_chunks.push(append_aligned(&mut blob, &png)?);
        }

        let bone_count = self.bone_names.len().max(1);
        if bone_count > MAX_BONES {
            return Err(RvdtmError::Invalid(format!(
                "bone count {bone_count} exceeds MAX_BONES ({MAX_BONES})"
            )));
        }
        let mut clip_metas = Vec::with_capacity(self.clips.len());
        for clip in &self.clips {
            let has_weapon = clip.frames.iter().any(|f| f.weapon.is_some());
            let mut raw = Vec::new();
            for frame in &clip.frames {
                for bi in 0..bone_count {
                    let b = frame.bones.get(bi).copied().unwrap_or_else(DualQuat::identity);
                    for v in b.qr {
                        raw.extend_from_slice(&v.to_le_bytes());
                    }
                    for v in b.qd {
                        raw.extend_from_slice(&v.to_le_bytes());
                    }
                }
                if has_weapon {
                    let wp = frame.weapon.unwrap_or(SocketPose {
                        grip: [0.0; 3],
                        dir: [0.0, 1.0, 0.0],
                        side: [1.0, 0.0, 0.0],
                        flat: [0.0, 0.0, 1.0],
                        len: 0.0,
                    });
                    for v in wp
                        .grip
                        .into_iter()
                        .chain(wp.dir)
                        .chain(wp.side)
                        .chain(wp.flat)
                        .chain([wp.len])
                    {
                        raw.extend_from_slice(&v.to_le_bytes());
                    }
                }
            }
            let chunk = append_aligned(&mut blob, &raw)?;
            clip_metas.push(RvdtmClipMeta {
                name: clip.name.clone(),
                fps: clip.fps,
                looping: clip.looping,
                frame_count: u32::try_from(clip.frames.len())
                    .map_err(|_| RvdtmError::Invalid("clip frame count overflow".to_owned()))?,
                has_weapon,
                chunk,
            });
        }

        let face_meta = match &self.face {
            Some(f) => {
                let mut png = Vec::new();
                PngEncoder::new(Cursor::new(&mut png)).write_image(
                    &f.rgba,
                    f.width,
                    f.height,
                    ColorType::Rgba8.into(),
                )?;
                let chunk = append_aligned(&mut blob, &png)?;
                Some(RvdtmFaceMeta {
                    center: f.center,
                    ortho_scale: f.ortho_scale,
                    split_v: f.split_v,
                    grid: f.grid,
                    cell_names: f.cell_names.clone(),
                    width: f.width,
                    height: f.height,
                    chunk,
                })
            }
            None => None,
        };

        let header = RvdtmHeader {
            version: 1,
            name: self.name.clone(),
            target: self.target,
            ortho_scale: self.ortho_scale,
            pitch_deg: self.pitch_deg,
            z_min: self.z_min,
            z_max: self.z_max,
            bone_names: self.bone_names.clone(),
            bone_parents: self.bone_parents.clone(),
            bone_rest_pivots: self.bone_rest_pivots.clone(),
            rest_joints: self.rest_joints.clone(),
            vertex_count: u32::try_from(self.vertices.len())
                .map_err(|_| RvdtmError::Invalid("vertex count overflow".to_owned()))?,
            index_count: u32::try_from(self.indices.len())
                .map_err(|_| RvdtmError::Invalid("index count overflow".to_owned()))?,
            body_only_indices: self.body_only_indices,
            collar_end_index: self.collar_end_index,
            tex_width: self.tex_width,
            tex_height: self.tex_height,
            depth_width: self.depth_width,
            depth_height: self.depth_height,
            views: self.views.clone(),
            sockets: self.sockets.clone(),
            clips: clip_metas,
            vertices_chunk,
            indices_chunk,
            fallback_rgb_chunk,
            view_color_chunks,
            view_depth_chunks,
            face: face_meta,
        };
        let header_json = serde_json::to_vec(&header)?;
        let header_len = u32::try_from(header_json.len())
            .map_err(|_| RvdtmError::Invalid("header JSON overflow".to_owned()))?;
        let blob_len = u32::try_from(blob.len())
            .map_err(|_| RvdtmError::Invalid("binary blob overflow".to_owned()))?;

        let mut out = Vec::with_capacity(16 + header_json.len() + blob.len());
        out.extend_from_slice(&MAGIC);
        out.extend_from_slice(&header_len.to_le_bytes());
        out.extend_from_slice(&blob_len.to_le_bytes());
        out.extend_from_slice(&header_json);
        out.extend_from_slice(&blob);
        Ok(out)
    }
}

fn slice_chunk<'a>(
    blob: &'a [u8],
    c: ChunkRef,
    label: &'static str,
) -> Result<&'a [u8], RvdtmError> {
    let start = c.offset as usize;
    let len = c.length as usize;
    let end = start.checked_add(len).ok_or(RvdtmError::BadChunk {
        label,
        offset: start,
        len,
        blob_len: blob.len(),
    })?;
    if end > blob.len() {
        return Err(RvdtmError::BadChunk {
            label,
            offset: start,
            len,
            blob_len: blob.len(),
        });
    }
    Ok(&blob[start..end])
}

fn append_aligned(blob: &mut Vec<u8>, data: &[u8]) -> Result<ChunkRef, RvdtmError> {
    while !blob.len().is_multiple_of(4) {
        blob.push(0);
    }
    let offset = u32::try_from(blob.len())
        .map_err(|_| RvdtmError::Invalid("blob offset overflow".to_owned()))?;
    let length = u32::try_from(data.len())
        .map_err(|_| RvdtmError::Invalid("chunk length overflow".to_owned()))?;
    blob.extend_from_slice(data);
    Ok(ChunkRef { offset, length })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_asset() -> RvdtmAsset {
        let vertices = vec![
            RvdtmVertex {
                pos_rest: [-0.2, 0.0, 0.0],
                norm_rest: [0.0, 0.0, 1.0],
                bone_ids: [0, 0, 0, 0],
                bone_weights: [255, 0, 0, 0],
            },
            RvdtmVertex {
                pos_rest: [0.2, 0.0, 0.0],
                norm_rest: [0.0, 0.0, 1.0],
                bone_ids: [0, 0, 0, 0],
                bone_weights: [255, 0, 0, 0],
            },
            RvdtmVertex {
                pos_rest: [0.0, 1.5, 0.0],
                norm_rest: [0.0, 0.0, 1.0],
                bone_ids: [3, 0, 0, 0],
                bone_weights: [255, 0, 0, 0],
            },
        ];
        let mut color = vec![0u8; 8 * 8 * 4];
        for px in color.as_chunks_mut::<4>().0 {
            *px = [180, 90, 40, 255];
        }
        let depth = vec![32768u16; 4 * 4];
        let view = RvdtmView {
            frame: 0,
            yaw_deg: 0.0,
            location: [0.0, 1.9, 2.3],
            target: [0.0, 0.86, 0.0],
            right: [1.0, 0.0, 0.0],
            up: [0.0, 0.906_307_8, -0.422_618_26],
            v_to_cam: [0.0, 0.422_618_26, 0.906_307_8],
            ortho_scale: 1.95,
            uv_min: [0.2, 0.05],
            uv_max: [0.8, 0.95],
        };
        let mut p1 = RvdtmPose::rest();
        p1.bones[3] = DualQuat {
            qr: [0.923_879_5, 0.0, 0.382_683_43, 0.0],
            qd: [0.0, 0.0, 0.0, 0.0],
        };
        let clip = RvdtmClip {
            name: "idle".to_owned(),
            fps: 12.0,
            looping: true,
            frames: vec![RvdtmPose::rest(), p1],
        };
        RvdtmAsset {
            name: "unit_test".to_owned(),
            target: [0.0, 0.86, 0.0],
            ortho_scale: 1.95,
            pitch_deg: 25.0,
            z_min: -1.5,
            z_max: 1.5,
            bone_names: DEFAULT_BONE_NAMES.iter().map(|s| (*s).to_owned()).collect(),
            bone_parents: BONE_PARENTS.to_vec(),
            bone_rest_pivots: Vec::new(),
            rest_joints: BTreeMap::from([("neck".to_owned(), [0.0, 1.42, 0.0])]),
            vertices,
            indices: vec![0, 1, 2],
            fallback_rgba: vec![[180, 90, 40, 255]; 3],
            body_only_indices: 0,
            collar_end_index: 3,
            tex_width: 8,
            tex_height: 8,
            depth_width: 4,
            depth_height: 4,
            views: vec![view],
            view_colors_rgba: vec![color],
            view_depths_u16: vec![depth],
            sockets: vec![RvdtmSocket {
                name: "weapon_l".to_owned(),
                bone_index: 7,
                rest_pos: [0.25, 0.9, 0.05],
                rest_dir: [0.0, 1.0, 0.0],
            }],
            clips: vec![clip],
            face: None,
        }
    }

    #[test]
    fn roundtrip_binary_and_pose_blending() -> Result<(), RvdtmError> {
        let src = sample_asset();
        let bytes = src.to_bytes()?;
        let dst = RvdtmAsset::from_bytes(&bytes)?;
        assert_eq!(dst.name, src.name);
        assert_eq!(dst.vertices, src.vertices);
        assert_eq!(dst.indices, src.indices);
        assert_eq!(dst.fallback_rgba, src.fallback_rgba);
        assert_eq!(dst.view_colors_rgba, src.view_colors_rgba);
        assert_eq!(dst.view_depths_u16, src.view_depths_u16);
        assert!(dst.face.is_none());
        assert_eq!(dst.clips.len(), 1);
        let mid = dst.sample_clip("idle", 0.5 / 12.0);
        // Halfway between 0 deg and 45 deg yaw -> ~22.5 deg (cos(11.25 deg) ≈ 0.9808)
        assert!((mid.bones[3].qr[0] - 0.9808).abs() < 0.01);
        assert!(dst.vram_breakdown().total_bytes < 10_000);
        Ok(())
    }

    #[test]
    fn roundtrip_embedded_face_atlas() -> Result<(), RvdtmError> {
        let mut src = sample_asset();
        let mut rgba = vec![0u8; 16 * 8 * 4];
        for px in rgba.as_chunks_mut::<4>().0 {
            *px = [210, 150, 110, 200];
        }
        src.face = Some(RvdtmFace {
            center: [0.0, 1.55, -0.02],
            ortho_scale: 0.44,
            split_v: 0.47,
            grid: [4, 2],
            cell_names: vec!["neutral".to_owned(), "blink".to_owned()],
            width: 16,
            height: 8,
            rgba,
        });
        let bytes = src.to_bytes()?;
        let dst = RvdtmAsset::from_bytes(&bytes)?;
        assert_eq!(dst.face, src.face);
        assert_eq!(dst.vram_breakdown().face_atlas_bytes, 16 * 8 * 4);
        Ok(())
    }

    #[test]
    fn roundtrip_variable_bone_count_with_cloth_chains() -> Result<(), RvdtmError> {
        let mut src = sample_asset();
        // Append 4 skirt panels (parent 0) + 3 cape chain links (parent 2 -> 18 -> 19) = 21 bones
        for name in [
            "skirt_f", "skirt_b", "skirt_r", "skirt_l",
            "cape_upper", "cape_mid", "cape_lower",
        ] {
            src.bone_names.push(name.to_owned());
        }
        src.bone_parents.extend_from_slice(&[0, 0, 0, 0, 2, 18, 19]);
        src.bone_rest_pivots = vec![[0.0, 0.9, 0.0]; src.bone_names.len()];
        src.vertices[0].bone_ids = [18, 19, 2, 0];
        src.vertices[0].bone_weights = [128, 127, 0, 0];

        let p0 = RvdtmPose::rest_n(21);
        let mut p1 = RvdtmPose::rest_n(21);
        p1.bones[18] = DualQuat {
            qr: [0.965_925_8, 0.258_819_04, 0.0, 0.0],
            qd: [0.0; 4],
        };
        p1.bones[20] = DualQuat {
            qr: [0.923_879_5, 0.382_683_43, 0.0, 0.0],
            qd: [0.0; 4],
        };
        src.clips = vec![RvdtmClip {
            name: "walk".to_owned(),
            fps: 12.0,
            looping: true,
            frames: vec![p0, p1],
        }];

        let bytes = src.to_bytes()?;
        let dst = RvdtmAsset::from_bytes(&bytes)?;
        assert_eq!(dst.bone_names.len(), 21);
        assert_eq!(dst.bone_parents, src.bone_parents);
        assert_eq!(dst.bone_rest_pivots.len(), 21);
        let mid = dst.sample_clip("walk", 0.5 / 12.0);
        assert_eq!(mid.bones.len(), 21);
        assert!((mid.bones[20].qr[0] - 0.9808).abs() < 0.01);
        Ok(())
    }
}
