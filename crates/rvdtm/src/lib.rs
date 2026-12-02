//! Portable binary Bone-Local VDTM (`.rvdtm`) container and real-time WGSL/wgpu renderer.
//!
//! One compact `.rvdtm` file packs a 14-bone Dual-Quaternion-skinned proxy mesh,
//! tight-cropped calibrated H3 orbit view textures + R16 rest-depth maps (<5 MB VRAM),
//! modular body/collar/head triangle slices, 3D weapon/shield sockets, and reusable
//! 3D skeletal animation clips. The exact same asset can render live on GPU at
//! arbitrary facing (`0..360°`), arbitrary pitch (`-15°..85°`), and smooth clip
//! cross-fading, or bake offline sprite sheets on GPU.

pub mod format;
pub mod renderer;

pub use format::{
    BONE_COUNT, BONE_PARENTS, DEFAULT_BONE_NAMES, DualQuat, MAX_BONES, MAX_VIEWS, RvdtmAsset,
    RvdtmClip, RvdtmError, RvdtmFace, RvdtmFaceMeta, RvdtmHeader, RvdtmPose, RvdtmSocket,
    RvdtmVertex, RvdtmView, SocketPose, VramBreakdown, blend_poses, blend_poses_with_parents,
};
pub use renderer::{
    CameraParams, FaceControl, HEAD_SHARPNESS, RenderRegion, RvdtmGpuAsset, RvdtmRenderer,
    RvdtmWeaponGpu,
};
