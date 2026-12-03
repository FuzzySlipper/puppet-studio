//! Real-time WGSL / wgpu GPU renderer for `.rvdtm` Bone-Local VDTM assets.
//!
//! Designed to mount on any host `wgpu::Device` / `wgpu::Queue` (no global state) OR open
//! its own headless GPU device when the `backends` feature is enabled. Supports:
//! - 14-bone Dual Quaternion Skinning in the vertex shader
//! - Multi-view Bone-Local VDTM in the fragment shader against tight-cropped RGBA8 view arrays
//!   and 16-bit (`Rg8Unorm`) self-occlusion rest-depth arrays
//! - Hardware `Depth32Float` Z-buffer enabling modular body + head proxy swaps and 3D weapon
//!   cards in a single render pass with zero re-baking
//! - Arbitrary runtime camera azimuth (`0..360°`) and elevation pitch (`-15°..85°`)

use std::ops::Range;

use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3, Vec4};
use thiserror::Error;
use wgpu::util::DeviceExt;

use crate::format::{
    MAX_BONES, MAX_VIEWS, RvdtmAsset, RvdtmPose, RvdtmVertex, SocketPose, VramBreakdown,
};

const VDTM_WGSL: &str = include_str!("vdtm.wgsl");
const WEAPON_WGSL: &str = include_str!("weapon.wgsl");

/// Which triangle slice of an [`RvdtmGpuAsset`] to draw.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RenderRegion {
    /// Entire character mesh (`0..index_count`).
    Full,
    /// Body plus 2 cm collar overlap (`0..collar_end_index`), ready to receive a swapped head.
    BodyOnly,
    /// Modular head/helmet plus 2 cm collar overlap (`body_only_indices..index_count`).
    HeadOnly,
}

/// Camera parameters for orthographic (Gold Box / isometric / lineup) VDTM rendering.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CameraParams {
    pub azimuth_deg: f32,
    pub pitch_deg: f32,
    pub target: [f32; 3],
    pub ortho_scale: f32,
    pub sharpness: f32,
    /// View sharpness on the head bone. At the default the head takes the one painting nearest
    /// the camera and cross-fades to the next within about half a degree of the midpoint between
    /// them, so a face is almost never a mix of paintings. `0.0` shades the head like the body.
    pub head_sharpness: f32,
    /// The whole figure takes one painting at a time, not only the head. Facing a painted view
    /// at rest it is then that painting exactly; each limb changes painting as it turns instead
    /// of gliding between two.
    pub lock_body: bool,
    /// Facing a painted view, cut mesh that overshoots that painting back to its outline, so the
    /// figure has the painting's own silhouette. The mesh's shape grows back from the outline
    /// between 3 and 7.5 degrees off the view. Needs a pack that marks its margins (alpha 6); older packs are
    /// trimmed only along their one-texel antialiased rim.
    pub trim_overshoot: bool,
}

/// Default [`CameraParams::head_sharpness`]. At 200 the cross-fade band was five degrees of every
/// fifteen, and a face inside it is a ghosted mix of two paintings.
pub const HEAD_SHARPNESS: f32 = 800.0;

impl CameraParams {
    #[must_use]
    pub fn from_asset(asset: &RvdtmAsset, azimuth_deg: f32, pitch_deg: Option<f32>, ortho_pad: f32) -> Self {
        Self {
            azimuth_deg,
            pitch_deg: pitch_deg.unwrap_or(asset.pitch_deg),
            target: asset.target,
            ortho_scale: asset.ortho_scale * ortho_pad,
            sharpness: 10.0,
            head_sharpness: HEAD_SHARPNESS,
            lock_body: false,
            trim_overshoot: true,
        }
    }

    /// Compute `(right, up, v_to_cam, view_proj)` matching `orbit_guide.make_ortho_camera` exactly.
    #[must_use]
    pub fn basis_and_proj(&self, aspect: f32) -> (Vec3, Vec3, Vec3, Mat4) {
        let az = self.azimuth_deg.to_radians();
        let el = self.pitch_deg.to_radians();
        let v_to_cam = Vec3::new(az.sin() * el.cos(), el.sin(), az.cos() * el.cos())
            .normalize_or_zero();
        let world_up = Vec3::Y;
        let right = world_up.cross(v_to_cam).normalize_or_zero();
        let up = v_to_cam.cross(right).normalize_or_zero();

        let tgt = Vec3::from_array(self.target);
        let sx = 2.0 / (self.ortho_scale * aspect.max(1e-4));
        let sy = 2.0 / self.ortho_scale.max(1e-4);
        // Hardware Depth32Float (0 = near, 1 = far) covering [-3.0 m, +3.0 m] around target
        let z_range = 6.0_f32;
        let sz = -1.0 / z_range;

        let rx = right * sx;
        let uy = up * sy;
        let vz = v_to_cam * sz;

        let tx = -tgt.dot(rx);
        let ty = -tgt.dot(uy);
        let tz = 0.5 - tgt.dot(vz);

        let mat = Mat4::from_cols(
            Vec4::new(rx.x, uy.x, vz.x, 0.0),
            Vec4::new(rx.y, uy.y, vz.y, 0.0),
            Vec4::new(rx.z, uy.z, vz.z, 0.0),
            Vec4::new(tx, ty, tz, 1.0),
        );
        (right, up, v_to_cam, mat)
    }

    /// Project a 3D character-space point into `(px, py_down)` inside a `width x height` frame.
    #[must_use]
    pub fn project_px(&self, pt: [f32; 3], width: u32, height: u32) -> (f32, f32) {
        let aspect = (width as f32) / (height.max(1) as f32);
        let (right, up, _, _) = self.basis_and_proj(aspect);
        let rel = Vec3::from_array(pt) - Vec3::from_array(self.target);
        let u = rel.dot(right) / (self.ortho_scale * aspect) + 0.5;
        let v = 0.5 - rel.dot(up) / self.ortho_scale;
        (u * (width as f32), v * (height as f32))
    }
}

#[derive(Debug, Error)]
pub enum RenderError {
    #[error("no suitable wgpu adapter found: {0}")]
    Adapter(#[from] wgpu::RequestAdapterError),
    #[error("failed to open wgpu device: {0}")]
    Device(#[from] wgpu::RequestDeviceError),
    #[error("failed to map GPU readback buffer: {0}")]
    BufferMap(#[from] wgpu::BufferAsyncError),
    #[error("invalid render argument: {0}")]
    Invalid(String),
}

/// Live per-frame controls for optional straight-on animated face/viseme fusion.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FaceControl {
    /// Blend strength (`0.0` disables face fusion, `1.0` enables full strength when the asset embeds a face atlas).
    pub strength: f32,
    pub eye_cell_a: f32,
    pub eye_cell_b: f32,
    pub eye_blend_t: f32,
    pub mouth_cell_a: f32,
    pub mouth_cell_b: f32,
    pub mouth_blend_t: f32,
    pub view_fade_lo_deg: f32,
    pub view_fade_hi_deg: f32,
    pub norm_fade_lo: f32,
    pub norm_fade_hi: f32,
}

impl Default for FaceControl {
    fn default() -> Self {
        Self {
            strength: 1.0,
            eye_cell_a: 0.0,
            eye_cell_b: 0.0,
            eye_blend_t: 0.0,
            mouth_cell_a: 0.0,
            mouth_cell_b: 0.0,
            mouth_blend_t: 0.0,
            view_fade_lo_deg: 17.0,
            view_fade_hi_deg: 9.0,
            norm_fade_lo: 0.42,
            norm_fade_hi: 0.72,
        }
    }
}

impl FaceControl {
    #[must_use]
    pub fn off() -> Self {
        Self {
            strength: 0.0,
            ..Self::default()
        }
    }

    #[must_use]
    pub fn cells(eye: u32, mouth: u32) -> Self {
        Self {
            eye_cell_a: eye as f32,
            eye_cell_b: eye as f32,
            mouth_cell_a: mouth as f32,
            mouth_cell_b: mouth as f32,
            ..Self::default()
        }
    }

    /// Sticky dialogue / portrait mode: widens horizontal yaw hold (`22°..36°`) and surface normal
    /// tolerance so conversational head turns stay locked cleanly on the animated face atlas.
    #[must_use]
    pub fn sticky_dialogue(eye: u32, mouth: u32) -> Self {
        Self {
            eye_cell_a: eye as f32,
            eye_cell_b: eye as f32,
            mouth_cell_a: mouth as f32,
            mouth_cell_b: mouth as f32,
            view_fade_lo_deg: 36.0,
            view_fade_hi_deg: 22.0,
            norm_fade_lo: 0.24,
            norm_fade_hi: 0.56,
            ..Self::default()
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct FrameUniformsGpu {
    view_proj: [[f32; 4]; 4],
    cam_dir_sharp: [f32; 4],
    bone_qr: [[f32; 4]; MAX_BONES],
    bone_qd: [[f32; 4]; MAX_BONES],
    face_eye_cells: [f32; 4],
    face_mouth_cells: [f32; 4],
    face_angles: [f32; 4],
    blend: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct ViewCameraGpu {
    v_to_cam_ortho: [f32; 4],
    right_loc: [f32; 4],
    up_loc: [f32; 4],
    uv_rect: [f32; 4],
    depth_params: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct AssetUniformsGpu {
    meta: [f32; 4],
    face_center_ortho: [f32; 4],
    face_grid_split: [f32; 4],
    views: [ViewCameraGpu; MAX_VIEWS],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct WeaponUniformsGpu {
    view_proj: [[f32; 4]; 4],
    corners: [[f32; 4]; 4],
}

/// GPU-resident `.rvdtm` character (vertex/index buffers + calibrated color & depth texture arrays).
#[derive(Debug)]
pub struct RvdtmGpuAsset {
    pub name: String,
    pub vram: VramBreakdown,
    vertex_buf: wgpu::Buffer,
    fallback_buf: wgpu::Buffer,
    index_buf: wgpu::Buffer,
    index_count: u32,
    body_only_indices: u32,
    collar_end_index: u32,
    bind_group: wgpu::BindGroup,
}

impl RvdtmGpuAsset {
    #[must_use]
    pub const fn index_range(&self, region: RenderRegion) -> Range<u32> {
        match region {
            RenderRegion::Full => 0..self.index_count,
            RenderRegion::BodyOnly => 0..self.collar_end_index,
            RenderRegion::HeadOnly => self.body_only_indices..self.index_count,
        }
    }
}

/// GPU-resident 2D weapon/shield sprite mounted onto a live 3D socket quad.
#[derive(Debug)]
pub struct RvdtmWeaponGpu {
    pub width: u32,
    pub height: u32,
    pub grip_uv: [f32; 2],
    uniform_buf: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
}

/// Headless or host-mounted real-time Bone-Local VDTM GPU renderer.
#[derive(Debug)]
pub struct RvdtmRenderer {
    device: wgpu::Device,
    queue: wgpu::Queue,
    adapter_name: String,
    color_format: wgpu::TextureFormat,
    vdtm_pipeline: wgpu::RenderPipeline,
    weapon_pipeline: wgpu::RenderPipeline,
    asset_bgl: wgpu::BindGroupLayout,
    weapon_bgl: wgpu::BindGroupLayout,
    frame_buf: wgpu::Buffer,
    frame_bg: wgpu::BindGroup,
    color_sampler: wgpu::Sampler,
    depth_sampler: wgpu::Sampler,
}

impl RvdtmRenderer {
    /// Open a standalone high-performance hardware `wgpu` device (requires `backends` feature).
    #[cfg(feature = "backends")]
    pub fn new_headless(color_format: wgpu::TextureFormat) -> Result<Self, RenderError> {
        pollster::block_on(Self::new_headless_async(color_format))
    }

    #[cfg(feature = "backends")]
    async fn new_headless_async(color_format: wgpu::TextureFormat) -> Result<Self, RenderError> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::PRIMARY,
            flags: wgpu::InstanceFlags::default(),
            memory_budget_thresholds: wgpu::MemoryBudgetThresholds::default(),
            backend_options: wgpu::BackendOptions::default(),
            display: None,
        });
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: None,
                force_fallback_adapter: false,
                apply_limit_buckets: false,
            })
            .await?;
        let info = adapter.get_info();
        let adapter_name = format!("{} ({:?})", info.name, info.backend);
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("rvdtm-device"),
                required_features: wgpu::Features::empty(),
                required_limits: adapter.limits(),
                memory_hints: wgpu::MemoryHints::Performance,
                trace: wgpu::Trace::Off,
                experimental_features: wgpu::ExperimentalFeatures::default(),
            })
            .await?;
        Ok(Self::from_device(device, queue, adapter_name, color_format))
    }

    /// Mount the VDTM pipeline on an existing host `wgpu::Device` and `wgpu::Queue` (e.g. Rusty Engine).
    #[must_use]
    pub fn from_device(
        device: wgpu::Device,
        queue: wgpu::Queue,
        adapter_name: String,
        color_format: wgpu::TextureFormat,
    ) -> Self {
        let frame_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("rvdtm-frame-bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });

        let asset_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("rvdtm-asset-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2Array,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2Array,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::NonFiltering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });

        let weapon_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("rvdtm-weapon-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        let vdtm_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("rvdtm-shader"),
            source: wgpu::ShaderSource::Wgsl(VDTM_WGSL.into()),
        });
        let weapon_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("rvdtm-weapon-shader"),
            source: wgpu::ShaderSource::Wgsl(WEAPON_WGSL.into()),
        });

        let vdtm_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("rvdtm-pipeline-layout"),
            bind_group_layouts: &[Some(&frame_bgl), Some(&asset_bgl)],
            immediate_size: 0,
        });
        let weapon_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("rvdtm-weapon-layout"),
            bind_group_layouts: &[Some(&weapon_bgl)],
            immediate_size: 0,
        });

        let vtx_attrs = [
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Float32x3,
                offset: 0,
                shader_location: 0,
            },
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Float32x3,
                offset: 12,
                shader_location: 1,
            },
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Uint8x4,
                offset: 24,
                shader_location: 2,
            },
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Unorm8x4,
                offset: 28,
                shader_location: 3,
            },
        ];

        let fb_attrs = [wgpu::VertexAttribute {
            format: wgpu::VertexFormat::Unorm8x4,
            offset: 0,
            shader_location: 4,
        }];

        let vdtm_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("rvdtm-pipeline"),
            layout: Some(&vdtm_layout),
            vertex: wgpu::VertexState {
                module: &vdtm_shader,
                entry_point: Some("vs_main"),
                buffers: &[
                    Some(wgpu::VertexBufferLayout {
                        array_stride: size_of::<RvdtmVertex>() as wgpu::BufferAddress,
                        step_mode: wgpu::VertexStepMode::Vertex,
                        attributes: &vtx_attrs,
                    }),
                    Some(wgpu::VertexBufferLayout {
                        array_stride: size_of::<[u8; 4]>() as wgpu::BufferAddress,
                        step_mode: wgpu::VertexStepMode::Vertex,
                        attributes: &fb_attrs,
                    }),
                ],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &vdtm_shader,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: color_format,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                strip_index_format: None,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: Some(wgpu::Face::Back),
                unclipped_depth: false,
                polygon_mode: wgpu::PolygonMode::Fill,
                conservative: false,
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::LessEqual),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        let weapon_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("rvdtm-weapon-pipeline"),
            layout: Some(&weapon_layout),
            vertex: wgpu::VertexState {
                module: &weapon_shader,
                entry_point: Some("vs_weapon"),
                buffers: &[],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &weapon_shader,
                entry_point: Some("fs_weapon"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: color_format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                strip_index_format: None,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: None,
                unclipped_depth: false,
                polygon_mode: wgpu::PolygonMode::Fill,
                conservative: false,
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::LessEqual),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        let def_face = FaceControl::default();
        let frame_init = FrameUniformsGpu {
            view_proj: Mat4::IDENTITY.to_cols_array_2d(),
            cam_dir_sharp: [0.0, 0.0, 1.0, 10.0],
            bone_qr: [[1.0, 0.0, 0.0, 0.0]; MAX_BONES],
            bone_qd: [[0.0; 4]; MAX_BONES],
            face_eye_cells: [
                def_face.eye_cell_a,
                def_face.eye_cell_b,
                def_face.eye_blend_t,
                def_face.strength,
            ],
            face_mouth_cells: [
                def_face.mouth_cell_a,
                def_face.mouth_cell_b,
                def_face.mouth_blend_t,
                0.0,
            ],
            face_angles: [
                def_face.view_fade_lo_deg.to_radians().cos(),
                def_face.view_fade_hi_deg.to_radians().cos(),
                def_face.norm_fade_lo,
                def_face.norm_fade_hi,
            ],
            blend: [HEAD_SHARPNESS, 0.0, 1.0, 0.0],
        };
        let frame_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("rvdtm-frame-ubo"),
            contents: bytemuck::bytes_of(&frame_init),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let frame_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("rvdtm-frame-bg"),
            layout: &frame_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: frame_buf.as_entire_binding(),
            }],
        });

        let color_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("rvdtm-color-sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            ..Default::default()
        });
        let depth_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("rvdtm-depth-sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Nearest,
            min_filter: wgpu::FilterMode::Nearest,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            ..Default::default()
        });

        Self {
            device,
            queue,
            adapter_name,
            color_format,
            vdtm_pipeline,
            weapon_pipeline,
            asset_bgl,
            weapon_bgl,
            frame_buf,
            frame_bg,
            color_sampler,
            depth_sampler,
        }
    }

    #[must_use]
    pub fn adapter_name(&self) -> &str {
        &self.adapter_name
    }

    #[must_use]
    pub const fn device(&self) -> &wgpu::Device {
        &self.device
    }

    #[must_use]
    pub const fn queue(&self) -> &wgpu::Queue {
        &self.queue
    }

    /// Upload a decoded [`RvdtmAsset`] into GPU vertex/index buffers and calibrated 2D texture arrays.
    pub fn upload_asset(&self, asset: &RvdtmAsset) -> Result<RvdtmGpuAsset, RenderError> {
        let layers = u32::try_from(asset.views.len())
            .map_err(|_| RenderError::Invalid("too many views".to_owned()))?;
        if layers == 0 || (layers as usize) > MAX_VIEWS {
            return Err(RenderError::Invalid(format!(
                "view count {layers} outside 1..={MAX_VIEWS}"
            )));
        }

        let vertex_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("rvdtm-vb"),
                contents: bytemuck::cast_slice(&asset.vertices),
                usage: wgpu::BufferUsages::VERTEX,
            });
        let fb_zeros: Vec<[u8; 4]>;
        let fb_slice: &[[u8; 4]] = if asset.fallback_rgba.len() == asset.vertices.len() {
            &asset.fallback_rgba
        } else {
            fb_zeros = vec![[0u8; 4]; asset.vertices.len()];
            &fb_zeros
        };
        let fallback_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("rvdtm-fb-vb"),
                contents: bytemuck::cast_slice(fb_slice),
                usage: wgpu::BufferUsages::VERTEX,
            });
        let index_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("rvdtm-ib"),
                contents: bytemuck::cast_slice(&asset.indices),
                usage: wgpu::BufferUsages::INDEX,
            });

        // Color 2D array texture (Rgba8Unorm: inpainted RGB + crisp alpha)
        let color_tex = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("rvdtm-view-colors"),
            size: wgpu::Extent3d {
                width: asset.tex_width,
                height: asset.tex_height,
                depth_or_array_layers: layers,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        for (layer, rgba) in asset.view_colors_rgba.iter().enumerate() {
            self.queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &color_tex,
                    mip_level: 0,
                    origin: wgpu::Origin3d {
                        x: 0,
                        y: 0,
                        z: u32::try_from(layer).unwrap_or(0),
                    },
                    aspect: wgpu::TextureAspect::All,
                },
                rgba,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(asset.tex_width * 4),
                    rows_per_image: Some(asset.tex_height),
                },
                wgpu::Extent3d {
                    width: asset.tex_width,
                    height: asset.tex_height,
                    depth_or_array_layers: 1,
                },
            );
        }
        let color_view = color_tex.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            ..Default::default()
        });

        // Rest-pose self-occlusion depth 2D array texture (core-WebGPU Rg8Unorm packing 16-bit depth hi/lo)
        let depth_tex = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("rvdtm-view-depths"),
            size: wgpu::Extent3d {
                width: asset.depth_width,
                height: asset.depth_height,
                depth_or_array_layers: layers,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rg8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let mut rg_buf = vec![0u8; (asset.depth_width as usize) * (asset.depth_height as usize) * 2];
        for (layer, d16) in asset.view_depths_u16.iter().enumerate() {
            for (dst, &val) in rg_buf.as_chunks_mut::<2>().0.iter_mut().zip(d16.iter()) {
                dst[0] = (val >> 8) as u8;
                dst[1] = (val & 0xFF) as u8;
            }
            self.queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &depth_tex,
                    mip_level: 0,
                    origin: wgpu::Origin3d {
                        x: 0,
                        y: 0,
                        z: u32::try_from(layer).unwrap_or(0),
                    },
                    aspect: wgpu::TextureAspect::All,
                },
                &rg_buf,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(asset.depth_width * 2),
                    rows_per_image: Some(asset.depth_height),
                },
                wgpu::Extent3d {
                    width: asset.depth_width,
                    height: asset.depth_height,
                    depth_or_array_layers: 1,
                },
            );
        }
        let depth_view = depth_tex.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            ..Default::default()
        });

        let mut views_gpu = [ViewCameraGpu::default(); MAX_VIEWS];
        for (dst, v) in views_gpu.iter_mut().zip(asset.views.iter()) {
            let loc = Vec3::from_array(v.location);
            let tgt = Vec3::from_array(v.target);
            let right = Vec3::from_array(v.right);
            let up = Vec3::from_array(v.up);
            let vdir = Vec3::from_array(v.v_to_cam);
            let u_span = (v.uv_max[0] - v.uv_min[0]).max(1e-5);
            let v_span = (v.uv_max[1] - v.uv_min[1]).max(1e-5);
            *dst = ViewCameraGpu {
                v_to_cam_ortho: [vdir.x, vdir.y, vdir.z, v.ortho_scale],
                right_loc: [right.x, right.y, right.z, loc.dot(right)],
                up_loc: [up.x, up.y, up.z, loc.dot(up)],
                uv_rect: [v.uv_min[0], v.uv_min[1], 1.0 / u_span, 1.0 / v_span],
                depth_params: [tgt.dot(vdir), asset.z_min, asset.z_max, 0.0],
            };
        }
        // Optional straight-on face fusion atlas (1x1 transparent dummy when absent)
        let (face_w, face_h, face_bytes, face_center_ortho, face_grid_split) = match &asset.face {
            Some(f) => (
                f.width.max(1),
                f.height.max(1),
                f.rgba.as_slice(),
                [f.center[0], f.center[1], f.center[2], f.ortho_scale],
                [f.grid[0] as f32, f.grid[1] as f32, f.split_v, 1.0],
            ),
            None => (1u32, 1u32, &[0u8; 4][..], [0.0; 4], [1.0, 1.0, 0.5, 0.0]),
        };
        let face_tex = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("rvdtm-face-atlas"),
            size: wgpu::Extent3d {
                width: face_w,
                height: face_h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        self.queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &face_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            face_bytes,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(face_w * 4),
                rows_per_image: Some(face_h),
            },
            wgpu::Extent3d {
                width: face_w,
                height: face_h,
                depth_or_array_layers: 1,
            },
        );
        let face_view = face_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let asset_ubo = AssetUniformsGpu {
            meta: [layers as f32, asset.z_min, asset.z_max, 0.045],
            face_center_ortho,
            face_grid_split,
            views: views_gpu,
        };
        let asset_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("rvdtm-asset-ubo"),
                contents: bytemuck::bytes_of(&asset_ubo),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("rvdtm-asset-bg"),
            layout: &self.asset_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: asset_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&color_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&depth_view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::Sampler(&self.color_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::Sampler(&self.depth_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::TextureView(&face_view),
                },
            ],
        });

        Ok(RvdtmGpuAsset {
            name: asset.name.clone(),
            vram: asset.vram_breakdown(),
            vertex_buf,
            fallback_buf,
            index_buf,
            index_count: u32::try_from(asset.indices.len())
                .map_err(|_| RenderError::Invalid("index count overflow".to_owned()))?,
            body_only_indices: asset.body_only_indices,
            collar_end_index: asset.collar_end_index,
            bind_group,
        })
    }

    /// Upload an RGBA8 weapon or shield sprite for 3D socket rendering in the shared Z-buffer.
    #[must_use]
    pub fn upload_weapon_rgba(
        &self,
        width: u32,
        height: u32,
        rgba: &[u8],
        grip_uv: [f32; 2],
    ) -> RvdtmWeaponGpu {
        let tex = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("rvdtm-weapon-tex"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        self.queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            rgba,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(width * 4),
                rows_per_image: Some(height),
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );
        let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
        let init = WeaponUniformsGpu {
            view_proj: Mat4::IDENTITY.to_cols_array_2d(),
            corners: [[0.0; 4]; 4],
        };
        let uniform_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("rvdtm-weapon-ubo"),
                contents: bytemuck::bytes_of(&init),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            });
        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("rvdtm-weapon-bg"),
            layout: &self.weapon_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&self.color_sampler),
                },
            ],
        });
        RvdtmWeaponGpu {
            width,
            height,
            grip_uv,
            uniform_buf,
            bind_group,
        }
    }

    /// Update per-frame camera + 14-bone dual-quaternion pose uniform buffer (with default face fusion).
    pub fn write_frame_uniforms(&self, camera: &CameraParams, pose: &RvdtmPose, aspect: f32) {
        self.write_frame_uniforms_with_face(camera, pose, FaceControl::default(), aspect);
    }

    /// Update per-frame camera, 14-bone dual-quaternion pose, and live facial expression/viseme controls.
    pub fn write_frame_uniforms_with_face(
        &self,
        camera: &CameraParams,
        pose: &RvdtmPose,
        face: FaceControl,
        aspect: f32,
    ) {
        let (_, _, v_to_cam, view_proj) = camera.basis_and_proj(aspect);
        let mut bone_qr = [[1.0, 0.0, 0.0, 0.0]; MAX_BONES];
        let mut bone_qd = [[0.0; 4]; MAX_BONES];
        let n_bones = pose.bones.len().min(MAX_BONES);
        for i in 0..n_bones {
            bone_qr[i] = pose.bones[i].qr;
            bone_qd[i] = pose.bones[i].qd;
        }
        let ubo = FrameUniformsGpu {
            view_proj: view_proj.to_cols_array_2d(),
            cam_dir_sharp: [v_to_cam.x, v_to_cam.y, v_to_cam.z, camera.sharpness],
            bone_qr,
            bone_qd,
            face_eye_cells: [
                face.eye_cell_a,
                face.eye_cell_b,
                face.eye_blend_t,
                face.strength,
            ],
            face_mouth_cells: [
                face.mouth_cell_a,
                face.mouth_cell_b,
                face.mouth_blend_t,
                0.0,
            ],
            face_angles: [
                face.view_fade_lo_deg.to_radians().cos(),
                face.view_fade_hi_deg.to_radians().cos(),
                face.norm_fade_lo,
                face.norm_fade_hi,
            ],
            blend: [
                camera.head_sharpness,
                if camera.lock_body { 1.0 } else { 0.0 },
                if camera.trim_overshoot { 1.0 } else { 0.0 },
                0.0,
            ],
        };
        self.queue
            .write_buffer(&self.frame_buf, 0, bytemuck::bytes_of(&ubo));
    }

    /// Update weapon quad world corners for the active camera + socket pose.
    pub fn write_weapon_uniforms(
        &self,
        weapon: &RvdtmWeaponGpu,
        camera: &CameraParams,
        socket: &SocketPose,
        aspect: f32,
    ) {
        let (right, _, v_to_cam, view_proj) = camera.basis_and_proj(aspect);
        let grip = Vec3::from_array(socket.grip) + v_to_cam * 0.035;
        let dir = Vec3::from_array(socket.dir).normalize_or_zero();
        let flat = Vec3::from_array(socket.flat).normalize_or_zero();

        let src_gy = (weapon.grip_uv[1] * (weapon.height as f32)).max(10.0);
        let m_per_px = socket.len / src_gy;
        let top_len = src_gy * m_per_px;
        let bot_len = ((weapon.height as f32) - src_gy) * m_per_px;

        let flat_vis = flat.dot(v_to_cam).abs();
        let width_scale = 0.42 + 0.58 * flat_vis;
        let left_w = weapon.grip_uv[0] * (weapon.width as f32) * m_per_px * width_scale;
        let right_w = (1.0 - weapon.grip_uv[0]) * (weapon.width as f32) * m_per_px * width_scale;

        let mut w_axis = dir.cross(v_to_cam);
        if w_axis.length_squared() < 1e-6 {
            w_axis = right;
        } else {
            w_axis = w_axis.normalize();
        }
        // Keep texture left-to-right consistent with screen right
        if w_axis.dot(right) < 0.0 {
            w_axis = -w_axis;
        }

        let top_center = grip + dir * top_len;
        let bot_center = grip - dir * bot_len;
        let c0 = top_center - w_axis * left_w;
        let c1 = top_center + w_axis * right_w;
        let c2 = bot_center + w_axis * right_w;
        let c3 = bot_center - w_axis * left_w;

        let ubo = WeaponUniformsGpu {
            view_proj: view_proj.to_cols_array_2d(),
            corners: [
                [c0.x, c0.y, c0.z, 1.0],
                [c1.x, c1.y, c1.z, 1.0],
                [c2.x, c2.y, c2.z, 1.0],
                [c3.x, c3.y, c3.z, 1.0],
            ],
        };
        self.queue
            .write_buffer(&weapon.uniform_buf, 0, bytemuck::bytes_of(&ubo));
    }

    /// Record VDTM character (+ optional modular head swap + optional 3D weapon) into an active render pass.
    pub fn draw_into_pass<'a>(
        &'a self,
        pass: &mut wgpu::RenderPass<'a>,
        body: &'a RvdtmGpuAsset,
        head: Option<&'a RvdtmGpuAsset>,
        weapon: Option<&'a RvdtmWeaponGpu>,
    ) {
        pass.set_pipeline(&self.vdtm_pipeline);
        pass.set_bind_group(0, &self.frame_bg, &[]);

        if let Some(head_asset) = head {
            let b_range = body.index_range(RenderRegion::BodyOnly);
            if !b_range.is_empty() {
                pass.set_bind_group(1, &body.bind_group, &[]);
                pass.set_vertex_buffer(0, body.vertex_buf.slice(..));
                pass.set_vertex_buffer(1, body.fallback_buf.slice(..));
                pass.set_index_buffer(body.index_buf.slice(..), wgpu::IndexFormat::Uint16);
                pass.draw_indexed(b_range, 0, 0..1);
            }
            let h_range = head_asset.index_range(RenderRegion::HeadOnly);
            if !h_range.is_empty() {
                pass.set_bind_group(1, &head_asset.bind_group, &[]);
                pass.set_vertex_buffer(0, head_asset.vertex_buf.slice(..));
                pass.set_vertex_buffer(1, head_asset.fallback_buf.slice(..));
                pass.set_index_buffer(head_asset.index_buf.slice(..), wgpu::IndexFormat::Uint16);
                pass.draw_indexed(h_range, 0, 0..1);
            }
        } else {
            let range = body.index_range(RenderRegion::Full);
            if !range.is_empty() {
                pass.set_bind_group(1, &body.bind_group, &[]);
                pass.set_vertex_buffer(0, body.vertex_buf.slice(..));
                pass.set_vertex_buffer(1, body.fallback_buf.slice(..));
                pass.set_index_buffer(body.index_buf.slice(..), wgpu::IndexFormat::Uint16);
                pass.draw_indexed(range, 0, 0..1);
            }
        }

        if let Some(wp) = weapon {
            pass.set_pipeline(&self.weapon_pipeline);
            pass.set_bind_group(0, &wp.bind_group, &[]);
            pass.draw(0..6, 0..1);
        }
    }

    /// Create reusable offscreen color + depth targets for fast batch rendering or benchmarking.
    #[must_use]
    pub fn create_offscreen_target(&self, width: u32, height: u32) -> OffscreenTarget {
        let color_tex = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("rvdtm-offscreen-color"),
            size: wgpu::Extent3d {
                width: width.max(1),
                height: height.max(1),
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: self.color_format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let depth_tex = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("rvdtm-offscreen-depth"),
            size: wgpu::Extent3d {
                width: width.max(1),
                height: height.max(1),
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let color_view = color_tex.create_view(&wgpu::TextureViewDescriptor::default());
        let depth_view = depth_tex.create_view(&wgpu::TextureViewDescriptor::default());
        let bytes_per_row = align_to(width.max(1) * 4, wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
        let readback = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rvdtm-readback"),
            size: u64::from(bytes_per_row) * u64::from(height.max(1)),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        OffscreenTarget {
            width: width.max(1),
            height: height.max(1),
            bytes_per_row,
            color_tex,
            color_view,
            depth_view,
            readback,
        }
    }

    /// Submit one GPU render pass into `target` (without CPU readback, for real-time benchmarking).
    pub fn render_to_target(
        &self,
        target: &OffscreenTarget,
        body: &RvdtmGpuAsset,
        head: Option<&RvdtmGpuAsset>,
        weapon: Option<&RvdtmWeaponGpu>,
        camera: &CameraParams,
        pose: &RvdtmPose,
    ) {
        let aspect = (target.width as f32) / (target.height as f32);
        self.write_frame_uniforms(camera, pose, aspect);
        let active_weapon = match (weapon, pose.weapon) {
            (Some(wp), Some(sock)) if sock.len > 1e-4 => {
                self.write_weapon_uniforms(wp, camera, &sock, aspect);
                Some(wp)
            }
            _ => None,
        };

        let mut enc = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("rvdtm-encoder"),
            });
        {
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("rvdtm-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &target.color_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &target.depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            self.draw_into_pass(&mut pass, body, head, active_weapon);
        }
        self.queue.submit(Some(enc.finish()));
    }

    /// Render one frame into `target` and read back transparent RGBA8 pixels.
    pub fn render_to_rgba(
        &self,
        target: &OffscreenTarget,
        body: &RvdtmGpuAsset,
        head: Option<&RvdtmGpuAsset>,
        weapon: Option<&RvdtmWeaponGpu>,
        camera: &CameraParams,
        pose: &RvdtmPose,
    ) -> Result<Vec<u8>, RenderError> {
        self.render_to_rgba_with_face(
            target,
            body,
            head,
            weapon,
            camera,
            pose,
            FaceControl::default(),
        )
    }

    /// Render one frame with explicit live facial expression/viseme controls and read back RGBA8 pixels.
    #[allow(clippy::too_many_arguments, reason = "Direct GPU render pass inputs")]
    pub fn render_to_rgba_with_face(
        &self,
        target: &OffscreenTarget,
        body: &RvdtmGpuAsset,
        head: Option<&RvdtmGpuAsset>,
        weapon: Option<&RvdtmWeaponGpu>,
        camera: &CameraParams,
        pose: &RvdtmPose,
        face: FaceControl,
    ) -> Result<Vec<u8>, RenderError> {
        let aspect = (target.width as f32) / (target.height as f32);
        self.write_frame_uniforms_with_face(camera, pose, face, aspect);
        let active_weapon = match (weapon, pose.weapon) {
            (Some(wp), Some(sock)) if sock.len > 1e-4 => {
                self.write_weapon_uniforms(wp, camera, &sock, aspect);
                Some(wp)
            }
            _ => None,
        };

        let mut enc = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("rvdtm-readback-encoder"),
            });
        {
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("rvdtm-readback-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &target.color_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &target.depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            self.draw_into_pass(&mut pass, body, head, active_weapon);
        }
        enc.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &target.color_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &target.readback,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(target.bytes_per_row),
                    rows_per_image: Some(target.height),
                },
            },
            wgpu::Extent3d {
                width: target.width,
                height: target.height,
                depth_or_array_layers: 1,
            },
        );
        self.queue.submit(Some(enc.finish()));

        let slice = target.readback.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        let map_res = rx
            .recv()
            .map_err(|_| RenderError::Invalid("GPU readback channel closed".to_owned()))?;
        map_res?;

        let mapped = slice
            .get_mapped_range()
            .map_err(|e| RenderError::Invalid(format!("failed to read mapped GPU buffer: {e}")))?;
        let row_bytes = (target.width as usize) * 4;
        let stride = target.bytes_per_row as usize;
        let mut rgba = Vec::with_capacity(row_bytes * (target.height as usize));
        for y in 0..(target.height as usize) {
            let start = y * stride;
            rgba.extend_from_slice(&mapped[start..start + row_bytes]);
        }
        drop(mapped);
        target.readback.unmap();
        Ok(rgba)
    }

    /// Block until all queued GPU work completes (used for clean benchmark timing).
    pub fn wait_idle(&self) {
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
    }
}

/// Reusable offscreen color + depth + staging buffer bundle.
#[derive(Debug)]
pub struct OffscreenTarget {
    pub width: u32,
    pub height: u32,
    bytes_per_row: u32,
    color_tex: wgpu::Texture,
    color_view: wgpu::TextureView,
    depth_view: wgpu::TextureView,
    readback: wgpu::Buffer,
}

const fn align_to(value: u32, align: u32) -> u32 {
    let rem = value % align;
    if rem == 0 {
        value
    } else {
        value + (align - rem)
    }
}

#[cfg(all(test, feature = "backends"))]
mod tests {
    use std::collections::BTreeMap;

    use super::*;
    use crate::format::{DEFAULT_BONE_NAMES, DualQuat, RvdtmClip, RvdtmView, blend_poses};

    fn make_quad_asset(rgb: [u8; 3]) -> RvdtmAsset {
        // Two CCW triangles facing +Z covering [-0.35..0.35] x [0.1..1.6]
        let vertices = vec![
            RvdtmVertex {
                pos_rest: [-0.35, 0.10, 0.0],
                norm_rest: [0.0, 0.0, 1.0],
                bone_ids: [0, 0, 0, 0],
                bone_weights: [255, 0, 0, 0],
            },
            RvdtmVertex {
                pos_rest: [0.35, 0.10, 0.0],
                norm_rest: [0.0, 0.0, 1.0],
                bone_ids: [0, 0, 0, 0],
                bone_weights: [255, 0, 0, 0],
            },
            RvdtmVertex {
                pos_rest: [0.35, 1.60, 0.0],
                norm_rest: [0.0, 0.0, 1.0],
                bone_ids: [3, 0, 0, 0],
                bone_weights: [255, 0, 0, 0],
            },
            RvdtmVertex {
                pos_rest: [-0.35, 1.60, 0.0],
                norm_rest: [0.0, 0.0, 1.0],
                bone_ids: [3, 0, 0, 0],
                bone_weights: [255, 0, 0, 0],
            },
        ];
        let mut color = vec![0u8; 32 * 32 * 4];
        for px in color.as_chunks_mut::<4>().0 {
            *px = [rgb[0], rgb[1], rgb[2], 255];
        }
        let depth = vec![32768u16; 16 * 16];
        let view = RvdtmView {
            frame: 0,
            yaw_deg: 0.0,
            location: [0.0, 0.86, 3.0],
            target: [0.0, 0.86, 0.0],
            right: [1.0, 0.0, 0.0],
            up: [0.0, 1.0, 0.0],
            v_to_cam: [0.0, 0.0, 1.0],
            ortho_scale: 1.95,
            uv_min: [0.0, 0.0],
            uv_max: [1.0, 1.0],
        };
        let mut pose_b = RvdtmPose::rest();
        pose_b.bones[3] = DualQuat {
            qr: [0.984_807_7, 0.0, 0.173_648_18, 0.0],
            qd: [0.0; 4],
        };
        pose_b.weapon = Some(SocketPose {
            grip: [0.25, 0.85, 0.15],
            dir: [0.0, 1.0, 0.0],
            side: [1.0, 0.0, 0.0],
            flat: [0.0, 0.0, 1.0],
            len: 0.8,
        });
        RvdtmAsset {
            name: "gpu_test".to_owned(),
            target: [0.0, 0.86, 0.0],
            ortho_scale: 1.95,
            pitch_deg: 0.0,
            z_min: -1.5,
            z_max: 1.5,
            bone_names: DEFAULT_BONE_NAMES.iter().map(|s| (*s).to_owned()).collect(),
            bone_parents: crate::format::BONE_PARENTS.to_vec(),
            bone_rest_pivots: Vec::new(),
            rest_joints: BTreeMap::new(),
            vertices,
            indices: vec![0, 1, 2, 0, 2, 3],
            fallback_rgba: vec![[rgb[0], rgb[1], rgb[2], 255]; 4],
            body_only_indices: 3,
            collar_end_index: 3,
            tex_width: 32,
            tex_height: 32,
            depth_width: 16,
            depth_height: 16,
            views: vec![view],
            view_colors_rgba: vec![color],
            view_depths_u16: vec![depth],
            sockets: Vec::new(),
            clips: vec![RvdtmClip {
                name: "wave".to_owned(),
                fps: 12.0,
                looping: true,
                frames: vec![RvdtmPose::rest(), pose_b],
            }],
            face: None,
        }
    }

    #[test]
    fn gpu_renders_vdtm_with_modular_head_weapon_and_blend() -> Result<(), RenderError> {
        let renderer = RvdtmRenderer::new_headless(wgpu::TextureFormat::Rgba8Unorm)?;
        let body_a = make_quad_asset([200, 60, 40]);
        let head_a = make_quad_asset([40, 180, 220]);
        let gpu_body = renderer.upload_asset(&body_a)?;
        let gpu_head = renderer.upload_asset(&head_a)?;

        let mut w_rgba = vec![0u8; 8 * 16 * 4];
        for px in w_rgba.as_chunks_mut::<4>().0 {
            *px = [240, 220, 60, 255];
        }
        let gpu_weapon = renderer.upload_weapon_rgba(8, 16, &w_rgba, [0.5, 0.85]);

        let target = renderer.create_offscreen_target(96, 96);
        let cam = CameraParams::from_asset(&body_a, 0.0, Some(20.0), 1.15);
        let p0 = body_a.sample_clip("wave", 0.0);
        let p1 = body_a.sample_clip("wave", 1.0 / 12.0);
        let pose = blend_poses(&p0, &p1, 0.5);

        let rgba = renderer.render_to_rgba(
            &target,
            &gpu_body,
            Some(&gpu_head),
            Some(&gpu_weapon),
            &cam,
            &pose,
        )?;
        let pixels = rgba.as_chunks::<4>().0;
        let opaque_pixels = pixels.iter().filter(|p| p[3] > 200).count();
        assert!(opaque_pixels > 400, "expected rendered pixels, got {opaque_pixels}");
        // Verify modular head pixels (cyan) and body pixels (crimson) both rendered cleanly
        let has_body = pixels
            .iter()
            .any(|p| p[3] > 200 && p[0] > 170 && p[2] < 80);
        let has_head = pixels
            .iter()
            .any(|p| p[3] > 200 && p[2] > 170 && p[0] < 80);
        assert!(has_body && has_head);
        Ok(())
    }
}
