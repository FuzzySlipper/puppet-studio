// Bone-Local View-Dependent Texture Mapping (VDTM) shader for `.rvdtm` assets.
//
// Vertex stage: 14-bone Dual Quaternion Skinning (DQS) with hemisphere alignment +
// exact bone-local camera view direction `d_local = R_vert^T * v_to_cam`.
// Fragment stage: evaluates all calibrated orbit views in hardware against tight-cropped
// RGBA8 view textures and R16Unorm rest-pose self-occlusion depth maps, blending the top-2
// unoccluded painted views cleanly into the hardware Depth32Float Z-buffer.

struct FrameUniforms {
    view_proj: mat4x4<f32>,
    // xyz = unit vector from target toward camera in character world space; w = sharpness (default 10.0)
    cam_dir_sharp: vec4<f32>,
    // 14 bone dual-quaternions (padded to 16): qr = (w, x, y, z), qd = (dw, dx, dy, dz)
    bone_qr: array<vec4<f32>, 16>,
    bone_qd: array<vec4<f32>, 16>,
}

struct ViewCameraGpu {
    // xyz = v_to_cam, w = ortho_scale
    v_to_cam_ortho: vec4<f32>,
    // xyz = right, w = dot(location, right)
    right_loc: vec4<f32>,
    // xyz = up, w = dot(location, up)
    up_loc: vec4<f32>,
    // xy = (u_min, v_min), zw = (1 / u_span, 1 / v_span) mapping full-frame UV -> tight crop UV
    uv_rect: vec4<f32>,
    // x = dot(target, v_to_cam), y = z_min, z = z_max, w = unused
    depth_params: vec4<f32>,
}

struct AssetUniforms {
    // x = num_views, y = z_min, z = z_max, w = occlusion_bias (0.045 m)
    params: vec4<f32>,
    views: array<ViewCameraGpu, 32>,
}

@group(0) @binding(0) var<uniform> frame: FrameUniforms;

@group(1) @binding(0) var<uniform> asset: AssetUniforms;
@group(1) @binding(1) var view_colors: texture_2d_array<f32>;
@group(1) @binding(2) var view_depths: texture_2d_array<f32>;
@group(1) @binding(3) var color_sampler: sampler;
@group(1) @binding(4) var depth_sampler: sampler;

struct VertexIn {
    @location(0) pos_rest: vec3<f32>,
    @location(1) norm_rest: vec3<f32>,
    @location(2) bone_ids: vec4<u32>,
    @location(3) bone_weights: vec4<f32>,
}

struct VertexOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) pos_rest: vec3<f32>,
    @location(1) norm_rest: vec3<f32>,
    @location(2) d_local: vec3<f32>,
}

fn quat_rot(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    let qv = q.yzw;
    return v + 2.0 * cross(qv, cross(qv, v) + q.x * v);
}

fn quat_rot_inv(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    let qv = -q.yzw;
    return v + 2.0 * cross(qv, cross(qv, v) + q.x * v);
}

@vertex
fn vs_main(v: VertexIn) -> VertexOut {
    let b0 = min(v.bone_ids.x, 15u);
    let b1 = min(v.bone_ids.y, 15u);
    let b2 = min(v.bone_ids.z, 15u);
    let b3 = min(v.bone_ids.w, 15u);

    let dom_qr = frame.bone_qr[b0];
    var qr_sum = dom_qr * v.bone_weights.x;
    var qd_sum = frame.bone_qd[b0] * v.bone_weights.x;

    let qr1 = frame.bone_qr[b1];
    let s1 = select(1.0, -1.0, dot(dom_qr, qr1) < 0.0) * v.bone_weights.y;
    qr_sum += qr1 * s1;
    qd_sum += frame.bone_qd[b1] * s1;

    let qr2 = frame.bone_qr[b2];
    let s2 = select(1.0, -1.0, dot(dom_qr, qr2) < 0.0) * v.bone_weights.z;
    qr_sum += qr2 * s2;
    qd_sum += frame.bone_qd[b2] * s2;

    let qr3 = frame.bone_qr[b3];
    let s3 = select(1.0, -1.0, dot(dom_qr, qr3) < 0.0) * v.bone_weights.w;
    qr_sum += qr3 * s3;
    qd_sum += frame.bone_qd[b3] * s3;

    let inv_len = 1.0 / max(length(qr_sum), 1e-8);
    let qr = qr_sum * inv_len;
    let qd = qd_sum * inv_len;

    // Rigid unit dual quaternion point transform: p' = R(qr) * p + 2 * (w*dv - dw*qv + qv x dv)
    let t_v = 2.0 * (qr.x * qd.yzw - qd.x * qr.yzw + cross(qr.yzw, qd.yzw));
    let pos_live = quat_rot(qr, v.pos_rest) + t_v;
    let d_local = quat_rot_inv(qr, frame.cam_dir_sharp.xyz);

    var out: VertexOut;
    out.clip_pos = frame.view_proj * vec4<f32>(pos_live, 1.0);
    out.pos_rest = v.pos_rest;
    out.norm_rest = v.norm_rest;
    out.d_local = d_local;
    return out;
}

@fragment
fn fs_main(in: VertexOut) -> @location(0) vec4<f32> {
    let n_rest = normalize(in.norm_rest);
    let d_local = normalize(in.d_local);
    let sharpness = frame.cam_dir_sharp.w;
    let num_views = min(u32(asset.params.x + 0.5), 32u);
    let z_min = asset.params.y;
    let z_span = max(asset.params.z - asset.params.y, 1e-4);
    let occ_bias = asset.params.w;

    var sc1 = -1.0;
    var sc2 = -1.0;
    var col1 = vec3<f32>(0.0);
    var col2 = vec3<f32>(0.0);

    for (var c = 0u; c < num_views; c = c + 1u) {
        let vc = asset.views[c];
        let v_dir = vc.v_to_cam_ortho.xyz;
        let ortho = vc.v_to_cam_ortho.w;

        let align = max(0.0, dot(d_local, v_dir));
        let facing = max(0.0, dot(n_rest, v_dir));

        let u_full = (dot(in.pos_rest, vc.right_loc.xyz) - vc.right_loc.w) / ortho + 0.5;
        let v_full = 0.5 - (dot(in.pos_rest, vc.up_loc.xyz) - vc.up_loc.w) / ortho;
        let uv = (vec2<f32>(u_full, v_full) - vc.uv_rect.xy) * vc.uv_rect.zw;
        let in_bounds = uv.x >= 0.0 && uv.x <= 1.0 && uv.y >= 0.0 && uv.y <= 1.0;
        let uv_clamped = clamp(uv, vec2<f32>(0.0), vec2<f32>(1.0));

        let z_proj = dot(in.pos_rest, v_dir) - vc.depth_params.x;
        let d_rg = textureSampleLevel(view_depths, depth_sampler, uv_clamped, i32(c), 0.0).rg;
        let z_norm = (d_rg.r * 65280.0 + d_rg.g * 255.0) / 65535.0;
        let unoccluded = (z_norm <= 0.0) || (z_proj >= (z_min + z_norm * z_span - occ_bias));

        let texel = textureSampleLevel(view_colors, color_sampler, uv_clamped, i32(c), 0.0);
        let in_paint = in_bounds && (texel.a > 0.25);

        let vis_mult = select(select(1e-6, 1e-4, in_paint), 1.0, unoccluded && in_paint);
        let score = pow(align, sharpness) * pow(facing + 0.08, 1.2) * vis_mult;

        if score > sc1 {
            sc2 = sc1;
            col2 = col1;
            sc1 = score;
            col1 = texel.rgb;
        } else if score > sc2 {
            sc2 = score;
            col2 = texel.rgb;
        }
    }

    let w_sum = max(sc1 + max(sc2, 0.0), 1e-12);
    var w1 = max(sc1, 0.0) / w_sum;
    if w1 > 0.80 {
        w1 = 1.0;
    }
    let rgb = col1 * w1 + col2 * (1.0 - w1);
    return vec4<f32>(rgb, 1.0);
}
