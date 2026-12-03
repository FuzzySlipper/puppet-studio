// Bone-Local View-Dependent Texture Mapping (VDTM) shader for `.rvdtm` assets.
//
// Vertex stage: 14-bone Dual Quaternion Skinning (DQS) with hemisphere alignment +
// exact bone-local camera view direction `d_local = R_vert^T * v_to_cam` + rigid head weight.
// Fragment stage: evaluates all calibrated orbit views in hardware against tight-cropped
// RGBA8 view textures and R16Unorm rest-pose self-occlusion depth maps, smoothly blending
// the top-2 unoccluded painted views into the hardware Depth32Float Z-buffer, with optional
// high-resolution straight-on animated face/viseme fusion (`face_atlas`) on the head bone.

struct FrameUniforms {
    view_proj: mat4x4<f32>,
    // xyz = unit vector from target toward camera in character world space; w = sharpness (default 10.0)
    cam_dir_sharp: vec4<f32>,
    // Variable bone dual-quaternions (up to 32: 14 body + cloth/hair chains): qr = (w, x, y, z), qd = (dw, dx, dy, dz)
    bone_qr: array<vec4<f32>, 32>,
    bone_qd: array<vec4<f32>, 32>,
    // x = eye_cell_a, y = eye_cell_b, z = eye_blend_t, w = face_enable [0..1]
    face_eye_cells: vec4<f32>,
    // x = mouth_cell_a, y = mouth_cell_b, z = mouth_blend_t, w = unused
    face_mouth_cells: vec4<f32>,
    // x = cos(view_fade_lo), y = cos(view_fade_hi), z = norm_fade_lo, w = norm_fade_hi
    face_angles: vec4<f32>,
    // x = view sharpness on the head bone (0 = shade the head like the body);
    // y = 1 when the whole figure takes one painting at a time, as the head does;
    // z = 1 to cut the mesh back to a painting's outline when facing that painted view; w unused
    blend: vec4<f32>,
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
    // xyz = calibrated frontal face center in rest space; w = calibrated frontal ortho scale (0 = disabled)
    face_center_ortho: vec4<f32>,
    // x = cols, y = rows, z = nose-bridge split_v, w = has_face (1.0 when embedded)
    face_grid_split: vec4<f32>,
    views: array<ViewCameraGpu, 32>,
}

@group(0) @binding(0) var<uniform> frame: FrameUniforms;

@group(1) @binding(0) var<uniform> asset: AssetUniforms;
@group(1) @binding(1) var view_colors: texture_2d_array<f32>;
@group(1) @binding(2) var view_depths: texture_2d_array<f32>;
@group(1) @binding(3) var color_sampler: sampler;
@group(1) @binding(4) var depth_sampler: sampler;
@group(1) @binding(5) var face_atlas: texture_2d<f32>;

struct VertexIn {
    @location(0) pos_rest: vec3<f32>,
    @location(1) norm_rest: vec3<f32>,
    @location(2) bone_ids: vec4<u32>,
    @location(3) bone_weights: vec4<f32>,
    @location(4) fallback_rgba: vec4<f32>,
}

struct VertexOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) pos_rest: vec3<f32>,
    @location(1) norm_rest: vec3<f32>,
    @location(2) d_local: vec3<f32>,
    @location(3) head_weight: f32,
    @location(4) fallback_rgba: vec4<f32>,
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
    let b0 = min(v.bone_ids.x, 31u);
    let b1 = min(v.bone_ids.y, 31u);
    let b2 = min(v.bone_ids.z, 31u);
    let b3 = min(v.bone_ids.w, 31u);

    // Bones are pre-aligned along the skeleton hierarchy, so direct weighted DLB is C-infinity smooth everywhere.
    let qr_sum = frame.bone_qr[b0] * v.bone_weights.x
        + frame.bone_qr[b1] * v.bone_weights.y
        + frame.bone_qr[b2] * v.bone_weights.z
        + frame.bone_qr[b3] * v.bone_weights.w;
    let qd_sum = frame.bone_qd[b0] * v.bone_weights.x
        + frame.bone_qd[b1] * v.bone_weights.y
        + frame.bone_qd[b2] * v.bone_weights.z
        + frame.bone_qd[b3] * v.bone_weights.w;

    let inv_len = 1.0 / max(length(qr_sum), 1e-8);
    let qr = qr_sum * inv_len;
    let qd = qd_sum * inv_len;

    // Rigid unit dual quaternion point transform: p' = R(qr) * p + 2 * (w*dv - dw*qv + qv x dv)
    let t_v = 2.0 * (qr.x * qd.yzw - qd.x * qr.yzw + cross(qr.yzw, qd.yzw));
    let pos_live = quat_rot(qr, v.pos_rest) + t_v;
    let d_local = quat_rot_inv(qr, frame.cam_dir_sharp.xyz);

    // Bone 3 is the rigid head bone in canonical 14-bone VDTM rigs.
    var hw = 0.0;
    if b0 == 3u { hw += v.bone_weights.x; }
    if b1 == 3u { hw += v.bone_weights.y; }
    if b2 == 3u { hw += v.bone_weights.z; }
    if b3 == 3u { hw += v.bone_weights.w; }

    var out: VertexOut;
    out.clip_pos = frame.view_proj * vec4<f32>(pos_live, 1.0);
    out.pos_rest = v.pos_rest;
    out.norm_rest = v.norm_rest;
    out.d_local = d_local;
    out.head_weight = hw;
    out.fallback_rgba = v.fallback_rgba;
    return out;
}

fn sample_face_cell(local_uv: vec2<f32>, cell_f: f32) -> vec4<f32> {
    let cols = max(asset.face_grid_split.x, 1.0);
    let rows = max(asset.face_grid_split.y, 1.0);
    let dims = vec2<f32>(textureDimensions(face_atlas, 0));
    let cell_px = dims / vec2<f32>(cols, rows);
    let half_px = vec2<f32>(0.5) / max(cell_px, vec2<f32>(1.0));
    let uv_inset = clamp(local_uv, half_px, vec2<f32>(1.0) - half_px);

    let idx = max(0.0, floor(cell_f + 0.5));
    let c = idx % cols;
    let r = floor(idx / cols);
    let atlas_uv = (vec2<f32>(c, r) + uv_inset) / vec2<f32>(cols, rows);
    return textureSampleLevel(face_atlas, color_sampler, atlas_uv, 0.0);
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

    var n_sc1 = -1.0;
    var n_sc2 = -1.0;
    var n_col1 = vec3<f32>(0.0);
    var n_col2 = vec3<f32>(0.0);
    var best_valid = 0.0;
    var best_n_facing = 0.0;

    // Head rule: the two paintings nearest the camera, ranked the same way for every pixel of the
    // head (log scores, so a high sharpness cannot underflow).
    let head_sharpness = frame.blend.x;
    var h_l1 = -1e30;
    var h_l2 = -1e30;
    var h_col1 = vec3<f32>(0.0);
    var h_col2 = vec3<f32>(0.0);

    // The painting the camera is nearest to, and whether this pixel is mesh that overshoots it.
    var top_align = -1.0;
    var top_overshoot = -1.0; // how far out past that painting's outline, 0..1; -1 = not overshoot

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
        let z_ref = z_min + z_norm * z_span - occ_bias;
        let occ_soft = select(smoothstep(z_ref - 0.035, z_ref + 0.015, z_proj), 1.0, z_norm <= 0.0);
        let unoccluded = (z_norm <= 0.0) || (z_proj >= z_ref);

        let texel = textureSampleLevel(view_colors, color_sampler, uv_clamped, i32(c), 0.0);
        let in_paint = in_bounds && (texel.a > 0.25);
        let is_valid = unoccluded && in_paint;

        let vis_mult = select(1e-6, mix(1e-4, 1.0, occ_soft), in_paint);
        let score = pow(align, sharpness) * pow(facing + 0.22, 0.65) * vis_mult;

        if score > sc1 {
            sc2 = sc1;
            col2 = col1;
            sc1 = score;
            col1 = texel.rgb;
        } else if score > sc2 {
            sc2 = score;
            col2 = texel.rgb;
        }

        // A painting that cannot show this pixel (hidden there, or outside its figure) must lose
        // to any that can, however far round: the penalty is larger than the sharpness term can reach.
        // One exception: just past its own outline, on the same part, the pack carries a painting's
        // edge colour outward and marks those texels with a faint alpha (6 of 255; the cut is at 4).
        // Taking that beats handing a sliver of surface to the edge of a neighbouring painting,
        // which is what left stair-steps along the shoulders.
        let in_margin = unoccluded && in_bounds && !in_paint && texel.a > 0.0157;
        let cannot_show = select(select(-2.0e4, -1.0e4, in_paint), -10.0, in_margin);
        let h_l = head_sharpness * log(max(align, 1e-4)) + select(cannot_show, 0.0, is_valid);
        if align > top_align {
            top_align = align;
            // Mesh in front with no paint from this painting is overshoot: marked margin says how
            // far out, and anything beyond the marks is furthest out and is cut first.
            let how_far = select(1.0, clamp((texel.a * 255.0 - 6.0) / 54.0, 0.0, 1.0), in_margin);
            top_overshoot = select(-1.0, how_far, unoccluded && !in_paint);
        }
        if h_l > h_l1 {
            h_l2 = h_l1;
            h_col2 = h_col1;
            h_l1 = h_l;
            h_col1 = texel.rgb;
        } else if h_l > h_l2 {
            h_l2 = h_l;
            h_col2 = texel.rgb;
        }

        if in_paint && occ_soft > 0.01 {
            best_valid = max(best_valid, align * occ_soft * smoothstep(0.0, 0.22, facing));
            best_n_facing = max(best_n_facing, facing * occ_soft);
            let n_score = pow(facing + 0.05, 4.0) * occ_soft;
            if n_score > n_sc1 {
                n_sc2 = n_sc1;
                n_col2 = n_col1;
                n_sc1 = n_score;
                n_col1 = texel.rgb;
            } else if n_score > n_sc2 {
                n_sc2 = n_score;
                n_col2 = texel.rgb;
            }
        }
    }

    // Facing a painted view, the painting's own outline is the truth and the mesh's invented shape
    // beyond it is not: that sliver is cut away, so the figure has the painting's crisp silhouette.
    // The cut works from the outside in. It is complete within 3 degrees of the view and gone by
    // 7.5 (halfway to the next painting), so the outline grows smoothly back to the mesh's as it turns.
    if frame.blend.z > 0.0 && top_overshoot >= 0.0 {
        let trim = frame.blend.z * smoothstep(0.99144, 0.99863, top_align);
        if trim > 0.0 && top_overshoot >= 1.0 - trim {
            discard;
        }
    }

    let w_sum = max(sc1 + max(sc2, 0.0), 1e-12);
    let w1_raw = max(sc1, 0.0) / w_sum;
    let w1 = mix(w1_raw, 1.0, smoothstep(0.72, 0.94, w1_raw));
    var rgb = col1 * w1 + col2 * (1.0 - w1);

    // A face cannot take a mix of paintings: they disagree on its small features, and a mix ghosts
    // them. Ranking by the surface's own facing also lets each cheek choose a different painting.
    // So the head takes the one painting nearest the camera, whole, and fades to the next only
    // within about half a degree of the midpoint between two paintings.
    if head_sharpness > 0.0 {
        let hw1_raw = 1.0 / (1.0 + exp(h_l2 - h_l1));
        let hw1 = mix(hw1_raw, 1.0, smoothstep(0.72, 0.94, hw1_raw));
        let head_rgb = h_col1 * hw1 + h_col2 * (1.0 - hw1);
        rgb = mix(rgb, head_rgb, max(smoothstep(0.25, 0.75, in.head_weight), frame.blend.y));
    }

    // Two-stage soft fallback (#11335): foreshortened limbs glide into top-2 unoccluded normal-aligned
    // views; truly unseen surfaces (armpits/flanks) glide into baked per-vertex fallback RGB.
    let view_trust = smoothstep(0.10, 0.35, best_valid);
    if view_trust < 0.999 {
        let nw_sum = max(max(n_sc1, 0.0) + max(n_sc2, 0.0), 1e-12);
        let nw1 = max(n_sc1, 0.0) / nw_sum;
        let normal_rgb = n_col1 * nw1 + n_col2 * (1.0 - nw1);
        let surf_trust = smoothstep(0.0, 0.34, best_n_facing);
        let has_fb = in.fallback_rgba.a;
        let unseen_rgb = mix(normal_rgb, in.fallback_rgba.rgb, (1.0 - surf_trust) * has_fb);
        let fallback_target = select(unseen_rgb, in.fallback_rgba.rgb, n_sc1 < 0.0 && has_fb > 0.5);
        let use_fallback = select(view_trust, 1.0, n_sc1 < 0.0 && has_fb <= 0.5);
        rgb = mix(fallback_target, rgb, use_fallback);
    }

    // Optional high-resolution straight-on animated face fusion on the head bone.
    let face_strength = asset.face_grid_split.w * frame.face_eye_cells.w;
    if face_strength > 0.001 && asset.face_center_ortho.w > 1e-4 {
        let rel = in.pos_rest - asset.face_center_ortho.xyz;
        let fuv = vec2<f32>(
            rel.x / asset.face_center_ortho.w + 0.5,
            0.5 - rel.y / asset.face_center_ortho.w,
        );
        if fuv.x > 0.002 && fuv.x < 0.998 && fuv.y > 0.002 && fuv.y < 0.998 {
            let yaw_cos = d_local.z / max(length(d_local.xz), 1e-4);
            let pitch_w = smoothstep(-0.46, -0.20, d_local.y) * (1.0 - smoothstep(0.50, 0.72, d_local.y));
            let view_w = smoothstep(frame.face_angles.x, frame.face_angles.y, yaw_cos) * pitch_w;
            let surf_w = smoothstep(frame.face_angles.z, frame.face_angles.w, dot(n_rest, vec3<f32>(0.0, 0.0, 1.0)));
            let head_mask = smoothstep(0.25, 0.75, in.head_weight);

            let eye_col = mix(
                sample_face_cell(fuv, frame.face_eye_cells.x),
                sample_face_cell(fuv, frame.face_eye_cells.y),
                frame.face_eye_cells.z,
            );
            let mouth_col = mix(
                sample_face_cell(fuv, frame.face_mouth_cells.x),
                sample_face_cell(fuv, frame.face_mouth_cells.y),
                frame.face_mouth_cells.z,
            );
            let split_v = asset.face_grid_split.z;
            let lower_t = smoothstep(split_v - 0.012, split_v + 0.012, fuv.y);
            let face_sample = mix(eye_col, mouth_col, lower_t);

            let blend_w = clamp(face_strength * view_w * surf_w * head_mask * face_sample.a, 0.0, 1.0);
            rgb = mix(rgb, face_sample.rgb, blend_w);
        }
    }

    return vec4<f32>(rgb, 1.0);
}
