/* Real-time WebGL2 Bone-Local VDTM (.rvdtm) + Straight-On Animated Face Fusion runtime viewer.
 *
 * Parses compact binary `.rvdtm` v1 assets directly in the browser (zero external dependencies),
 * decodes 24 calibrated RGBA8 orbit views + exact 16-bit rest-depth PNGs into WebGL2 TEXTURE_2D_ARRAYs
 * plus optional embedded 4x2 animated face atlases, and renders 14-bone Dual Quaternion Skinned
 * characters at 60+ FPS with full 360° orbit, zoom, pan, modular head swaps, clip playback,
 * procedural conversational head motion, and live facial expression/viseme mixing.
 */
(function (global) {
  'use strict';

  const DEFAULT_BONE_COUNT = 14;
  const MAX_BONES = 32;
  // View sharpness on the head bone: at 800 the head is one painting except within about half a
  // degree of the midpoint between two paintings, where it cross-fades. At 200 that band was five
  // degrees of every fifteen, and a face inside it is a ghosted mix. 0 turns the rule off.
  const HEAD_SHARPNESS = 800.0;
  const DEFAULT_BONE_PARENTS = [-1, 0, 1, 2, 2, 4, 2, 6, 0, 8, 9, 0, 11, 12];
  const MAX_VIEWS = 32;

  const VS_SRC = `#version 300 es
precision highp float;
precision highp int;

layout(location = 0) in vec3 a_pos_rest;
layout(location = 1) in vec3 a_norm_rest;
layout(location = 2) in uvec4 a_bone_ids;
layout(location = 3) in vec4 a_bone_weights;
layout(location = 4) in vec4 a_fallback_rgba;

uniform mat4 u_view_proj;
uniform vec4 u_cam_dir_sharp;
uniform vec4 u_bone_qr[32];
uniform vec4 u_bone_qd[32];

out vec3 v_pos_rest;
out vec3 v_norm_rest;
out vec3 v_d_local;
out float v_head_weight;
out vec3 v_bone_color;
out vec4 v_fallback_rgba;

vec3 bone_palette(uint bi) {
  int i = int(bi % 16u);
  if (i == 0)  return vec3(0.35, 0.72, 0.96); // pelvis (sky)
  if (i == 1)  return vec3(0.22, 0.82, 0.88); // spine1 (cyan)
  if (i == 2)  return vec3(0.18, 0.62, 0.95); // spine2 (blue)
  if (i == 3)  return vec3(0.98, 0.80, 0.22); // head (gold)
  if (i == 4)  return vec3(0.96, 0.48, 0.20); // upperarm_r (orange)
  if (i == 5)  return vec3(0.96, 0.28, 0.34); // forearm_r (red-orange)
  if (i == 6)  return vec3(0.28, 0.86, 0.44); // upperarm_l (green)
  if (i == 7)  return vec3(0.16, 0.72, 0.56); // forearm_l (teal)
  if (i == 8)  return vec3(0.92, 0.62, 0.28); // thigh_r (amber)
  if (i == 9)  return vec3(0.84, 0.42, 0.58); // shin_r (rose)
  if (i == 10) return vec3(0.70, 0.32, 0.62); // foot_r (plum)
  if (i == 11) return vec3(0.56, 0.88, 0.28); // thigh_l (lime)
  if (i == 12) return vec3(0.32, 0.78, 0.72); // shin_l (aqua)
  if (i == 13) return vec3(0.46, 0.56, 0.96); // foot_l (periwinkle)
  if (i == 14) return vec3(0.76, 0.46, 0.96); // extra/wing/cloth A
  return vec3(0.95, 0.42, 0.78);              // extra/wing/cloth B
}

vec3 quat_rot(vec4 q, vec3 v) {
  vec3 qv = q.yzw;
  return v + 2.0 * cross(qv, cross(qv, v) + q.x * v);
}

vec3 quat_rot_inv(vec4 q, vec3 v) {
  vec3 qv = -q.yzw;
  return v + 2.0 * cross(qv, cross(qv, v) + q.x * v);
}

void main() {
  uint b0 = min(a_bone_ids.x, 31u);
  uint b1 = min(a_bone_ids.y, 31u);
  uint b2 = min(a_bone_ids.z, 31u);
  uint b3 = min(a_bone_ids.w, 31u);

  vec4 qr_sum = u_bone_qr[b0] * a_bone_weights.x
              + u_bone_qr[b1] * a_bone_weights.y
              + u_bone_qr[b2] * a_bone_weights.z
              + u_bone_qr[b3] * a_bone_weights.w;
  vec4 qd_sum = u_bone_qd[b0] * a_bone_weights.x
              + u_bone_qd[b1] * a_bone_weights.y
              + u_bone_qd[b2] * a_bone_weights.z
              + u_bone_qd[b3] * a_bone_weights.w;

  float inv_len = 1.0 / max(length(qr_sum), 1e-8);
  vec4 qr = qr_sum * inv_len;
  vec4 qd = qd_sum * inv_len;

  vec3 t_v = 2.0 * (qr.x * qd.yzw - qd.x * qr.yzw + cross(qr.yzw, qd.yzw));
  vec3 pos_live = quat_rot(qr, a_pos_rest) + t_v;
  vec3 d_local = quat_rot_inv(qr, u_cam_dir_sharp.xyz);

  float hw = 0.0;
  if (b0 == 3u) hw += a_bone_weights.x;
  if (b1 == 3u) hw += a_bone_weights.y;
  if (b2 == 3u) hw += a_bone_weights.z;
  if (b3 == 3u) hw += a_bone_weights.w;

  gl_Position = u_view_proj * vec4(pos_live, 1.0);
  v_pos_rest = a_pos_rest;
  v_norm_rest = a_norm_rest;
  v_d_local = d_local;
  v_head_weight = hw;
  v_bone_color = bone_palette(b0) * a_bone_weights.x
               + bone_palette(b1) * a_bone_weights.y
               + bone_palette(b2) * a_bone_weights.z
               + bone_palette(b3) * a_bone_weights.w;
  v_fallback_rgba = a_fallback_rgba;
}
`;

  const FS_SRC = `#version 300 es
precision highp float;
precision highp sampler2DArray;

in vec3 v_pos_rest;
in vec3 v_norm_rest;
in vec3 v_d_local;
in float v_head_weight;
in vec3 v_bone_color;
in vec4 v_fallback_rgba;

uniform vec4 u_cam_dir_sharp;
uniform float u_head_sharpness;    // view sharpness on the head bone; 0 = shade the head like the body
uniform float u_lock_body;         // 1 = the whole figure takes one painting at a time, as the head does
uniform float u_trim;              // 1 = facing a painted view, cut the mesh back to that painting's outline
uniform vec4 u_asset_params;       // x=num_views, y=z_min, z=z_max, w=occ_bias
uniform vec4 u_view_dir_ortho[32];
uniform vec4 u_view_right_loc[32];
uniform vec4 u_view_up_loc[32];
uniform vec4 u_view_uv_rect[32];
uniform vec4 u_view_depth_params[32];

uniform vec4 u_face_center_ortho;  // xyz=center, w=ortho_scale
uniform vec4 u_face_grid_split;    // x=cols, y=rows, z=split_v, w=has_face
uniform vec4 u_face_eye_cells;     // x=eye_a, y=eye_b, z=eye_t, w=face_strength
uniform vec4 u_face_mouth_cells;   // x=mouth_a, y=mouth_b, z=mouth_t, w=debug_mode
uniform vec4 u_face_angles;        // x=cos(view_lo), y=cos(view_hi), z=norm_lo, w=norm_hi

uniform sampler2DArray u_view_colors;
uniform sampler2DArray u_view_depths;
uniform sampler2D u_face_atlas;

out vec4 frag_color;

vec4 sample_face_cell(vec2 local_uv, float cell_f) {
  float cols = max(u_face_grid_split.x, 1.0);
  float rows = max(u_face_grid_split.y, 1.0);
  vec2 dims = vec2(textureSize(u_face_atlas, 0));
  vec2 cell_px = dims / vec2(cols, rows);
  vec2 half_px = vec2(0.5) / max(cell_px, vec2(1.0));
  vec2 uv_inset = clamp(local_uv, half_px, vec2(1.0) - half_px);

  float idx = max(0.0, floor(cell_f + 0.5));
  float c = mod(idx, cols);
  float r = floor(idx / cols);
  vec2 atlas_uv = (vec2(c, r) + uv_inset) / vec2(cols, rows);
  return textureLod(u_face_atlas, atlas_uv, 0.0);
}

void main() {
  vec3 n_rest = normalize(v_norm_rest);
  vec3 d_local = normalize(v_d_local);
  int debug_mode = int(floor(u_face_mouth_cells.w + 0.5));

  if (debug_mode == 3) {
    frag_color = vec4(n_rest * 0.5 + 0.5, 1.0);
    return;
  }
  if (debug_mode == 4) {
    vec3 col = mix(vec3(0.22, 0.44, 0.72), vec3(0.95, 0.65, 0.20), clamp(v_head_weight, 0.0, 1.0));
    frag_color = vec4(col, 1.0);
    return;
  }
  if (debug_mode == 5) {
    float shade = 0.48 + 0.52 * max(0.0, dot(n_rest, normalize(vec3(0.3, 0.6, 0.75))));
    frag_color = vec4(v_bone_color * shade, 1.0);
    return;
  }

  float sharpness = u_cam_dir_sharp.w;
  int num_views = min(int(floor(u_asset_params.x + 0.5)), 32);
  float z_min = u_asset_params.y;
  float z_span = max(u_asset_params.z - u_asset_params.y, 1e-4);
  float occ_bias = u_asset_params.w;

  float sc1 = -1.0;
  float sc2 = -1.0;
  vec3 col1 = vec3(0.0);
  vec3 col2 = vec3(0.0);

  float n_sc1 = -1.0;
  float n_sc2 = -1.0;
  vec3 n_col1 = vec3(0.0);
  vec3 n_col2 = vec3(0.0);
  float best_valid = 0.0;
  float best_n_facing = 0.0;

  // Head rule: the two paintings nearest the camera, ranked the same way for every pixel of the
  // head (log scores, so a high sharpness cannot underflow).
  float h_l1 = -1e30;
  float h_l2 = -1e30;
  vec3 h_col1 = vec3(0.0);
  vec3 h_col2 = vec3(0.0);

  // The painting the camera is nearest to, and whether this pixel is mesh that overshoots it.
  float top_align = -1.0;
  float top_overshoot = -1.0;        // how far out past that painting's outline, 0..1; -1 = not overshoot

  for (int c = 0; c < 32; c++) {
    if (c >= num_views) break;
    vec3 v_dir = u_view_dir_ortho[c].xyz;
    float ortho = u_view_dir_ortho[c].w;

    float align = max(0.0, dot(d_local, v_dir));
    float facing = max(0.0, dot(n_rest, v_dir));

    float u_full = (dot(v_pos_rest, u_view_right_loc[c].xyz) - u_view_right_loc[c].w) / ortho + 0.5;
    float v_full = 0.5 - (dot(v_pos_rest, u_view_up_loc[c].xyz) - u_view_up_loc[c].w) / ortho;
    vec2 uv = (vec2(u_full, v_full) - u_view_uv_rect[c].xy) * u_view_uv_rect[c].zw;
    bool in_bounds = uv.x >= 0.0 && uv.x <= 1.0 && uv.y >= 0.0 && uv.y <= 1.0;
    vec2 uv_clamped = clamp(uv, vec2(0.0), vec2(1.0));

    float z_proj = dot(v_pos_rest, v_dir) - u_view_depth_params[c].x;
    vec2 d_rg = textureLod(u_view_depths, vec3(uv_clamped, float(c)), 0.0).rg;
    float z_norm = (d_rg.r * 65280.0 + d_rg.g * 255.0) / 65535.0;
    float z_ref = z_min + z_norm * z_span - occ_bias;
    float occ_soft = (z_norm <= 0.0) ? 1.0 : smoothstep(z_ref - 0.035, z_ref + 0.015, z_proj);
    bool unoccluded = (z_norm <= 0.0) || (z_proj >= z_ref);

    vec4 texel = textureLod(u_view_colors, vec3(uv_clamped, float(c)), 0.0);
    bool in_paint = in_bounds && (texel.a > 0.25);
    bool in_margin = unoccluded && in_bounds && !in_paint && texel.a > 0.0157;
    bool is_valid = unoccluded && in_paint;

    float vis_mult = in_paint ? mix(1e-4, 1.0, occ_soft) : (in_margin ? (0.18 * occ_soft) : 1e-6);
    float score = pow(align, sharpness) * pow(facing + 0.22, 0.65) * vis_mult;

    if (score > sc1) {
      sc2 = sc1;
      col2 = col1;
      sc1 = score;
      col1 = texel.rgb;
    } else if (score > sc2) {
      sc2 = score;
      col2 = texel.rgb;
    }

    // A painting that cannot show this pixel (hidden there, or outside its figure) must lose to
    // any that can, however far round: the penalty is larger than the sharpness term can reach.
    // One exception: just past its own outline, on the same part, the pack carries a painting's edge
    // colour outward and marks those texels with a faint alpha (6 of 255; the cut is at 4). Taking
    // that beats handing a sliver of surface to the edge of a neighbouring painting, which is
    // what left stair-steps along the shoulders.
    float h_l = u_head_sharpness * log(max(align, 1e-4))
              + (is_valid ? 0.0 : (in_margin ? -10.0 : (in_paint ? -1.0e4 : -2.0e4)));
    if (align > top_align) {
      top_align = align;
      // Mesh in front with no paint from this painting is overshoot: marked margin says how far out,
      // and anything beyond the marks is furthest out and is cut first.
      top_overshoot = (unoccluded && !in_paint)
        ? (in_margin ? clamp((texel.a * 255.0 - 6.0) / 54.0, 0.0, 1.0) : 1.0) : -1.0;
    }
    if (h_l > h_l1) {
      h_l2 = h_l1;
      h_col2 = h_col1;
      h_l1 = h_l;
      h_col1 = texel.rgb;
    } else if (h_l > h_l2) {
      h_l2 = h_l;
      h_col2 = texel.rgb;
    }

    if (in_paint && occ_soft > 0.01) {
      best_valid = max(best_valid, align * occ_soft * smoothstep(0.0, 0.22, facing));
      best_n_facing = max(best_n_facing, facing * occ_soft);
      float n_score = pow(facing + 0.05, 4.0) * occ_soft;
      if (n_score > n_sc1) {
        n_sc2 = n_sc1;
        n_col2 = n_col1;
        n_sc1 = n_score;
        n_col1 = texel.rgb;
      } else if (n_score > n_sc2) {
        n_sc2 = n_score;
        n_col2 = texel.rgb;
      }
    }
  }

  // Facing a painted view, the painting's own outline is the truth and the mesh's invented shape
  // beyond it is not: that sliver is cut away, so the figure has the painting's crisp silhouette.
  // The cut works from the outside in. It is complete within 3 degrees of the view and gone by 7.5
  // (halfway to the next painting), so the outline grows smoothly back to the mesh's as it turns.
  if (u_trim > 0.0 && top_overshoot >= 0.0) {
    float trim = u_trim * smoothstep(0.99144, 0.99863, top_align);
    if (trim > 0.0 && top_overshoot >= 1.0 - trim) discard;
  }

  float w_sum = max(sc1 + max(sc2, 0.0), 1e-12);
  float w1_raw = max(sc1, 0.0) / w_sum;
  float w1 = mix(w1_raw, 1.0, smoothstep(0.72, 0.94, w1_raw));
  vec3 rgb = col1 * w1 + col2 * (1.0 - w1);

  // A face cannot take a mix of paintings: they disagree on its small features, and a mix ghosts
  // them. Ranking by the surface's own facing also lets each cheek choose a different painting.
  // So the head takes the one painting nearest the camera, whole, and fades to the next only
  // within about half a degree of the midpoint between two paintings.
  if (u_head_sharpness > 0.0) {
    float hw1_raw = 1.0 / (1.0 + exp(h_l2 - h_l1));
    float hw1 = mix(hw1_raw, 1.0, smoothstep(0.72, 0.94, hw1_raw));
    vec3 head_rgb = h_col1 * hw1 + h_col2 * (1.0 - hw1);
    rgb = mix(rgb, head_rgb, max(smoothstep(0.25, 0.75, v_head_weight), u_lock_body));
  }

  float view_trust = smoothstep(0.10, 0.35, best_valid);
  if (view_trust < 0.999) {
    float nw_sum = max(max(n_sc1, 0.0) + max(n_sc2, 0.0), 1e-12);
    float nw1 = max(n_sc1, 0.0) / nw_sum;
    vec3 normal_rgb = n_col1 * nw1 + n_col2 * (1.0 - nw1);
    float surf_trust = smoothstep(0.0, 0.34, best_n_facing);
    float has_fb = v_fallback_rgba.a;
    vec3 unseen_rgb = mix(normal_rgb, v_fallback_rgba.rgb, (1.0 - surf_trust) * has_fb);
    vec3 fallback_target = (n_sc1 < 0.0 && has_fb > 0.5) ? v_fallback_rgba.rgb : unseen_rgb;
    float use_fallback = (n_sc1 < 0.0 && has_fb <= 0.5) ? 1.0 : view_trust;
    rgb = mix(fallback_target, rgb, use_fallback);
  }

  float face_strength = (debug_mode == 1) ? 0.0 : (u_face_grid_split.w * u_face_eye_cells.w);
  float blend_w = 0.0;
  if (face_strength > 0.001 && u_face_center_ortho.w > 1e-4) {
    vec3 rel = v_pos_rest - u_face_center_ortho.xyz;
    vec2 fuv = vec2(
      rel.x / u_face_center_ortho.w + 0.5,
      0.5 - rel.y / u_face_center_ortho.w
    );
    if (fuv.x > 0.002 && fuv.x < 0.998 && fuv.y > 0.002 && fuv.y < 0.998) {
      // Separate horizontal yaw cone from vertical pitch tolerance so frontal face fusion holds
      // cleanly from eye-level/low-angle close-ups up to the 25° orbit elevation while fading out
      // smoothly before 3/4 views (or staying sticky across wider turns in Sticky Face Mode).
      float yaw_cos = d_local.z / max(length(d_local.xz), 1e-4);
      float pitch_w = smoothstep(-0.46, -0.20, d_local.y) * (1.0 - smoothstep(0.50, 0.72, d_local.y));
      float view_w = smoothstep(u_face_angles.x, u_face_angles.y, yaw_cos) * pitch_w;
      float surf_w = smoothstep(u_face_angles.z, u_face_angles.w, dot(n_rest, vec3(0.0, 0.0, 1.0)));
      float head_mask = smoothstep(0.25, 0.75, v_head_weight);

      vec4 eye_col = mix(
        sample_face_cell(fuv, u_face_eye_cells.x),
        sample_face_cell(fuv, u_face_eye_cells.y),
        u_face_eye_cells.z
      );
      vec4 mouth_col = mix(
        sample_face_cell(fuv, u_face_mouth_cells.x),
        sample_face_cell(fuv, u_face_mouth_cells.y),
        u_face_mouth_cells.z
      );
      float split_v = u_face_grid_split.z;
      float lower_t = smoothstep(split_v - 0.012, split_v + 0.012, fuv.y);
      vec4 face_sample = mix(eye_col, mouth_col, lower_t);

      blend_w = clamp(face_strength * view_w * surf_w * head_mask * face_sample.a, 0.0, 1.0);
      rgb = mix(rgb, face_sample.rgb, blend_w);
    }
  }

  if (debug_mode == 2) {
    rgb = mix(rgb * 0.45, vec3(0.18, 0.95, 0.55), blend_w);
  }

  frag_color = vec4(rgb, 1.0);
}
`;

  // Exact 16-bit grayscale PNG decoder using native DecompressionStream('deflate')
  // so 16-bit rest-depth self-occlusion in WebGL2 matches native Rust wgpu bit-for-bit.
  async function decodePng16ToRg8(pngBytes, expectedW, expectedH) {
    const view = new DataView(pngBytes.buffer, pngBytes.byteOffset, pngBytes.byteLength);
    let pos = 8;
    let width = 0, height = 0, bitDepth = 0, colorType = 0;
    const idatParts = [];
    while (pos + 8 <= pngBytes.byteLength) {
      const len = view.getUint32(pos, false);
      const type = String.fromCharCode(
        pngBytes[pos + 4], pngBytes[pos + 5], pngBytes[pos + 6], pngBytes[pos + 7]
      );
      const dataStart = pos + 8;
      if (type === 'IHDR') {
        width = view.getUint32(dataStart, false);
        height = view.getUint32(dataStart + 4, false);
        bitDepth = pngBytes[dataStart + 8];
        colorType = pngBytes[dataStart + 9];
      } else if (type === 'IDAT') {
        idatParts.push(pngBytes.subarray(dataStart, dataStart + len));
      } else if (type === 'IEND') {
        break;
      }
      pos = dataStart + len + 4;
    }
    if (width !== expectedW || height !== expectedH || bitDepth !== 16 || colorType !== 0 || typeof DecompressionStream === 'undefined') {
      // Fallback: decode via ImageBitmap (8-bit precision)
      const bmp = await createImageBitmap(new Blob([pngBytes], { type: 'image/png' }));
      const cv = document.createElement('canvas');
      cv.width = expectedW; cv.height = expectedH;
      const ctx = cv.getContext('2d');
      ctx.drawImage(bmp, 0, 0, expectedW, expectedH);
      bmp.close();
      const px = ctx.getImageData(0, 0, expectedW, expectedH).data;
      const rg = new Uint8Array(expectedW * expectedH * 2);
      for (let i = 0; i < expectedW * expectedH; i++) {
        rg[i * 2] = px[i * 4];
        rg[i * 2 + 1] = 0;
      }
      return rg;
    }

    let totalIdat = 0;
    for (const p of idatParts) totalIdat += p.byteLength;
    const zbuf = new Uint8Array(totalIdat);
    let off = 0;
    for (const p of idatParts) { zbuf.set(p, off); off += p.byteLength; }

    const ds = new DecompressionStream('deflate');
    const writer = ds.writable.getWriter();
    writer.write(zbuf);
    writer.close();
    const raw = new Uint8Array(await new Response(ds.readable).arrayBuffer());

    const bpp = 2; // 16-bit grayscale = 2 bytes per pixel (big-endian hi, lo -> exact RG8!)
    const stride = width * bpp;
    const out = new Uint8Array(height * stride);
    for (let y = 0; y < height; y++) {
      const ftype = raw[y * (stride + 1)];
      const srcRow = y * (stride + 1) + 1;
      const dstRow = y * stride;
      const prevRow = (y - 1) * stride;
      for (let x = 0; x < stride; x++) {
        const cur = raw[srcRow + x];
        const a = x >= bpp ? out[dstRow + x - bpp] : 0;
        const b = y > 0 ? out[prevRow + x] : 0;
        const c = (x >= bpp && y > 0) ? out[prevRow + x - bpp] : 0;
        let val = cur;
        if (ftype === 1) val = (cur + a) & 0xff;
        else if (ftype === 2) val = (cur + b) & 0xff;
        else if (ftype === 3) val = (cur + ((a + b) >> 1)) & 0xff;
        else if (ftype === 4) {
          const p = a + b - c;
          const pa = Math.abs(p - a), pb = Math.abs(p - b), pc = Math.abs(p - c);
          const pr = (pa <= pb && pa <= pc) ? a : (pb <= pc ? b : c);
          val = (cur + pr) & 0xff;
        }
        out[dstRow + x] = val;
      }
    }
    return out;
  }

  // A scratch WebGL2 context used only to read PNGs back as straight (un-premultiplied) RGBA.
  let decodeGl = null;
  function straightRgbaReader() {
    if (decodeGl === null) {
      const cv = typeof OffscreenCanvas !== 'undefined' ? new OffscreenCanvas(1, 1) : document.createElement('canvas');
      decodeGl = cv.getContext('webgl2', { premultipliedAlpha: false, antialias: false }) || false;
    }
    return decodeGl;
  }

  /**
   * Decode a PNG to straight RGBA8 bytes, top row first.
   *
   * A 2D canvas stores premultiplied colour, so reading a PNG back through one loses the colour of
   * every transparent texel (it comes back black) and coarsens it in faint ones. The pack keeps
   * real colour there on purpose: each painting's edge colour is carried outward past its
   * outline for filtering and for covering proxy overshoot. So the bitmap goes to a texture and
   * is read back with WebGL, which keeps the bytes as stored; the canvas is the fallback.
   */
  async function decodePngRgba(pngBytes, w, h) {
    const bmp = await createImageBitmap(new Blob([pngBytes], { type: 'image/png' }), {
      premultiplyAlpha: 'none',
      colorSpaceConversion: 'none',
    });
    const gl = straightRgbaReader();
    if (gl && (!w || w === bmp.width) && (!h || h === bmp.height)) {
      const tex = gl.createTexture();
      const fb = gl.createFramebuffer();
      gl.bindTexture(gl.TEXTURE_2D, tex);
      gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, false);
      gl.pixelStorei(gl.UNPACK_COLORSPACE_CONVERSION_WEBGL, gl.NONE);
      gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE, bmp);
      gl.bindFramebuffer(gl.FRAMEBUFFER, fb);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
      const ok = gl.checkFramebufferStatus(gl.FRAMEBUFFER) === gl.FRAMEBUFFER_COMPLETE;
      const out = new Uint8Array(bmp.width * bmp.height * 4);
      if (ok) gl.readPixels(0, 0, bmp.width, bmp.height, gl.RGBA, gl.UNSIGNED_BYTE, out);
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      gl.deleteFramebuffer(fb);
      gl.deleteTexture(tex);
      if (ok) {
        bmp.close();
        return out;
      }
    }
    const cv = document.createElement('canvas');
    cv.width = w || bmp.width;
    cv.height = h || bmp.height;
    const ctx = cv.getContext('2d', { willReadFrequently: true });
    ctx.clearRect(0, 0, cv.width, cv.height);
    ctx.drawImage(bmp, 0, 0, cv.width, cv.height);
    bmp.close();
    return new Uint8Array(ctx.getImageData(0, 0, cv.width, cv.height).data.buffer);
  }

  async function parseRvdtm(arrayBuffer) {
    const bytes = new Uint8Array(arrayBuffer);
    if (bytes.byteLength < 16) throw new Error('File too short for .rvdtm');
    const magic = String.fromCharCode(...bytes.subarray(0, 5));
    if (magic !== 'RVDTM' || bytes[5] !== 0 || bytes[6] !== 1 || bytes[7] !== 0) {
      throw new Error('Invalid .rvdtm v1 magic header');
    }
    const dv = new DataView(arrayBuffer);
    const headerLen = dv.getUint32(8, true);
    const blobLen = dv.getUint32(12, true);
    const header = JSON.parse(new TextDecoder().decode(bytes.subarray(16, 16 + headerLen)));
    const blobOffset = 16 + headerLen;
    const blob = bytes.subarray(blobOffset, blobOffset + blobLen);
    const slice = (ref) => blob.subarray(ref.offset, ref.offset + ref.length);

    const vertexBytes = slice(header.vertices_chunk);
    const indexBytes = slice(header.indices_chunk);
    const indices = new Uint16Array(indexBytes.buffer.slice(indexBytes.byteOffset, indexBytes.byteOffset + indexBytes.byteLength));
    const fallbackBytes = (header.fallback_rgb_chunk && header.fallback_rgb_chunk.length === header.vertex_count * 4)
      ? new Uint8Array(slice(header.fallback_rgb_chunk))
      : new Uint8Array(header.vertex_count * 4);

    const colorRgbas = await Promise.all(
      header.view_color_chunks.map((c) => decodePngRgba(slice(c), header.tex_width, header.tex_height))
    );
    const depthRg8s = await Promise.all(
      header.view_depth_chunks.map((c) => decodePng16ToRg8(slice(c), header.depth_width, header.depth_height))
    );

    let face = null;
    if (header.face && header.face.chunk) {
      const f = header.face;
      const rgba = await decodePngRgba(slice(f.chunk), f.width, f.height);
      face = {
        center: f.center,
        ortho_scale: f.ortho_scale,
        split_v: f.split_v ?? 0.47,
        grid: f.grid || [4, 2],
        cell_names: f.cell_names || ['neutral', 'blink', 'talk_ah', 'talk_oh', 'talk_ee', 'smile', 'angry', 'surprised'],
        width: f.width,
        height: f.height,
        rgba,
      };
    }

    const boneCount = Math.min(
      MAX_BONES,
      (header.bone_names && header.bone_names.length > 0) ? header.bone_names.length : DEFAULT_BONE_COUNT
    );
    const boneParents = (header.bone_parents && header.bone_parents.length === boneCount)
      ? header.bone_parents
      : Array.from({ length: boneCount }, (_, i) => (i < DEFAULT_BONE_PARENTS.length ? DEFAULT_BONE_PARENTS[i] : -1));

    const clips = {};
    for (const cm of (header.clips || [])) {
      const cb = slice(cm.chunk);
      const f32 = new Float32Array(cb.buffer.slice(cb.byteOffset, cb.byteOffset + cb.byteLength));
      const stride = boneCount * 8 + (cm.has_weapon ? 13 : 0);
      clips[cm.name] = {
        name: cm.name,
        fps: cm.fps || 12,
        looping: cm.looping !== false,
        frameCount: cm.frame_count,
        boneCount,
        boneParents,
        stride,
        data: f32,
      };
    }

    let handParts = null;
    if (header.hand_slots && header.hand_slots.parts_chunk) {
      const rawParts = slice(header.hand_slots.parts_chunk);
      if (header.hand_slots.parts_format === 'bin28-v1' && header.hand_slots.parts_meta) {
        const pm = header.hand_slots.parts_meta;
        handParts = { format: 'bin28-v1', rgbScale: pm.rgb_scale || 1.5, parts: {} };
        for (const [k, info] of Object.entries(pm.parts || {})) {
          const vSlice = rawParts.subarray(info.vtx.offset, info.vtx.offset + info.vtx.length);
          const iSlice = rawParts.subarray(info.idx.offset, info.idx.offset + info.idx.length);
          handParts.parts[k] = {
            bone: info.bone,
            vtxBytes: new Uint8Array(vSlice),
            indices: new Uint16Array(iSlice.buffer.slice(iSlice.byteOffset, iSlice.byteOffset + iSlice.byteLength)),
          };
        }
      } else {
        handParts = { format: 'json', parts: JSON.parse(new TextDecoder().decode(rawParts)) };
      }
    }

    const vramBytes =
      vertexBytes.byteLength +
      fallbackBytes.byteLength +
      indexBytes.byteLength +
      header.views.length * header.tex_width * header.tex_height * 4 +
      header.views.length * header.depth_width * header.depth_height * 2 +
      (face ? face.width * face.height * 4 : 0) +
      2608;

    return {
      header,
      diskBytes: arrayBuffer.byteLength,
      vramBytes,
      vertexBytes: new Uint8Array(vertexBytes),
      fallbackBytes,
      indices,
      colorRgbas,
      depthRg8s,
      face,
      handParts,
      clips,
    };
  }

  // Dual quaternion helpers for clip playback & procedural conversational head motion
  function makeRestBones() {
    const qr = new Float32Array(MAX_BONES * 4);
    const qd = new Float32Array(MAX_BONES * 4);
    for (let i = 0; i < MAX_BONES; i++) qr[i * 4] = 1.0;
    return { qr, qd };
  }

  function sampleClip(clip, timeSec) {
    const out = makeRestBones();
    if (!clip || clip.frameCount <= 0) return out;
    const boneCount = clip.boneCount || DEFAULT_BONE_COUNT;
    const boneParents = clip.boneParents || DEFAULT_BONE_PARENTS;
    const n = clip.frameCount;
    const rawF = timeSec * Math.max(clip.fps, 1e-3);
    let i0, i1, frac;
    if (n === 1) {
      i0 = i1 = 0; frac = 0;
    } else if (clip.looping) {
      const w = ((rawF % n) + n) % n;
      i0 = Math.floor(w) % n;
      i1 = (i0 + 1) % n;
      frac = w - Math.floor(w);
    } else {
      const c = Math.max(0, Math.min(n - 1, rawF));
      i0 = Math.min(Math.floor(c), n - 1);
      i1 = Math.min(i0 + 1, n - 1);
      frac = c - Math.floor(c);
    }
    const d = clip.data;
    const o0 = i0 * clip.stride;
    const o1 = i1 * clip.stride;
    for (let b = 0; b < boneCount; b++) {
      const a = o0 + b * 8;
      const k = o1 + b * 8;
      const dot = d[a] * d[k] + d[a + 1] * d[k + 1] + d[a + 2] * d[k + 2] + d[a + 3] * d[k + 3];
      const sgn = dot < 0 ? -1 : 1;
      let r0 = d[a] * (1 - frac) + d[k] * sgn * frac;
      let r1 = d[a + 1] * (1 - frac) + d[k + 1] * sgn * frac;
      let r2 = d[a + 2] * (1 - frac) + d[k + 2] * sgn * frac;
      let r3 = d[a + 3] * (1 - frac) + d[k + 3] * sgn * frac;
      let d0 = d[a + 4] * (1 - frac) + d[k + 4] * sgn * frac;
      let d1 = d[a + 5] * (1 - frac) + d[k + 5] * sgn * frac;
      let d2 = d[a + 6] * (1 - frac) + d[k + 6] * sgn * frac;
      let d3 = d[a + 7] * (1 - frac) + d[k + 7] * sgn * frac;
      const inv = 1.0 / Math.max(Math.hypot(r0, r1, r2, r3), 1e-8);
      const bi = b * 4;
      out.qr[bi] = r0 * inv; out.qr[bi + 1] = r1 * inv; out.qr[bi + 2] = r2 * inv; out.qr[bi + 3] = r3 * inv;
      out.qd[bi] = d0 * inv; out.qd[bi + 1] = d1 * inv; out.qd[bi + 2] = d2 * inv; out.qd[bi + 3] = d3 * inv;
    }
    for (let b = 0; b < boneCount; b++) {
      const par = boneParents[b];
      if (par >= 0 && par < boneCount) {
        const po = par * 4, bo = b * 4;
        const dp = out.qr[po] * out.qr[bo] + out.qr[po + 1] * out.qr[bo + 1]
                 + out.qr[po + 2] * out.qr[bo + 2] + out.qr[po + 3] * out.qr[bo + 3];
        if (dp < 0) {
          for (let k = 0; k < 4; k++) {
            out.qr[bo + k] = -out.qr[bo + k];
            out.qd[bo + k] = -out.qd[bo + k];
          }
        }
      }
    }
    return out;
  }

  function quatMul(a, b) {
    return [
      a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
      a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
      a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
      a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0],
    ];
  }

  function quatRotateVec(q, v) {
    const qv = [q[1], q[2], q[3]];
    const cx1 = qv[1] * v[2] - qv[2] * v[1] + q[0] * v[0];
    const cy1 = qv[2] * v[0] - qv[0] * v[2] + q[0] * v[1];
    const cz1 = qv[0] * v[1] - qv[1] * v[0] + q[0] * v[2];
    return [
      v[0] + 2 * (qv[1] * cz1 - qv[2] * cy1),
      v[1] + 2 * (qv[2] * cx1 - qv[0] * cz1),
      v[2] + 2 * (qv[0] * cy1 - qv[1] * cx1),
    ];
  }

  function quatFromEulerYXZ(yawDeg, pitchDeg, rollDeg) {
    const hy = yawDeg * Math.PI / 360;
    const hp = pitchDeg * Math.PI / 360;
    const hr = rollDeg * Math.PI / 360;
    const qy = [Math.cos(hy), 0, Math.sin(hy), 0];
    const qp = [Math.cos(hp), Math.sin(hp), 0, 0];
    const qr = [Math.cos(hr), 0, 0, Math.sin(hr)];
    return quatMul(quatMul(qy, qp), qr);
  }

  function composeBonePivot(bones, bi, pivot, addQ, addT) {
    const o = bi * 4;
    const q0 = [bones.qr[o], bones.qr[o + 1], bones.qr[o + 2], bones.qr[o + 3]];
    const d0 = [bones.qd[o], bones.qd[o + 1], bones.qd[o + 2], bones.qd[o + 3]];
    const qv = [q0[1], q0[2], q0[3]];
    const dv = [d0[1], d0[2], d0[3]];
    const t0 = [
      2 * (q0[0] * dv[0] - d0[0] * qv[0] + (qv[1] * dv[2] - qv[2] * dv[1])),
      2 * (q0[0] * dv[1] - d0[0] * qv[1] + (qv[2] * dv[0] - qv[0] * dv[2])),
      2 * (q0[0] * dv[2] - d0[0] * qv[2] + (qv[0] * dv[1] - qv[1] * dv[0])),
    ];
    let q1 = quatMul(addQ, q0);
    const inv = 1 / Math.max(Math.hypot(...q1), 1e-8);
    q1 = q1.map((x) => x * inv);
    const rel = [t0[0] - pivot[0], t0[1] - pivot[1], t0[2] - pivot[2]];
    const rotRel = quatRotateVec(addQ, rel);
    const t1 = [rotRel[0] + pivot[0] + addT[0], rotRel[1] + pivot[1] + addT[1], rotRel[2] + pivot[2] + addT[2]];
    const dw = -0.5 * (t1[0] * q1[1] + t1[1] * q1[2] + t1[2] * q1[3]);
    const dv1 = [
      0.5 * (t1[0] * q1[0] + (t1[1] * q1[3] - t1[2] * q1[2])),
      0.5 * (t1[1] * q1[0] + (t1[2] * q1[1] - t1[0] * q1[3])),
      0.5 * (t1[2] * q1[0] + (t1[0] * q1[2] - t1[1] * q1[1])),
    ];
    bones.qr[o] = q1[0]; bones.qr[o + 1] = q1[1]; bones.qr[o + 2] = q1[2]; bones.qr[o + 3] = q1[3];
    bones.qd[o] = dw; bones.qd[o + 1] = dv1[0]; bones.qd[o + 2] = dv1[1]; bones.qd[o + 3] = dv1[2];
  }

  function applyDialogueMotion(bones, restJoints, t) {
    const neck = (restJoints && restJoints.neck) ? restJoints.neck : [0, 1.42, 0];
    const chest = [0, neck[1] - 0.27, 0];
    const breathe = Math.sin(t * 2.05);
    const hy = Math.sin(t * 0.95) * 11.0 + Math.sin(t * 2.1) * 3.0;
    const hp = Math.sin(t * 1.45) * 4.5 - 1.5;
    const hr = Math.sin(t * 0.72) * 5.0;
    const chestQ = quatFromEulerYXZ(hy * 0.20, hp * 0.16 + breathe * 0.8, hr * 0.16);
    const chestLift = [0, 0.004 * breathe, 0];
    for (const bi of [2, 4, 5, 6, 7]) {
      composeBonePivot(bones, bi, chest, chestQ, chestLift);
    }
    const headQ = quatFromEulerYXZ(hy, hp, hr);
    const relNeck = [neck[0] - chest[0], neck[1] - chest[1], neck[2] - chest[2]];
    const movedNeck = quatRotateVec(chestQ, relNeck);
    const headDt = [
      movedNeck[0] + chest[0] + chestLift[0] - neck[0],
      movedNeck[1] + chest[1] + chestLift[1] - neck[1],
      movedNeck[2] + chest[2] + chestLift[2] - neck[2],
    ];
    composeBonePivot(bones, 3, neck, headQ, headDt);
  }

  function compileShader(gl, type, src) {
    const sh = gl.createShader(type);
    gl.shaderSource(sh, src);
    gl.compileShader(sh);
    if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
      const log = gl.getShaderInfoLog(sh);
      gl.deleteShader(sh);
      throw new Error('WGSL/GLSL compile error: ' + log);
    }
    return sh;
  }

  function buildOrthoCamera(azDeg, pitchDeg, target, orthoScale, aspect) {
    const az = azDeg * Math.PI / 180;
    const el = pitchDeg * Math.PI / 180;
    let vx = Math.sin(az) * Math.cos(el);
    let vy = Math.sin(el);
    let vz = Math.cos(az) * Math.cos(el);
    const vl = Math.max(Math.hypot(vx, vy, vz), 1e-8);
    vx /= vl; vy /= vl; vz /= vl;

    // right = normalize(cross((0,1,0), v_to_cam)) = normalize((vz, 0, -vx))
    let rx = vz, ry = 0, rz = -vx;
    const rl = Math.max(Math.hypot(rx, rz), 1e-8);
    rx /= rl; rz /= rl;
    // up = cross(v_to_cam, right)
    const ux = vy * rz - vz * ry;
    const uy = vz * rx - vx * rz;
    const uz = vx * ry - vy * rx;

    const sx = 2.0 / (orthoScale * Math.max(aspect, 1e-4));
    const sy = 2.0 / Math.max(orthoScale, 1e-4);
    // OpenGL NDC Z in [-1, 1] over [-3m, +3m]
    const sz = -2.0 / 6.0;

    const rxs = rx * sx, rys = ry * sx, rzs = rz * sx;
    const uxs = ux * sy, uys = uy * sy, uzs = uz * sy;
    const vxs = vx * sz, vys = vy * sz, vzs = vz * sz;

    const tx = -(target[0] * rxs + target[1] * rys + target[2] * rzs);
    const ty = -(target[0] * uxs + target[1] * uys + target[2] * uzs);
    const tz = -(target[0] * vxs + target[1] * vys + target[2] * vzs);

    // Column-major 4x4 matrix
    const mat = new Float32Array([
      rxs, uxs, vxs, 0,
      rys, uys, vys, 0,
      rzs, uzs, vzs, 0,
      tx,  ty,  tz,  1,
    ]);
    return { vToCam: [vx, vy, vz], mat };
  }

  const PROP_VS_SRC = `#version 300 es
  precision highp float;
  layout(location = 0) in vec3 a_pos;
  layout(location = 1) in vec3 a_norm;
  layout(location = 2) in vec2 a_uv;

  uniform mat4 u_view_proj;
  uniform vec4 u_qr;
  uniform vec4 u_qd;
  uniform vec4 u_local_rot;
  uniform vec4 u_socket_scale; // xyz = rest_pos + offset, w = uniform scale

  out vec3 v_norm;
  out vec2 v_uv;

  vec3 qrot(vec4 q, vec3 v) {
    vec3 t = 2.0 * cross(q.yzw, v);
    return v + q.x * t + cross(q.yzw, t);
  }
  vec3 dq_trans(vec4 qr, vec4 qd) {
    return 2.0 * (qr.x * qd.yzw - qd.x * qr.yzw + cross(qr.yzw, qd.yzw));
  }

  void main() {
    vec3 lp = qrot(u_local_rot, a_pos * u_socket_scale.w) + u_socket_scale.xyz;
    vec3 ln = normalize(qrot(u_local_rot, a_norm));
    vec3 wp = qrot(u_qr, lp) + dq_trans(u_qr, u_qd);
    vec3 wn = normalize(qrot(u_qr, ln));
    v_norm = wn;
    v_uv = a_uv;
    gl_Position = u_view_proj * vec4(wp, 1.0);
  }`;

  const PROP_FS_SRC = `#version 300 es
  precision highp float;
  in vec3 v_norm;
  in vec2 v_uv;

  uniform sampler2D u_base_tex;
  uniform vec4 u_base_color;
  uniform vec3 u_cam_dir;
  uniform float u_has_tex;

  out vec4 out_color;

  void main() {
    vec4 tex = u_has_tex > 0.5 ? texture(u_base_tex, v_uv) : vec4(1.0);
    if (tex.a * u_base_color.a < 0.25) discard;
    vec3 albedo = tex.rgb * u_base_color.rgb;
    vec3 n = normalize(v_norm);
    vec3 v = normalize(u_cam_dir);
    if (dot(n, v) < 0.0) n = -n;
    vec3 l_top = normalize(vec3(0.22, 0.88, 0.42));
    vec3 l_fill = normalize(vec3(-0.45, 0.20, 0.85));
    float ndl = max(dot(n, l_top), 0.0);
    float fill = max(dot(n, l_fill), 0.0);
    float shade = 0.66 + 0.30 * ndl + 0.10 * fill;
    float spec = pow(max(dot(reflect(-l_top, n), v), 0.0), 18.0) * 0.14;
    vec3 col = clamp(albedo * shade + vec3(spec), 0.0, 1.0);
    out_color = vec4(col, 1.0);
  }`;

  async function parseGlbProp(buf) {
    const dv = new DataView(buf);
    if (dv.getUint32(0, true) !== 0x46546C67) throw new Error('Invalid GLB magic');
    let off = 12;
    let jsonObj = null;
    let binSlice = null;
    while (off + 8 <= buf.byteLength) {
      const len = dv.getUint32(off, true);
      const typ = dv.getUint32(off + 4, true);
      off += 8;
      if (typ === 0x4E4F534A) {
        jsonObj = JSON.parse(new TextDecoder('utf-8').decode(new Uint8Array(buf, off, len)));
      } else if (typ === 0x004E4942) {
        binSlice = new Uint8Array(buf, off, len);
      }
      off += (len + 3) & ~3;
    }
    if (!jsonObj || !binSlice) throw new Error('GLB missing JSON or BIN chunk');
    const bvs = jsonObj.bufferViews || [];
    const accs = jsonObj.accessors || [];

    function readAccessor(idx) {
      const a = accs[idx];
      const bv = bvs[a.bufferView];
      const start = (bv.byteOffset || 0) + (a.byteOffset || 0);
      const comps = { SCALAR: 1, VEC2: 2, VEC3: 3, VEC4: 4 }[a.type] || 1;
      const count = a.count * comps;
      const stride = bv.byteStride || 0;
      const Ctor = { 5121: Uint8Array, 5123: Uint16Array, 5125: Uint32Array, 5126: Float32Array }[a.componentType];
      if (!Ctor) throw new Error('Unsupported GLB componentType ' + a.componentType);
      const bpe = Ctor.BYTES_PER_ELEMENT;
      if (!stride || stride === comps * bpe) {
        return new Ctor(binSlice.buffer.slice(binSlice.byteOffset + start, binSlice.byteOffset + start + count * bpe));
      }
      const out = new Ctor(count);
      const srcDv = new DataView(binSlice.buffer, binSlice.byteOffset);
      for (let i = 0; i < a.count; i++) {
        const base = start + i * stride;
        for (let c = 0; c < comps; c++) {
          const p = base + c * bpe;
          out[i * comps + c] = a.componentType === 5126 ? srcDv.getFloat32(p, true)
            : a.componentType === 5125 ? srcDv.getUint32(p, true)
            : a.componentType === 5123 ? srcDv.getUint16(p, true)
            : srcDv.getUint8(p);
        }
      }
      return out;
    }

    const decodedImages = [];
    for (const img of (jsonObj.images || [])) {
      if (img.bufferView != null) {
        const bv = bvs[img.bufferView];
        const bytes = binSlice.slice(bv.byteOffset || 0, (bv.byteOffset || 0) + bv.byteLength);
        const blob = new Blob([bytes], { type: img.mimeType || 'image/png' });
        const bmp = await createImageBitmap(blob);
        decodedImages.push(bmp);
      } else {
        decodedImages.push(null);
      }
    }

    const prims = [];
    for (const mesh of (jsonObj.meshes || [])) {
      for (const prim of (mesh.primitives || [])) {
        if (prim.attributes.POSITION == null) continue;
        const pos = readAccessor(prim.attributes.POSITION);
        const nVerts = pos.length / 3;
        const norm = prim.attributes.NORMAL != null ? readAccessor(prim.attributes.NORMAL) : new Float32Array(nVerts * 3);
        const uv = prim.attributes.TEXCOORD_0 != null ? readAccessor(prim.attributes.TEXCOORD_0) : new Float32Array(nVerts * 2);
        let indices = prim.indices != null ? readAccessor(prim.indices) : null;
        if (!indices) {
          indices = new Uint32Array(nVerts);
          for (let i = 0; i < nVerts; i++) indices[i] = i;
        }
        // Compute flat/smooth normals if missing
        if (prim.attributes.NORMAL == null) {
          for (let i = 0; i + 2 < indices.length; i += 3) {
            const a = indices[i] * 3, b = indices[i + 1] * 3, c = indices[i + 2] * 3;
            const e1x = pos[b] - pos[a], e1y = pos[b + 1] - pos[a + 1], e1z = pos[b + 2] - pos[a + 2];
            const e2x = pos[c] - pos[a], e2y = pos[c + 1] - pos[a + 1], e2z = pos[c + 2] - pos[a + 2];
            const nx = e1y * e2z - e1z * e2y, ny = e1z * e2x - e1x * e2z, nz = e1x * e2y - e1y * e2x;
            for (const vi of [a, b, c]) { norm[vi] += nx; norm[vi + 1] += ny; norm[vi + 2] += nz; }
          }
          for (let i = 0; i < nVerts; i++) {
            const l = Math.hypot(norm[i * 3], norm[i * 3 + 1], norm[i * 3 + 2]) || 1;
            norm[i * 3] /= l; norm[i * 3 + 1] /= l; norm[i * 3 + 2] /= l;
          }
        }
        let baseColor = [1, 1, 1, 1];
        let image = null;
        if (prim.material != null && jsonObj.materials && jsonObj.materials[prim.material]) {
          const pbr = jsonObj.materials[prim.material].pbrMetallicRoughness || {};
          if (Array.isArray(pbr.baseColorFactor) && pbr.baseColorFactor.length === 4) {
            baseColor = pbr.baseColorFactor;
          }
          if (pbr.baseColorTexture != null && jsonObj.textures) {
            const texDef = jsonObj.textures[pbr.baseColorTexture.index];
            if (texDef && texDef.source != null) image = decodedImages[texDef.source] || null;
          }
        }
        prims.push({ pos, norm, uv, indices, baseColor, image });
      }
    }
    return { prims };
  }

  const HAND_PART_VS_SRC = `#version 300 es
  precision highp float;
  layout(location = 0) in vec3 a_pos;
  layout(location = 1) in vec3 a_norm;
  layout(location = 2) in vec4 a_rgba;

  uniform mat4 u_view_proj;
  uniform vec4 u_qr;
  uniform vec4 u_qd;
  uniform float u_rgb_scale;

  out vec3 v_norm;
  out vec3 v_rgb;
  out float v_mat;

  vec3 qrot(vec4 q, vec3 v) {
    vec3 t = 2.0 * cross(q.yzw, v);
    return v + q.x * t + cross(q.yzw, t);
  }
  vec3 dq_trans(vec4 qr, vec4 qd) {
    return 2.0 * (qr.x * qd.yzw - qd.x * qr.yzw + cross(qr.yzw, qd.yzw));
  }

  void main() {
    vec3 wp = qrot(u_qr, a_pos) + dq_trans(u_qr, u_qd);
    vec3 wn = normalize(qrot(u_qr, a_norm));
    v_norm = wn;
    v_rgb = a_rgba.rgb * u_rgb_scale;
    v_mat = a_rgba.a * 255.0;
    gl_Position = u_view_proj * vec4(wp, 1.0);
  }`;

  const HAND_PART_FS_SRC = `#version 300 es
  precision highp float;
  in vec3 v_norm;
  in vec3 v_rgb;
  in float v_mat;
  uniform vec3 u_cam_dir;
  uniform vec3 u_skin_shadow;
  uniform vec3 u_skin_mid;
  uniform vec3 u_skin_lit;
  uniform float u_metallic;
  uniform float u_is_glove;
  out vec4 out_color;

  void main() {
    vec3 n = normalize(v_norm);
    vec3 v = normalize(u_cam_dir);
    // Studio overhead key + warm side bounce matching the calibrated orbit lighting
    vec3 keyDir = normalize(vec3(0.24, 0.86, 0.44));
    vec3 fillDir = normalize(vec3(-0.52, 0.22, -0.55));
    float ndl = dot(n, keyDir) * 0.5 + 0.5;
    float fill = dot(n, fillDir) * 0.5 + 0.5;
    float ndv = clamp(abs(dot(n, v)), 0.0, 1.0);

    // Neutralize rosy nail coloration when rendering leather gloves or steel gauntlets
    float isNail = step(0.5, v_mat) * step(v_mat, 2.5);
    float luma = dot(v_rgb, vec3(0.299, 0.587, 0.114));
    vec3 detailMul = mix(v_rgb, vec3(mix(luma, 0.96, isNail)), u_is_glove);

    // 3-stop procedural painted skin gradient sampled directly from the character's orbit cutouts:
    //   shadow (painted umber/sienna) -> mid (flesh midtone) -> lit (warm gouache highlight)
    float tone = clamp(ndl * 0.78 + fill * 0.14 + (luma - 0.94) * 0.55, 0.0, 1.0);
    vec3 rampLo = mix(u_skin_shadow, u_skin_mid, smoothstep(0.14, 0.56, tone));
    vec3 rampCol = mix(rampLo, u_skin_lit, smoothstep(0.54, 0.92, tone));
    // Re-apply hue-preserving crease / flush / nail shifts around neutral luma
    vec3 chromaShift = detailMul / max(luma, 0.12);
    vec3 col = rampCol * mix(vec3(1.0), chromaShift, 0.85) * clamp(0.60 + 0.45 * luma, 0.55, 1.15);

    if (u_metallic > 0.5) {
      vec3 h = normalize(keyDir + v);
      float spec = pow(max(dot(n, h), 0.0), 22.0);
      col = mix(col, vec3(0.92, 0.95, 1.0), 0.52 * spec);
    } else if (isNail > 0.5 && u_is_glove < 0.5) {
      vec3 h = normalize(keyDir + v);
      float nspec = pow(max(dot(n, h), 0.0), 28.0);
      col += vec3(0.14, 0.12, 0.11) * nspec;
    }
    // Soft dark-umber painted edge contour matching the VDTM gouache finish
    float edge = smoothstep(0.05, 0.30, ndv);
    col = mix(u_skin_shadow * 0.65, col, edge);
    out_color = vec4(clamp(col, 0.0, 1.0), 1.0);
  }`;

  const HAND_TINT_PRESETS = {
    skin: null,
    pale: { shadow: [0.48, 0.34, 0.29], mid: [0.78, 0.61, 0.52], lit: [0.92, 0.78, 0.69] },
    deep: { shadow: [0.16, 0.09, 0.07], mid: [0.35, 0.21, 0.15], lit: [0.54, 0.36, 0.26] },
    leather: { shadow: [0.15, 0.09, 0.06], mid: [0.34, 0.21, 0.14], lit: [0.52, 0.34, 0.22] },
    steel: { shadow: [0.12, 0.15, 0.20], mid: [0.28, 0.34, 0.42], lit: [0.52, 0.60, 0.70] },
  };

  class VdtmViewport {
    constructor(canvas, opts = {}) {
      this.canvas = canvas;
      this.onStats = opts.onStats || null;
      this.onCameraChange = opts.onCameraChange || null;
      const gl = canvas.getContext('webgl2', { antialias: true, alpha: true, premultipliedAlpha: false });
      if (!gl) throw new Error('WebGL2 is required for the VDTM 3D Orbit Viewer');
      this.gl = gl;

      const vs = compileShader(gl, gl.VERTEX_SHADER, VS_SRC);
      const fs = compileShader(gl, gl.FRAGMENT_SHADER, FS_SRC);
      const prog = gl.createProgram();
      gl.attachShader(prog, vs);
      gl.attachShader(prog, fs);
      gl.linkProgram(prog);
      if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
        throw new Error('Shader link failed: ' + gl.getProgramInfoLog(prog));
      }
      this.prog = prog;
      this.u = {
        viewProj: gl.getUniformLocation(prog, 'u_view_proj'),
        camDirSharp: gl.getUniformLocation(prog, 'u_cam_dir_sharp'),
        headSharpness: gl.getUniformLocation(prog, 'u_head_sharpness'),
        lockBody: gl.getUniformLocation(prog, 'u_lock_body'),
        trim: gl.getUniformLocation(prog, 'u_trim'),
        boneQr: gl.getUniformLocation(prog, 'u_bone_qr'),
        boneQd: gl.getUniformLocation(prog, 'u_bone_qd'),
        assetParams: gl.getUniformLocation(prog, 'u_asset_params'),
        viewDirOrtho: gl.getUniformLocation(prog, 'u_view_dir_ortho'),
        viewRightLoc: gl.getUniformLocation(prog, 'u_view_right_loc'),
        viewUpLoc: gl.getUniformLocation(prog, 'u_view_up_loc'),
        viewUvRect: gl.getUniformLocation(prog, 'u_view_uv_rect'),
        viewDepthParams: gl.getUniformLocation(prog, 'u_view_depth_params'),
        faceCenterOrtho: gl.getUniformLocation(prog, 'u_face_center_ortho'),
        faceGridSplit: gl.getUniformLocation(prog, 'u_face_grid_split'),
        faceEyeCells: gl.getUniformLocation(prog, 'u_face_eye_cells'),
        faceMouthCells: gl.getUniformLocation(prog, 'u_face_mouth_cells'),
        faceAngles: gl.getUniformLocation(prog, 'u_face_angles'),
        viewColors: gl.getUniformLocation(prog, 'u_view_colors'),
        viewDepths: gl.getUniformLocation(prog, 'u_view_depths'),
        faceAtlas: gl.getUniformLocation(prog, 'u_face_atlas'),
      };

      const hvs = compileShader(gl, gl.VERTEX_SHADER, HAND_PART_VS_SRC);
      const hfs = compileShader(gl, gl.FRAGMENT_SHADER, HAND_PART_FS_SRC);
      const hprog = gl.createProgram();
      gl.attachShader(hprog, hvs);
      gl.attachShader(hprog, hfs);
      gl.linkProgram(hprog);
      if (!gl.getProgramParameter(hprog, gl.LINK_STATUS)) {
        throw new Error('Hand part shader link failed: ' + gl.getProgramInfoLog(hprog));
      }
      this.handProg = hprog;
      this.hu = {
        viewProj: gl.getUniformLocation(hprog, 'u_view_proj'),
        qr: gl.getUniformLocation(hprog, 'u_qr'),
        qd: gl.getUniformLocation(hprog, 'u_qd'),
        rgbScale: gl.getUniformLocation(hprog, 'u_rgb_scale'),
        camDir: gl.getUniformLocation(hprog, 'u_cam_dir'),
        skinShadow: gl.getUniformLocation(hprog, 'u_skin_shadow'),
        skinMid: gl.getUniformLocation(hprog, 'u_skin_mid'),
        skinLit: gl.getUniformLocation(hprog, 'u_skin_lit'),
        metallic: gl.getUniformLocation(hprog, 'u_metallic'),
        isGlove: gl.getUniformLocation(hprog, 'u_is_glove'),
      };

      const pvs = compileShader(gl, gl.VERTEX_SHADER, PROP_VS_SRC);
      const pfs = compileShader(gl, gl.FRAGMENT_SHADER, PROP_FS_SRC);
      const pprog = gl.createProgram();
      gl.attachShader(pprog, pvs);
      gl.attachShader(pprog, pfs);
      gl.linkProgram(pprog);
      if (!gl.getProgramParameter(pprog, gl.LINK_STATUS)) {
        throw new Error('Prop shader link failed: ' + gl.getProgramInfoLog(pprog));
      }
      this.propProg = pprog;
      this.pu = {
        viewProj: gl.getUniformLocation(pprog, 'u_view_proj'),
        qr: gl.getUniformLocation(pprog, 'u_qr'),
        qd: gl.getUniformLocation(pprog, 'u_qd'),
        localRot: gl.getUniformLocation(pprog, 'u_local_rot'),
        socketScale: gl.getUniformLocation(pprog, 'u_socket_scale'),
        baseTex: gl.getUniformLocation(pprog, 'u_base_tex'),
        baseColor: gl.getUniformLocation(pprog, 'u_base_color'),
        camDir: gl.getUniformLocation(pprog, 'u_cam_dir'),
        hasTex: gl.getUniformLocation(pprog, 'u_has_tex'),
      };

      // State
      this.body = null;
      this.head = null;
      this.props = {}; // socketName -> { url, meta, prims: [{vao, vboPos, vboNorm, vboUv, ibo, count, idxType, tex, baseColor}] }
      this.camera = { az: 0, pitch: 22, target: [0, 0.86, 0], ortho: 2.05, sharpness: 10.0, headSharpness: HEAD_SHARPNESS, lockBody: 0.0, trim: 1.0 };
      // false = bilinear colour (smooth when zoomed in), true = nearest (each texel a hard square).
      this.pixelTexels = false;
      this.bg = [34 / 255, 38 / 255, 46 / 255, 1.0];
      this.anim = {
        clip: 'idle',
        playing: true,
        speed: 1.0,
        time: 0.0,
        autoOrbit: false,
        autoOrbitSpeed: 28.0,
        dialogueMotion: false,
      };
      this.face = {
        enabled: true,
        stickyMode: false,
        strength: 1.0,
        eye: 0,
        mouth: 0,
        autoTalk: false,
        viewLoDeg: 17.0,
        viewHiDeg: 9.0,
        normLo: 0.42,
        normHi: 0.72,
        debugMode: 0,
      };
      this.overlay = {
        showBones: false,
        showLabels: true,
        showSockets: true,
      };
      this.hands = {
        right: 'baked',        // 'baked' | 'fist' | 'open' | 'hidden'
        left: 'baked',         // 'baked' | 'fist' | 'open' | 'hidden'
        tintPreset: 'skin',    // 'skin' | 'pale' | 'deep' | 'leather' | 'steel'
        attackAutoFist: false, // auto-snap to closed fists on attack strike window
      };

      // Transparent 2D overlay canvas for X-ray live animated skeleton & sockets
      this.overlayCanvas = opts.overlayCanvas || null;
      if (!this.overlayCanvas && canvas.parentElement) {
        const oc = document.createElement('canvas');
        oc.className = 'vdtm-bone-overlay';
        oc.style.position = 'absolute';
        oc.style.inset = '0';
        oc.style.width = '100%';
        oc.style.height = '100%';
        oc.style.pointerEvents = 'none';
        oc.style.zIndex = '4';
        canvas.parentElement.appendChild(oc);
        this.overlayCanvas = oc;
        this._ownsOverlay = true;
      }
      this.overlayCtx = this.overlayCanvas ? this.overlayCanvas.getContext('2d') : null;

      this._raf = 0;
      this._lastMs = performance.now();
      this._fpsAccum = 0;
      this._fpsFrames = 0;
      this.fps = 60;
      this._bindPointerControls();
      this._resize();
      this._ro = new ResizeObserver(() => this._resize());
      this._ro.observe(canvas.parentElement || canvas);
      this._loop();
    }

    _resize() {
      const parent = this.canvas.parentElement;
      const rect = (parent || this.canvas).getBoundingClientRect();
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const w = Math.max(64, Math.round(rect.width * dpr));
      const h = Math.max(64, Math.round(rect.height * dpr));
      if (this.canvas.width !== w || this.canvas.height !== h) {
        this.canvas.width = w;
        this.canvas.height = h;
      }
      if (this.overlayCanvas && (this.overlayCanvas.width !== w || this.overlayCanvas.height !== h)) {
        this.overlayCanvas.width = w;
        this.overlayCanvas.height = h;
      }
    }

    _bindPointerControls() {
      const el = this.canvas;
      let drag = null;
      el.addEventListener('contextmenu', (e) => e.preventDefault());
      el.addEventListener('pointerdown', (e) => {
        el.setPointerCapture(e.pointerId);
        const pan = e.button === 1 || e.button === 2 || e.shiftKey;
        drag = {
          id: e.pointerId,
          pan,
          x: e.clientX,
          y: e.clientY,
          az: this.camera.az,
          pitch: this.camera.pitch,
          target: [...this.camera.target],
        };
      });
      el.addEventListener('pointermove', (e) => {
        if (!drag || e.pointerId !== drag.id) return;
        const dx = e.clientX - drag.x;
        const dy = e.clientY - drag.y;
        if (drag.pan) {
          const rect = el.getBoundingClientRect();
          const mPerPx = this.camera.ortho / Math.max(rect.height, 1);
          const azRad = this.camera.az * Math.PI / 180;
          const rx = Math.cos(azRad), rz = -Math.sin(azRad);
          this.camera.target[0] = drag.target[0] - dx * mPerPx * rx;
          this.camera.target[2] = drag.target[2] - dx * mPerPx * rz;
          this.camera.target[1] = drag.target[1] + dy * mPerPx;
        } else {
          this.camera.az = ((drag.az - dx * 0.48) % 360 + 360) % 360;
          this.camera.pitch = Math.max(-25, Math.min(85, drag.pitch + dy * 0.35));
        }
        if (this.onCameraChange) this.onCameraChange(this.camera);
      });
      const end = (e) => {
        if (drag && e.pointerId === drag.id) {
          try { el.releasePointerCapture(e.pointerId); } catch (_) {}
          drag = null;
        }
      };
      el.addEventListener('pointerup', end);
      el.addEventListener('pointercancel', end);
      el.addEventListener('wheel', (e) => {
        e.preventDefault();
        const factor = Math.exp(e.deltaY * 0.0012);
        this.camera.ortho = Math.max(0.24, Math.min(3.2, this.camera.ortho * factor));
        if (this.onCameraChange) this.onCameraChange(this.camera);
      }, { passive: false });
      el.addEventListener('dblclick', () => this.applyPreset('full'));
    }

    _disposeGpu(gpu) {
      if (!gpu) return;
      const gl = this.gl;
      gl.deleteVertexArray(gpu.vao);
      gl.deleteBuffer(gpu.vbo);
      gl.deleteBuffer(gpu.fbVbo);
      gl.deleteBuffer(gpu.ibo);
      gl.deleteTexture(gpu.colorTex);
      gl.deleteTexture(gpu.depthTex);
      gl.deleteTexture(gpu.faceTex);
      if (gpu.handPartsGpu) {
        for (const p of Object.values(gpu.handPartsGpu)) {
          gl.deleteVertexArray(p.vao);
          if (p.vbo) gl.deleteBuffer(p.vbo);
          if (p.vboPos) gl.deleteBuffer(p.vboPos);
          if (p.vboNorm) gl.deleteBuffer(p.vboNorm);
          if (p.vboShade) gl.deleteBuffer(p.vboShade);
          gl.deleteBuffer(p.ibo);
        }
      }
    }

    _uploadParsed(parsed) {
      const gl = this.gl;
      const h = parsed.header;
      const vao = gl.createVertexArray();
      gl.bindVertexArray(vao);

      const vbo = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, vbo);
      gl.bufferData(gl.ARRAY_BUFFER, parsed.vertexBytes, gl.STATIC_DRAW);

      gl.enableVertexAttribArray(0);
      gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 32, 0);
      gl.enableVertexAttribArray(1);
      gl.vertexAttribPointer(1, 3, gl.FLOAT, false, 32, 12);
      gl.enableVertexAttribArray(2);
      gl.vertexAttribIPointer(2, 4, gl.UNSIGNED_BYTE, 32, 24);
      gl.enableVertexAttribArray(3);
      gl.vertexAttribPointer(3, 4, gl.UNSIGNED_BYTE, true, 32, 28);

      const fbVbo = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, fbVbo);
      gl.bufferData(gl.ARRAY_BUFFER, parsed.fallbackBytes, gl.STATIC_DRAW);
      gl.enableVertexAttribArray(4);
      gl.vertexAttribPointer(4, 4, gl.UNSIGNED_BYTE, true, 4, 0);

      const ibo = gl.createBuffer();
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, ibo);
      gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, parsed.indices, gl.STATIC_DRAW);
      gl.bindVertexArray(null);

      // View color 2D array texture
      const layers = h.views.length;
      const colorTex = gl.createTexture();
      gl.bindTexture(gl.TEXTURE_2D_ARRAY, colorTex);
      gl.texStorage3D(gl.TEXTURE_2D_ARRAY, 1, gl.RGBA8, h.tex_width, h.tex_height, layers);
      for (let i = 0; i < layers; i++) {
        gl.texSubImage3D(
          gl.TEXTURE_2D_ARRAY, 0, 0, 0, i, h.tex_width, h.tex_height, 1,
          gl.RGBA, gl.UNSIGNED_BYTE, parsed.colorRgbas[i]
        );
      }
      const colorFilter = this.pixelTexels ? gl.NEAREST : gl.LINEAR;
      gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_MIN_FILTER, colorFilter);
      gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_MAG_FILTER, colorFilter);
      gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);

      // Rest-depth 16-bit (RG8) 2D array texture
      const depthTex = gl.createTexture();
      gl.bindTexture(gl.TEXTURE_2D_ARRAY, depthTex);
      gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
      gl.texStorage3D(gl.TEXTURE_2D_ARRAY, 1, gl.RG8, h.depth_width, h.depth_height, layers);
      for (let i = 0; i < layers; i++) {
        gl.texSubImage3D(
          gl.TEXTURE_2D_ARRAY, 0, 0, 0, i, h.depth_width, h.depth_height, 1,
          gl.RG, gl.UNSIGNED_BYTE, parsed.depthRg8s[i]
        );
      }
      gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
      gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
      gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);

      // Optional straight-on face fusion atlas (1x1 transparent dummy when absent)
      const faceTex = gl.createTexture();
      gl.bindTexture(gl.TEXTURE_2D, faceTex);
      const fw = parsed.face ? parsed.face.width : 1;
      const fh = parsed.face ? parsed.face.height : 1;
      const fpx = parsed.face ? parsed.face.rgba : new Uint8Array([0, 0, 0, 0]);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, fw, fh, 0, gl.RGBA, gl.UNSIGNED_BYTE, fpx);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, colorFilter);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, colorFilter);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);

      // Prepack view uniform arrays
      const viewDirOrtho = new Float32Array(MAX_VIEWS * 4);
      const viewRightLoc = new Float32Array(MAX_VIEWS * 4);
      const viewUpLoc = new Float32Array(MAX_VIEWS * 4);
      const viewUvRect = new Float32Array(MAX_VIEWS * 4);
      const viewDepthParams = new Float32Array(MAX_VIEWS * 4);
      for (let i = 0; i < Math.min(layers, MAX_VIEWS); i++) {
        const v = h.views[i];
        const o = i * 4;
        viewDirOrtho[o] = v.v_to_cam[0]; viewDirOrtho[o + 1] = v.v_to_cam[1]; viewDirOrtho[o + 2] = v.v_to_cam[2]; viewDirOrtho[o + 3] = v.ortho_scale;
        const locR = v.location[0] * v.right[0] + v.location[1] * v.right[1] + v.location[2] * v.right[2];
        viewRightLoc[o] = v.right[0]; viewRightLoc[o + 1] = v.right[1]; viewRightLoc[o + 2] = v.right[2]; viewRightLoc[o + 3] = locR;
        const locU = v.location[0] * v.up[0] + v.location[1] * v.up[1] + v.location[2] * v.up[2];
        viewUpLoc[o] = v.up[0]; viewUpLoc[o + 1] = v.up[1]; viewUpLoc[o + 2] = v.up[2]; viewUpLoc[o + 3] = locU;
        const du = Math.max(v.uv_max[0] - v.uv_min[0], 1e-5);
        const dv = Math.max(v.uv_max[1] - v.uv_min[1], 1e-5);
        viewUvRect[o] = v.uv_min[0]; viewUvRect[o + 1] = v.uv_min[1]; viewUvRect[o + 2] = 1 / du; viewUvRect[o + 3] = 1 / dv;
        const tgtD = v.target[0] * v.v_to_cam[0] + v.target[1] * v.v_to_cam[1] + v.target[2] * v.v_to_cam[2];
        viewDepthParams[o] = tgtD; viewDepthParams[o + 1] = h.z_min; viewDepthParams[o + 2] = h.z_max; viewDepthParams[o + 3] = 0;
      }

      const handPartsGpu = {};
      if (parsed.handParts && parsed.handParts.format === 'bin28-v1') {
        const rgbScale = parsed.handParts.rgbScale || 1.5;
        for (const [k, part] of Object.entries(parsed.handParts.parts || {})) {
          const pVao = gl.createVertexArray();
          gl.bindVertexArray(pVao);
          const pVbo = gl.createBuffer();
          gl.bindBuffer(gl.ARRAY_BUFFER, pVbo);
          gl.bufferData(gl.ARRAY_BUFFER, part.vtxBytes, gl.STATIC_DRAW);
          gl.enableVertexAttribArray(0);
          gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 28, 0);
          gl.enableVertexAttribArray(1);
          gl.vertexAttribPointer(1, 3, gl.FLOAT, false, 28, 12);
          gl.enableVertexAttribArray(2);
          gl.vertexAttribPointer(2, 4, gl.UNSIGNED_BYTE, true, 28, 24);

          const pIbo = gl.createBuffer();
          gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, pIbo);
          gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, part.indices, gl.STATIC_DRAW);
          gl.bindVertexArray(null);
          handPartsGpu[k] = {
            vao: pVao,
            vbo: pVbo,
            ibo: pIbo,
            count: part.indices.length,
            bone: part.bone,
            rgbScale,
          };
        }
      }

      const f = parsed.face;
      return {
        parsed,
        vao,
        vbo,
        fbVbo,
        ibo,
        colorTex,
        depthTex,
        faceTex,
        handPartsGpu,
        handSlots: h.hand_slots || null,
        indexCount: parsed.indices.length,
        bodyOnlyIndices: h.body_only_indices,
        collarEndIndex: h.collar_end_index,
        assetParams: new Float32Array([layers, h.z_min, h.z_max, 0.045]),
        viewDirOrtho,
        viewRightLoc,
        viewUpLoc,
        viewUvRect,
        viewDepthParams,
        faceCenterOrtho: f
          ? new Float32Array([f.center[0], f.center[1], f.center[2], f.ortho_scale])
          : new Float32Array([0, 0, 0, 0]),
        faceGridSplit: f
          ? new Float32Array([f.grid[0], f.grid[1], f.split_v, 1.0])
          : new Float32Array([1, 1, 0.5, 0.0]),
      };
    }

    async loadBodyUrl(url) {
      const resp = await fetch(url);
      if (!resp.ok) throw new Error(`HTTP ${resp.status} loading ${url}`);
      const parsed = await parseRvdtm(await resp.arrayBuffer());
      this._disposeGpu(this.body);
      this.body = this._uploadParsed(parsed);
      const h = parsed.header;
      this.camera.target = [...h.target];
      this.camera.ortho = h.ortho_scale * 1.15;
      this.camera.pitch = h.pitch_deg;
      this.camera.az = 0;
      this.camera.trim = (typeof h.default_trim === 'number') ? h.default_trim : (h.unified_body ? 0.0 : 1.0);
      const clipNames = Object.keys(parsed.clips);
      if (!clipNames.includes(this.anim.clip)) {
        this.anim.clip = clipNames.includes('idle') ? 'idle' : (clipNames[0] || 'rest');
      }
      if (this.onCameraChange) this.onCameraChange(this.camera);
      return parsed;
    }

    async loadHeadUrl(url) {
      if (!url) {
        this._disposeGpu(this.head);
        this.head = null;
        return null;
      }
      const resp = await fetch(url);
      if (!resp.ok) throw new Error(`HTTP ${resp.status} loading head ${url}`);
      const parsed = await parseRvdtm(await resp.arrayBuffer());
      this._disposeGpu(this.head);
      this.head = this._uploadParsed(parsed);
      return parsed;
    }

    /** Attach a 3D glTF .glb prop to a named socket (weapon_r, weapon_l, head_attach, shoulder_r, shoulder_l, back_attach). */
    async loadPropUrl(socketName, url, meta = {}) {
      this.clearProp(socketName);
      if (!url) return null;
      const resp = await fetch(url);
      if (!resp.ok) throw new Error(`HTTP ${resp.status} loading prop ${url}`);
      const parsed = await parseGlbProp(await resp.arrayBuffer());
      const gl = this.gl;
      const filter = this.pixelTexels ? gl.NEAREST : gl.LINEAR;
      const gpuPrims = [];
      for (const pr of parsed.prims) {
        const vao = gl.createVertexArray();
        gl.bindVertexArray(vao);
        const vboPos = gl.createBuffer();
        gl.bindBuffer(gl.ARRAY_BUFFER, vboPos);
        gl.bufferData(gl.ARRAY_BUFFER, pr.pos, gl.STATIC_DRAW);
        gl.enableVertexAttribArray(0);
        gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);

        const vboNorm = gl.createBuffer();
        gl.bindBuffer(gl.ARRAY_BUFFER, vboNorm);
        gl.bufferData(gl.ARRAY_BUFFER, pr.norm, gl.STATIC_DRAW);
        gl.enableVertexAttribArray(1);
        gl.vertexAttribPointer(1, 3, gl.FLOAT, false, 0, 0);

        const vboUv = gl.createBuffer();
        gl.bindBuffer(gl.ARRAY_BUFFER, vboUv);
        gl.bufferData(gl.ARRAY_BUFFER, pr.uv, gl.STATIC_DRAW);
        gl.enableVertexAttribArray(2);
        gl.vertexAttribPointer(2, 2, gl.FLOAT, false, 0, 0);

        const ibo = gl.createBuffer();
        gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, ibo);
        gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, pr.indices, gl.STATIC_DRAW);
        gl.bindVertexArray(null);

        let tex = null;
        if (pr.image) {
          tex = gl.createTexture();
          gl.bindTexture(gl.TEXTURE_2D, tex);
          gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE, pr.image);
          gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, filter);
          gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, filter);
          gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
          gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
          gl.bindTexture(gl.TEXTURE_2D, null);
        }
        const idxType = pr.indices instanceof Uint32Array ? gl.UNSIGNED_INT
          : pr.indices instanceof Uint16Array ? gl.UNSIGNED_SHORT : gl.UNSIGNED_BYTE;
        gpuPrims.push({ vao, vboPos, vboNorm, vboUv, ibo, count: pr.indices.length, idxType, tex, baseColor: pr.baseColor });
      }
      this.props[socketName] = { url, meta: meta || {}, prims: gpuPrims };
      return this.props[socketName];
    }

    clearProp(socketName) {
      const existing = this.props[socketName];
      if (!existing) return;
      const gl = this.gl;
      for (const pr of existing.prims) {
        gl.deleteVertexArray(pr.vao);
        gl.deleteBuffer(pr.vboPos);
        gl.deleteBuffer(pr.vboNorm);
        gl.deleteBuffer(pr.vboUv);
        gl.deleteBuffer(pr.ibo);
        if (pr.tex) gl.deleteTexture(pr.tex);
      }
      delete this.props[socketName];
    }

    /** Sample the view paintings, face fusion atlas, and prop textures unfiltered (hard texels) or bilinear. */
    setPixelTexels(on) {
      this.pixelTexels = !!on;
      const gl = this.gl;
      const filter = this.pixelTexels ? gl.NEAREST : gl.LINEAR;
      for (const asset of [this.body, this.head]) {
        if (!asset) continue;
        if (asset.colorTex) {
          gl.bindTexture(gl.TEXTURE_2D_ARRAY, asset.colorTex);
          gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_MIN_FILTER, filter);
          gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_MAG_FILTER, filter);
        }
        if (asset.faceTex) {
          gl.bindTexture(gl.TEXTURE_2D, asset.faceTex);
          gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, filter);
          gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, filter);
        }
      }
      for (const prop of Object.values(this.props)) {
        for (const pr of prop.prims) {
          if (!pr.tex) continue;
          gl.bindTexture(gl.TEXTURE_2D, pr.tex);
          gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, filter);
          gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, filter);
        }
      }
      gl.bindTexture(gl.TEXTURE_2D_ARRAY, null);
      gl.bindTexture(gl.TEXTURE_2D, null);
    }

    /** One painting at a time on the head (true) or the same two-painting blend as the body (false). */
    setHeadLock(on) {
      this.camera.headSharpness = on ? HEAD_SHARPNESS : 0.0;
    }

    setFaceSticky(on) {
      this.face.stickyMode = !!on;
      if (this.face.stickyMode) {
        this.face.viewHiDeg = 22.0;
        this.face.viewLoDeg = 36.0;
        this.face.normLo = 0.24;
        this.face.normHi = 0.56;
      } else {
        this.face.viewHiDeg = 9.0;
        this.face.viewLoDeg = 17.0;
        this.face.normLo = 0.42;
        this.face.normHi = 0.72;
      }
    }

    /**
     * One painting at a time on the whole figure (true), not only the head. Facing a painted view
     * at rest, the figure is then that painting exactly; the cost is that each limb changes
     * painting as it turns instead of gliding between two.
     */
    setBodyLock(on) {
      this.camera.lockBody = on ? 1.0 : 0.0;
    }

    /** Facing a painted view, cut mesh that overshoots that painting back to its outline (true). */
    setTrim(on) {
      this.camera.trim = on ? 1.0 : 0.0;
    }

    /** Turn the camera to the painted view nearest to it, at the paintings' own pitch. */
    snapToPaintedView() {
      const h = this.body ? this.body.parsed.header : null;
      if (!h || !h.views || !h.views.length) return;
      const step = 360 / h.views.length;
      this.camera.az = ((Math.round(this.camera.az / step) * step) % 360 + 360) % 360;
      this.camera.pitch = h.pitch_deg;
      if (this.onCameraChange) this.onCameraChange(this.camera);
    }

    setBackgroundHex(hex) {
      if (!hex || hex === 'transparent') {
        this.bg = [0, 0, 0, 0];
        return;
      }
      const h = hex.replace('#', '');
      this.bg = [
        parseInt(h.slice(0, 2), 16) / 255,
        parseInt(h.slice(2, 4), 16) / 255,
        parseInt(h.slice(4, 6), 16) / 255,
        1.0,
      ];
    }

    applyPreset(name) {
      const h = this.body ? this.body.parsed.header : null;
      const baseT = h ? h.target : [0, 0.86, 0];
      const baseO = h ? h.ortho_scale : 2.0;
      const headJ = (h && h.rest_joints && h.rest_joints.head) ? h.rest_joints.head : [0, 1.56, 0];
      const neckJ = (h && h.rest_joints && h.rest_joints.neck) ? h.rest_joints.neck : [0, 1.42, 0];

      if (name === 'full') {
        this.camera.az = 0; this.camera.pitch = h ? h.pitch_deg : 25;
        this.camera.target = [...baseT]; this.camera.ortho = baseO * 1.15;
      } else if (name === 'bust') {
        this.camera.az = 0; this.camera.pitch = 13;
        this.camera.target = [headJ[0], neckJ[1] + 0.06, headJ[2]]; this.camera.ortho = 0.56;
      } else if (name === 'face') {
        this.camera.az = 0; this.camera.pitch = 11;
        this.camera.target = [headJ[0], headJ[1] - 0.03, headJ[2]]; this.camera.ortho = 0.34;
      } else if (name === 'tactical') {
        this.camera.az = 35; this.camera.pitch = 45;
        this.camera.target = [...baseT]; this.camera.ortho = baseO * 1.18;
      } else if (name === 'side') {
        this.camera.az = 90; this.camera.pitch = 15;
        this.camera.target = [...baseT]; this.camera.ortho = baseO * 1.12;
      } else if (name === 'back') {
        this.camera.az = 180; this.camera.pitch = 18;
        this.camera.target = [...baseT]; this.camera.ortho = baseO * 1.12;
      } else if (name === 'hands') {
        const lw = (h && h.rest_joints && h.rest_joints.l_wrist) ? h.rest_joints.l_wrist : [0.38, 0.85, 0.04];
        const rw = (h && h.rest_joints && h.rest_joints.r_wrist) ? h.rest_joints.r_wrist : [-0.38, 0.85, 0.04];
        this.camera.az = -18; this.camera.pitch = 14;
        this.camera.target = [0.5 * (lw[0] + rw[0]), 0.5 * (lw[1] + rw[1]) - 0.04, 0.5 * (lw[2] + rw[2])];
        this.camera.ortho = 0.98;
      }
      if (this.onCameraChange) this.onCameraChange(this.camera);
    }

    _drawAssetSlice(gpu, startIdx, count) {
      if (count <= 0) return;
      const gl = this.gl;
      gl.uniform4fv(this.u.assetParams, gpu.assetParams);
      gl.uniform4fv(this.u.viewDirOrtho, gpu.viewDirOrtho);
      gl.uniform4fv(this.u.viewRightLoc, gpu.viewRightLoc);
      gl.uniform4fv(this.u.viewUpLoc, gpu.viewUpLoc);
      gl.uniform4fv(this.u.viewUvRect, gpu.viewUvRect);
      gl.uniform4fv(this.u.viewDepthParams, gpu.viewDepthParams);
      gl.uniform4fv(this.u.faceCenterOrtho, gpu.faceCenterOrtho);
      gl.uniform4fv(this.u.faceGridSplit, gpu.faceGridSplit);

      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D_ARRAY, gpu.colorTex);
      gl.uniform1i(this.u.viewColors, 0);

      gl.activeTexture(gl.TEXTURE1);
      gl.bindTexture(gl.TEXTURE_2D_ARRAY, gpu.depthTex);
      gl.uniform1i(this.u.viewDepths, 1);

      gl.activeTexture(gl.TEXTURE2);
      gl.bindTexture(gl.TEXTURE_2D, gpu.faceTex);
      gl.uniform1i(this.u.faceAtlas, 2);

      gl.bindVertexArray(gpu.vao);
      gl.drawElements(gl.TRIANGLES, count, gl.UNSIGNED_SHORT, startIdx * 2);
      gl.bindVertexArray(null);
    }

    _stepAutoTalk(t) {
      const cyc = t % 8.0;
      let baseEye = 0, restMouth = 0, talking = false;
      if (cyc < 2.0) { baseEye = 0; restMouth = 0; talking = cyc > 0.25 && cyc < 1.75; }
      else if (cyc < 4.2) { baseEye = 5; restMouth = 5; talking = cyc > 2.2 && cyc < 3.6; }
      else if (cyc < 5.7) { baseEye = 7; restMouth = 7; talking = cyc > 4.65 && cyc < 5.45; }
      else if (cyc < 7.2) { baseEye = 6; restMouth = 6; talking = cyc > 5.85 && cyc < 6.85; }
      else { baseEye = 5; restMouth = 5; talking = false; }

      const blink = ((t + 0.6) % 2.4) < 0.13 && baseEye !== 7;
      const eye = blink ? 1 : baseEye;
      const seq = [2, 4, 3, 2, 0, 4, 2, 3, 4, 2, 3, 0];
      const mouth = talking ? seq[Math.floor(t * 7.8) % seq.length] : restMouth;
      return { eye, mouth };
    }

    _drawHandPart(gpu, partKey, bones, cam) {
      if (!gpu.handPartsGpu || !gpu.handPartsGpu[partKey]) return;
      const p = gpu.handPartsGpu[partKey];
      const gl = this.gl;
      const bi = Math.max(0, Math.min(MAX_BONES - 1, p.bone || 0));
      const o = bi * 4;
      const preset = HAND_TINT_PRESETS[this.hands.tintPreset];
      const headSp = (this.head && this.head.handSlots && this.head.handSlots.skin_palette) ? this.head.handSlots.skin_palette : null;
      const bodySp = (gpu.handSlots && gpu.handSlots.skin_palette) ? gpu.handSlots.skin_palette : null;
      const sp = headSp || bodySp;
      const fallbackMid = (this.head && this.head.handSlots && this.head.handSlots.skin_tint)
        ? this.head.handSlots.skin_tint
        : ((gpu.handSlots && gpu.handSlots.skin_tint) ? gpu.handSlots.skin_tint : [0.62, 0.41, 0.32]);
      const pal = preset || sp || {
        shadow: [fallbackMid[0] * 0.56, fallbackMid[1] * 0.47, fallbackMid[2] * 0.45],
        mid: fallbackMid,
        lit: [Math.min(0.96, fallbackMid[0] * 1.24), Math.min(0.96, fallbackMid[1] * 1.19), Math.min(0.96, fallbackMid[2] * 1.14)],
      };

      gl.useProgram(this.handProg);
      gl.uniformMatrix4fv(this.hu.viewProj, false, cam.mat);
      gl.uniform4f(this.hu.qr, bones.qr[o], bones.qr[o + 1], bones.qr[o + 2], bones.qr[o + 3]);
      gl.uniform4f(this.hu.qd, bones.qd[o], bones.qd[o + 1], bones.qd[o + 2], bones.qd[o + 3]);
      gl.uniform1f(this.hu.rgbScale, p.rgbScale || 1.5);
      gl.uniform3f(this.hu.camDir, cam.vToCam[0], cam.vToCam[1], cam.vToCam[2]);
      gl.uniform3f(this.hu.skinShadow, pal.shadow[0], pal.shadow[1], pal.shadow[2]);
      gl.uniform3f(this.hu.skinMid, pal.mid[0], pal.mid[1], pal.mid[2]);
      gl.uniform3f(this.hu.skinLit, pal.lit[0], pal.lit[1], pal.lit[2]);
      gl.uniform1f(this.hu.metallic, this.hands.tintPreset === 'steel' ? 1.0 : 0.0);
      gl.uniform1f(this.hu.isGlove, (this.hands.tintPreset === 'leather' || this.hands.tintPreset === 'steel') ? 1.0 : 0.0);

      gl.bindVertexArray(p.vao);
      gl.drawElements(gl.TRIANGLES, p.count, gl.UNSIGNED_SHORT, 0);
      gl.bindVertexArray(null);
      gl.useProgram(this.prog);
    }

    _activeHandModes(clip) {
      let right = this.hands.right || 'baked';
      let left = this.hands.left || 'baked';
      // When a modular head is active with bare skin tint, auto-swap baked outfit hands to
      // sculpted open hands so the swapped character's own skin palette drives the hands.
      if (this.head && this.hands.tintPreset === 'skin') {
        if (right === 'baked') right = 'open';
        if (left === 'baked') left = 'open';
      }
      // When holding a weapon/shield prop on a hand socket, auto-close that hand into a fist.
      if (this.props.weapon_r && (right === 'baked' || right === 'open')) {
        right = (this.props.weapon_r.meta && this.props.weapon_r.meta.hand_pose) || 'fist';
      }
      if (this.props.weapon_l && (left === 'baked' || left === 'open')) {
        left = (this.props.weapon_l.meta && this.props.weapon_l.meta.hand_pose) || 'fist';
      }
      if (this.hands.attackAutoFist && clip && this.anim.clip === 'attack') {
        const dur = clip.frameCount / Math.max(clip.fps, 1);
        const phase = dur > 0 ? (((this.anim.time % dur) + dur) % dur) / dur : 0;
        const strike = phase >= 0.14 && phase <= 0.72;
        if (!this.props.weapon_r) right = strike ? 'fist' : right;
        if (!this.props.weapon_l) left = strike ? 'fist' : left;
      }
      return { right, left };
    }

    _resolveSocket(socketName) {
      const src = (socketName === 'head_attach' && this.head) ? this.head : this.body;
      if (!src || !src.parsed || !src.parsed.header) return null;
      const hdr = src.parsed.header;
      const socks = Array.isArray(hdr.sockets) ? hdr.sockets : [];
      const found = socks.find((s) => s.name === socketName);
      if (found) return found;
      // Fallback for older .rvdtm assets before shoulder/back sockets were added
      const rj = hdr.rest_joints || {};
      const bones = hdr.bones || [];
      if (socketName === 'shoulder_r' && rj.r_shoulder) {
        return { name: socketName, bone_index: Math.max(0, bones.indexOf('upperarm_r')), rest_pos: rj.r_shoulder };
      }
      if (socketName === 'shoulder_l' && rj.l_shoulder) {
        return { name: socketName, bone_index: Math.max(0, bones.indexOf('upperarm_l')), rest_pos: rj.l_shoulder };
      }
      if (socketName === 'back_attach' && rj.neck && rj.r_hip && rj.l_hip) {
        const px = 0.5 * (rj.r_hip[0] + rj.l_hip[0]);
        const py = 0.5 * (rj.r_hip[1] + rj.l_hip[1]) + 0.72 * (rj.neck[1] - 0.5 * (rj.r_hip[1] + rj.l_hip[1]));
        const pz = 0.5 * (rj.r_hip[2] + rj.l_hip[2]) - 0.115;
        return { name: socketName, bone_index: Math.max(0, bones.indexOf('spine2')), rest_pos: [px, py, pz] };
      }
      return null;
    }

    _buildAlignedHeadBones(bones) {
      if (!this.head || !this.body) return bones;
      const bNeck = this.body.parsed && this.body.parsed.header && this.body.parsed.header.rest_joints && this.body.parsed.header.rest_joints.neck;
      const hNeck = this.head.parsed && this.head.parsed.header && this.head.parsed.header.rest_joints && this.head.parsed.header.rest_joints.neck;
      if (!bNeck || !hNeck) return bones;
      const headBi = 3;
      const bLive = this._dqTransformPoint(bones, headBi, bNeck);
      const hLive = this._dqTransformPoint(bones, headBi, hNeck);
      // Tuck swapped head neck 8 mm down into the outfit's collar so there is never an air gap
      const dw = [bLive[0] - hLive[0], bLive[1] - hLive[1] - 0.008, bLive[2] - hLive[2]];
      if (Math.hypot(dw[0], dw[1], dw[2]) < 1e-5) return bones;
      const qr = new Float32Array(bones.qr);
      const qd = new Float32Array(bones.qd);
      for (let bi = 0; bi < MAX_BONES; bi++) {
        const o = bi * 4;
        const r0 = qr[o], r1 = qr[o + 1], r2 = qr[o + 2], r3 = qr[o + 3];
        // Add world translation dw to dual quaternion: qd' = qd + 0.5 * (0, dw) * qr
        qd[o]     += 0.5 * (-dw[0] * r1 - dw[1] * r2 - dw[2] * r3);
        qd[o + 1] += 0.5 * ( dw[0] * r0 + dw[1] * r3 - dw[2] * r2);
        qd[o + 2] += 0.5 * (-dw[0] * r3 + dw[1] * r0 + dw[2] * r1);
        qd[o + 3] += 0.5 * ( dw[0] * r2 - dw[1] * r1 + dw[2] * r0);
      }
      return { qr, qd };
    }

    _drawProps(bones, headBones, cam) {
      const entries = Object.entries(this.props);
      if (!entries.length) return;
      const gl = this.gl;
      gl.useProgram(this.propProg);
      gl.uniformMatrix4fv(this.pu.viewProj, false, cam.mat);
      gl.uniform3f(this.pu.camDir, cam.vToCam[0], cam.vToCam[1], cam.vToCam[2]);
      gl.disable(gl.CULL_FACE);

      for (const [sockName, prop] of entries) {
        const sock = this._resolveSocket(sockName);
        if (!sock || !sock.rest_pos) continue;
        const useBones = (sockName === 'head_attach' && this.head) ? headBones : bones;
        const bi = Math.max(0, Math.min(MAX_BONES - 1, sock.bone_index || 0));
        const o = bi * 4;
        const m = prop.meta || {};
        const off = Array.isArray(m.offset) && m.offset.length === 3 ? m.offset : [0, 0, 0];
        const rot = Array.isArray(m.rot_deg) && m.rot_deg.length === 3 ? m.rot_deg : [0, 0, 0];
        const sc = typeof m.scale === 'number' && m.scale > 0 ? m.scale : 1.0;
        const lq = quatFromEulerYXZ(rot[1], rot[0], rot[2]);

        gl.uniform4f(this.pu.qr, useBones.qr[o], useBones.qr[o + 1], useBones.qr[o + 2], useBones.qr[o + 3]);
        gl.uniform4f(this.pu.qd, useBones.qd[o], useBones.qd[o + 1], useBones.qd[o + 2], useBones.qd[o + 3]);
        gl.uniform4f(this.pu.localRot, lq[0], lq[1], lq[2], lq[3]);
        gl.uniform4f(
          this.pu.socketScale,
          sock.rest_pos[0] + off[0],
          sock.rest_pos[1] + off[1],
          sock.rest_pos[2] + off[2],
          sc
        );

        for (const pr of prop.prims) {
          gl.uniform4f(this.pu.baseColor, pr.baseColor[0], pr.baseColor[1], pr.baseColor[2], pr.baseColor[3]);
          if (pr.tex) {
            gl.activeTexture(gl.TEXTURE0);
            gl.bindTexture(gl.TEXTURE_2D, pr.tex);
            gl.uniform1i(this.pu.baseTex, 0);
            gl.uniform1f(this.pu.hasTex, 1.0);
          } else {
            gl.uniform1f(this.pu.hasTex, 0.0);
          }
          gl.bindVertexArray(pr.vao);
          gl.drawElements(gl.TRIANGLES, pr.count, pr.idxType, 0);
          gl.bindVertexArray(null);
        }
      }
      gl.enable(gl.CULL_FACE);
      gl.useProgram(this.prog);
    }

    _drawBodyWithHands(gpu, endIdx, handModes) {
      const hs = gpu.handSlots;
      if (!hs || (handModes.right === 'baked' && handModes.left === 'baked')) {
        this._drawAssetSlice(gpu, 0, endIdx);
        return;
      }
      // Body core up to wrist cuts
      this._drawAssetSlice(gpu, 0, hs.body_core_end);
      if (handModes.right === 'baked' && hs.hand_r_count > 0) {
        this._drawAssetSlice(gpu, hs.hand_r_start, hs.hand_r_count);
      }
      if (handModes.left === 'baked' && hs.hand_l_count > 0) {
        this._drawAssetSlice(gpu, hs.hand_l_start, hs.hand_l_count);
      }
      // Remainder (collar + head if included in endIdx)
      if (endIdx > gpu.bodyOnlyIndices) {
        this._drawAssetSlice(gpu, gpu.bodyOnlyIndices, endIdx - gpu.bodyOnlyIndices);
      }
    }

    _render(dt) {
      const gl = this.gl;
      gl.viewport(0, 0, this.canvas.width, this.canvas.height);
      gl.clearColor(this.bg[0], this.bg[1], this.bg[2], this.bg[3]);
      gl.clearDepth(1.0);
      gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
      if (!this.body) return;

      if (this.anim.playing) {
        this.anim.time += dt * this.anim.speed;
      }
      if (this.anim.autoOrbit) {
        this.camera.az = (this.camera.az + dt * this.anim.autoOrbitSpeed) % 360;
      }

      const clip = this.anim.clip && this.anim.clip !== 'rest' ? this.body.parsed.clips[this.anim.clip] : null;
      const bones = clip ? sampleClip(clip, this.anim.time) : makeRestBones();
      if (this.anim.dialogueMotion) {
        applyDialogueMotion(bones, this.body.parsed.header.rest_joints, this.anim.time);
      }

      let eyeCell = this.face.eye;
      let mouthCell = this.face.mouth;
      if (this.face.autoTalk) {
        const auto = this._stepAutoTalk(this.anim.time);
        eyeCell = auto.eye;
        mouthCell = auto.mouth;
      }

      const aspect = this.canvas.width / Math.max(this.canvas.height, 1);
      const cam = buildOrthoCamera(this.camera.az, this.camera.pitch, this.camera.target, this.camera.ortho, aspect);

      gl.enable(gl.DEPTH_TEST);
      gl.depthFunc(gl.LEQUAL);
      gl.enable(gl.CULL_FACE);
      gl.cullFace(gl.BACK);
      gl.frontFace(gl.CCW);
      gl.useProgram(this.prog);

      gl.uniformMatrix4fv(this.u.viewProj, false, cam.mat);
      gl.uniform4f(this.u.camDirSharp, cam.vToCam[0], cam.vToCam[1], cam.vToCam[2], this.camera.sharpness);
      gl.uniform1f(this.u.headSharpness, this.camera.headSharpness);
      gl.uniform1f(this.u.lockBody, this.camera.headSharpness > 0.0 ? this.camera.lockBody : 0.0);
      gl.uniform1f(this.u.trim, this.camera.trim);
      gl.uniform4fv(this.u.boneQr, bones.qr);
      gl.uniform4fv(this.u.boneQd, bones.qd);
      gl.uniform4f(this.u.faceEyeCells, eyeCell, eyeCell, 0.0, this.face.enabled ? this.face.strength : 0.0);
      gl.uniform4f(this.u.faceMouthCells, mouthCell, mouthCell, 0.0, this.face.debugMode);
      gl.uniform4f(
        this.u.faceAngles,
        Math.cos(this.face.viewLoDeg * Math.PI / 180),
        Math.cos(this.face.viewHiDeg * Math.PI / 180),
        this.face.normLo,
        this.face.normHi
      );

      const handModes = this._activeHandModes(clip);
      const headBones = this.head ? this._buildAlignedHeadBones(bones) : bones;
      if (this.head) {
        // Draw body strictly up to bodyOnlyIndices (stopping cleanly at the collar / neck cut,
        // without the armor model's original chin/neck collar overlap band).
        this._drawBodyWithHands(this.body, this.body.bodyOnlyIndices, handModes);
        gl.uniform4fv(this.u.boneQr, headBones.qr);
        gl.uniform4fv(this.u.boneQd, headBones.qd);
        this._drawAssetSlice(this.head, this.head.bodyOnlyIndices, this.head.indexCount - this.head.bodyOnlyIndices);
        gl.uniform4fv(this.u.boneQr, bones.qr);
        gl.uniform4fv(this.u.boneQd, bones.qd);
      } else {
        this._drawBodyWithHands(this.body, this.body.indexCount, handModes);
      }
      if (handModes.right === 'fist' || handModes.right === 'open') {
        this._drawHandPart(this.body, `${handModes.right}_r`, bones, cam);
      }
      if (handModes.left === 'fist' || handModes.left === 'open') {
        this._drawHandPart(this.body, `${handModes.left}_l`, bones, cam);
      }
      this._drawProps(bones, headBones, cam);

      this._renderBoneOverlay(bones, cam);
    }

    _dqTransformPoint(bones, bi, pt) {
      const o = bi * 4;
      const qr = [bones.qr[o], bones.qr[o + 1], bones.qr[o + 2], bones.qr[o + 3]];
      const qd = [bones.qd[o], bones.qd[o + 1], bones.qd[o + 2], bones.qd[o + 3]];
      const qv = [qr[1], qr[2], qr[3]];
      const dv = [qd[1], qd[2], qd[3]];
      const tv = [
        2 * (qr[0] * dv[0] - qd[0] * qv[0] + (qv[1] * dv[2] - qv[2] * dv[1])),
        2 * (qr[0] * dv[1] - qd[0] * qv[1] + (qv[2] * dv[0] - qv[0] * dv[2])),
        2 * (qr[0] * dv[2] - qd[0] * qv[2] + (qv[0] * dv[1] - qv[1] * dv[0])),
      ];
      const rp = quatRotateVec(qr, pt);
      return [rp[0] + tv[0], rp[1] + tv[1], rp[2] + tv[2]];
    }

    _projectPoint(mat, pt, w, h) {
      const x = pt[0], y = pt[1], z = pt[2];
      const cx = mat[0] * x + mat[4] * y + mat[8] * z + mat[12];
      const cy = mat[1] * x + mat[5] * y + mat[9] * z + mat[13];
      const cw = mat[3] * x + mat[7] * y + mat[11] * z + mat[15];
      const invW = Math.abs(cw) > 1e-6 ? 1 / cw : 1;
      return [(cx * invW * 0.5 + 0.5) * w, (0.5 - cy * invW * 0.5) * h];
    }

    _boneColor(name) {
      const n = (name || '').toLowerCase();
      if (n.includes('cloth') || n.includes('cape') || n.includes('skirt') || n.includes('beard') || n.includes('robe')) return '#f472b6';
      if (n.includes('wing')) return '#a78bfa';
      if (n === 'head' || n === 'neck' || n === 'jaw') return '#facc15';
      if (n.endsWith('_l') || n.startsWith('l_')) return '#4ade80';
      if (n.endsWith('_r') || n.startsWith('r_')) return '#fb923c';
      return '#38bdf8';
    }

    _renderBoneOverlay(bones, cam) {
      const ctx = this.overlayCtx;
      if (!ctx || !this.overlayCanvas) return;
      const w = this.overlayCanvas.width;
      const h = this.overlayCanvas.height;
      ctx.clearRect(0, 0, w, h);
      if (!this.overlay.showBones || !this.body) return;

      const hdr = this.body.parsed.header;
      const names = (hdr.bone_names && hdr.bone_names.length) ? hdr.bone_names : [];
      const parents = (hdr.bone_parents && hdr.bone_parents.length === names.length) ? hdr.bone_parents : DEFAULT_BONE_PARENTS;
      const pivots = hdr.bone_rest_pivots || [];
      const rj = hdr.rest_joints || {};
      const n = Math.min(names.length, pivots.length, MAX_BONES);
      if (n === 0) return;

      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const livePos = new Array(n);
      const screenPos = new Array(n);
      for (let i = 0; i < n; i++) {
        livePos[i] = this._dqTransformPoint(bones, i, pivots[i]);
        screenPos[i] = this._projectPoint(cam.mat, livePos[i], w, h);
      }

      const drawLink = (pA, pB, color, dashed) => {
        ctx.save();
        ctx.lineCap = 'round';
        if (dashed) ctx.setLineDash([5 * dpr, 4 * dpr]);
        ctx.strokeStyle = 'rgba(10, 14, 22, 0.85)';
        ctx.lineWidth = 4.5 * dpr;
        ctx.beginPath();
        ctx.moveTo(pA[0], pA[1]);
        ctx.lineTo(pB[0], pB[1]);
        ctx.stroke();

        ctx.strokeStyle = color;
        ctx.lineWidth = 2.2 * dpr;
        ctx.beginPath();
        ctx.moveTo(pA[0], pA[1]);
        ctx.lineTo(pB[0], pB[1]);
        ctx.stroke();
        ctx.restore();
      };

      // Parent -> child bone segments
      const hasChild = new Uint8Array(n);
      for (let i = 0; i < n; i++) {
        const p = parents[i];
        if (p >= 0 && p < n) {
          hasChild[p] = 1;
          drawLink(screenPos[p], screenPos[i], this._boneColor(names[i]), false);
        }
      }

      // Terminal tips for end-effector bones (head top, wrists, toes) so full span is visible
      const tips = [];
      for (let i = 0; i < n; i++) {
        const bn = names[i];
        let restTip = null;
        if (bn === 'head' && rj.head && rj.neck) {
          restTip = [
            rj.head[0] + 0.55 * (rj.head[0] - rj.neck[0]),
            rj.head[1] + 0.55 * (rj.head[1] - rj.neck[1]),
            rj.head[2] + 0.55 * (rj.head[2] - rj.neck[2]),
          ];
        } else if (bn === 'forearm_l' && rj.l_wrist) {
          restTip = rj.l_wrist;
        } else if (bn === 'forearm_r' && rj.r_wrist) {
          restTip = rj.r_wrist;
        } else if (bn === 'foot_l' && rj.l_toe) {
          restTip = rj.l_toe;
        } else if (bn === 'foot_r' && rj.r_toe) {
          restTip = rj.r_toe;
        }
        if (restTip) {
          const liveTip = this._dqTransformPoint(bones, i, restTip);
          const scTip = this._projectPoint(cam.mat, liveTip, w, h);
          drawLink(screenPos[i], scTip, this._boneColor(bn), false);
          tips.push({ pos: scTip, color: this._boneColor(bn) });
        }
      }

      // Joint spheres
      for (let i = 0; i < n; i++) {
        const [sx, sy] = screenPos[i];
        const col = this._boneColor(names[i]);
        ctx.beginPath();
        ctx.arc(sx, sy, 4.2 * dpr, 0, Math.PI * 2);
        ctx.fillStyle = 'rgba(10, 14, 22, 0.92)';
        ctx.fill();
        ctx.beginPath();
        ctx.arc(sx, sy, 2.7 * dpr, 0, Math.PI * 2);
        ctx.fillStyle = col;
        ctx.fill();
      }
      for (const tip of tips) {
        ctx.beginPath();
        ctx.arc(tip.pos[0], tip.pos[1], 2.4 * dpr, 0, Math.PI * 2);
        ctx.fillStyle = tip.color;
        ctx.fill();
      }

      // Sockets (weapon_l, weapon_r, head_attach)
      if (this.overlay.showSockets && Array.isArray(hdr.sockets)) {
        for (const sock of hdr.sockets) {
          const bi = sock.bone_index;
          if (bi < 0 || bi >= n || !sock.rest_pos) continue;
          const liveS = this._dqTransformPoint(bones, bi, sock.rest_pos);
          const [sx, sy] = this._projectPoint(cam.mat, liveS, w, h);
          const r = 5.5 * dpr;
          ctx.save();
          ctx.strokeStyle = 'rgba(10, 14, 22, 0.9)';
          ctx.lineWidth = 3.2 * dpr;
          ctx.beginPath();
          ctx.moveTo(sx, sy - r); ctx.lineTo(sx + r, sy); ctx.lineTo(sx, sy + r); ctx.lineTo(sx - r, sy); ctx.closePath();
          ctx.stroke();
          ctx.strokeStyle = '#f87171';
          ctx.lineWidth = 1.8 * dpr;
          ctx.stroke();
          if (this.overlay.showLabels) {
            this._drawTag(ctx, sx + 8 * dpr, sy - 6 * dpr, `◆ ${sock.name}`, '#fca5a5', dpr);
          }
          ctx.restore();
        }
      }

      // Bone name labels
      if (this.overlay.showLabels) {
        for (let i = 0; i < n; i++) {
          const [sx, sy] = screenPos[i];
          const bn = names[i];
          const offX = (bn.endsWith('_r') || bn.startsWith('r_')) ? -8 * dpr : 8 * dpr;
          const alignRight = offX < 0;
          this._drawTag(ctx, sx + offX, sy, bn, this._boneColor(bn), dpr, alignRight);
        }
      }
    }

    _drawTag(ctx, x, y, text, color, dpr, alignRight = false) {
      ctx.save();
      ctx.font = `600 ${Math.round(10.5 * dpr)}px ui-monospace, SFMono-Regular, Menlo, monospace`;
      const tw = ctx.measureText(text).width;
      const padX = 4 * dpr;
      const boxH = 14 * dpr;
      const bx = alignRight ? (x - tw - padX * 2) : x;
      const by = y - boxH * 0.5;
      ctx.fillStyle = 'rgba(12, 16, 24, 0.78)';
      ctx.fillRect(bx, by, tw + padX * 2, boxH);
      ctx.fillStyle = color;
      ctx.textBaseline = 'middle';
      ctx.fillText(text, bx + padX, y + 0.5 * dpr);
      ctx.restore();
    }

    _loop() {
      const now = performance.now();
      const dt = Math.min((now - this._lastMs) / 1000, 0.1);
      this._lastMs = now;
      this._render(dt);

      this._fpsAccum += dt;
      this._fpsFrames += 1;
      if (this._fpsAccum >= 0.4) {
        this.fps = Math.round(this._fpsFrames / this._fpsAccum);
        this._fpsAccum = 0;
        this._fpsFrames = 0;
        if (this.onStats) this.onStats({ fps: this.fps, camera: this.camera, anim: this.anim });
      }
      this._raf = requestAnimationFrame(() => this._loop());
    }

    destroy() {
      cancelAnimationFrame(this._raf);
      this._ro.disconnect();
      this._disposeGpu(this.body);
      this._disposeGpu(this.head);
      if (this._ownsOverlay && this.overlayCanvas && this.overlayCanvas.parentElement) {
        this.overlayCanvas.parentElement.removeChild(this.overlayCanvas);
      }
    }
  }

  global.VdtmViewport = VdtmViewport;
})(window);
