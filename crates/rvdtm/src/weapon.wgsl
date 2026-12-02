// Dynamic 3D weapon / shield socket quad rendered directly in the shared hardware Z-buffer.

struct WeaponUniforms {
    view_proj: mat4x4<f32>,
    // 4 world-space quad corners: 0=(0,0) top-left, 1=(1,0) top-right, 2=(1,1) bottom-right, 3=(0,1) bottom-left
    corners: array<vec4<f32>, 4>,
}

@group(0) @binding(0) var<uniform> wu: WeaponUniforms;
@group(0) @binding(1) var weapon_tex: texture_2d<f32>;
@group(0) @binding(2) var weapon_sampler: sampler;

struct WeaponOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
}

@vertex
fn vs_weapon(@builtin(vertex_index) vid: u32) -> WeaponOut {
    var idx = array<u32, 6>(0u, 2u, 1u, 0u, 3u, 2u);
    var uvs = array<vec2<f32>, 4>(
        vec2<f32>(0.0, 0.0),
        vec2<f32>(1.0, 0.0),
        vec2<f32>(1.0, 1.0),
        vec2<f32>(0.0, 1.0),
    );
    let c = idx[vid];
    var out: WeaponOut;
    out.clip_pos = wu.view_proj * vec4<f32>(wu.corners[c].xyz, 1.0);
    out.uv = uvs[c];
    return out;
}

@fragment
fn fs_weapon(in: WeaponOut) -> @location(0) vec4<f32> {
    let texel = textureSample(weapon_tex, weapon_sampler, in.uv);
    if texel.a < 0.20 {
        discard;
    }
    return texel;
}
