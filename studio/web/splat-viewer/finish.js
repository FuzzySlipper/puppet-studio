// Screen-space finishes for the townswoman and crowd pages: they change the finished
// image only, never the splats (the per-splat kernel trial is a different, rejected idea).
//
//   ?pixel=N          sprite finish: the frame is reduced to 1/N resolution (each N x N block
//                     averaged), every block is snapped to the nearest colour of
//   &palette=URL      a palette JSON from creatures/image_palette.py (default: her own,
//                     pinoc/townswoman453/palette-453.json; palette=0 skips the snap),
//                     and drawn back with hard pixels.
//   ?sharpen=S        contrast-adaptive sharpening (AMD CAS, the formula PlayCanvas's
//                     CameraFrame ships), 0..1, at native resolution: it only steepens
//                     edges that are already there, and caps itself (1 is its maximum).
//   ?unsharp=A        unsharp mask at native resolution: frame + A x (frame - 5x5 Gaussian
//                     blur, sigma about 1.2 px). Stronger than CAS, not adaptive, so it can halo.
//
// Route: a second WebGL2 canvas laid over the scene canvas copies the finished frame each
// frame (right after PlayCanvas renders, while the drawing buffer is still valid) and draws
// the finish. No SDK or package patch. Why not the SDK's postfx chain (PixelartEffect, or
// a BaseCapturingPass, or CameraFrame's own sharpness): any of them makes PlayCanvas render
// the scene through CameraFrame, which blends the splats in linear light into a float target
// and re-encodes. Measured on her: the clear colour is encoded twice (14,17,23 -> 68,73,85)
// and the figure comes out lighter (mean 130,71,40 -> 151,92,60), and decoding cannot undo
// it because the blending itself changed. The overlay keeps the native colours exactly.

const MAX_COLOURS = 160;   // an indexed sprite's own palette can run past 100
const DEFAULT_PALETTE = 'pinoc/townswoman453/palette-453.json';

const VERTEX = `#version 300 es
void main() {
  vec2 p = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2));
  gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
}`;

const FRAGMENT = `#version 300 es
precision highp float;
uniform sampler2D uSource;
uniform int uMode;            // 0 native/renorm, 1 sharpen (CAS), 2 pixel blocks, 3 unsharp mask, 4 expand blocks
uniform float uAmount;        // unsharp amount
uniform float uPeak;          // CAS lobe weight, -0.125 .. -0.2
uniform int uBlock;           // pixel block size
uniform int uHeight;          // original frame height for top-aligned block expansion
uniform float uRenorm;        // >0.5: interior alpha renormalization (Option 2B) over uBgColor
uniform vec3 uBgColor;
uniform vec3 uPalette[${MAX_COLOURS}];
uniform int uCount;
out vec4 outColor;

vec4 tap4(ivec2 p, ivec2 size) { return texelFetch(uSource, clamp(p, ivec2(0), size - ivec2(1)), 0); }
vec3 tap(ivec2 p, ivec2 size) {
  vec4 s = tap4(p, size);
  if (uRenorm < 0.5) return s.rgb;
  float a = s.a;
  float aMin = a;
  for (int dy = -1; dy <= 1; dy++)
    for (int dx = -1; dx <= 1; dx++)
      aMin = min(aMin, tap4(p + ivec2(dx, dy), size).a);
  float interior = smoothstep(0.12, 0.45, aMin);
  float outA = mix(a, 1.0, interior);
  vec3 surf = a > 1e-3 ? clamp(s.rgb / a, 0.0, 1.0) : vec3(0.0);
  return surf * outA + uBgColor * (1.0 - outA);
}

void main() {
  ivec2 size = textureSize(uSource, 0);
  ivec2 p = ivec2(gl_FragCoord.xy);
  if (uMode == 4) {
    int row = (uHeight - 1 - p.y) / uBlock;
    outColor = vec4(tap(ivec2(p.x / uBlock, size.y - 1 - row), size), 1.0);
    return;
  }
  if (uMode == 1) {
    vec3 a = tap(p + ivec2(0, -1), size), b = tap(p + ivec2(-1, 0), size), c = tap(p, size);
    vec3 d = tap(p + ivec2(1, 0), size), e = tap(p + ivec2(0, 1), size);
    float mn = min(a.g, min(b.g, min(c.g, min(d.g, e.g))));
    float mx = max(a.g, max(b.g, max(c.g, max(d.g, e.g))));
    float w = sqrt(max(min(1.0 - mx, mn), 0.0) / max(mx, 1e-4)) * uPeak;
    outColor = vec4(clamp((w * (a + b + d + e) + c) / (4.0 * w + 1.0), 0.0, 1.0), 1.0);
    return;
  }
  if (uMode == 3) {
    const float k[5] = float[5](0.0625, 0.25, 0.375, 0.25, 0.0625);   // binomial, sigma ~1.2 px
    vec3 blur = vec3(0.0);
    for (int y = 0; y < 5; y++) for (int x = 0; x < 5; x++) blur += k[x] * k[y] * tap(p + ivec2(x - 2, y - 2), size);
    vec3 c = tap(p, size);
    outColor = vec4(clamp(c + uAmount * (c - blur), 0.0, 1.0), 1.0);
    return;
  }
  if (uMode == 2) {
    // One output texel per block, aligned to the top-left as before.
    // The last (partial) block samples clamped edges of the original frame.
    int rows = (size.y + uBlock - 1) / uBlock;
    ivec2 origin = ivec2(p.x * uBlock, size.y - 1 - (rows - 1 - p.y) * uBlock);
    vec3 sum = vec3(0.0); float n = 0.0;
    for (int y = 0; y < 16; y++) {
      if (y >= uBlock) break;
      for (int x = 0; x < 16; x++) {
        if (x >= uBlock) break;
        sum += tap(origin + ivec2(x, -y), size); n += 1.0;
      }
    }
    vec3 c = sum / n, best = c; float bestD = 1e9;
    for (int i = 0; i < ${MAX_COLOURS}; i++) {
      if (i >= uCount) break;
      vec3 d = c - uPalette[i];
      float dist = dot(d * d, vec3(2.0, 4.0, 3.0));   // weighted RGB, closer to perceived difference
      if (dist < bestD) { bestD = dist; best = uPalette[i]; }
    }
    outColor = vec4(best, 1.0);
    return;
  }
  outColor = vec4(tap(p, size), 1.0);
}`;

function compile(gl, type, source) {
  const shader = gl.createShader(type);
  gl.shaderSource(shader, source); gl.compileShader(shader);
  if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(shader));
  return shader;
}

function createOverlay(scene, embedded) {
  const source = scene.app.graphicsDevice.canvas;
  const canvas = document.createElement('canvas');
  canvas.id = 'finish-overlay';
  Object.assign(canvas.style, { position: embedded ? 'absolute' : 'fixed', pointerEvents: 'none', display: 'none' });
  if (embedded) Object.assign(canvas.style, { inset: '0', width: '100%', height: '100%' });
  const gl = canvas.getContext('webgl2', { antialias: false, alpha: false, premultipliedAlpha: false });
  if (!gl) throw new Error('The splat finish needs a second WebGL2 canvas.');
  const program = gl.createProgram();
  for (const [type, source] of [[gl.VERTEX_SHADER, VERTEX], [gl.FRAGMENT_SHADER, FRAGMENT]]) {
    const shader = compile(gl, type, source);
    gl.attachShader(program, shader);
    gl.deleteShader(shader);
  }
  gl.linkProgram(program);
  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(program));
  const makeTexture = () => {
    const texture = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, texture);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    return texture;
  };
  const texture = makeTexture();
  let tileTexture, tileTarget, tileWidth, tileHeight;
  const u = Object.fromEntries(['uSource', 'uMode', 'uAmount', 'uPeak', 'uBlock', 'uHeight', 'uRenorm', 'uBgColor', 'uPalette[0]', 'uCount']
    .map(name => [name, gl.getUniformLocation(program, name)]));
  const overlay = { canvas, spec: null, palette: new Float32Array(MAX_COLOURS * 3), count: 0 };
  let rendered = false;
  const didRender = () => { rendered = true; };
  const copy = () => {
    if (!rendered) return;
    rendered = false;
    if (!overlay.spec || (overlay.spec.kind === 'native' && !overlay.spec.renorm)) return;
    if (!embedded) {
      const rect = source.getBoundingClientRect();
      Object.assign(canvas.style, { left: `${rect.left}px`, top: `${rect.top}px`, width: `${rect.width}px`, height: `${rect.height}px` });
    }
    if (canvas.width !== source.width || canvas.height !== source.height) { canvas.width = source.width; canvas.height = source.height; }
    gl.viewport(0, 0, canvas.width, canvas.height);
    gl.bindTexture(gl.TEXTURE_2D, texture);
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, true);
    gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, false);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, source);
    gl.useProgram(program);
    gl.uniform1i(u.uSource, 0);
    gl.uniform1i(u.uMode, { native: 0, sharpen: 1, pixel: 2, unsharp: 3 }[overlay.spec.kind] ?? 0);
    gl.uniform1f(u.uAmount, overlay.spec.amount ?? 0);
    gl.uniform1f(u.uPeak, overlay.peak ?? -0.125);
    gl.uniform1f(u.uRenorm, overlay.spec.renorm ? 1 : 0);
    gl.uniform3f(u.uBgColor, 0.055, 0.065, 0.09);
    const block = Math.max(1, Math.min(16, Math.round(overlay.spec.scale ?? 1)));
    gl.uniform1i(u.uBlock, block);
    gl.uniform3fv(u['uPalette[0]'], overlay.palette);
    gl.uniform1i(u.uCount, overlay.count);
    if (overlay.spec.kind === 'pixel') {
      const width = Math.ceil(canvas.width / block), height = Math.ceil(canvas.height / block);
      if (!tileTexture) {
        tileTexture = makeTexture();
        tileTarget = gl.createFramebuffer();
      }
      gl.bindFramebuffer(gl.FRAMEBUFFER, tileTarget);
      if (width !== tileWidth || height !== tileHeight) {
        tileWidth = width; tileHeight = height;
        gl.bindTexture(gl.TEXTURE_2D, tileTexture);
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, width, height, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
        gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tileTexture, 0);
      }
      gl.bindTexture(gl.TEXTURE_2D, texture);
      gl.viewport(0, 0, width, height);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      gl.viewport(0, 0, canvas.width, canvas.height);
      gl.bindTexture(gl.TEXTURE_2D, tileTexture);
      gl.uniform1i(u.uMode, 4);
      gl.uniform1f(u.uRenorm, 0);
      gl.uniform1i(u.uHeight, canvas.height);
    }
    gl.drawArrays(gl.TRIANGLES, 0, 3);
  };
  scene.app.on('postrender', didRender);
  scene.app.on('frameend', copy);
  source.insertAdjacentElement('afterend', canvas);
  overlay.dispose = () => {
    scene.app.off('postrender', didRender);
    scene.app.off('frameend', copy);
    gl.deleteTexture(texture);
    if (tileTexture) gl.deleteTexture(tileTexture);
    if (tileTarget) gl.deleteFramebuffer(tileTarget);
    gl.deleteProgram(program);
    gl.getExtension('WEBGL_lose_context')?.loseContext();
    canvas.remove();
  };
  return overlay;
}

/** Parse URL flags into a finish spec. */
export function finishFromQuery(qs) {
  if (qs.get('pixel')) return { kind: 'pixel', scale: Number(qs.get('pixel')), palette: qs.get('palette') ?? DEFAULT_PALETTE };
  if (qs.get('sharpen')) return { kind: 'sharpen', sharpness: Number(qs.get('sharpen')) };
  if (qs.get('unsharp')) return { kind: 'unsharp', amount: Number(qs.get('unsharp')) };
  return { kind: 'native' };
}

/** Parse 'native' | 'sharpen:S' | 'unsharp:A' | 'pixel:N' | 'pixel:N:nopalette' into a finish spec. */
export function finishFromText(text) {
  const [kind, value, extra] = String(text || 'native').split(':');
  if (kind === 'pixel') return { kind, scale: Number(value), palette: extra === 'nopalette' ? '0' : DEFAULT_PALETTE };
  if (kind === 'sharpen') return { kind, sharpness: Number(value) };
  if (kind === 'unsharp') return { kind, amount: Number(value) };
  return { kind: 'native' };
}

export function finishLabel(spec) {
  if (!spec) return 'native';
  if (spec.kind === 'pixel') return `pixel ${spec.scale}${spec.palette === '0' ? ' (no palette)' : ' + palette'}`;
  if (spec.kind === 'sharpen') return `CAS sharpen ${spec.sharpness}`;
  if (spec.kind === 'unsharp') return `unsharp ${spec.amount}`;
  return 'native';
}

/** Install a finish (or none) on the scene; `state` keeps the overlay between calls. */
export async function applyFinish(scene, spec, state = {}, { embedded = false, signal } = {}) {
  let palette;
  if (spec.kind === 'pixel' && spec.palette && spec.palette !== '0') {
    const response = await fetch(spec.palette, { signal });
    if (!response.ok) throw new Error(`Palette returned ${response.status}.`);
    palette = await response.json();
  }
  if (signal?.aborted) return state;
  if ((spec.kind !== 'native' || spec.renorm) && !state.overlay) state.overlay = createOverlay(scene, embedded);
  const overlay = state.overlay;
  if (overlay) {
    overlay.count = 0;
    if (palette) {
      const colours = palette.colours.concat(palette.extra ?? []).slice(0, MAX_COLOURS);
      overlay.palette.fill(0);
      colours.forEach((hex, i) => {
        const v = parseInt(hex.replace('#', ''), 16);
        overlay.palette.set([(v >> 16 & 255) / 255, (v >> 8 & 255) / 255, (v & 255) / 255], i * 3);
      });
      overlay.count = colours.length;
      state.paletteSize = { painting: palette.colours.length, extra: (palette.extra ?? []).length };
    }
    // PlayCanvas maps sharpness 0..1 to a negative lobe weight of -0.125..-0.2.
    overlay.peak = spec.kind === 'sharpen' ? -0.125 - 0.075 * Math.min(Math.max(spec.sharpness, 0), 1) : -0.125;
    overlay.spec = spec;
    overlay.canvas.style.display = (spec.kind === 'native' && !spec.renorm) ? 'none' : 'block';
  }
  state.spec = spec;
  return state;
}

export function disposeFinish(state) {
  state.overlay?.dispose();
  state.overlay = null;
}
