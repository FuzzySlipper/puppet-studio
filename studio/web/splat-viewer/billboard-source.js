async function fetchJson(url, signal) {
  const response = await fetch(url, { signal });
  if (!response.ok) throw new Error(`${new URL(url).pathname.split('/').pop()} returned ${response.status}.`);
  return response.json();
}

export const BILLBOARD_CHARACTER_MEDIA_TYPE = 'application/vnd.asset-pipeline.bbsplat-character+json';
export const BBBIN_MAGIC = 0x50534242; // "BBSP" little-endian
export const BBBIN_VERSION = 1;
export const BBBIN_HEADER_BYTES = 32;
export const BBBIN_RECORD_BYTES = 48;

export const isBillboardSplat = member =>
  member?.mediaType === BILLBOARD_CHARACTER_MEDIA_TYPE || /\.bbbin$/i.test(member?.path ?? '');

const clamp = (value, min, max, fallback) => {
  const n = Number(value ?? fallback);
  return Number.isFinite(n) ? Math.max(min, Math.min(max, n)) : fallback;
};

/** Parse a compact .bbbin binary buffer into flat typed arrays ready for WebGL2 rendering. */
export function parseBillboardBinary(buffer) {
  const bytes = buffer instanceof Uint8Array ? buffer : new Uint8Array(buffer);
  if (bytes.byteLength < BBBIN_HEADER_BYTES) {
    throw new Error(`Billboard binary is truncated (${bytes.byteLength} bytes).`);
  }
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const magic = view.getUint32(0, true);
  if (magic !== BBBIN_MAGIC) {
    throw new Error('Invalid billboard binary header (expected BBSP).');
  }
  const version = view.getUint32(4, true);
  if (version !== BBBIN_VERSION) {
    throw new Error(`Unsupported billboard binary version ${version}.`);
  }
  const count = view.getUint32(8, true);
  const tilePx = view.getUint32(12, true);
  const atlasW = view.getUint32(16, true);
  const atlasH = view.getUint32(20, true);
  const flags = view.getUint32(24, true);
  const jointNamesLen = view.getUint32(28, true);

  if (!count || !tilePx || !atlasW || !atlasH) {
    throw new Error('Billboard binary has zero count or atlas dimensions.');
  }
  if (jointNamesLen % 4 !== 0) {
    throw new Error('Billboard binary joint-name header is not 4-byte aligned.');
  }
  const recordsOffset = BBBIN_HEADER_BYTES + jointNamesLen;
  const expectedBytes = recordsOffset + count * BBBIN_RECORD_BYTES;
  if (bytes.byteLength !== expectedBytes) {
    throw new Error(`Billboard binary size mismatch: got ${bytes.byteLength}, expected ${expectedBytes}.`);
  }

  let jointNames = [];
  if (jointNamesLen > 0) {
    const rawNames = new TextDecoder().decode(bytes.subarray(BBBIN_HEADER_BYTES, recordsOffset));
    const parsed = JSON.parse(rawNames);
    if (!Array.isArray(parsed) || !parsed.every(n => typeof n === 'string')) {
      throw new Error('Billboard binary joint names must be a JSON string array.');
    }
    jointNames = parsed;
  }

  const xyz = new Float32Array(count * 3);
  const tu = new Float32Array(count * 3);
  const tv = new Float32Array(count * 3);
  const tileOrigins = new Float32Array(count * 2);
  const bones = new Uint8Array(count * 4);
  const weights = new Float32Array(count * 4);

  let minX = Infinity, minY = Infinity, minZ = Infinity;
  let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;

  for (let i = 0; i < count; i++) {
    const off = recordsOffset + i * BBBIN_RECORD_BYTES;
    const o3 = i * 3;
    const o2 = i * 2;
    const o4 = i * 4;

    const cx = view.getFloat32(off, true);
    const cy = view.getFloat32(off + 4, true);
    const cz = view.getFloat32(off + 8, true);
    const ux = view.getFloat32(off + 12, true);
    const uy = view.getFloat32(off + 16, true);
    const uz = view.getFloat32(off + 20, true);
    const vx = view.getFloat32(off + 24, true);
    const vy = view.getFloat32(off + 28, true);
    const vz = view.getFloat32(off + 32, true);

    xyz[o3] = cx; xyz[o3 + 1] = cy; xyz[o3 + 2] = cz;
    tu[o3] = ux; tu[o3 + 1] = uy; tu[o3 + 2] = uz;
    tv[o3] = vx; tv[o3 + 1] = vy; tv[o3 + 2] = vz;

    const ex = Math.abs(ux) + Math.abs(vx);
    const ey = Math.abs(uy) + Math.abs(vy);
    const ez = Math.abs(uz) + Math.abs(vz);
    if (cx - ex < minX) minX = cx - ex;
    if (cy - ey < minY) minY = cy - ey;
    if (cz - ez < minZ) minZ = cz - ez;
    if (cx + ex > maxX) maxX = cx + ex;
    if (cy + ey > maxY) maxY = cy + ey;
    if (cz + ez > maxZ) maxZ = cz + ez;

    tileOrigins[o2] = view.getUint16(off + 36, true);
    tileOrigins[o2 + 1] = view.getUint16(off + 38, true);

    bones[o4] = view.getUint8(off + 40);
    bones[o4 + 1] = view.getUint8(off + 41);
    bones[o4 + 2] = view.getUint8(off + 42);
    bones[o4 + 3] = view.getUint8(off + 43);

    const w0 = view.getUint8(off + 44);
    const w1 = view.getUint8(off + 45);
    const w2 = view.getUint8(off + 46);
    const w3 = view.getUint8(off + 47);
    const sum = w0 + w1 + w2 + w3;
    if (sum > 0) {
      const inv = 1 / sum;
      weights[o4] = w0 * inv;
      weights[o4 + 1] = w1 * inv;
      weights[o4 + 2] = w2 * inv;
      weights[o4 + 3] = w3 * inv;
    } else {
      weights[o4] = 1;
    }
  }

  return {
    count,
    tilePx,
    atlasW,
    atlasH,
    hasSkinning: (flags & 1) !== 0,
    jointNames,
    xyz,
    tu,
    tv,
    tileOrigins,
    bones,
    weights,
    bounds: { min: [minX, minY, minZ], max: [maxX, maxY, maxZ] },
  };
}

/** Allocate reusable scratch arrays for zero-GC depth sorting. */
export function createSortScratch(count) {
  return {
    keys: new Uint32Array(count),
    tmpOrder: new Uint32Array(count),
    counts: new Uint32Array(256),
    f32: new Float32Array(1),
    u32: null,
  };
}

/**
 * Stable IEEE-754 float32 ascending 4-pass 8-bit LSD radix sort.
 * Writes indices 0..n-1 into `orderOut` ordered from smallest (most negative) to largest depth.
 */
export function sortDepthIndices(depths, orderOut, scratch) {
  const n = depths.length;
  const s = scratch && scratch.keys.length >= n ? scratch : createSortScratch(n);
  const { keys, tmpOrder, counts } = s;
  const depthBits = new Uint32Array(depths.buffer, depths.byteOffset, n);

  for (let i = 0; i < n; i++) {
    const d = depths[i];
    if (d === d) { // finite or +-Inf (not NaN)
      const u = depthBits[i];
      keys[i] = (u & 0x80000000) ? (~u >>> 0) : ((u ^ 0x80000000) >>> 0);
    } else {
      keys[i] = 0;
    }
    orderOut[i] = i;
  }

  let src = orderOut;
  let dst = tmpOrder;
  for (let shift = 0; shift < 32; shift += 8) {
    counts.fill(0);
    for (let i = 0; i < n; i++) {
      counts[(keys[src[i]] >>> shift) & 0xff]++;
    }
    let total = 0;
    for (let b = 0; b < 256; b++) {
      const c = counts[b];
      counts[b] = total;
      total += c;
    }
    for (let i = 0; i < n; i++) {
      const idx = src[i];
      const bucket = (keys[idx] >>> shift) & 0xff;
      dst[counts[bucket]++] = idx;
    }
    const swap = src;
    src = dst;
    dst = swap;
  }
  return orderOut;
}

/** Resolve a billboard character manifest against admitted catalog member URLs. */
export function resolveBillboardSource(manifest, uri, members) {
  const resolve = (path, extensions) => {
    if (typeof path !== 'string') return null;
    const lower = path.toLowerCase();
    const list = Array.isArray(extensions) ? extensions : [extensions];
    if (!list.some(ext => lower.endsWith(ext))) return null;
    const resolved = new URL(path, uri).href;
    return members.has(resolved) ? resolved : null;
  };
  const atlasExts = ['.png', '.webp'];
  const entries = value => value && typeof value === 'object' ? Object.entries(value) : [];

  const issues = [];
  const rig = manifest?.rig == null ? null : resolve(manifest.rig, '.glb');
  if (manifest?.rig != null && !rig) {
    throw new Error('The billboard character manifest must name a published rig GLB.');
  }
  const sharedCore = manifest?.core == null ? null : resolve(manifest.core, '.glb');
  if (manifest?.core != null && !sharedCore) {
    issues.push('The inset core mesh is missing.');
  }

  const variants = {};
  for (const [id, entry] of entries(manifest?.variants)) {
    const vBody = resolve(entry?.body, '.bbbin');
    const vAtlas = resolve(entry?.atlas, atlasExts);
    if (!vBody || !vAtlas) {
      issues.push(`Variant "${id}" is missing its .bbbin or atlas image.`);
      continue;
    }
    let vCore = sharedCore;
    if (entry?.core === null) {
      vCore = null;
    } else if (entry?.core != null) {
      vCore = resolve(entry.core, '.glb');
      if (!vCore) issues.push(`Variant "${id}" inset core mesh is missing.`);
    }
    variants[id] = {
      id,
      label: typeof entry.label === 'string' && entry.label ? entry.label : id,
      body: vBody,
      atlas: vAtlas,
      core: vCore,
    };
  }

  const topBody = resolve(manifest?.body, '.bbbin');
  const topAtlas = resolve(manifest?.atlas, atlasExts);
  if (!Object.keys(variants).length) {
    if (!topBody || !topAtlas) {
      throw new Error('The billboard character manifest must name a published .bbbin body and atlas PNG/WebP.');
    }
    variants.default = {
      id: 'default',
      label: typeof manifest?.label === 'string' && manifest.label ? manifest.label : 'Default',
      body: topBody,
      atlas: topAtlas,
      core: sharedCore,
    };
  }

  const variantIds = Object.keys(variants);
  const defaultVariant = [manifest?.defaultVariant, variantIds.find(id => variants[id].body === topBody)]
    .find(id => id && Object.hasOwn(variants, id)) ?? variantIds[0];

  const clips = {};
  for (const [id, clip] of entries(manifest?.clips)) {
    const file = resolve(clip?.file, '.glb');
    if (!file || id === 'rest') {
      issues.push(`Clip "${id}" has no playable GLB member.`);
      continue;
    }
    if (!rig || file !== rig) {
      issues.push(`Clip "${id}" must come from the character rig GLB.`);
      continue;
    }
    clips[id] = { ...clip, file };
  }

  const palettes = {};
  for (const [id, path] of entries(manifest?.palettes)) {
    const file = resolve(path, '.json');
    if (file) palettes[id] = file;
    else issues.push(`Palette "${id}" is missing.`);
  }

  return {
    ...manifest,
    kind: 'bbsplat',
    body: variants[defaultVariant].body,
    atlas: variants[defaultVariant].atlas,
    core: variants[defaultVariant].core,
    rig,
    variants,
    defaultVariant,
    clips,
    palettes,
    issues,
  };
}

export async function loadBillboardSource(asset, member, url, signal) {
  const uri = url(member.uri);
  const declared = member.mediaType === BILLBOARD_CHARACTER_MEDIA_TYPE;
  const members = new Set(asset.artifacts.map(m => url(m.uri)));
  const descriptor = declared ? member : asset.artifacts.find(m => m.mediaType === BILLBOARD_CHARACTER_MEDIA_TYPE);

  if (descriptor) {
    const manifestUri = url(descriptor.uri);
    const manifest = await fetchJson(manifestUri, signal);
    const source = resolveBillboardSource(manifest, manifestUri, members);
    if (declared) return source;
    const matchedVariant = Object.values(source.variants).find(v => v.body === uri);
    if (matchedVariant) {
      return {
        ...source,
        body: matchedVariant.body,
        atlas: matchedVariant.atlas,
        core: matchedVariant.core,
        defaultVariant: matchedVariant.id,
      };
    }
  }

  // Fallback for a bare .bbbin member without a character manifest: match sibling atlas PNG/WebP.
  const stem = member.path?.replace(/\.bbbin$/i, '') ?? '';
  const atlasMember = asset.artifacts.find(m =>
    m.path === `${stem}-atlas.png` || m.path === `${stem}-atlas.webp` ||
    m.path === `${stem}.png` || /atlas.*\.(png|webp)$/i.test(m.path ?? ''));
  if (!atlasMember) {
    throw new Error('Standalone .bbbin member needs a matching atlas PNG/WebP or billboard manifest.');
  }
  const atlasUri = url(atlasMember.uri);
  return {
    kind: 'bbsplat',
    body: uri,
    atlas: atlasUri,
    core: null,
    rig: null,
    variants: { default: { id: 'default', label: member.id || 'Billboards', body: uri, atlas: atlasUri, core: null } },
    defaultVariant: 'default',
    clips: {},
    palettes: {},
    issues: [],
  };
}

export function billboardDefaults(source, link = {}) {
  const variant = [link.variant, source.defaultVariant].find(id => id && Object.hasOwn(source.variants, id))
    ?? Object.keys(source.variants)[0];
  const active = source.variants[variant];
  const clip = [link.clip, source.defaultClip].find(id => id === 'rest' || Object.hasOwn(source.clips, id))
    ?? Object.keys(source.clips)[0] ?? 'rest';
  const speed = [Number(link.speed), Number(source.defaultSpeed)].find(n => n >= 0.1 && n <= 4) ?? 1;
  const opacityOpts = active?.core ? ['off', 'core', 'core-depth', 'core-inspect'] : ['off'];
  const opacity = [link.opacity, source.defaultOpacity].find(id => opacityOpts.includes(id)) ?? 'off';
  const wire = link.wire == null ? source.defaultWire === true : link.wire === '1';
  const bgOpts = ['dark', 'mid', 'light'];
  const bg = [link.bg, source.defaultBg].find(id => bgOpts.includes(id)) ?? 'dark';
  return {
    variant,
    clip,
    opacity,
    wire,
    bg,
    finish: link.finish ?? source.defaultFinish ?? 'native',
    loop: link.loop == null ? source.defaultLoop !== false : link.loop !== '0',
    speed,
    pose: link.pose == null ? null : clamp(link.pose, 0, 1, 0),
  };
}
