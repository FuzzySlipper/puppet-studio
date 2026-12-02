import { BILLBOARD_CHARACTER_MEDIA_TYPE, isBillboardSplat } from './billboard-source.js';

export { BILLBOARD_CHARACTER_MEDIA_TYPE, isBillboardSplat };
export const CHARACTER_MEDIA_TYPE = 'application/vnd.viggle.splat-character+json';
export const SPLAT_LINK_KEYS = ['clip', 'layer', 'variant', 'finish', 'opacity', 'wire', 'bg', 'rootMotion', 'speed', 'loop', 'pose', 'camera'];
export const isSplat = member => member?.mediaType === CHARACTER_MEDIA_TYPE || /\.vsplat$/i.test(member?.path ?? '') || isBillboardSplat(member);

export async function fetchJson(url, signal) {
  const response = await fetch(url, { signal });
  if (!response.ok) throw new Error(`${new URL(url).pathname.split('/').pop()} returned ${response.status}.`);
  return response.json();
}

export async function loadSplatSource(asset, member, url, signal) {
  const uri = url(member.uri);
  const declared = member.mediaType === CHARACTER_MEDIA_TYPE;
  const bare = { body: uri, clips: {}, layers: {}, palettes: {}, issues: [] };
  const descriptor = declared ? member : asset.artifacts.find(m => m.mediaType === CHARACTER_MEDIA_TYPE);
  if (!descriptor) return bare;
  let usesCustomRig = false;
  try {
    const manifestUri = url(descriptor.uri);
    const manifest = await fetchJson(manifestUri, signal);
    usesCustomRig = manifest?.rig != null;
    const source = resolveSplatSource(manifest, manifestUri, new Set(asset.artifacts.map(m => url(m.uri))));
    if (declared) return source;
    const forBody = bodyUri => ({
      ...source, body: bodyUri,
      normals: source.normalsByBody?.[bodyUri] ?? (bodyUri === source.body ? source.normals : null),
    });
    if (Object.values(source.variants).includes(uri)) return forBody(uri);
    // A declared body or merged variant can use the same clips without a
    // second garment. Other raw members (e.g. the cloak alone) open at rest.
    if (source.body === uri || Object.values(source.merged).includes(uri))
      return { ...forBody(uri), layers: {}, defaultLayer: 'off', under: source.body === uri ? source.under : null };
    return bare;
  } catch (error) {
    if (declared || usesCustomRig || signal?.aborted) throw error;
    return { ...bare, issues: [`Character clips unavailable: ${error.message}`] };
  }
}

// The manifest names siblings in the publication; resolve to the catalog's
// admitted URLs so an incomplete set cannot borrow files from another run.
export function resolveSplatSource(manifest, uri, members) {
  const resolve = (path, extension) => {
    if (typeof path !== 'string' || !path.toLowerCase().endsWith(extension)) return null;
    const resolved = new URL(path, uri).href;
    return members.has(resolved) ? resolved : null;
  };
  const body = resolve(manifest?.body, '.vsplat');
  if (!body) throw new Error('The character manifest must name a published .vsplat body.');
  const rig = manifest.rig == null ? null : resolve(manifest.rig, '.glb');
  if (manifest.rig != null && !rig) throw new Error('The character manifest must name a published rig GLB.');
  const issues = [];
  const entries = value => value && typeof value === 'object' ? Object.entries(value) : [];
  const clips = {}, layers = {}, palettes = {}, merged = {}, variants = {};
  for (const [id, clip] of entries(manifest.clips)) {
    const file = resolve(clip?.file, '.glb');
    if (!file || id === 'rest') { issues.push(`Clip "${id}" has no playable GLB member.`); continue; }
    if (rig && file !== rig) { issues.push(`Clip "${id}" must come from the custom rig GLB.`); continue; }
    clips[id] = { ...clip, file };
  }
  for (const [name, layer] of entries(manifest.layers)) {
    for (const [mode, path] of entries(layer?.modes)) {
      const file = resolve(path, '.vsplat'), chain = mode === 'chain' ? resolve(layer.chain, '.json') : null;
      if (!file || (mode === 'chain' && !chain)) { issues.push(`Layer "${name}:${mode}" is incomplete.`); continue; }
      layers[`${name}:${mode}`] = { name, mode, file, chain, isDefault: layer.default === mode, covers: layer.covers === true };
    }
  }
  for (const [id, path] of entries(manifest.palettes)) {
    const file = resolve(path, '.json');
    if (file) palettes[id] = file;
    else issues.push(`Palette "${id}" is missing.`);
  }
  for (const [id, path] of entries(manifest.merged)) {
    const file = resolve(path, '.vsplat');
    if (file) merged[id] = file;
  }
  for (const [id, path] of entries(manifest.variants)) {
    const file = resolve(path, '.vsplat');
    if (file) variants[id] = file;
  }
  // "under" is the part of the body a covering layer hides (layer_rig.py --cover): shown while no such layer is on.
  const under = manifest.under == null ? null : resolve(manifest.under, '.vsplat');
  if (manifest.under != null && !under) issues.push('The covered body part is missing.');
  // Optional render-side opacity aids: an inset matte core GLB (Option 2A) and/or per-splat outward normals .bin (Option 2B).
  const core = manifest.core == null ? null : resolve(manifest.core, '.glb');
  if (manifest.core != null && !core) issues.push('The inset core mesh is missing.');
  const normalsByBody = {};
  let normals = null;
  if (typeof manifest.normals === 'string') {
    normals = resolve(manifest.normals, '.bin');
    if (!normals) issues.push('The splat normals file is missing.');
    else normalsByBody[body] = normals;
  } else if (manifest.normals && typeof manifest.normals === 'object') {
    for (const [bodyPath, normPath] of Object.entries(manifest.normals)) {
      const bUrl = resolve(bodyPath, '.vsplat'), nUrl = resolve(normPath, '.bin');
      if (bUrl && nUrl) normalsByBody[bUrl] = nUrl;
      else issues.push(`Normals entry for "${bodyPath}" is incomplete.`);
    }
    normals = normalsByBody[body] ?? null;
  }
  return { ...manifest, body, rig, clips, layers, palettes, merged, variants, under, core, normals, normalsByBody, issues };
}

const clamp = (value, min, max, fallback) => {
  const n = Number(value ?? fallback);
  return Number.isFinite(n) ? Math.max(min, Math.min(max, n)) : fallback;
};

export function splatFinish(value, palettes) {
  const [kind, setting, palette] = String(value ?? 'native').split(':');
  if (kind === 'pixel') {
    const scale = Math.round(clamp(setting, 1, 16, 5));
    const name = palette === 'nopalette' || palette === '0' ? 'nopalette'
      : (Object.hasOwn(palettes, palette) ? palette : Object.keys(palettes)[0] ?? 'nopalette');
    return { value: `pixel:${scale}:${name}`, spec: { kind, scale, palette: name === 'nopalette' ? '0' : palettes[name] } };
  }
  if (kind === 'sharpen') {
    const sharpness = clamp(setting, 0, 1, 1);
    return { value: `sharpen:${sharpness}`, spec: { kind, sharpness } };
  }
  return { value: 'native', spec: { kind: 'native' } };
}

export function splatDefaults(source, link) {
  const { clips, layers } = source;
  const clip = [link.clip, source.defaultClip].find(id => id === 'rest' || Object.hasOwn(clips, id))
    ?? Object.keys(clips)[0] ?? 'rest';
  const layer = [link.layer, source.defaultLayer].find(id => id === 'off' || Object.hasOwn(layers, id))
    ?? Object.keys(layers).find(id => layers[id].isDefault) ?? Object.keys(layers)[0] ?? 'off';
  const speed = [Number(link.speed), Number(source.defaultSpeed)].find(n => n >= 0.1 && n <= 4) ?? 1;
  const opacityOpts = [
    'off',
    ...(source.core ? ['core', 'core-depth', 'core-inspect'] : []),
    ...(source.normals ? ['backface'] : []),
  ];
  const opacity = [link.opacity, source.defaultOpacity].find(id => opacityOpts.includes(id)) ?? 'off';
  return { clip, layer, finish: link.finish ?? source.defaultFinish, opacity,
    rootMotion: link.rootMotion == null ? source.defaultRootMotion === true : link.rootMotion === '1',
    loop: link.loop == null ? source.defaultLoop !== false : link.loop !== '0', speed,
    pose: link.pose == null ? null : clamp(link.pose, 0, 1, 0) };
}
