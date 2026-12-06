#!/usr/bin/env node
/**
 * Rusty Human (`parahuman`) -> Puppet Studio VDTM Proxy Bridge.
 *
 * Runs headlessly via `node --import tsx` using `rusty-human`'s installed packages
 * (zero Blender, zero GPU required). Consumes a `rusty-human` MPFB preset + optional
 * parameter/stance overrides, bakes posed 8-weight geometry via `snapshot(human, true)`,
 * solidifies `DoubleSide` thin shells for single-sided backface culling (`wgpu::Face::Back`),
 * emits canonical-space `proxy.glb` + `parametric_parts.json` with exact 4-part semantic
 * triangle tags (`0=body, 1=head, 2=hand_r, 3=hand_l`), 16 canonical joints, and 6 analytic
 * sockets ready for `puppet-studio orbit vdtm-proxy --refine-only` and `vdtm-export`.
 *
 * Usage (from rusty-human root or with NODE_PATH):
 *   node --import tsx /home/agent/dev/puppet-studio/scripts/rusty_human_proxy.ts \
 *     --preset mpfb-wayfarer --pose portrait --quality medium --surface styled \
 *     --set frame.height=1.72 --set outfit.armor=plate \
 *     --out proxy.glb --parts-out parametric_parts.json
 */
import fs from 'node:fs';
import path from 'node:path';
import readline from 'node:readline';
import { pathToFileURL } from 'node:url';

const RUSTY_HUMAN_DIR = path.resolve(
  process.env.RUSTY_HUMAN_DIR || '/home/agent/dev/experiments/rusty-human',
);

async function main() {
const coreMod = await import(pathToFileURL(path.join(RUSTY_HUMAN_DIR, 'src/core/index.ts')).href);
const surfMod = await import(pathToFileURL(path.join(RUSTY_HUMAN_DIR, 'authoring/orbit/surface.ts')).href);
const threeMod = await import(
  pathToFileURL(path.join(RUSTY_HUMAN_DIR, 'node_modules/three/build/three.module.js')).href,
);

const { createHuman, presetParams, PARAM_BY_ID, PORTRAIT_STANCE } = coreMod;
const { snapshot, stancePose } = surfMod;
const { DoubleSide, SkinnedMesh, Vector3 } = threeMod;

const args = process.argv.slice(2);

if (args.includes('--serve')) {
  const rl = readline.createInterface({ input: process.stdin, terminal: false });
  let cachedKey = '';
  let cachedHuman: any = null;
  try {
    for await (const line of rl) {
      const trimmed = line.trim();
      if (!trimmed) continue;
      try {
        const req = JSON.parse(trimmed);
        if (req.cmd === 'quit') break;
        const pName = typeof req.preset === 'string' && req.preset ? req.preset : 'mpfb-wayfarer';
        const qMode = (req.quality === 'medium' ? 'medium' : 'low') as 'low' | 'medium';
        const sMode = (req.surface || 'styled') as 'stick' | 'mannequin' | 'blockout' | 'styled';
        const pMap: Record<string, unknown> = { ...presetParams(pName) };
        if (req.params && typeof req.params === 'object') {
          for (const [k, v] of Object.entries(req.params)) {
            const def = PARAM_BY_ID.get(k);
            if (!def) continue;
            if (def.kind === 'range') {
              const nv = Number(v);
              if (Number.isFinite(nv)) pMap[k] = Math.max(def.min, Math.min(def.max, nv));
            } else {
              pMap[k] = v;
            }
          }
        }
        const key = JSON.stringify([pName, qMode, sMode, pMap]);
        if (!cachedHuman || key !== cachedKey) {
          if (cachedHuman) cachedHuman.dispose();
          cachedHuman = createHuman({
            params: pMap,
            quality: qMode,
            surfaceMode: sMode,
            textures: false,
            seed: 1,
          });
          cachedKey = key;
        }
        const human = cachedHuman;
        if (req.pose && typeof req.pose === 'object') {
          human.setPose(req.pose);
        } else if (typeof req.pose === 'string' && req.pose) {
          human.setPose(req.pose);
        } else {
          human.setPose('portrait');
        }
        human.root.updateMatrixWorld(true);
        const surf = snapshot(human, true);
        const skinMesh = human.meshes['body.skin'];
        const tmpV = new Vector3();
        let px = 0, pz = 0;
        if (skinMesh && skinMesh instanceof SkinnedMesh) {
          const pel = skinMesh.skeleton.bones.find((b: any) => b.name === 'pelvis' || b.name === 'hips');
          if (pel) {
            pel.getWorldPosition(tmpV);
            px = tmpV.x;
            pz = tmpV.z;
          }
        }
        const nV = surf.points.length / 3;
        let minY = Infinity, maxY = -Infinity;
        for (let i = 1; i < surf.points.length; i += 3) {
          const y = surf.points[i];
          if (y < minY) minY = y;
          if (y > maxY) maxY = y;
        }
        const vBuf = new Float32Array(surf.points.length);
        for (let i = 0; i < surf.points.length; i += 3) {
          vBuf[i] = surf.points[i] - px;
          vBuf[i + 1] = surf.points[i + 1] - minY;
          vBuf[i + 2] = surf.points[i + 2] - pz;
        }
        const fBuf = new Uint32Array(surf.faces);
        process.stdout.write(
          JSON.stringify({
            ok: true,
            n_v: nV,
            n_f: fBuf.length / 3,
            height_m: Number((maxY - minY).toFixed(4)),
            verts_b64: Buffer.from(vBuf.buffer).toString('base64'),
            faces_b64: Buffer.from(fBuf.buffer).toString('base64'),
          }) + '\n',
        );
      } catch (err) {
        process.stdout.write(
          JSON.stringify({ ok: false, error: err instanceof Error ? err.message : String(err) }) + '\n',
        );
      }
    }
  } finally {
    if (cachedHuman) cachedHuman.dispose();
  }
  return;
}

function getArg(flag: string, fallback: string | null = null): string | null {
  const i = args.indexOf(flag);
  return i >= 0 && i + 1 < args.length ? args[i + 1] : fallback;
}
function getAllArgs(flag: string): string[] {
  const out: string[] = [];
  for (let i = 0; i < args.length - 1; i++) {
    if (args[i] === flag) out.push(args[i + 1]);
  }
  return out;
}

const hasArg = (flag: string): boolean => args.indexOf(flag) >= 0;
const paramsPath = getArg('--params', null);
const mannequinPath = getArg('--mannequin', null);
const paramsDoc: Record<string, any> | null =
  paramsPath && fs.existsSync(paramsPath) ? JSON.parse(fs.readFileSync(paramsPath, 'utf8')) : null;

const preset = hasArg('--preset')
  ? getArg('--preset', 'mpfb-wayfarer')!
  : (typeof paramsDoc?.preset === 'string' && paramsDoc.preset ? paramsDoc.preset : 'mpfb-wayfarer');
const poseArg = hasArg('--pose') ? getArg('--pose', 'portrait')! : null;
const poseName = poseArg ?? (typeof paramsDoc?.pose === 'string' && paramsDoc.pose ? paramsDoc.pose : 'portrait');
const poseSpecFromDoc: Record<string, any> | null =
  !poseArg && paramsDoc?.pose && typeof paramsDoc.pose === 'object' ? paramsDoc.pose : null;
const quality = (
  hasArg('--quality')
    ? getArg('--quality', 'medium') || 'medium'
    : (paramsDoc?.quality === 'low' || paramsDoc?.quality === 'medium' ? paramsDoc.quality : 'medium')
) as 'low' | 'medium';
const surfaceMode = (
  hasArg('--surface')
    ? getArg('--surface', 'styled') || 'styled'
    : (typeof paramsDoc?.proxy_surface === 'string' && paramsDoc.proxy_surface
      ? paramsDoc.proxy_surface
      : (typeof paramsDoc?.surface_mode === 'string' && paramsDoc.surface_mode ? paramsDoc.surface_mode : 'styled'))
) as 'stick' | 'mannequin' | 'blockout' | 'styled';
const outPath = getArg('--out', null);
const partsOut = getArg('--parts-out', null);
const solidify = !args.includes('--no-solidify');
const setArgs = getAllArgs('--set');

// 1. Assemble parameters & stance/pose overrides
const params: Record<string, unknown> = { ...presetParams(preset) };
let stanceOverrides: Record<string, number> | null = null;

if (mannequinPath && fs.existsSync(mannequinPath)) {
  const mq = JSON.parse(fs.readFileSync(mannequinPath, 'utf8'));
  if (typeof mq.height_m === 'number' && Number.isFinite(mq.height_m)) {
    params['frame.height'] = mq.height_m;
  }
}

if (paramsDoc) {
  const rawParams = paramsDoc.params || paramsDoc.sliders || paramsDoc;
  if (rawParams && typeof rawParams === 'object') {
    for (const [k, v] of Object.entries(rawParams)) {
      if (k.startsWith('stance.')) {
        stanceOverrides = stanceOverrides || {};
        stanceOverrides[k.slice(7)] = Number(v);
      } else if (PARAM_BY_ID.has(k)) {
        const def = PARAM_BY_ID.get(k);
        if (def?.kind === 'range') {
          const nv = Number(v);
          if (Number.isFinite(nv)) params[k] = Math.max(def.min, Math.min(def.max, nv));
        } else {
          params[k] = v;
        }
      }
    }
  }
  if (paramsDoc.stance && typeof paramsDoc.stance === 'object') {
    stanceOverrides = { ...(stanceOverrides || {}), ...paramsDoc.stance };
  }
}

for (const item of setArgs) {
  for (const tok of item.split(',')) {
    const trimmed = tok.trim();
    if (!trimmed) continue;
    const eq = trimmed.indexOf('=');
    if (eq < 0) throw new Error(`Invalid --set entry "${trimmed}" (expected key=value)`);
    const k = trimmed.slice(0, eq).trim();
    const rawV = trimmed.slice(eq + 1).trim();
    if (k.startsWith('stance.')) {
      stanceOverrides = stanceOverrides || {};
      const nv = Number(rawV);
      if (!Number.isFinite(nv)) throw new Error(`Stance parameter ${k} must be numeric, got "${rawV}"`);
      stanceOverrides[k.slice(7)] = nv;
      continue;
    }
    const def = PARAM_BY_ID.get(k);
    if (!def) {
      throw new Error(`Unknown rusty-human parameter "${k}". Run \`pnpm docs:handles\` in rusty-human to list valid keys.`);
    }
    if (def.kind === 'range') {
      const nv = Number(rawV);
      if (!Number.isFinite(nv)) throw new Error(`Parameter ${k} must be numeric, got "${rawV}"`);
      params[k] = Math.max(def.min, Math.min(def.max, nv));
    } else {
      params[k] = rawV;
    }
  }
}

const t0 = performance.now();
const human = createHuman({
  params,
  quality,
  surfaceMode,
  textures: false,
  seed: 1,
});

try {
  if (stanceOverrides) {
    const basePortrait = poseSpecFromDoc?.portrait && typeof poseSpecFromDoc.portrait === 'object'
      ? poseSpecFromDoc.portrait
      : {};
    human.setPose(stancePose({ ...PORTRAIT_STANCE, profile: 'portrait', ...basePortrait, ...stanceOverrides }));
  } else if (poseSpecFromDoc) {
    human.setPose(poseSpecFromDoc);
  } else {
    human.setPose(poseName);
  }
  human.root.updateMatrixWorld(true);

  // 2. Capture exact 8-weight posed surface via rusty-human's official snapshot()
  const surf = snapshot(human, true);

  // 3. Extract canonical 16 joints from the live posed skeleton (prefer body.skin's 123-bone MPFB rig)
  const skinMesh = human.meshes['body.skin'];
  const boneMap = new Map<string, [number, number, number]>();
  const tmpV = new Vector3();

  if (skinMesh && skinMesh instanceof SkinnedMesh) {
    for (const b of skinMesh.skeleton.bones) {
      b.getWorldPosition(tmpV);
      boneMap.set(b.name, [tmpV.x, tmpV.y, tmpV.z]);
    }
  }
  for (const [bn, b] of human.skeleton.bones.entries()) {
    if (!boneMap.has(bn)) {
      b.getWorldPosition(tmpV);
      boneMap.set(bn, [tmpV.x, tmpV.y, tmpV.z]);
    }
  }

  const pickBone = (...names: string[]): [number, number, number] => {
    for (const n of names) {
      const hit = boneMap.get(n);
      if (hit) return [...hit];
    }
    throw new Error(`Missing required bone (tried: ${names.join(', ')})`);
  };

  // Compute global grounding & horizontal centering offset: center (x,z) on pelvis, floor soles at y = 0.000
  const rawPelvis = pickBone('pelvis', 'hips');
  let minY = Infinity;
  let maxY = -Infinity;
  for (let i = 1; i < surf.points.length; i += 3) {
    const y = surf.points[i];
    if (y < minY) minY = y;
    if (y > maxY) maxY = y;
  }
  const shift: [number, number, number] = [-rawPelvis[0], -minY, -rawPelvis[2]];
  const applyShift = (p: [number, number, number]): [number, number, number] => [
    p[0] + shift[0],
    p[1] + shift[1],
    p[2] + shift[2],
  ];

  const neckPos = applyShift(pickBone('neck_01', 'neck'));
  const headPivot = applyShift(pickBone('head'));
  // puppet-studio's `head` joint is the cranium center (~8.2 cm above & ~2.2 cm forward of atlas pivot)
  const headCenter: [number, number, number] = [headPivot[0], headPivot[1] + 0.082, headPivot[2] + 0.022];

  const joints: Record<string, [number, number, number]> = {
    head: headCenter,
    neck: neckPos,
    r_shoulder: applyShift(pickBone('upperarm_r', 'upperarm.R')),
    r_elbow: applyShift(pickBone('lowerarm_r', 'forearm.R')),
    r_wrist: applyShift(pickBone('hand_r', 'hand.R')),
    l_shoulder: applyShift(pickBone('upperarm_l', 'upperarm.L')),
    l_elbow: applyShift(pickBone('lowerarm_l', 'forearm.L')),
    l_wrist: applyShift(pickBone('hand_l', 'hand.L')),
    r_hip: applyShift(pickBone('thigh_r', 'thigh.R')),
    r_knee: applyShift(pickBone('calf_r', 'shin.R')),
    r_ankle: applyShift(pickBone('foot_r', 'foot.R')),
    r_toe: applyShift(pickBone('ball_r', 'toe.R')),
    l_hip: applyShift(pickBone('thigh_l', 'thigh.L')),
    l_knee: applyShift(pickBone('calf_l', 'shin.L')),
    l_ankle: applyShift(pickBone('foot_l', 'foot.L')),
    l_toe: applyShift(pickBone('ball_l', 'toe.L')),
  };

  // Classify every vertex on `body.skin` into semantic part {0=body, 1=head, 2=hand_r, 3=hand_l}
  // using all 8 skin weights (skinIndex/skinWeight + JOINTS_1/WEIGHTS_1)!
  function classifySkinVertices(mesh: any, start: number, count: number): Uint8Array {
    const out = new Uint8Array(count);
    const g = mesh.geometry;
    const bones = mesh.skeleton?.bones || [];
    const roleByBone = new Uint8Array(bones.length); // 0=body, 1=head, 2=hand_r, 3=hand_l
    for (let bi = 0; bi < bones.length; bi++) {
      const n = String(bones[bi].name || '').toLowerCase();
      if (n === 'head' || n === 'neck_01' || n === 'neck' || n === 'h_neckfront' || n === 'h_neckback') {
        roleByBone[bi] = 1;
      } else if (n === 'hand_r' || n === 'hand.r' || /^(index|middle|ring|pinky|thumb)_\d+_r$/.test(n) || /^(index|middle|ring|pinky|thumb)\.\d+\.r$/.test(n)) {
        roleByBone[bi] = 2;
      } else if (n === 'hand_l' || n === 'hand.l' || /^(index|middle|ring|pinky|thumb)_\d+_l$/.test(n) || /^(index|middle|ring|pinky|thumb)\.\d+\.l$/.test(n)) {
        roleByBone[bi] = 3;
      }
    }
    const si0 = g.getAttribute('skinIndex');
    const sw0 = g.getAttribute('skinWeight');
    const si1 = g.getAttribute('JOINTS_1');
    const sw1 = g.getAttribute('WEIGHTS_1');
    if (!si0 || !sw0) return out;

    const wRole = new Float32Array(4);
    // Forearm unit vectors so low-LOD long forearm triangles never bleed into hand_r/hand_l
    const faR = [joints.r_wrist[0] - joints.r_elbow[0], joints.r_wrist[1] - joints.r_elbow[1], joints.r_wrist[2] - joints.r_elbow[2]];
    const faRL = Math.hypot(faR[0], faR[1], faR[2]) || 1;
    faR[0] /= faRL; faR[1] /= faRL; faR[2] /= faRL;
    const faL = [joints.l_wrist[0] - joints.l_elbow[0], joints.l_wrist[1] - joints.l_elbow[1], joints.l_wrist[2] - joints.l_elbow[2]];
    const faLL = Math.hypot(faL[0], faL[1], faL[2]) || 1;
    faL[0] /= faLL; faL[1] /= faLL; faL[2] /= faLL;

    for (let i = 0; i < count; i++) {
      wRole.fill(0);
      for (let k = 0; k < 4; k++) {
        const w = sw0.getComponent(i, k);
        if (w > 0) wRole[roleByBone[si0.getComponent(i, k)] ?? 0] += w;
      }
      if (si1 && sw1) {
        for (let k = 0; k < 4; k++) {
          const w = sw1.getComponent(i, k);
          if (w > 0) wRole[roleByBone[si1.getComponent(i, k)] ?? 0] += w;
        }
      }
      const vx = surf.points[(start + i) * 3] + shift[0];
      const vy = surf.points[(start + i) * 3 + 1] + shift[1];
      const vz = surf.points[(start + i) * 3 + 2] + shift[2];
      const dR = (vx - joints.r_wrist[0]) * faR[0] + (vy - joints.r_wrist[1]) * faR[1] + (vz - joints.r_wrist[2]) * faR[2];
      const dL = (vx - joints.l_wrist[0]) * faL[0] + (vy - joints.l_wrist[1]) * faL[1] + (vz - joints.l_wrist[2]) * faL[2];
      // Check hand first (strictly distal of wrist - 1.5cm), then head+neck down to collar line
      if (wRole[2] >= 0.45 && dR >= -0.015) out[i] = 2;
      else if (wRole[3] >= 0.45 && dL >= -0.015) out[i] = 3;
      else if (wRole[1] >= 0.35 && vy >= neckPos[1] - 0.045) out[i] = 1;
      else out[i] = 0;
    }
    return out;
  }

  // 4. Build final centered, single-sided-safe vertex/triangle buffers + per-triangle part IDs
  const outPos: number[] = [];
  const outNorm: number[] = [];
  const outTris: [number, number, number][] = [];
  const triPartIds: number[] = [];

  // Map surface.faces slices back to each part cleanly
  let faceCursor = 0;
  for (const part of surf.parts) {
    const mesh = part.mesh;
    const g = mesh.geometry;
    const nIdx = g.index ? g.index.count : part.count;
    const fStart = faceCursor;
    faceCursor += nIdx;
    const name = String(mesh.name || '');

    // Skip tiny hidden inner eyeball disks (iris/pupil sit inside sclera & add ~1k unneeded verts)
    if (/^(iris|pupil)\./.test(name)) continue;

    const mat = Array.isArray(mesh.material) ? mesh.material[0] : mesh.material;
    const isDoubleSide = Boolean(solidify && mat?.side === DoubleSide);

    let skinVertRoles: Uint8Array | null = null;
    let fixedPartId = 0;
    if (name === 'body.skin') {
      skinVertRoles = classifySkinVertices(mesh, part.start, part.count);
    } else if (/^(hair\.|wig$|sclera\.|brow\.|body\.head$|body\.neck$)/.test(name)) {
      fixedPartId = 1;
    } else if (name === 'body.hand.R') {
      fixedPartId = 2;
    } else if (name === 'body.hand.L') {
      fixedPartId = 3;
    } else {
      fixedPartId = 0;
    }

    // Weld duplicate UV-seam vertices within 0.1 mm inside this mesh part so body.skin is 100% watertight
    // across wrists, forearms, neck, and legs (zero UV-seam tears during skeletal animation!).
    const vBase = outPos.length / 3;
    const localToGlobal = new Int32Array(part.count);
    const weldMap = new Map<string, number>();
    const weldNormX: number[] = [];
    const weldNormY: number[] = [];
    const weldNormZ: number[] = [];
    let uniqueCount = 0;

    for (let i = 0; i < part.count; i++) {
      const si = (part.start + i) * 3;
      const px = surf.points[si] + shift[0];
      const py = surf.points[si + 1] + shift[1];
      const pz = surf.points[si + 2] + shift[2];
      const nx = surf.normals[si], ny = surf.normals[si + 1], nz = surf.normals[si + 2];
      const key = `${Math.round(px * 1e4)},${Math.round(py * 1e4)},${Math.round(pz * 1e4)}`;
      let wid = weldMap.get(key);
      if (wid === undefined) {
        wid = uniqueCount++;
        weldMap.set(key, wid);
        outPos.push(px, py, pz);
        weldNormX.push(nx);
        weldNormY.push(ny);
        weldNormZ.push(nz);
      } else {
        weldNormX[wid] += nx;
        weldNormY[wid] += ny;
        weldNormZ[wid] += nz;
      }
      localToGlobal[i] = vBase + wid;
    }
    for (let w = 0; w < uniqueCount; w++) {
      const len = Math.hypot(weldNormX[w], weldNormY[w], weldNormZ[w]) || 1;
      outNorm.push(weldNormX[w] / len, weldNormY[w] / len, weldNormZ[w] / len);
    }

    const triRoles: number[] = [];
    for (let t = fStart; t < fStart + nIdx; t += 3) {
      const la = surf.faces[t] - part.start;
      const lb = surf.faces[t + 1] - part.start;
      const lc = surf.faces[t + 2] - part.start;
      const ga = localToGlobal[la];
      const gb = localToGlobal[lb];
      const gc = localToGlobal[lc];
      if (ga === gb || gb === gc || gc === ga) continue;
      let pid = fixedPartId;
      if (skinVertRoles) {
        const ra = skinVertRoles[la], rb = skinVertRoles[lb], rc = skinVertRoles[lc];
        if (ra === 2 || rb === 2 || rc === 2) {
          pid = (ra === 2 ? 1 : 0) + (rb === 2 ? 1 : 0) + (rc === 2 ? 1 : 0) >= 2 ? 2 : 0;
        } else if (ra === 3 || rb === 3 || rc === 3) {
          pid = (ra === 3 ? 1 : 0) + (rb === 3 ? 1 : 0) + (rc === 3 ? 1 : 0) >= 2 ? 3 : 0;
        } else if ((ra === 1 ? 1 : 0) + (rb === 1 ? 1 : 0) + (rc === 1 ? 1 : 0) >= 2) {
          pid = 1;
        } else {
          pid = 0;
        }
      }
      outTris.push([ga, gb, gc]);
      triPartIds.push(pid);
      triRoles.push(pid);
    }

    // Solidify DoubleSide thin shells with a -1.5 mm reversed inner wall (for single-sided backface culling)
    // Skip solidifying hair.eyebrows or tiny decals, and keep total verts strictly <= 64,500 (u16 safe!)
    const canSolidify =
      isDoubleSide &&
      name !== 'hair.eyebrows' &&
      (outPos.length / 3) + uniqueCount < 64500;
    if (canSolidify) {
      const innerBase = outPos.length / 3;
      const inset = 0.0015;
      for (let w = 0; w < uniqueCount; w++) {
        const gi = (vBase + w) * 3;
        const nx = outNorm[gi], ny = outNorm[gi + 1], nz = outNorm[gi + 2];
        outPos.push(
          outPos[gi] - nx * inset,
          outPos[gi + 1] - ny * inset,
          outPos[gi + 2] - nz * inset,
        );
        outNorm.push(-nx, -ny, -nz);
      }
      let ti = 0;
      for (let t = fStart; t < fStart + nIdx; t += 3) {
        const ga = localToGlobal[surf.faces[t] - part.start];
        const gb = localToGlobal[surf.faces[t + 1] - part.start];
        const gc = localToGlobal[surf.faces[t + 2] - part.start];
        if (ga === gb || gb === gc || gc === ga) continue;
        outTris.push([innerBase + (ga - vBase), innerBase + (gc - vBase), innerBase + (gb - vBase)]); // reversed winding!
        triPartIds.push(triRoles[ti++]);
      }
    }
  }

  const nV = outPos.length / 3;
  if (nV > 65535) {
    throw new Error(`Exported vertex count ${nV} exceeds .rvdtm u16 limit (65535). Try --quality low or --no-solidify.`);
  }

  // 5. Analytic 6 sockets derived directly from live posed bones!
  const midR = boneMap.has('middle_01_r') ? applyShift(boneMap.get('middle_01_r')!) : null;
  const midL = boneMap.has('middle_01_l') ? applyShift(boneMap.get('middle_01_l')!) : null;
  const lerp3 = (a: [number, number, number], b: [number, number, number], t: number): [number, number, number] => [
    a[0] + (b[0] - a[0]) * t,
    a[1] + (b[1] - a[1]) * t,
    a[2] + (b[2] - a[2]) * t,
  ];
  const weaponR: [number, number, number] = midR
    ? lerp3(joints.r_wrist, midR, 0.72)
    : lerp3(joints.r_elbow, joints.r_wrist, 1.24);
  const weaponL: [number, number, number] = midL
    ? lerp3(joints.l_wrist, midL, 0.72)
    : lerp3(joints.l_elbow, joints.l_wrist, 1.24);

  const pelvisC: [number, number, number] = [
    0.5 * (joints.r_hip[0] + joints.l_hip[0]),
    0.5 * (joints.r_hip[1] + joints.l_hip[1]),
    0.5 * (joints.r_hip[2] + joints.l_hip[2]),
  ];
  const backAttach: [number, number, number] = [
    pelvisC[0],
    pelvisC[1] + 0.72 * (joints.neck[1] - pelvisC[1]),
    pelvisC[2] - 0.135,
  ];

  const sockets = [
    { name: 'weapon_l', bone_index: 7, rest_pos: weaponL, rest_dir: [0, 1, 0] },
    { name: 'weapon_r', bone_index: 5, rest_pos: weaponR, rest_dir: [0, 1, 0] },
    { name: 'head_attach', bone_index: 3, rest_pos: [headCenter[0], headCenter[1] + 0.028, headCenter[2] + 0.004], rest_dir: [0, 1, 0] },
    { name: 'shoulder_r', bone_index: 4, rest_pos: joints.r_shoulder, rest_dir: [0, 1, 0] },
    { name: 'shoulder_l', bone_index: 6, rest_pos: joints.l_shoulder, rest_dir: [0, 1, 0] },
    { name: 'back_attach', bone_index: 2, rest_pos: backAttach, rest_dir: [0, 1, 0] },
  ];

  // 6. Write binary GLB (unwelded, preserving 1:1 triangle order with tri_part_ids)
  if (outPath) {
    const posArr = new Float32Array(outPos);
    const normArr = new Float32Array(outNorm);
    const idxArr = new Uint32Array(outTris.length * 3);
    const min = [Infinity, Infinity, Infinity];
    const max = [-Infinity, -Infinity, -Infinity];
    for (let i = 0; i < nV; i++) {
      const x = posArr[i * 3], y = posArr[i * 3 + 1], z = posArr[i * 3 + 2];
      if (x < min[0]) min[0] = x; if (y < min[1]) min[1] = y; if (z < min[2]) min[2] = z;
      if (x > max[0]) max[0] = x; if (y > max[1]) max[1] = y; if (z > max[2]) max[2] = z;
    }
    for (let t = 0; t < outTris.length; t++) {
      idxArr[t * 3] = outTris[t][0];
      idxArr[t * 3 + 1] = outTris[t][1];
      idxArr[t * 3 + 2] = outTris[t][2];
    }
    const posBuf = Buffer.from(posArr.buffer);
    const normBuf = Buffer.from(normArr.buffer);
    const idxBuf = Buffer.from(idxArr.buffer);
    const binLen = posBuf.length + normBuf.length + idxBuf.length;
    const padBin = (4 - (binLen % 4)) % 4;
    const binChunk = Buffer.concat([posBuf, normBuf, idxBuf, Buffer.alloc(padBin)]);

    const gltf = {
      asset: { version: '2.0', generator: 'puppet-studio rusty_human_proxy' },
      scene: 0,
      scenes: [{ nodes: [0] }],
      nodes: [{ mesh: 0, name: `RustyHuman_${preset}` }],
      meshes: [{
        name: `RustyHuman_${preset}`,
        primitives: [{ attributes: { POSITION: 0, NORMAL: 1 }, indices: 2, mode: 4 }],
      }],
      buffers: [{ byteLength: binChunk.length }],
      bufferViews: [
        { buffer: 0, byteOffset: 0, byteLength: posBuf.length, target: 34962 },
        { buffer: 0, byteOffset: posBuf.length, byteLength: normBuf.length, target: 34962 },
        { buffer: 0, byteOffset: posBuf.length + normBuf.length, byteLength: idxBuf.length, target: 34963 },
      ],
      accessors: [
        { bufferView: 0, componentType: 5126, count: nV, type: 'VEC3', min, max },
        { bufferView: 1, componentType: 5126, count: nV, type: 'VEC3' },
        { bufferView: 2, componentType: 5125, count: idxArr.length, type: 'SCALAR' },
      ],
    };
    const jsonRaw = Buffer.from(JSON.stringify(gltf), 'utf8');
    const padJson = (4 - (jsonRaw.length % 4)) % 4;
    const jsonChunk = Buffer.concat([jsonRaw, Buffer.alloc(padJson, 0x20)]);
    const totalLen = 12 + 8 + jsonChunk.length + 8 + binChunk.length;
    const hdr = Buffer.alloc(12);
    hdr.writeUInt32LE(0x46546C67, 0);
    hdr.writeUInt32LE(2, 4);
    hdr.writeUInt32LE(totalLen, 8);
    const jh = Buffer.alloc(8);
    jh.writeUInt32LE(jsonChunk.length, 0);
    jh.writeUInt32LE(0x4E4F534A, 4);
    const bh = Buffer.alloc(8);
    bh.writeUInt32LE(binChunk.length, 0);
    bh.writeUInt32LE(0x004E4942, 4);
    fs.mkdirSync(path.dirname(outPath), { recursive: true });
    fs.writeFileSync(outPath, Buffer.concat([hdr, jh, jsonChunk, bh, binChunk]));
  }

  // 7. Write parametric_parts.json (100% compatible with puppet_studio/orbit_vdtm.py!)
  const partCounts = [0, 0, 0, 0];
  for (const pid of triPartIds) partCounts[pid]++;

  if (partsOut) {
    fs.mkdirSync(path.dirname(partsOut), { recursive: true });
    fs.writeFileSync(
      partsOut,
      JSON.stringify(
        {
          spec: 'parametric-humanoid-parts/1',
          backend: 'rusty-human',
          unified_body: true,
          preset,
          quality,
          surfaceMode,
          pose: stanceOverrides ? { profile: 'portrait', ...stanceOverrides } : (poseSpecFromDoc ?? poseName),
          part_names: ['body', 'head', 'hand_r', 'hand_l'],
          tri_part_ids: triPartIds,
          joints,
          sockets,
          sliders: {
            ...params,
            hand_scale: Number((Number(params['frame.height'] || 1.72) / 1.72).toFixed(4)),
          },
          verts: nV,
          tris: outTris.length,
          height_m: Number((maxY - minY).toFixed(4)),
        },
        null,
        2,
      ) + '\n',
    );
  }

  const ms = Math.round((performance.now() - t0) * 10) / 10;
  console.log(
    JSON.stringify({
      status: 'ok',
      backend: 'rusty-human',
      preset,
      quality,
      surfaceMode,
      verts: nV,
      tris: outTris.length,
      part_tris: {
        body: partCounts[0],
        head: partCounts[1],
        hand_r: partCounts[2],
        hand_l: partCounts[3],
      },
      height_m: Number((maxY - minY).toFixed(4)),
      out: outPath,
      parts_out: partsOut,
      ms,
    }),
  );
} finally {
  human.dispose();
}
}

main().catch((err) => {
  console.error(err instanceof Error ? err.message : String(err));
  process.exit(1);
});
