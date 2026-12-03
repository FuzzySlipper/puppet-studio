#!/usr/bin/env node
/**
 * Bake posed canonical right/left parametric hands (`fist` and `open`) from
 * `asset-pipeline/tools/parametric-hands/hand.js` into a compact JSON/binary bundle
 * consumed by `puppet_studio/hand_parts.py` (converted to `assets/parametric_hands.npz`).
 *
 * Usage:
 *   node scripts/bake_parametric_hands.mjs [--src /path/to/tools/parametric-hands] [--recipe hands.json] [--out /tmp/phands.json]
 */
import fs from 'node:fs';
import path from 'node:path';
import { pathToFileURL } from 'node:url';

const args = process.argv.slice(2);
function getArg(flag, fallback) {
  const i = args.indexOf(flag);
  return i >= 0 && i + 1 < args.length ? args[i + 1] : fallback;
}

const srcDir = path.resolve(getArg('--src', '/home/agent/dev/asset-pipeline/tools/parametric-hands'));
const recipePath = getArg('--recipe', null);
const outPath = path.resolve(getArg('--out', '/tmp/parametric_hands_raw.json'));

const threeMod = await import(pathToFileURL(path.join(srcDir, 'node_modules/three/build/three.module.js')).href);
const handMod = await import(pathToFileURL(path.join(srcDir, 'hand.js')).href);
const T = threeMod;
const { buildHands, poseHands, defaults } = handMod;

const baseRecipe = recipePath
  ? (JSON.parse(fs.readFileSync(recipePath, 'utf8')).handRecipe || JSON.parse(fs.readFileSync(recipePath, 'utf8')))
  : structuredClone(defaults);

// Evaluate exact linear-blend-skinned world positions for a posed Three.js SkinnedMesh
function bakeSkinnedMesh(mesh) {
  mesh.updateMatrixWorld(true);
  mesh.skeleton.update();
  const geom = mesh.geometry;
  const posAttr = geom.getAttribute('position');
  const uvAttr = geom.getAttribute('uv');
  const colAttr = geom.getAttribute('color');
  const siAttr = geom.getAttribute('skinIndex');
  const swAttr = geom.getAttribute('skinWeight');
  const index = geom.getIndex();
  const n = posAttr.count;

  // Build bone matrices = bone.matrixWorld * boneInverses[i]
  const skel = mesh.skeleton;
  const mats = skel.bones.map((b, i) => new T.Matrix4().multiplyMatrices(b.matrixWorld, skel.boneInverses[i]));

  const outPos = new Float32Array(n * 3);
  const v = new T.Vector3();
  const tmp = new T.Vector3();
  const acc = new T.Vector3();
  for (let i = 0; i < n; i++) {
    v.fromBufferAttribute(posAttr, i);
    acc.set(0, 0, 0);
    for (let k = 0; k < 4; k++) {
      const w = swAttr.getComponent(i, k);
      if (w <= 0) continue;
      const bi = siAttr.getComponent(i, k);
      tmp.copy(v).applyMatrix4(mats[bi]);
      acc.addScaledVector(tmp, w);
    }
    outPos[i * 3] = acc.x;
    outPos[i * 3 + 1] = acc.y;
    outPos[i * 3 + 2] = acc.z;
  }

  // Recompute smooth vertex normals on the posed surface
  const baked = new T.BufferGeometry();
  baked.setAttribute('position', new T.BufferAttribute(outPos, 3));
  baked.setIndex(index.clone());
  baked.computeVertexNormals();
  const normAttr = baked.getAttribute('normal');

  // Map each vertex to its primary material group (0=skin/back, 1=nail, 2=freeEdge, 3=palm)
  const matId = new Uint8Array(n);
  const idxArr = index.array;
  for (const g of geom.groups) {
    const end = g.start + g.count;
    for (let t = g.start; t < end; t++) {
      const vi = idxArr[t];
      // Prioritize nail/freeEdge over skin/palm on shared cuticle border vertices
      if (g.materialIndex === 1 || g.materialIndex === 2 || matId[vi] === 0) {
        matId[vi] = g.materialIndex;
      }
    }
  }

  return {
    positions: Array.from(outPos, x => Math.round(x * 1e5) / 1e5),
    normals: Array.from(normAttr.array, x => Math.round(x * 1e4) / 1e4),
    uvs: Array.from(uvAttr.array, x => Math.round(x * 1e4) / 1e4),
    colors: Array.from(colAttr.array, x => Math.round(x * 1e4) / 1e4),
    mat_ids: Array.from(matId),
    indices: Array.from(idxArr),
  };
}

// Pose presets tuned for RPG modular character hands:
//   - fist: tight closed fist / weapon grip (spread 0.06, curl 1.05, slightly tighter thumb tuck)
//   - open: relaxed palm-inward hanging hand (spread 0.18, curl 0.26)
const configs = [
  { key: 'fist', spread: 0.06, thumbAngle: 36, curl: 1.06, thumbExtra: 0.18 },
  { key: 'open', spread: 0.18, thumbAngle: 38, curl: 0.26, thumbExtra: 0.0 },
];

const payload = {
  source: 'asset-pipeline/tools/parametric-hands',
  skin_back_png: path.join(srcDir, 'skin-back.png'),
  skin_palm_png: path.join(srcDir, 'skin-palm.png'),
  parts: {},
};

for (const cfg of configs) {
  const rec = structuredClone(baseRecipe);
  rec.spread = cfg.spread;
  rec.thumbAngle = cfg.thumbAngle;
  for (const sideName of ['right', 'left']) {
    const hands = buildHands(rec, sideName, null);
    poseHands(hands, cfg.curl);
    // For closed fist, tuck the thumb slightly further across the curled index/middle fingers
    if (cfg.thumbExtra > 0) {
      const rig = hands.rigs[0];
      const q = new T.Quaternion();
      q.setFromAxisAngle(rig.axes[1], -T.MathUtils.degToRad(18) * cfg.thumbExtra);
      rig.bones[1].quaternion.multiply(q);
      q.setFromAxisAngle(new T.Vector3(0, 0, rig.side), -T.MathUtils.degToRad(24) * cfg.thumbExtra);
      rig.bones[1].quaternion.premultiply(q);
      q.setFromAxisAngle(rig.axes[2], -T.MathUtils.degToRad(22) * cfg.thumbExtra);
      rig.bones[2].quaternion.multiply(q);
      hands.group.updateMatrixWorld(true);
    }
    const mesh = hands.rigs[0].mesh;
    const shortSide = sideName === 'right' ? 'r' : 'l';
    payload.parts[`${cfg.key}_${shortSide}`] = bakeSkinnedMesh(mesh);
  }
}

fs.writeFileSync(outPath, JSON.stringify(payload));
for (const [k, v] of Object.entries(payload.parts)) {
  console.log(`${k}: verts=${v.positions.length / 3}, tris=${v.indices.length / 3}`);
}
console.log(`Wrote ${outPath}`);
