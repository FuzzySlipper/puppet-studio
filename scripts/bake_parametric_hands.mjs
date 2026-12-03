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
const { buildHands, poseHands, defaults, digits } = handMod;

const baseRecipe = recipePath
  ? (JSON.parse(fs.readFileSync(recipePath, 'utf8')).handRecipe || JSON.parse(fs.readFileSync(recipePath, 'utf8')))
  : {
      ...structuredClone(defaults),
      // Heroic fantasy adventurer baseline (meatier palm, knuckles, wrist & digit girth than slender default)
      palmLength: 98,
      palmWidth: 92,
      palmDepth: 34,
      wristWidth: 64,
      girth: {
        thumb: 23.5,
        index: 20.8,
        middle: 21.4,
        ring: 19.6,
        little: 17.0,
      },
    };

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

  const baked = new T.BufferGeometry();
  baked.setAttribute('position', new T.BufferAttribute(outPos, 3));
  baked.setIndex(index.clone());
  baked.computeVertexNormals();
  const normAttr = baked.getAttribute('normal');

  const matId = new Uint8Array(n);
  const idxArr = index.array;
  for (const g of geom.groups) {
    const end = g.start + g.count;
    for (let t = g.start; t < end; t++) {
      const vi = idxArr[t];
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

/**
 * Pose a genuinely clenched anatomical fist matching real hand mechanics:
 *   - All 4 fingers flex ~88-96 deg at MCP, ~106-114 deg at PIP, ~70-78 deg at DIP
 *     so the fingertips tuck solidly into the palm with zero hollow C-gap.
 *   - Fingers adduct tightly together (no inter-finger gaps).
 *   - Thumb opposes strongly across the palm and presses cleanly over the index & middle phalanges.
 */
function poseTightFist(hands) {
  const rad = T.MathUtils.degToRad;
  const qYaw = new T.Quaternion();
  const qRoll = new T.Quaternion();
  // [MCP, PIP, DIP] degrees per finger (index, middle, ring, little)
  const fingerAngles = [
    [96, 118, 82], // index
    [98, 120, 82], // middle
    [100, 120, 82], // ring
    [102, 118, 78], // little
  ];
  const fingerAdduct = [-6.5, -1.5, 4.0, 12.0];

  for (const rig of hands.rigs) {
    const s = rig.side; // +1 right, -1 left
    for (let fi = 0; fi < 4; fi++) {
      const b0 = 4 + fi * 3;
      const [a0, a1, a2] = fingerAngles[fi];
      [a0, a1, a2].forEach((deg, j) => {
        const bone = rig.bones[b0 + j];
        bone.quaternion.setFromAxisAngle(rig.axes[b0 + j], -rad(deg));
        if (j === 0) {
          qYaw.setFromAxisAngle(new T.Vector3(0, 0, s), rad(fingerAdduct[fi]));
          bone.quaternion.premultiply(qYaw);
        }
      });
    }

    // Thumb (bones 1=CMC, 2=MCP, 3=IP):
    // Keep CMC raised up along index side, roll gently forward (-Z) over the curled fingers,
    // and lay MCP/IP flush across the index & middle middle-phalanges (matching reference photo).
    rig.bones[1].quaternion.setFromAxisAngle(rig.axes[1], -rad(8));
    qRoll.setFromAxisAngle(new T.Vector3(0, 1, 0), -s * rad(34));
    rig.bones[1].quaternion.premultiply(qRoll);
    qYaw.setFromAxisAngle(new T.Vector3(0, 0, s), -rad(28));
    rig.bones[1].quaternion.premultiply(qYaw);

    // MCP: lay smoothly across the folded index finger toward the middle finger
    rig.bones[2].quaternion.setFromAxisAngle(rig.axes[2], -rad(22));
    qYaw.setFromAxisAngle(new T.Vector3(0, 0, s), -rad(34));
    rig.bones[2].quaternion.premultiply(qYaw);

    // IP: gentle press flush onto the middle finger (no downward hook!)
    rig.bones[3].quaternion.setFromAxisAngle(rig.axes[3], -rad(14));
  }
  hands.group.updateMatrixWorld(true);
}

const payload = {
  source: 'asset-pipeline/tools/parametric-hands',
  skin_back_png: path.join(srcDir, 'skin-back.png'),
  skin_palm_png: path.join(srcDir, 'skin-palm.png'),
  parts: {},
};

// 1. Tight clenched fist
{
  const rec = structuredClone(baseRecipe);
  rec.spread = 0.02;
  rec.thumbAngle = 36;
  for (const sideName of ['right', 'left']) {
    const hands = buildHands(rec, sideName, null);
    poseTightFist(hands);
    const shortSide = sideName === 'right' ? 'r' : 'l';
    payload.parts[`fist_${shortSide}`] = bakeSkinnedMesh(hands.rigs[0].mesh);
  }
}

// 2. Relaxed palm-inward open hand
{
  const rec = structuredClone(baseRecipe);
  rec.spread = 0.16;
  rec.thumbAngle = 38;
  for (const sideName of ['right', 'left']) {
    const hands = buildHands(rec, sideName, null);
    poseHands(hands, 0.28);
    const shortSide = sideName === 'right' ? 'r' : 'l';
    payload.parts[`open_${shortSide}`] = bakeSkinnedMesh(hands.rigs[0].mesh);
  }
}

fs.writeFileSync(outPath, JSON.stringify(payload));
for (const [k, v] of Object.entries(payload.parts)) {
  console.log(`${k}: verts=${v.positions.length / 3}, tris=${v.indices.length / 3}`);
}
console.log(`Wrote ${outPath}`);
