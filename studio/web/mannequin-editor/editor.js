/* Puppet Studio — Interactive Three.js 3D Mannequin & Framing Editor
 * Mirrors studio/puppet_studio/mannequin.py & orbit_guide.py 1:1 (y-up, right-handed, H3 linear depth).
 */
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { TransformControls } from "three/addons/controls/TransformControls.js";

const $ = (id) => document.getElementById(id);

const DEPTH_HALF_RANGE_M = 0.45;

const SKELETON_EDGES = [
  ["head", "neck"],
  ["neck", "r_shoulder"], ["neck", "l_shoulder"],
  ["r_shoulder", "l_shoulder"],
  ["r_shoulder", "r_elbow"], ["r_elbow", "r_wrist"],
  ["l_shoulder", "l_elbow"], ["l_elbow", "l_wrist"],
  ["r_shoulder", "r_hip"], ["l_shoulder", "l_hip"],
  ["r_hip", "l_hip"],
  ["r_hip", "r_knee"], ["r_knee", "r_ankle"], ["r_ankle", "r_toe"],
  ["l_hip", "l_knee"], ["l_knee", "l_ankle"], ["l_ankle", "l_toe"],
];

const PROP_SLIDERS = [
  { key: "chest", label: "Chest", min: 0.05, max: 0.24, step: 0.004 },
  { key: "waist", label: "Waist", min: 0.04, max: 0.20, step: 0.004 },
  { key: "pauldron", label: "Shoulder", min: 0.03, max: 0.16, step: 0.003 },
  { key: "upperarm", label: "Upper Arm", min: 0.02, max: 0.11, step: 0.002 },
  { key: "forearm", label: "Forearm", min: 0.018, max: 0.095, step: 0.002 },
  { key: "thigh", label: "Thigh", min: 0.03, max: 0.15, step: 0.003 },
  { key: "shin", label: "Shin", min: 0.02, max: 0.11, step: 0.002 },
  { key: "head_rx", label: "Head W", min: 0.05, max: 0.20, step: 0.003 },
  { key: "head_ry", label: "Head H", min: 0.06, max: 0.24, step: 0.003 },
];

const params = new URLSearchParams(window.location.search);
const CHAR_ID = params.get("char") || "";

const state = {
  charId: CHAR_ID,
  doc: null,
  gate: null,
  hasScaffold: false,
  presets: [],
  templates: [],
  viewMode: "free", // free | front | side | back | depth
  mirror: true,
  showBones: true,
  showRing: true,
  selectedJoint: null,
  dirty: false,
  undoStack: [],
  framing: { target: new THREE.Vector3(0, 0.85, 0), orthoScale: 2.0, figH: 1.72 },
};

// --- Three.js Scene Setup ---------------------------------------------------------------------

const canvas = $("me-canvas");
const wrap = $("me-canvas-wrap");
const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, preserveDrawingBuffer: true });
renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
renderer.outputColorSpace = THREE.SRGBColorSpace;

const scene = new THREE.Scene();
scene.background = new THREE.Color(0x111622);

const perspCam = new THREE.PerspectiveCamera(38, 1, 0.05, 60);
perspCam.position.set(1.8, 1.55, 2.75);

const orthoCam = new THREE.OrthographicCamera(-1, 1, 1, -1, 0.05, 60);
let activeCam = perspCam;

const orbit = new OrbitControls(perspCam, canvas);
orbit.enableDamping = true;
orbit.dampingFactor = 0.08;
orbit.target.set(0, 0.86, 0);
orbit.update();

const transform = new TransformControls(perspCam, canvas);
transform.setMode("translate");
transform.setSize(0.72);
const transformHelper = typeof transform.getHelper === "function" ? transform.getHelper() : transform;
scene.add(transformHelper);

transform.addEventListener("dragging-changed", (ev) => {
  orbit.enabled = !ev.value;
  if (ev.value) pushUndo();
});

// Lighting matching matte clay look
const hemi = new THREE.HemisphereLight(0xeef4ff, 0x263142, 0.85);
scene.add(hemi);
const keyLight = new THREE.DirectionalLight(0xffffff, 1.15);
keyLight.position.set(2.4, 3.6, 2.6);
scene.add(keyLight);
const fillLight = new THREE.DirectionalLight(0x9fc2ff, 0.5);
fillLight.position.set(-2.5, 1.5, 2.0);
scene.add(fillLight);
const rimLight = new THREE.DirectionalLight(0xa2e6ff, 0.45);
rimLight.position.set(0, 2.0, -3.2);
scene.add(rimLight);

// Ground grid & floor disc (hidden in H3 Depth mode)
const helpersGroup = new THREE.Group();
const grid = new THREE.GridHelper(4.0, 16, 0x33445d, 0x1d2636);
helpersGroup.add(grid);
const axes = new THREE.AxesHelper(0.35);
axes.position.set(-1.6, 0.005, -1.6);
helpersGroup.add(axes);
scene.add(helpersGroup);

// Dynamic scene groups
const bodyGroup = new THREE.Group();
const bonesGroup = new THREE.Group();
const ringGroup = new THREE.Group();
scene.add(bodyGroup);
scene.add(bonesGroup);
scene.add(ringGroup);

// Shared geometries & materials
const sphereGeo = new THREE.SphereGeometry(1, 20, 14);
const jointGeo = new THREE.SphereGeometry(0.026, 16, 12);

const clayMat = new THREE.MeshStandardMaterial({ color: 0xcad2de, roughness: 0.72, metalness: 0.05 });
const extraMat = new THREE.MeshStandardMaterial({ color: 0x5ccfc6, roughness: 0.62, metalness: 0.08 });
const jointMat = new THREE.MeshBasicMaterial({ color: 0xffd24c, depthTest: false });
const jointSelMat = new THREE.MeshBasicMaterial({ color: 0x4ecdc4, depthTest: false });
const boneLineMat = new THREE.LineBasicMaterial({ color: 0xff5a5a, depthTest: false });

// Exact H3 Linear Depth shader: [target - 0.45 .. target + 0.45] along camera view axis -> [40/255 .. 1.0]
const depthUniforms = {
  uTarget: { value: new THREE.Vector3(0, 0.85, 0) },
  uViewDir: { value: new THREE.Vector3(0, 0, 1) },
  uHalfRange: { value: DEPTH_HALF_RANGE_M },
};
const h3DepthMat = new THREE.ShaderMaterial({
  uniforms: depthUniforms,
  vertexShader: `
    varying vec3 vWorldPos;
    void main() {
      vec4 wp = modelMatrix * vec4(position, 1.0);
      vWorldPos = wp.xyz;
      gl_Position = projectionMatrix * viewMatrix * wp;
    }
  `,
  fragmentShader: `
    uniform vec3 uTarget;
    uniform vec3 uViewDir;
    uniform float uHalfRange;
    varying vec3 vWorldPos;
    void main() {
      float zNear = dot(vWorldPos - uTarget, uViewDir);
      float dNorm = clamp((zNear + uHalfRange) / (2.0 * uHalfRange), 0.0, 1.0);
      float v = (40.0 + 215.0 * dNorm) / 255.0;
      gl_FragColor = vec4(v, v, v, 1.0);
    }
  `,
});

const jointHandles = new Map(); // name -> THREE.Mesh
const raycaster = new THREE.Raycaster();
const pointer = new THREE.Vector2();

// --- Geometry Parity with mannequin.py --------------------------------------------------------

function v3(arr) {
  return new THREE.Vector3(arr[0], arr[1], arr[2]);
}

function makeOrthoBasis(azDeg, elDeg) {
  const az = THREE.MathUtils.degToRad(azDeg);
  const el = THREE.MathUtils.degToRad(elDeg);
  const vToCam = new THREE.Vector3(
    Math.cos(el) * Math.sin(az),
    Math.sin(el),
    Math.cos(el) * Math.cos(az),
  ).normalize();
  const worldUp = new THREE.Vector3(0, 1, 0);
  let right = new THREE.Vector3().crossVectors(worldUp, vToCam);
  if (right.lengthSq() < 1e-8) right.set(1, 0, 0);
  else right.normalize();
  const up = new THREE.Vector3().crossVectors(vToCam, right).normalize();
  return { right, up, vToCam };
}

// A five-fingered hand hanging relaxed from the wrist, palm to the body and thumb forward, as
// [a, b, r0, r1] tapered capsules. Mirrors `relaxed_hand_capsules` in orbit_guide.py line for line.
function relaxedHandCapsules(elbow, wrist, sideSign, scale = 1.0, turnDeg = 0.0) {
  const turn = (v, axis, deg) => v.clone().applyAxisAngle(axis.clone().normalize(), (deg * Math.PI) / 180);
  const d = wrist.clone().sub(elbow).normalize();
  const n = new THREE.Vector3(-sideSign, 0, 0);
  n.sub(d.clone().multiplyScalar(n.dot(d))).normalize();
  const c = new THREE.Vector3().crossVectors(n, d);
  // Left and right hands are mirror images, so for one of them this axis is flipped, and every
  // turn about it or about the palm normal flips with it.
  const mirror = c.z >= 0 ? 1 : -1;
  c.multiplyScalar(mirror).normalize();
  if (turnDeg) {
    // Same turn seen from above for both hands: thumbs swing in toward the body, palms back.
    n.applyAxisAngle(d, (turnDeg * sideSign * Math.PI) / 180);
    c.applyAxisAngle(d, (turnDeg * sideSign * Math.PI) / 180);
  }
  const at = (along, across, out = 0) =>
    wrist.clone().add(d.clone().multiplyScalar(along * scale)).add(c.clone().multiplyScalar(across * scale)).add(n.clone().multiplyScalar(out * scale));
  const caps = [];
  const palm = 0.092;
  for (const [off, length, splay] of [[0.030, 0.074, 5.0], [0.010, 0.082, 1.5], [-0.010, 0.076, -2.5], [-0.028, 0.060, -7.0]]) {
    const knuckle = at(palm, off);
    caps.push([at(0.012, off * 0.45), knuckle, 0.0155 * scale, 0.0125 * scale]);
    const fd = turn(turn(d, n, splay * mirror), c, -14.0 * mirror);
    const mid = knuckle.clone().add(fd.clone().multiplyScalar(length * 0.55 * scale));
    caps.push([knuckle, mid, 0.0098 * scale, 0.0086 * scale]);
    caps.push([mid, mid.clone().add(turn(fd, c, -18.0 * mirror).multiplyScalar(length * 0.45 * scale)), 0.0086 * scale, 0.0072 * scale]);
  }
  const base = at(0.028, 0.034);
  const td = d.clone().multiplyScalar(0.72).add(c.clone().multiplyScalar(0.60)).add(n.clone().multiplyScalar(0.25)).normalize();
  const tmid = base.clone().add(td.clone().multiplyScalar(0.038 * scale));
  caps.push([at(0, 0.012), base, 0.016 * scale, 0.014 * scale]);
  caps.push([base, tmid, 0.0125 * scale, 0.011 * scale]);
  caps.push([tmid, tmid.clone().add(turn(td, n, -12.0 * mirror).multiplyScalar(0.030 * scale)), 0.011 * scale, 0.0092 * scale]);
  return caps;
}

function buildPrimitivesFromDoc(doc) {
  const j = {};
  for (const [k, v] of Object.entries(doc.joints || {})) j[k] = v3(v);
  const p = doc.proportions || {};
  const hands = doc.hands || "fists";
  const isQuad = doc.archetype === "quadruped";
  const prims = [];

  const addCap = (part, a, b, r0, r1, extra = false) => {
    prims.push({ kind: "capsule", part, a: a.clone(), b: b.clone(), r0, r1: r1 ?? r0, extra });
  };
  const addEll = (part, center, radii, extra = false) => {
    prims.push({ kind: "ellipsoid", part, center: center.clone(), radii: [...radii], extra });
  };

  const pelvis = j.r_hip.clone().add(j.l_hip).multiplyScalar(0.5);
  const chest = j.r_shoulder.clone().add(j.l_shoulder).multiplyScalar(0.5);

  addEll("head", j.head, [p.head_rx, p.head_ry, p.head_rz]);
  const neckDir = j.head.clone().sub(j.neck).normalize();
  addCap("torso", j.neck, j.head.clone().sub(neckDir.multiplyScalar(p.head_ry * 0.45)), p.neck, p.neck * 0.9);

  if (isQuad) {
    addCap("torso", pelvis, chest, p.waist, p.chest);
    addCap("torso", chest, j.neck, p.chest * 0.85, p.neck * 1.2);
  } else {
    addCap("torso", pelvis.clone().add(new THREE.Vector3(0, -0.02, 0)), chest.clone().add(new THREE.Vector3(0, -0.04, 0)), p.waist, p.chest);
    addCap("torso", j.r_shoulder, j.l_shoulder, p.shoulder_bridge, p.shoulder_bridge);
    for (const [side, sgn] of [["r", -1], ["l", 1]]) {
      const rp = p.pauldron;
      addEll("torso", j[`${side}_shoulder`].clone().add(new THREE.Vector3(sgn * 0.012, 0.004, 0)), [rp * 0.9, rp * 0.78, rp * 0.82]);
    }
  }

  for (const side of ["r", "l"]) {
    const sh = j[`${side}_shoulder`];
    const el = j[`${side}_elbow`];
    const wr = j[`${side}_wrist`];
    const uaStart = isQuad ? sh.clone() : sh.clone().lerp(el, 0.18);
    addCap(`upperarm_${side}`, uaStart, el, p.upperarm * 1.05, p.upperarm * 0.88);
    addCap(`forearm_${side}`, el, wr, p.forearm * 1.02, p.forearm * 0.82);
    const faDir = wr.clone().sub(el).normalize();
    if (hands === "fists" || isQuad) {
      const rf = p.fist;
      addEll(`forearm_${side}`, wr.clone().add(faDir.multiplyScalar(rf * 0.9)), [rf, rf * 1.02, rf]);
    } else if (hands === "relaxed") {
      for (const [a, b, r0, r1] of relaxedHandCapsules(el, wr, side === "l" ? 1 : -1, (doc.height_m || 1.72) / 1.72, doc.hand_turn_deg || 0)) {
        addCap(`forearm_${side}`, a, b, r0, r1);
      }
    } else {
      addCap(`forearm_${side}`, wr, wr.clone().add(faDir.multiplyScalar(0.085)), p.forearm * 0.88, p.forearm * 0.65);
    }
  }

  for (const side of ["r", "l"]) {
    const hp = j[`${side}_hip`];
    const kn = j[`${side}_knee`];
    const ak = j[`${side}_ankle`];
    const to = j[`${side}_toe`];
    addCap(`thigh_${side}`, hp.clone().add(new THREE.Vector3(0, -0.02, 0)), kn, p.thigh, p.thigh * 0.74);
    addCap(`shin_${side}`, kn, ak, p.shin, p.shin * 0.72);
    if (isQuad) {
      addCap(`shin_${side}`, ak.clone().add(new THREE.Vector3(0, -0.012, -0.02)), to.clone().add(new THREE.Vector3(0, 0.014, 0)), p.foot, p.foot * 0.78);
    } else {
      const rHeel = p.foot;
      const rToe = p.foot * 0.78;
      const soleY = Math.min(ak.y - rHeel, to.y - rToe);
      const heelPt = new THREE.Vector3(ak.x, soleY + rHeel, ak.z - 0.02);
      const toePt = new THREE.Vector3(to.x, soleY + rToe, to.z);
      addCap(`shin_${side}`, ak, heelPt, p.shin * 0.72, rHeel * 0.92);
      addCap(`shin_${side}`, heelPt, toePt, rHeel, rToe);
    }
  }

  for (const ep of doc.primitives || []) {
    if (ep.kind === "capsule" && ep.a?.length === 3 && ep.b?.length === 3) {
      addCap(ep.part || "torso", v3(ep.a), v3(ep.b), Math.max(0.004, ep.r0 ?? 0.03), Math.max(0.004, ep.r1 ?? ep.r0 ?? 0.03), true);
    } else if (ep.kind === "ellipsoid" && ep.center?.length === 3 && ep.radii?.length === 3) {
      addEll(ep.part || "torso", v3(ep.center), ep.radii.map((x) => Math.max(0.004, x)), true);
    }
  }
  return prims;
}

function computeFraming(doc, prims) {
  let yMin = 1e9, yMax = -1e9, zMin = 1e9, zMax = -1e9;
  const spheres = [];
  for (const p of prims) {
    if (p.kind === "ellipsoid") {
      const [rx, ry, rz] = p.radii;
      yMin = Math.min(yMin, p.center.y - ry);
      yMax = Math.max(yMax, p.center.y + ry);
      zMin = Math.min(zMin, p.center.z - rz);
      zMax = Math.max(zMax, p.center.z + rz);
      spheres.push([p.center, Math.max(rx, ry, rz)]);
    } else {
      yMin = Math.min(yMin, p.a.y - p.r0, p.b.y - p.r1);
      yMax = Math.max(yMax, p.a.y + p.r0, p.b.y + p.r1);
      zMin = Math.min(zMin, p.a.z - p.r0, p.b.z - p.r1);
      zMax = Math.max(zMax, p.a.z + p.r0, p.b.z + p.r1);
      spheres.push([p.a, p.r0], [p.b, p.r1]);
    }
  }
  const figH = Math.max(0.5, yMax - yMin);
  const fr = doc.framing || {};
  const fill = fr.fill_frac ?? 0.8722;
  const pitch = fr.pitch_deg ?? 25;
  const off = fr.target_offset || [0, 0, 0];
  const zMid = doc.archetype === "quadruped" ? 0.5 * (zMin + zMax) : 0;
  const target = new THREE.Vector3(off[0], yMin + 0.5 * figH + off[1], zMid + off[2]);

  let maxHalf = 0.5 * figH;
  const rel = new THREE.Vector3();
  for (let az = 0; az < 360; az += 30) {
    const { right, up } = makeOrthoBasis(az, pitch);
    for (const [c, rad] of spheres) {
      rel.copy(c).sub(target);
      const u = Math.abs(rel.dot(right)) + rad;
      const v = Math.abs(rel.dot(up)) + rad;
      if (u > maxHalf) maxHalf = u;
      if (v > maxHalf) maxHalf = v;
    }
  }
  return { target, orthoScale: (2 * maxHalf) / fill, figH };
}

function clearGroup(grp) {
  while (grp.children.length) {
    const c = grp.children.pop();
    if (c.geometry && c.geometry !== sphereGeo && c.geometry !== jointGeo) c.geometry.dispose();
  }
}

function rebuildMesh() {
  if (!state.doc) return;
  const isDepth = state.viewMode === "depth";
  const prims = buildPrimitivesFromDoc(state.doc);
  state.framing = computeFraming(state.doc, prims);

  clearGroup(bodyGroup);
  const upAxis = new THREE.Vector3(0, 1, 0);
  const tmpDir = new THREE.Vector3();
  const tmpMid = new THREE.Vector3();
  const tmpQuat = new THREE.Quaternion();

  for (const p of prims) {
    const mat = isDepth ? h3DepthMat : (p.extra ? extraMat : clayMat);
    if (p.kind === "ellipsoid") {
      const m = new THREE.Mesh(sphereGeo, mat);
      m.position.copy(p.center);
      m.scale.set(p.radii[0], p.radii[1], p.radii[2]);
      bodyGroup.add(m);
    } else {
      // Tapered capsule = two endpoint spheres + truncated cone frustum
      const s0 = new THREE.Mesh(sphereGeo, mat);
      s0.position.copy(p.a);
      s0.scale.setScalar(p.r0);
      bodyGroup.add(s0);

      const s1 = new THREE.Mesh(sphereGeo, mat);
      s1.position.copy(p.b);
      s1.scale.setScalar(p.r1);
      bodyGroup.add(s1);

      tmpDir.copy(p.b).sub(p.a);
      const len = tmpDir.length();
      if (len > 1e-4) {
        const cylGeo = new THREE.CylinderGeometry(p.r1, p.r0, len, 18, 1, true);
        const cyl = new THREE.Mesh(cylGeo, mat);
        tmpMid.copy(p.a).add(p.b).multiplyScalar(0.5);
        cyl.position.copy(tmpMid);
        tmpQuat.setFromUnitVectors(upAxis, tmpDir.normalize());
        cyl.quaternion.copy(tmpQuat);
        bodyGroup.add(cyl);
      }
    }
  }

  // Bones overlay & draggable joint spheres
  clearGroup(bonesGroup);
  const prevSel = state.selectedJoint;
  jointHandles.clear();
  const jMap = state.doc.joints || {};

  const linePts = [];
  for (const [a, b] of SKELETON_EDGES) {
    if (jMap[a] && jMap[b]) {
      linePts.push(v3(jMap[a]), v3(jMap[b]));
    }
  }
  if (linePts.length) {
    const lg = new THREE.BufferGeometry().setFromPoints(linePts);
    const lines = new THREE.LineSegments(lg, boneLineMat);
    lines.renderOrder = 10;
    bonesGroup.add(lines);
  }
  for (const [name, coords] of Object.entries(jMap)) {
    const m = new THREE.Mesh(jointGeo, name === prevSel ? jointSelMat : jointMat);
    m.position.set(coords[0], coords[1], coords[2]);
    m.userData.jointName = name;
    m.renderOrder = 11;
    bonesGroup.add(m);
    jointHandles.set(name, m);
  }
  bonesGroup.visible = state.showBones && !isDepth;

  if (prevSel && jointHandles.has(prevSel) && state.viewMode === "free" && state.showBones) {
    transform.attach(jointHandles.get(prevSel));
    transformHelper.visible = true;
  } else {
    transform.detach();
    transformHelper.visible = false;
  }

  // Orbit camera path ring at current pitch
  clearGroup(ringGroup);
  const ringR = 1.9;
  const el = THREE.MathUtils.degToRad(state.doc.framing?.pitch_deg ?? 25);
  const ringY = state.framing.target.y + ringR * Math.sin(el);
  const ringHoriz = ringR * Math.cos(el);
  const ringPts = [];
  for (let i = 0; i <= 72; i++) {
    const a = (i / 72) * Math.PI * 2;
    ringPts.push(new THREE.Vector3(
      state.framing.target.x + ringHoriz * Math.sin(a),
      ringY,
      state.framing.target.z + ringHoriz * Math.cos(a),
    ));
  }
  const ringGeo = new THREE.BufferGeometry().setFromPoints(ringPts);
  const ringLine = new THREE.Line(ringGeo, new THREE.LineBasicMaterial({ color: 0x4ecdc4, transparent: true, opacity: 0.45 }));
  ringGroup.add(ringLine);
  ringGroup.visible = state.showRing && state.viewMode === "free";

  helpersGroup.visible = state.viewMode === "free";
  scene.background = new THREE.Color(isDepth ? 0x000000 : 0x111622);

  updateCameraAndOverlay();
  updateHUD();
}

function updateCameraAndOverlay() {
  const w = Math.max(1, wrap.clientWidth);
  const h = Math.max(1, wrap.clientHeight);
  renderer.setSize(w, h, false);

  const overlay = $("me-frame-overlay");
  if (state.viewMode === "free") {
    activeCam = perspCam;
    perspCam.aspect = w / h;
    perspCam.updateProjectionMatrix();
    overlay.classList.add("hidden");
    orbit.enabled = !transform.dragging;
    return;
  }

  activeCam = orthoCam;
  orbit.enabled = false;
  transform.detach();
  transformHelper.visible = false;

  const azMap = { front: 0, side: -90, back: -180, depth: 0 };
  const az = azMap[state.viewMode] ?? 0;
  const pitch = state.doc?.framing?.pitch_deg ?? 25;
  const { vToCam } = makeOrthoBasis(az, pitch);
  const tgt = state.framing.target;
  const scale = state.framing.orthoScale;

  // Square inscribed viewport matches exact square orbit_guide frame
  const aspect = w / h;
  const half = scale * 0.5;
  if (aspect >= 1) {
    orthoCam.left = -half * aspect;
    orthoCam.right = half * aspect;
    orthoCam.top = half;
    orthoCam.bottom = -half;
  } else {
    orthoCam.left = -half;
    orthoCam.right = half;
    orthoCam.top = half / aspect;
    orthoCam.bottom = -half / aspect;
  }
  orthoCam.position.copy(tgt).addScaledVector(vToCam, 6.0);
  orthoCam.up.set(0, 1, 0);
  orthoCam.lookAt(tgt);
  orthoCam.updateProjectionMatrix();

  depthUniforms.uTarget.value.copy(tgt);
  depthUniforms.uViewDir.value.copy(vToCam);

  // Position cyan safe-frame box accurately inside the inscribed square
  const sqPx = Math.floor(Math.min(w, h));
  const sq = $("me-frame-square");
  sq.style.width = `${sqPx}px`;
  sq.style.height = `${sqPx}px`;
  const fill = state.doc?.framing?.fill_frac ?? 0.8722;
  const padPct = ((1 - fill) * 50).toFixed(2);
  const sb = $("me-safe-box");
  sb.style.inset = `${padPct}%`;
  $("me-safe-lbl").textContent = `SAFE FRAME ${Math.round(fill * 100)}%`;
  overlay.classList.remove("hidden");
}

function updateHUD() {
  const jEl = $("me-hud-joint");
  if (state.selectedJoint && state.doc?.joints?.[state.selectedJoint]) {
    const [x, y, z] = state.doc.joints[state.selectedJoint];
    jEl.textContent = `${state.selectedJoint}: (${x.toFixed(3)}, ${y.toFixed(3)}, ${z.toFixed(3)}) m`;
  } else {
    jEl.textContent = state.viewMode === "free"
      ? "Click a yellow joint sphere to drag in 3D"
      : `Calibrated ${state.viewMode.toUpperCase()} framing preview`;
  }
  const frEl = $("me-hud-framing");
  const pitch = state.doc?.framing?.pitch_deg ?? 25;
  frEl.textContent = `H ${state.framing.figH.toFixed(2)}m · ortho ${state.framing.orthoScale.toFixed(2)}m · pitch ${pitch}°`;

  const pill = $("me-hud-gate");
  pill.className = "me-pill";
  if (state.dirty) {
    pill.textContent = "UNSAVED";
    pill.classList.add("dirty");
  } else if (state.gate?.gate === "pass") {
    pill.textContent = `GATE PASS · ${state.gate.clipped_pixels}px clip`;
    pill.classList.add("pass");
  } else if (state.gate?.gate === "warn") {
    pill.textContent = `WARN · ${(state.gate.warnings || [])[0] || "check framing"}`;
    pill.classList.add("warn");
  } else {
    pill.textContent = state.doc ? "READY" : "NO MANNEQUIN";
  }
}

// --- Joint Dragging + Mirror L↔R -------------------------------------------------------------

transform.addEventListener("objectChange", () => {
  const obj = transform.object;
  if (!obj || !state.doc) return;
  const name = obj.userData.jointName;
  if (!name) return;
  const pos = [
    Number(obj.position.x.toFixed(4)),
    Number(Math.max(0, obj.position.y).toFixed(4)),
    Number(obj.position.z.toFixed(4)),
  ];
  state.doc.joints[name] = pos;

  if (state.mirror) {
    let other = null;
    if (name.startsWith("l_")) other = "r_" + name.slice(2);
    else if (name.startsWith("r_")) other = "l_" + name.slice(2);
    if (other && state.doc.joints[other]) {
      state.doc.joints[other] = [-pos[0], pos[1], pos[2]];
    }
  }
  markDirty();
  rebuildMesh();
  syncJsonTextarea();
});

canvas.addEventListener("pointerdown", (ev) => {
  if (state.viewMode !== "free" || !state.showBones || !state.doc) return;
  if (transform.dragging) return;
  const rect = canvas.getBoundingClientRect();
  pointer.x = ((ev.clientX - rect.left) / rect.width) * 2 - 1;
  pointer.y = -((ev.clientY - rect.top) / rect.height) * 2 + 1;
  raycaster.setFromCamera(pointer, perspCam);
  const hits = raycaster.intersectObjects(Array.from(jointHandles.values()), false);
  if (hits.length) {
    const jName = hits[0].object.userData.jointName;
    selectJoint(jName);
  }
});

function selectJoint(name) {
  state.selectedJoint = name;
  for (const [k, mesh] of jointHandles.entries()) {
    mesh.material = k === name ? jointSelMat : jointMat;
  }
  if (name && jointHandles.has(name) && state.viewMode === "free") {
    transform.attach(jointHandles.get(name));
    transformHelper.visible = true;
  } else {
    transform.detach();
    transformHelper.visible = false;
  }
  updateHUD();
}

// --- Undo Stack -------------------------------------------------------------------------------

function pushUndo() {
  if (!state.doc) return;
  state.undoStack.push(JSON.stringify(state.doc));
  if (state.undoStack.length > 40) state.undoStack.shift();
  $("me-btn-undo").disabled = state.undoStack.length === 0;
}

function undo() {
  if (!state.undoStack.length) return;
  state.doc = JSON.parse(state.undoStack.pop());
  $("me-btn-undo").disabled = state.undoStack.length === 0;
  markDirty();
  syncSidebarFromDoc();
  rebuildMesh();
}

function markDirty() {
  state.dirty = true;
  updateHUD();
}

// --- Sidebar Controls & Declarative Blockout Primitives --------------------------------------

function renderPropSliders() {
  const host = $("me-prop-sliders");
  host.innerHTML = PROP_SLIDERS.map((s) => `
    <label class="me-slider-row">
      <span>${s.label}</span>
      <input type="range" data-prop="${s.key}" min="${s.min}" max="${s.max}" step="${s.step}" />
      <span class="me-mono" data-prop-val="${s.key}">—</span>
    </label>
  `).join("");

  host.querySelectorAll("input[data-prop]").forEach((inp) => {
    inp.addEventListener("pointerdown", () => pushUndo());
    inp.addEventListener("input", () => {
      if (!state.doc) return;
      const k = inp.dataset.prop;
      const val = parseFloat(inp.value);
      state.doc.proportions[k] = Number(val.toFixed(4));
      if (k === "head_rx") state.doc.proportions.head_rz = Number((val * 1.08).toFixed(4));
      host.querySelector(`[data-prop-val="${k}"]`).textContent = `${(val * 100).toFixed(1)}cm`;
      markDirty();
      rebuildMesh();
      syncJsonTextarea();
    });
  });
}

function renderPrimList() {
  const list = $("me-prim-list");
  const prims = state.doc?.primitives || [];
  $("me-prim-count").textContent = String(prims.length);
  if (!prims.length) {
    list.innerHTML = `<div class="me-muted" style="font-size:11px;padding:3px 0;">No extra blockout primitives yet.</div>`;
    return;
  }
  list.innerHTML = prims.map((p, idx) => `
    <div class="me-prim-item">
      <span><strong>${p.id || `prim_${idx + 1}`}</strong> <span class="me-muted">(${p.kind} · ${p.part})</span></span>
      <button data-del-prim="${idx}" title="Remove primitive">×</button>
    </div>
  `).join("");
  list.querySelectorAll("[data-del-prim]").forEach((btn) => {
    btn.onclick = () => {
      pushUndo();
      state.doc.primitives.splice(Number(btn.dataset.delPrim), 1);
      markDirty();
      renderPrimList();
      rebuildMesh();
      syncJsonTextarea();
    };
  });
}

function addBlockoutPreset(kind) {
  if (!state.doc) return;
  pushUndo();
  const j = state.doc.joints;
  const p = state.doc.proportions;
  const head = j.head;
  const shL = j.l_shoulder;
  const shR = j.r_shoulder;
  const wrR = j.r_wrist;
  const wrL = j.l_wrist;
  const hipMid = [
    0.5 * (j.r_hip[0] + j.l_hip[0]),
    0.5 * (j.r_hip[1] + j.l_hip[1]),
    0.5 * (j.r_hip[2] + j.l_hip[2]),
  ];
  const r = (v) => v.map((x) => Number(x.toFixed(4)));
  const prims = state.doc.primitives || (state.doc.primitives = []);

  if (kind === "antlers") {
    prims.push(
      { id: "antler_r", kind: "capsule", part: "head", a: r([head[0] - 0.04, head[1] + p.head_ry * 0.75, head[2]]), b: r([head[0] - 0.24, head[1] + p.head_ry + 0.26, head[2] - 0.03]), r0: 0.022, r1: 0.011 },
      { id: "antler_l", kind: "capsule", part: "head", a: r([head[0] + 0.04, head[1] + p.head_ry * 0.75, head[2]]), b: r([head[0] + 0.24, head[1] + p.head_ry + 0.26, head[2] - 0.03]), r0: 0.022, r1: 0.011 },
    );
  } else if (kind === "wings") {
    prims.push(
      { id: "wing_r_arm", kind: "capsule", part: "torso", a: r([shR[0] + 0.06, shR[1] - 0.02, shR[2] - 0.09]), b: r([shR[0] - 0.44, shR[1] + 0.30, shR[2] - 0.26]), r0: 0.034, r1: 0.022 },
      { id: "wing_r_tip", kind: "capsule", part: "torso", a: r([shR[0] - 0.44, shR[1] + 0.30, shR[2] - 0.26]), b: r([shR[0] - 0.58, shR[1] - 0.10, shR[2] - 0.30]), r0: 0.022, r1: 0.014 },
      { id: "wing_l_arm", kind: "capsule", part: "torso", a: r([shL[0] - 0.06, shL[1] - 0.02, shL[2] - 0.09]), b: r([shL[0] + 0.44, shL[1] + 0.30, shL[2] - 0.26]), r0: 0.034, r1: 0.022 },
      { id: "wing_l_tip", kind: "capsule", part: "torso", a: r([shL[0] + 0.44, shL[1] + 0.30, shL[2] - 0.26]), b: r([shL[0] + 0.58, shL[1] - 0.10, shL[2] - 0.30]), r0: 0.022, r1: 0.014 },
    );
  } else if (kind === "cape") {
    const shMid = [0.5 * (shR[0] + shL[0]), 0.5 * (shR[1] + shL[1]), 0.5 * (shR[2] + shL[2])];
    prims.push({
      id: "cape_drape", kind: "ellipsoid", part: "torso",
      center: r([shMid[0], shMid[1] * 0.56, shMid[2] - 0.16]),
      radii: [0.28, shMid[1] * 0.44, 0.06],
    });
  } else if (kind === "staff") {
    prims.push({
      id: "staff_shaft", kind: "capsule", part: "forearm_r",
      a: r([wrR[0] - 0.04, 0.03, wrR[2] + 0.04]),
      b: r([wrR[0] - 0.06, head[1] + 0.28, wrR[2] + 0.06]),
      r0: 0.018, r1: 0.022,
    });
  } else if (kind === "shield") {
    prims.push({
      id: "shield_disc", kind: "ellipsoid", part: "forearm_l",
      center: r([wrL[0] + 0.07, wrL[1] + 0.04, wrL[2] + 0.06]),
      radii: [0.05, 0.24, 0.19],
    });
  } else if (kind === "tail") {
    prims.push({
      id: "tail_main", kind: "capsule", part: "torso",
      a: r([hipMid[0], hipMid[1], hipMid[2] - 0.06]),
      b: r([hipMid[0], Math.max(0.18, hipMid[1] - 0.24), hipMid[2] - 0.48]),
      r0: 0.048, r1: 0.018,
    });
  }
  markDirty();
  renderPrimList();
  rebuildMesh();
  syncJsonTextarea();
}

function syncJsonTextarea() {
  if (!state.doc) return;
  $("me-json-area").value = JSON.stringify(state.doc, null, 2);
}

function syncSidebarFromDoc() {
  const empty = $("me-empty-overlay");
  if (!state.doc) {
    empty.classList.remove("hidden");
    $("me-empty-scaffold").classList.toggle("hidden", !state.hasScaffold);
    $("me-btn-save").disabled = true;
    return;
  }
  empty.classList.add("hidden");
  $("me-btn-save").disabled = false;

  $("me-source-tag").textContent = state.doc.source || state.doc.archetype || "custom";
  const fr = state.doc.framing || {};
  const pitch = Math.round(fr.pitch_deg ?? 25);
  $("me-pitch").value = String(pitch);
  $("me-pitch-val").textContent = `${pitch}°`;
  $("me-framing-badge").textContent = `${pitch}°`;
  const fill = fr.fill_frac ?? 0.8722;
  $("me-fill").value = fill.toFixed(2);
  $("me-fill-val").textContent = `${Math.round(fill * 100)}%`;
  $("me-path").value = fr.path || "level";
  $("me-lighting").value = fr.lighting || "even";
  $("me-hands").value = state.doc.hands || "fists";
  $("me-hand-turn").value = String(state.doc.hand_turn_deg || 0);

  const props = state.doc.proportions || {};
  for (const s of PROP_SLIDERS) {
    const inp = document.querySelector(`input[data-prop="${s.key}"]`);
    const lbl = document.querySelector(`[data-prop-val="${s.key}"]`);
    const v = props[s.key] ?? s.min;
    if (inp) inp.value = String(v);
    if (lbl) lbl.textContent = `${(v * 100).toFixed(1)}cm`;
  }
  renderPrimList();
  syncJsonTextarea();
}

function populatePresetSelect() {
  const sel = $("me-preset-sel");
  const opts = [];
  for (const p of state.presets || []) {
    opts.push(`<option value="preset:${p.id}">Preset: ${p.label || p.id}</option>`);
  }
  for (const t of state.templates || []) {
    opts.push(`<option value="template:${t}">Template: ${t}</option>`);
  }
  sel.innerHTML = opts.join("") || `<option value="preset:humanoid-neutral">Preset: Humanoid Neutral</option>`;
}

// --- API Wiring -------------------------------------------------------------------------------

function setStatus(msg, isErr = false) {
  const el = $("me-status-line");
  el.textContent = msg;
  el.style.color = isErr ? "var(--err)" : "var(--muted)";
}

async function apiJson(url, opts) {
  const res = await fetch(url, opts);
  const data = await res.json().catch(() => ({}));
  if (!res.ok || data.error) throw new Error(data.error || `HTTP ${res.status}`);
  return data;
}

async function loadFromServer() {
  if (!state.charId) {
    setStatus("No ?char=<id> specified", true);
    return;
  }
  setStatus("Loading mannequin…");
  try {
    const data = await apiJson(`../api/pipeline/${encodeURIComponent(state.charId)}/mannequin`);
    state.hasScaffold = Boolean(data.has_scaffold);
    state.presets = data.presets || [];
    state.templates = data.templates || [];
    state.doc = data.mannequin || null;
    state.gate = data.gate || null;
    state.dirty = false;
    state.undoStack = [];
    $("me-btn-undo").disabled = true;
    $("me-btn-import-scaffold").disabled = !state.hasScaffold;
    populatePresetSelect();
    syncSidebarFromDoc();
    if (state.doc) {
      rebuildMesh();
      orbit.target.copy(state.framing.target);
      orbit.update();
      setStatus(state.gate ? `Loaded (${state.gate.gate.toUpperCase()} · ${state.gate.primitive_count} prims)` : "Loaded");
    } else {
      updateHUD();
      setStatus("No mannequin.json yet — initialize below");
    }
  } catch (err) {
    setStatus(String(err), true);
  }
}

async function runBuildAction(payload, label) {
  setStatus(`${label}…`);
  try {
    const data = await apiJson(`../api/pipeline/${encodeURIComponent(state.charId)}/mannequin`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ action: "build", ...payload }),
    });
    state.doc = data.mannequin;
    state.gate = data.gate;
    state.dirty = false;
    state.undoStack = [];
    $("me-btn-undo").disabled = true;
    syncSidebarFromDoc();
    rebuildMesh();
    orbit.target.copy(state.framing.target);
    orbit.update();
    setStatus(`Saved (${data.gate?.gate?.toUpperCase() || "OK"})`);
    window.parent?.postMessage({ type: "mannequin-saved", charId: state.charId, gate: data.gate }, "*");
  } catch (err) {
    setStatus(String(err), true);
  }
}

async function saveCurrentDoc() {
  if (!state.doc) return;
  const btn = $("me-btn-save");
  btn.disabled = true;
  setStatus("Saving mannequin.json & rendering framing gate…");
  try {
    const data = await apiJson(`../api/pipeline/${encodeURIComponent(state.charId)}/mannequin`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ mannequin: state.doc }),
    });
    state.doc = data.mannequin;
    state.gate = data.gate;
    state.dirty = false;
    syncSidebarFromDoc();
    rebuildMesh();
    const staleNote = data.stale_stages?.length ? ` · marked ${data.stale_stages.length} downstream stale` : "";
    setStatus(`Saved · gate ${data.gate?.gate?.toUpperCase() || "OK"}${staleNote}`);
    window.parent?.postMessage({ type: "mannequin-saved", charId: state.charId, gate: data.gate }, "*");
  } catch (err) {
    setStatus(String(err), true);
  } finally {
    btn.disabled = false;
  }
}

// --- Wire DOM Events --------------------------------------------------------------------------

renderPropSliders();

$("me-view-seg").querySelectorAll("button").forEach((b) => {
  b.onclick = () => {
    state.viewMode = b.dataset.view;
    $("me-view-seg").querySelectorAll("button").forEach((x) => x.classList.toggle("active", x === b));
    rebuildMesh();
  };
});

$("me-btn-mirror").onclick = (ev) => {
  state.mirror = !state.mirror;
  ev.currentTarget.classList.toggle("active", state.mirror);
};
$("me-btn-bones").onclick = (ev) => {
  state.showBones = !state.showBones;
  ev.currentTarget.classList.toggle("active", state.showBones);
  rebuildMesh();
};
$("me-btn-ring").onclick = (ev) => {
  state.showRing = !state.showRing;
  ev.currentTarget.classList.toggle("active", state.showRing);
  rebuildMesh();
};
$("me-btn-undo").onclick = undo;

window.addEventListener("keydown", (ev) => {
  if ((ev.ctrlKey || ev.metaKey) && ev.key.toLowerCase() === "z") {
    if (document.activeElement?.tagName !== "TEXTAREA") {
      ev.preventDefault();
      undo();
    }
  }
});

$("me-btn-apply-preset").onclick = () => {
  const val = $("me-preset-sel").value || "preset:humanoid-neutral";
  if (val.startsWith("template:")) runBuildAction({ template: val.slice(9) }, `Loading template ${val.slice(9)}`);
  else runBuildAction({ preset: val.slice(7) }, `Loading preset ${val.slice(7)}`);
};
$("me-btn-import-scaffold").onclick = () => runBuildAction({ from_scaffold: true }, "Importing from scaffold.glb");
$("me-btn-reset-pose").onclick = loadFromServer;

$("me-empty-scaffold").onclick = () => runBuildAction({ from_scaffold: true }, "Importing from scaffold.glb");
$("me-empty-humanoid").onclick = () => runBuildAction({ preset: "humanoid-neutral" }, "Building humanoid mannequin");
$("me-empty-winged").onclick = () => runBuildAction({ preset: "winged-biped" }, "Building winged biped");
$("me-empty-quad").onclick = () => runBuildAction({ preset: "quadruped" }, "Building quadruped");

$("me-pitch").addEventListener("pointerdown", () => pushUndo());
$("me-pitch").addEventListener("input", (ev) => {
  if (!state.doc) return;
  const v = parseFloat(ev.target.value);
  state.doc.framing.pitch_deg = v;
  $("me-pitch-val").textContent = `${v}°`;
  $("me-framing-badge").textContent = `${v}°`;
  markDirty();
  rebuildMesh();
  syncJsonTextarea();
});

$("me-fill").addEventListener("pointerdown", () => pushUndo());
$("me-fill").addEventListener("input", (ev) => {
  if (!state.doc) return;
  const v = parseFloat(ev.target.value);
  state.doc.framing.fill_frac = Number(v.toFixed(4));
  $("me-fill-val").textContent = `${Math.round(v * 100)}%`;
  markDirty();
  rebuildMesh();
  syncJsonTextarea();
});

for (const [id, field] of [["me-path", "path"], ["me-lighting", "lighting"]]) {
  $(id).onchange = (ev) => {
    if (!state.doc) return;
    pushUndo();
    state.doc.framing[field] = ev.target.value;
    markDirty();
    syncJsonTextarea();
  };
}
$("me-hand-turn").onchange = (ev) => {
  if (!state.doc) return;
  pushUndo();
  state.doc.hand_turn_deg = Math.max(-90, Math.min(90, parseFloat(ev.target.value) || 0));
  markDirty();
  rebuildMesh();
  syncJsonTextarea();
};
$("me-hands").onchange = (ev) => {
  if (!state.doc) return;
  pushUndo();
  state.doc.hands = ev.target.value;
  markDirty();
  rebuildMesh();
  syncJsonTextarea();
};

function rotateArms(deltaDeg) {
  if (!state.doc) return;
  pushUndo();
  const rad = THREE.MathUtils.degToRad(deltaDeg);
  for (const [side, sgn] of [["r", -1], ["l", 1]]) {
    const sh = v3(state.doc.joints[`${side}_shoulder`]);
    const q = new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0, 0, 1), sgn * rad);
    for (const jn of [`${side}_elbow`, `${side}_wrist`]) {
      const p = v3(state.doc.joints[jn]).sub(sh).applyQuaternion(q).add(sh);
      state.doc.joints[jn] = [Number(p.x.toFixed(4)), Number(p.y.toFixed(4)), Number(p.z.toFixed(4))];
    }
  }
  markDirty();
  rebuildMesh();
  syncJsonTextarea();
}
$("me-arms-out").onclick = () => rotateArms(4);
$("me-arms-in").onclick = () => rotateArms(-4);

function scaleFigure(factor) {
  if (!state.doc) return;
  pushUndo();
  for (const [k, coords] of Object.entries(state.doc.joints)) {
    state.doc.joints[k] = coords.map((v) => Number((v * factor).toFixed(4)));
  }
  markDirty();
  rebuildMesh();
  syncJsonTextarea();
}
$("me-scale-up").onclick = () => scaleFigure(1.05);
$("me-scale-down").onclick = () => scaleFigure(0.95);

document.querySelectorAll("[data-add-prim]").forEach((btn) => {
  btn.onclick = () => addBlockoutPreset(btn.dataset.addPrim);
});

$("me-btn-apply-json").onclick = () => {
  try {
    const parsed = JSON.parse($("me-json-area").value);
    pushUndo();
    state.doc = parsed;
    markDirty();
    syncSidebarFromDoc();
    rebuildMesh();
    setStatus("Applied edited JSON to 3D viewport (remember to Save)");
  } catch (err) {
    setStatus(`Invalid JSON: ${err.message}`, true);
  }
};

$("me-btn-save").onclick = saveCurrentDoc;

// ResizeObserver keeps viewport + square framing overlay crisp inside iframe
const ro = new ResizeObserver(() => updateCameraAndOverlay());
ro.observe(wrap);

function animate() {
  requestAnimationFrame(animate);
  if (state.viewMode === "free") orbit.update();
  renderer.render(scene, activeCam);
}
animate();

loadFromServer();
