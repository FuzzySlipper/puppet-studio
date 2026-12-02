// Per-frame pose work for characters rigged by creatures/humanoid_splat_rig.py and garment layers
// rigged by creatures/layer_rig.py. One pose modifier per armature does both:
//
// - Pelvis fit (creatures/clip_fit.py): the PINOC clips' pelvis translation is absolute and authored
//   for the canonical skeleton's legs. A character with other legs gets pelvis = (k x, A + k y, k z),
//   so it stands on the floor and, with root motion on, travels the stride its own legs take.
// - Chain layer: a garment hung from the upper back on a chain of bones the body's weights do not
//   use (layer_rig.py places them down the garment's centre line). Each chain point is a damped
//   particle pulled toward where the chain would be if it were rigid on spine_05, kept at its segment
//   length, and clamped so it never moves forward of that rigid place by more than `forward` metres
//   (a cloak must not swing through the legs). The bones are then turned to follow the points.
// - Shoulder abduction (per character, manifest "arms": {"abduct": DEG, "forearm": DEG}): both upper
//   arms turned DEG further out from the body about the pelvis's forward axis, on top of the clip, and
//   the forearms a further `forearm` degrees out at the elbow, so a swinging hand clears a wide skirt layer.
//
// Layer files are linked to the body's armature with Character.addVariantSplat, so they share its
// pose exactly; their own joints blocks are ignored, hence the chain joints live in the body file.
import { Mat4, Quat, Vec3 } from 'playcanvas';

const ONE = new Vec3(1, 1, 1);

function fromTo(a, b, out) {
  // Shortest rotation taking direction a onto direction b.
  const ax = a.clone().normalize(), bx = b.clone().normalize();
  const d = ax.dot(bx);
  if (d > 0.999999) return out.set(0, 0, 0, 1);
  if (d < -0.999999) return out.setFromAxisAngle(Math.abs(ax.x) < 0.9 ? new Vec3(1, 0, 0) : new Vec3(0, 1, 0), 180);
  const c = new Vec3().cross(ax, bx);
  return out.set(c.x, c.y, c.z, 1 + d).normalize();
}

/** Model-space (entity-local) matrices of `bones` and their ancestors from a local pose. */
function modelMatrices(armature, pose, bones, cache) {
  const parents = armature.armatureData.stdMaleParents;
  const bindT = armature.armatureData.stdMaleRestTranslations;
  const pelvis = armature.pelvisBoneIndex;
  const get = (i) => {
    if (cache.has(i)) return cache.get(i);
    const p = pose.positions[i];
    // The engine clamps the pelvis to its bind X/Z after the modifier; the motion lives on the entity.
    const pos = i === pelvis ? new Vec3(bindT[i * 3], p.y, bindT[i * 3 + 2]) : p;
    const local = new Mat4().setTRS(pos, pose.rotations[i], ONE);
    const m = parents[i] >= 0 ? new Mat4().mul2(get(parents[i]), local) : local;
    cache.set(i, m);
    return m;
  };
  for (const b of bones) get(b);
  return cache;
}

/** A bone's world (model-space) rest rotation from the canonical local rest rotations (xyzw). */
function restWorldRot(armature, bone) {
  const parents = armature.armatureData.stdMaleParents, R = armature.armatureData.stdMaleRestRotations;
  let q = new Quat(0, 0, 0, 1);
  for (let i = bone; i >= 0; i = parents[i]) q = new Quat().mul2(new Quat(R[i * 4], R[i * 4 + 1], R[i * 4 + 2], R[i * 4 + 3]), q);
  return [q.x, q.y, q.z, q.w];
}

export function createChain(armature, info, opts = {}) {
  const names = armature.rigBoneNames;
  const bones = info.bones.map((b) => names.indexOf(b));
  const spine = names.indexOf('spine_05'), pelvis = armature.pelvisBoneIndex;
  const restSpine = new Mat4().setTRS(new Vec3(...info.spine_05_rest), new Quat(...info.spine_05_rest_rot), ONE);
  const invRestSpine = restSpine.clone().invert();
  const restPts = info.points.map((p) => invRestSpine.transformPoint(new Vec3(...p)));        // in spine_05's frame
  const restSpineRotInv = new Quat(...info.spine_05_rest_rot).invert();
  const boneRest = info.bone_rest_rots.map((q) => new Quat().mul2(restSpineRotInv, new Quat(...q))); // relative to spine_05
  const lengths = info.lengths;
  const restPelvisRot = new Quat(...(info.pelvis_rest_rot ?? [0, 0, 0, 1]));
  const o = { stiffness: [0.3, 0.2, 0.14, 0.1], damping: 0.12, forward: 0.02, back: 0.4, ...opts };
  const x = [], xp = [];
  let ready = false;
  return {
    reset() { ready = false; },
    apply(pose, dt) {
      const cache = modelMatrices(armature, pose, [spine, pelvis, armature.armatureData.stdMaleParents[bones[0]]], new Map());
      const E = armature.entity.getWorldTransform();
      const spineW = new Mat4().mul2(E, cache.get(spine));
      const targets = restPts.map((p) => spineW.transformPoint(p));
      // Forward: the character's front (+X at rest) as the pelvis now faces.
      const fwd = new Mat4().mul2(E, cache.get(pelvis)).transformVector(restPelvisRot.clone().invert().transformVector(new Vec3(1, 0, 0))).normalize();
      if (!ready) {
        for (let k = 0; k < targets.length; k++) { x[k] = targets[k].clone(); xp[k] = targets[k].clone(); }
        ready = true;
      }
      x[0].copy(targets[0]); xp[0].copy(targets[0]);
      const f = Math.min(Math.max(dt, 0), 0.1) * 60;
      // Held time (dt 0): the points stay where the motion left them, so a held pose keeps its lag.
      for (let k = 1; k < targets.length && f > 0; k++) {
        const v = new Vec3().sub2(x[k], xp[k]).mulScalar(Math.pow(1 - o.damping, f));
        xp[k].copy(x[k]); x[k].add(v);
        const s = 1 - Math.pow(1 - o.stiffness[Math.min(k - 1, o.stiffness.length - 1)], f);
        x[k].lerp(x[k], targets[k], s);
      }
      for (let it = 0; it < 3; it++) {
        for (let k = 1; k < targets.length; k++) {
          const d = new Vec3().sub2(x[k], x[k - 1]);
          x[k].copy(x[k - 1]).add(d.normalize().mulScalar(lengths[k - 1]));
          const ahead = new Vec3().sub2(x[k], targets[k]).dot(fwd);
          if (ahead > o.forward) x[k].sub(fwd.clone().mulScalar(ahead - o.forward));
          if (ahead < -o.back) x[k].add(fwd.clone().mulScalar(-o.back - ahead));
        }
      }
      // Bones: rotate each segment from its rigid direction onto the simulated one.
      const spineRotW = new Quat().setFromMat4(spineW);
      const invE = E.clone().invert();
      let parentModel = cache.get(armature.armatureData.stdMaleParents[bones[0]]);
      for (let k = 0; k < bones.length; k++) {
        const rigid = new Vec3().sub2(targets[k + 1], targets[k]);
        const now = new Vec3().sub2(x[k + 1], x[k]);
        const rotW = new Quat().mul2(fromTo(rigid, now, new Quat()), new Quat().mul2(spineRotW, boneRest[k]));
        const model = new Mat4().mul2(invE, new Mat4().setTRS(x[k], rotW, ONE));
        const local = new Mat4().mul2(parentModel.clone().invert(), model);
        pose.positions[bones[k]].copy(local.getTranslation());
        pose.rotations[bones[k]].setFromMat4(local);
        parentModel = model;
      }
    },
    points: () => x.map((p) => [p.x, p.y, p.z]),
  };
}

/**
 * Install one pose modifier on `character.armature`: the pelvis fit for the current clip (fits[name]
 * = {k, A}) and, when given, a chain layer's follow. Returns a controller to change either later.
 */
export function installModifier(character, { fits = {}, chain = null, chainOpts = {}, abduct = 0, forearm = 0 } = {}) {
  const armature = character.armature;
  const state = { fit: null, chain: null, abduct, forearm };
  const names = armature.rigBoneNames, parents = armature.armatureData.stdMaleParents;
  const arms = [['upperarm_l', 1], ['upperarm_r', -1]].map(([b, sign]) => [names.indexOf(b), sign]).filter(([i]) => i >= 0);
  const forearms = [['lowerarm_l', 1], ['lowerarm_r', -1]].map(([b, sign]) => [names.indexOf(b), sign]).filter(([i]) => i >= 0);
  const setChain = (info) => {
    state.chain = info ? createChain(armature, info, chainOpts) : null;
  };
  setChain(chain);
  armature.poseModifier = (pose, arm, dt) => {
    const fit = fits[character.currentAnimationName];
    const p = arm.pelvisBoneIndex;
    if (fit && p >= 0 && character.currentAnimationName) {
      const v = pose.positions[p];
      v.set(fit.k * v.x, fit.A + fit.k * v.y, fit.k * v.z);
    }
    state.chain?.apply(pose, dt);
    if ((state.abduct || state.forearm) && arms.length) {
      // The left arm hangs toward -Z at rest (the character faces +X): +DEG about the forward axis moves it out.
      const pel = arm.pelvisBoneIndex;
      const restPel = new Quat(...(state.pelvisRest ??= restWorldRot(armature, pel)));
      const turnOut = (bones, deg) => {
        const cache = modelMatrices(armature, pose, [pel, ...bones.map(([i]) => parents[i])], new Map());
        const fwd = new Quat().setFromMat4(cache.get(pel)).transformVector(restPel.clone().invert().transformVector(new Vec3(1, 0, 0))).normalize();
        for (const [i, sign] of bones) {
          const parentRot = new Quat().setFromMat4(cache.get(parents[i]));
          const turn = new Quat().setFromAxisAngle(fwd, sign * deg);
          const local = new Quat().mul2(parentRot.clone().invert(), new Quat().mul2(turn, parentRot));
          pose.rotations[i].copy(new Quat().mul2(local, pose.rotations[i]));
        }
      };
      if (state.abduct) turnOut(arms, state.abduct);
      if (state.forearm) turnOut(forearms, state.forearm);   // after the upper arms, from their new pose
    }
  };
  return { setChain, setAbduct(deg, forearm = state.forearm) { state.abduct = deg; state.forearm = forearm; }, get chain() { return state.chain; }, fits };
}
