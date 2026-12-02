import { Animation, Armature, Character, Splat, loadVsplatAsset } from '@viggle/splat-engine';
import { Vec3 } from 'playcanvas';
import { AnimationMixer, LoopOnce, Matrix4, Quaternion, Vector3 } from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';

// The VSPLAT palette follows the GLB scene's depth-first order, keeping only
// the first skin's joints. The same order is used for bind and animated poses.
export async function loadCustomRig(uri, signal) {
  const response = await fetch(uri, { signal });
  if (!response.ok) throw new Error(`Rig GLB returned ${response.status}.`);
  const gltf = await new GLTFLoader().parseAsync(await response.arrayBuffer(), new URL('.', uri).href);
  if (!gltf.parser.json.skins?.[0]?.joints?.length) throw new Error('The rig GLB has no skin joints.');

  const skin = await gltf.parser.getDependency('skin', 0);
  const inverseBinds = new Map(skin.bones.map((bone, index) => [bone, skin.boneInverses[index]]));
  const bones = [], parents = [];
  const order = new Map();
  gltf.scene.traverse(bone => {
    if (!inverseBinds.has(bone)) return;
    let parent = bone.parent;
    while (parent && !order.has(parent)) parent = parent.parent;
    parents.push(parent ? order.get(parent) : -1);
    order.set(bone, bones.length);
    bones.push(bone);
  });
  if (bones.length !== skin.bones.length) throw new Error('The rig GLB skin has joints outside its default scene.');

  const bind = bones.map(bone => inverseBinds.get(bone).clone().invert());
  const armatureBind = [], unitScale = new Vector3(1, 1, 1);
  const translations = new Float32Array(bones.length * 3), rotations = new Float32Array(bones.length * 4);
  const local = new Matrix4(), p = new Vector3(), q = new Quaternion(), scale = new Vector3();
  const relative = (world, index) => parents[index] < 0 ? local.copy(world[index]) :
    local.copy(world[parents[index]]).invert().multiply(world[index]);
  for (let index = 0; index < bones.length; index++) {
    relative(bind, index).decompose(p, q, scale);
    p.toArray(translations, index * 3);
    q.toArray(rotations, index * 4);
    const rigid = new Matrix4().compose(p, q, unitScale);
    armatureBind.push(parents[index] < 0 ? rigid : rigid.premultiply(armatureBind[parents[index]]));
  }
  // The SDK bind has unit scale. Apply the GLB's posed-world × inverse-bind
  // delta to that bind so the skin still follows the GLB's original weights.
  const bindCorrection = bones.map((bone, index) => armatureBind[index].premultiply(inverseBinds.get(bone)));
  const displayNames = bones.map((bone, index) => (bone.name && bone.name.trim()) ? bone.name.trim() : `joint-${index}`);
  const data = {
    numBones: bones.length, stdMaleParents: Int32Array.from(parents),
    stdMaleRestTranslations: translations, stdMaleRestRotations: rotations,
    // Index the joints here so the SDK doesn't apply its humanoid root and
    // pelvis rules to the authored GLB tracks.
    boneNames: bones.map((_, index) => `joint-${index}`),
  };

  return {
    displayNames,
    parents,
    async loadCharacter(scene, body) {
      const { asset, splatWeights, armatureData } = await loadVsplatAsset(scene.app, body);
      let armature, splat;
      try {
        signal.throwIfAborted();
        if (!splatWeights || armatureData?.numBones !== data.numBones ||
            splatWeights.indices.some((joint, influence) => joint >= data.numBones && splatWeights.weights[influence] > 0))
          throw new Error('The splat body and rig GLB must have matching skin joints.');
        armature = new Armature('custom-splat', data);
        armature.addToScene(scene);
        splat = new Splat(asset, new Vec3(), scene.app);
        splat.addToScene(scene);
        armature.linkSplat(splat);
        return new Character(armature, [splat], scene);
      } catch (error) {
        if (splat) splat.destroy();
        else { asset.registry?.remove(asset); asset.unload(); }
        armature?.destroy();
        throw error;
      }
    },
    loadClip(scene, id, name) {
      const clip = name == null ? gltf.animations[0] : gltf.animations.find(clip => clip.name === name);
      if (!clip) throw new Error(name == null ? 'The rig GLB has no animations.' : `The rig GLB has no animation named "${name}".`);

      // Sample the ordinary glTF tracks in the rig's own pose space. This
      // preserves joint translations and includes any animated parent nodes.
      const fps = 30, frames = Math.ceil(clip.duration * fps - 1e-4) + 1;
      const matrices = new Float32Array(frames * bones.length * 16);
      const mixer = new AnimationMixer(gltf.scene);
      const action = mixer.clipAction(clip).setLoop(LoopOnce, 1);
      action.clampWhenFinished = true;
      action.play();
      const world = bones.map(() => new Matrix4());
      for (let frame = 0; frame < frames; frame++) {
        mixer.setTime(Math.min(frame / fps, clip.duration));
        gltf.scene.updateMatrixWorld(true);
        for (let index = 0; index < bones.length; index++)
          world[index].multiplyMatrices(bones[index].matrixWorld, bindCorrection[index]);
        for (let index = 0; index < bones.length; index++)
          relative(world, index).toArray(matrices, (frame * bones.length + index) * 16);
      }
      action.stop();
      mixer.uncacheRoot(gltf.scene);
      const motion = new Animation(matrices, frames, bones.length);
      motion.translationMask.fill(1);
      motion.register(scene, id);
      return motion;
    },
  };
}
