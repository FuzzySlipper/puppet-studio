import { Animation, Character, Grid, Scene } from '@viggle/splat-engine';
import { Mat4 } from 'playcanvas';
import { Box3, MathUtils, PerspectiveCamera, Raycaster, Vector2, Vector3 } from 'three';
import { node } from './dom.js';
import { createFrameScheduler } from './frame-scheduler.js';
import { bindOrbitInput } from './orbit-input.js';
import { createBonesOverlay } from './bones-overlay.js';
import { mountSplatOptions } from './controls.js';
import { applyFinish, disposeFinish } from './finish.js';
import { installModifier } from './layers.js';
import { fetchJson, loadSplatSource, splatDefaults, splatFinish } from './source.js';
import { loadCustomRig } from './custom-rig.js';
import { createOpacityController } from './opacity.js';

const FOV = 42;
let nextCanvas = 0;

export function mountSplatPreview(host, panel, { asset, member, url, link, onLink, onChange }) {
  const stage = node('div', null, 'wb-splat-stage');
  const canvas = node('canvas', null, 'wb-splat-canvas');
  canvas.id = `wb-splat-canvas-${++nextCanvas}`;
  canvas.tabIndex = 0;
  canvas.setAttribute('aria-label', 'Splat character viewport');
  const status = node('output', 'Loading splat character…', 'wb-stage-error');
  stage.append(canvas, status);
  host.append(stage);
  const abort = new AbortController();
  const camera = new PerspectiveCamera(FOV, 1, 0.01, 200);
  camera.position.set(3, 1.15, 0);
  const orbit = bindOrbitInput(camera, canvas);
  const { controls } = orbit;
  controls.target.set(0, 1, 0);
  controls.minDistance = 0.05; controls.maxDistance = 100;
  controls.update();
  const finishState = {};
  const bonesOverlay = createBonesOverlay(stage);
  const worldCam = new PerspectiveCamera(FOV, 1, 0.01, 200);
  let scene, character, source, modifier, options, layerSplat, underSplat, finishAbort, opacityController, grid;
  let restInvBind = null, boneDisplayNames = [], boneParents = null;
  let layerVersion = 0, layer = 'off', finish = 'native', opacity = 'off', renorm = false, clip = 'rest', playing = false, rootMotion = false;
  let loop = true, speed = 1, clips = [], layerIssue = '', finishIssue = '';
  let ready = false, poseDirty = false, primeChain = false;
  let autoFrame = true, updatingCamera = false, cameraTimer, sharedCamera = '';
  const scheduler = createFrameScheduler(draw, {
    request: requestAnimationFrame, cancel: cancelAnimationFrame,
    visible: () => ready && !document.hidden && stage.isConnected && !!stage.clientWidth && !!stage.clientHeight,
  });
  const armature = () => character.armature;
  const fraction = () => armature().animationDuration ? character.animationTime / armature().animationDuration : 0;
  const redraw = () => scheduler.invalidate();
  const visibilityChanged = () => scheduler.visibilityChanged();
  document.addEventListener('visibilitychange', visibilityChanged);

  function syncSceneCamera() {
    // Keep the orbit relative to the figure so it follows root motion without
    // discarding the user's pan, zoom or angle.
    const { x, y, z } = character.getPosition();
    scene.cameraEntity.setPosition(camera.position.x + x, camera.position.y + y, camera.position.z + z);
    scene.cameraEntity.lookAt(controls.target.x + x, controls.target.y + y, controls.target.z + z);
  }
  function evaluatePose(dt) {
    const rig = armature();
    if (primeChain && modifier.chain && clip !== 'rest') {
      // Recreate the test page's one-second lead-in when seeking a chain pose.
      // Only the final pose needs posed centers for the depth sort.
      const end = character.animationTime, skip = rig.skipPositions;
      modifier.chain.reset();
      rig.skipPositions = true; rig.paused = true;
      for (let frame = Math.max(0, end - rig.frameRate); frame < end; frame += rig.frameRate * speed / 60) {
        character.animationTime = frame;
        rig.update(1 / 60);
      }
      rig.skipPositions = skip; rig.paused = !playing;
      character.animationTime = end;
    }
    primeChain = false; poseDirty = false;
    rig.update(dt);
  }
  function draw(dt) {
    const app = scene.app;
    syncSceneCamera();
    if (playing || poseDirty) evaluatePose(playing ? dt : 0);
    syncSceneCamera();
    opacityController?.updateFrame(armature());
    // Use the SDK's app and resize hooks, with Workbench owning the clock.
    // A worker sort can request one more draw without ticking the held pose.
    app.update(dt);
    app.fire('framerender');
    app.render();
    app.fire('frameend');
    if (bonesOverlay.isEnabled() && character) {
      const p = character.getPosition();
      worldCam.aspect = camera.aspect;
      worldCam.position.set(camera.position.x + p.x, camera.position.y + p.y, camera.position.z + p.z);
      worldCam.lookAt(controls.target.x + p.x, controls.target.y + p.y, controls.target.z + p.z);
      bonesOverlay.render(armature(), worldCam, boneDisplayNames, boneParents);
    }
    if (playing && armature().isFinished) { setPlaying(false); publish(); }
  }

  function setPlaying(value) {
    playing = value && clip !== 'rest';
    armature().paused = !playing;
    scheduler.play(playing);
  }
  function startClip(id, frame = 0) {
    clip = id;
    if (clip === 'rest') { armature().rootMotion = false; character.stop(); }
    else {
      character.playAnimation(id, { loop, rootMotion });
      armature().playbackSpeed = speed;
      character.animationTime = Math.min(frame, armature().animationDuration - 0.001);
    }
    modifier.chain?.reset();
    poseDirty = true;
  }

  function fit(yaw) {
    const forward = camera.position.clone().sub(controls.target).normalize();
    if (yaw != null) {
      const angle = MathUtils.degToRad(yaw), pitch = MathUtils.degToRad(4);
      forward.set(Math.sin(angle)*Math.cos(pitch), Math.sin(pitch), Math.cos(angle)*Math.cos(pitch));
    }
    const box = new Box3();
    for (const splat of [character.splat, layerSplat, underSplat].filter(Boolean)) {
      const bounds = splat.getWorldAabb();
      const min = bounds.getMin(), max = bounds.getMax();
      box.expandByPoint(new Vector3(min.x, min.y, min.z));
      box.expandByPoint(new Vector3(max.x, max.y, max.z));
    }
    const p = character.getPosition();
    const center = box.getCenter(new Vector3());
    controls.target.copy(center).sub(new Vector3(p.x, p.y, p.z));
    const right = new Vector3().crossVectors(camera.up, forward).normalize();
    const up = new Vector3().crossVectors(forward, right);
    const tan = Math.tan(MathUtils.degToRad(FOV / 2));
    let distance = 0.05;
    for (const x of [box.min.x, box.max.x]) for (const y of [box.min.y, box.max.y]) for (const z of [box.min.z, box.max.z]) {
      const corner = new Vector3(x, y, z).sub(center);
      distance = Math.max(distance, corner.dot(forward) + Math.max(
        Math.abs(corner.dot(up)) / tan, Math.abs(corner.dot(right)) / (tan * camera.aspect)));
    }
    camera.position.copy(controls.target).addScaledVector(forward, distance * 1.12);
    updateCamera();
    autoFrame = true;
  }
  function initialYaw() {
    if (source.rig) return 0;
    const names = armature().rigBoneNames;
    const left = armature().getBoneWorldMatrix(names.indexOf('thigh_l'))?.getTranslation();
    const right = armature().getBoneWorldMatrix(names.indexOf('thigh_r'))?.getTranslation();
    return left && right ? MathUtils.radToDeg(Math.atan2(right.z - left.z, left.x - right.x)) : 90;
  }
  function updateCamera() {
    updatingCamera = true; controls.update(); updatingCamera = false;
    redraw();
  }
  function view() {
    const forward = camera.getWorldDirection(new Vector3());
    return { cameraX: camera.position.x, cameraY: camera.position.y, cameraZ: camera.position.z,
      targetX: controls.target.x, targetY: controls.target.y, targetZ: controls.target.z,
      pitch: MathUtils.radToDeg(Math.asin(forward.y)), yaw: MathUtils.radToDeg(Math.atan2(-forward.x, -forward.z)),
      near: camera.near, far: camera.far, autoFrameOnOpen: autoFrame };
  }
  function resize() {
    if (!stage.clientWidth || !stage.clientHeight) return;
    camera.aspect = stage.clientWidth / stage.clientHeight; camera.updateProjectionMatrix();
    if (ready && autoFrame) fit();
    redraw();
  }
  const resizeObserver = new ResizeObserver(resize);
  resizeObserver.observe(stage);

  function writeCamera() {
    sharedCamera = [...camera.position, ...controls.target].map(n => Number(n.toFixed(5))).join(',');
  }
  function cameraChanged() {
    redraw();
    if (!ready || updatingCamera) return;
    autoFrame = false; writeCamera();
    clearTimeout(cameraTimer);
    cameraTimer = setTimeout(publish, 100);
  }
  controls.addEventListener('change', cameraChanged);
  controls.addEventListener('end', () => { clearTimeout(cameraTimer); publish(); });

  function publish() {
    if (!ready) return;
    options.update({ clip, layer, finish, opacity, rootMotion,
      notice: [layerIssue, finishIssue, ...(opacityController?.issues ?? []), ...source.issues].filter(Boolean).join(' ') });
    onLink({ clip, layer, finish, opacity: opacity === 'off' ? '' : opacity, rootMotion: rootMotion ? '1' : '0', speed: String(speed), loop: loop ? '1' : '0',
      pose: !playing && clip !== 'rest' ? String(Number(fraction().toFixed(6))) : '', camera: sharedCamera });
    onChange();
  }
  async function setLayer(key) {
    const version = ++layerVersion;
    const current = () => !abort.signal.aborted && version === layerVersion;
    if (key === layer) { layerIssue = ''; publish(); return; }
    let next;
    try {
      const def = source.layers[key];
      const chain = def?.chain ? await fetchJson(def.chain, abort.signal) : null;
      if (!current()) return;
      next = def ? await character.addVariantSplat(def.file) : null;
      // The body part a covering layer hides is its own file, shown while no such layer is on.
      const wantUnder = !!source.under && !def?.covers;
      const under = wantUnder && !underSplat ? await character.addVariantSplat(source.under) : null;
      if (!current()) {
        if (!abort.signal.aborted) for (const splat of [next, under]) if (splat) character.removeVariantSplat(splat);
        return;
      }
      modifier.setChain(chain);
      if (layerSplat) character.removeVariantSplat(layerSplat);
      if (under) underSplat = under;
      else if (!wantUnder && underSplat) { character.removeVariantSplat(underSplat); underSplat = null; }
      layerSplat = next; layer = key; layerIssue = '';
      poseDirty = true; primeChain = !playing;
      redraw(); publish();
    } catch (error) {
      if (!current()) return;
      if (next) character.removeVariantSplat(next);
      layer ??= 'off';
      layerIssue = `Layer could not open: ${error.message}`;
      publish();
    }
  }
  async function setFinish(value) {
    finishAbort?.abort();
    const { signal } = finishAbort = new AbortController();
    try {
      const next = splatFinish(value, source.palettes);
      await applyFinish(scene, { ...next.spec, renorm }, finishState, { embedded: true, signal });
      if (signal.aborted) return;
      finish = next.value; finishIssue = '';
      redraw(); publish();
    } catch (error) {
      if (signal.aborted) return;
      finishIssue = `Finish could not open: ${error.message}`;
      publish();
    }
  }
  async function setOpacity(value) {
    if (!opacityController) { opacity = 'off'; return; }
    opacity = opacityController.setMode(value);
    poseDirty = true;
    await setFinish(finish);
    redraw(); publish();
  }
  function setRootMotion(on) {
    rootMotion = on;
    armature().rootMotion = on && clip !== 'rest';
    poseDirty = true; primeChain = !playing;
    redraw(); publish();
  }

  async function load() {
    source = await loadSplatSource(asset, member, url, abort.signal);
    if (abort.signal.aborted) return;
    const loadedScene = await Scene.create(canvas, {
      backend: 'webgl', fov: FOV, near: camera.near, far: camera.far,
      bgColor: { r: 0.055, g: 0.065, b: 0.09, a: 1 }, maxPixelRatio: 2,
      loadSkeleton: !source.rig,
      depth: !!source.core,
      preserveDrawingBuffer: true,
    });
    if (abort.signal.aborted) { loadedScene.destroy(); return; }
    scene = loadedScene;
    scene.setSuspended(true);
    const customRig = source.rig ? await loadCustomRig(source.rig, abort.signal) : null;
    if (abort.signal.aborted) return;
    const animations = Object.entries(source.clips).map(async ([id, clip]) => {
      try {
        const motion = customRig ? customRig.loadClip(scene, id, clip.animation) :
          await Animation.loadGlb(scene, clip.file, id, clip.animation);
        return { id, name: clip.label ?? id, frames: motion.numFrames };
      } catch (error) {
        source.issues.push(`Clip "${id}" could not open: ${error.message}`);
        delete source.clips[id];
        return null;
      }
    });
    const loadedCharacter = customRig ? await customRig.loadCharacter(scene, source.body) :
      await Character.load(scene, source.body);
    if (abort.signal.aborted) { loadedCharacter.destroy(); return; }
    character = loadedCharacter;
    character.disableAutoUpdate();
    const loadedClips = (await Promise.all(animations)).filter(Boolean);
    if (abort.signal.aborted) return;
    clips = loadedClips.map(({ id, name, frames }) => ({ id, name, duration: frames / armature().frameRate }));
    if (clips.length) clips.push({ id: 'rest', name: 'Rest pose', duration: 0 });
    const defaults = splatDefaults(source, link);
    ({ rootMotion, loop, speed } = defaults);
    if (customRig) rootMotion = false;
    const fits = Object.fromEntries(Object.entries(source.clips).filter(([, c]) => Number.isFinite(c.k))
      .map(([id, c]) => [id, { k: c.k, A: c.A ?? 0 }]));
    modifier = installModifier(character, { fits, abduct: Number(source.arms?.abduct) || 0, forearm: Number(source.arms?.forearm) || 0 });
    grid = Grid.create(scene);
    // Capture rest-pose inverse bind matrices + bone display names & parent hierarchy before any clip runs.
    armature().update(0);
    {
      const rig = armature();
      const n = rig.numBones || 0;
      restInvBind = Array.from({ length: n }, (_, i) => {
        const m = rig.getBoneWorldMatrix(i);
        return m ? m.clone().invert() : new Mat4();
      });
      boneDisplayNames = customRig?.displayNames
        ?? Array.from({ length: n }, (_, i) => rig.rigBoneNames?.[i] || `joint-${i}`);
      boneParents = customRig?.parents
        ?? (rig.armatureData?.parents441?.length === n ? rig.armatureData.parents441 : rig.armatureData?.stdMaleParents)
        ?? null;
    }
    if (source.core || source.normals) {
      opacityController = await createOpacityController(scene, character, source, {
        grid, setRenorm: on => { renorm = on; }, signal: abort.signal,
      });
      if (abort.signal.aborted) return;
      opacityController.captureRest(armature());
    }
    resize();
    fit(90);
    syncSceneCamera();
    startClip(defaults.clip, (defaults.pose ?? 0) * (loadedClips.find(c => c.id === defaults.clip)?.frames ?? 0));
    layer = null;   // so the first call also links the covered body part when it starts with no layer
    await setLayer(defaults.layer);
    if (abort.signal.aborted) return;
    if (opacityController) opacity = opacityController.setMode(defaults.opacity);
    await setFinish(defaults.finish);
    if (abort.signal.aborted) return;
    evaluatePose(0);
    fit(initialYaw());
    const coords = link.camera?.split(',').map(Number);
    if (coords?.length === 6 && coords.every(Number.isFinite)) {
      camera.position.fromArray(coords); controls.target.fromArray(coords, 3);
      if (camera.position.distanceToSquared(controls.target) > 1e-6) {
        updateCamera(); autoFrame = false; writeCamera();
      } else fit(initialYaw());
    }
    options = mountSplatOptions(panel, source, {
      setLayer, setFinish, setOpacity, setRootMotion,
      opacityModes: opacityController?.available ?? ['off'],
    });
    // PlayCanvas emits this when the async WebGL sort result is available.
    scene.app.scene.on('gsplat:sorted', redraw);
    status.hidden = true;
    ready = true;
    setPlaying(defaults.pose == null);
    publish();
  }

  function handle(intent) {
    if (!ready) return ['fit-view', 'model-playback', 'set-camera'].includes(intent.action);
    switch (intent.action) {
      case 'fit-view':
        if (poseDirty) evaluatePose(0);
        fit(); writeCamera(); break;
      case 'set-camera': {
        const distance = camera.position.distanceTo(controls.target);
        const yaw = MathUtils.degToRad(intent.yaw), pitch = MathUtils.degToRad(intent.pitch);
        camera.position.set(intent.cameraX, intent.cameraY, intent.cameraZ);
        controls.target.copy(camera.position).addScaledVector(
          new Vector3(-Math.sin(yaw)*Math.cos(pitch), Math.sin(pitch), -Math.cos(yaw)*Math.cos(pitch)), distance);
        updateCamera(); autoFrame = false; writeCamera(); break;
      }
      case 'model-playback':
        if (intent.command === 'select') {
          startClip(intent.clip); setPlaying(true);
        } else if (clip !== 'rest') {
          if (intent.speed != null) speed = armature().playbackSpeed = intent.speed;
          if (intent.loop != null && loop !== intent.loop) {
            loop = intent.loop;
            const frame = character.animationTime;
            character.playAnimation(clip, { loop, rootMotion }); character.animationTime = frame;
            armature().playbackSpeed = speed; armature().paused = !playing; poseDirty = true;
          }
          if (intent.command === 'sample') {
            character.animationTime = Math.min(intent.sample * armature().animationDuration, armature().animationDuration - 0.001);
            poseDirty = primeChain = true; setPlaying(false);
          } else if (intent.command === 'pause') setPlaying(false);
          else if (intent.command === 'reset' || intent.command === 'play') {
            if (intent.command === 'reset' || armature().isFinished) startClip(clip);
            setPlaying(true);
          }
        }
        break;
      default: return false;
    }
    redraw(); publish(); return true;
  }
  function release() {
    finishAbort?.abort();
    disposeFinish(finishState);
    opacityController?.dispose(); opacityController = null;
    character?.destroy(); character = null;
    scene?.destroy(); scene = null;
  }
  load().catch(error => {
    if (abort.signal.aborted) return;
    release();
    status.textContent = `Splat preview unavailable: ${error.message}`;
  });
  function pickJointAtClient(clientX, clientY) {
    if (!ready || !character) return null;
    const rect = stage.getBoundingClientRect();
    if (rect.width < 1 || rect.height < 1) return null;
    const ndc = new Vector2(
      ((clientX - rect.left) / rect.width) * 2 - 1,
      -((clientY - rect.top) / rect.height) * 2 + 1,
    );
    const p = character.getPosition();
    const worldCam = camera.clone();
    worldCam.position.set(camera.position.x + p.x, camera.position.y + p.y, camera.position.z + p.z);
    worldCam.lookAt(controls.target.x + p.x, controls.target.y + p.y, controls.target.z + p.z);
    worldCam.updateMatrixWorld(true);
    const raycaster = new Raycaster();
    raycaster.setFromCamera(ndc, worldCam);

    const rig = armature();
    const numBones = rig.numBones || boneDisplayNames.length;
    let best = null;
    const pt = new Vector3();
    for (let i = 0; i < numBones; i++) {
      const m = rig.getBoneWorldMatrix(i);
      if (!m) continue;
      const t = m.getTranslation();
      pt.set(t.x, t.y, t.z);
      const dist = raycaster.ray.distanceToPoint(pt);
      if (!best || dist < best.dist) {
        best = {
          jointIndex: i,
          jointName: boneDisplayNames[i] || `joint-${i}`,
          world: [Number(pt.x.toFixed(5)), Number(pt.y.toFixed(5)), Number(pt.z.toFixed(5))],
          dist,
        };
      }
    }
    return best;
  }

  function computeSkinMatrices() {
    if (!ready || !character || !restInvBind) return null;
    const rig = armature();
    const n = restInvBind.length;
    const tmp = new Mat4();
    const out = new Array(n);
    for (let i = 0; i < n; i++) {
      const w = rig.getBoneWorldMatrix(i);
      if (w) tmp.mul2(w, restInvBind[i]);
      else tmp.setIdentity();
      out[i] = Array.from(tmp.data, v => Number(v.toFixed(6)));
    }
    return out;
  }

  function capturePng() {
    if (!ready || !scene) return null;
    draw(0);
    try { return canvas.toDataURL('image/png'); }
    catch { return null; }
  }

  function getAnnotationContext() {
    if (!ready || !character) return null;
    const p = character.getPosition();
    const descriptor = asset.artifacts?.find(m => m.mediaType === 'application/vnd.viggle.splat-character+json');
    return {
      stage,
      canvas,
      bodyUri: source.body,
      manifestUri: descriptor ? url(descriptor.uri) : null,
      pose: {
        clip,
        layer: layer || 'off',
        finish: finish || 'native',
        pose: clip !== 'rest' ? Number(fraction().toFixed(6)) : 0,
        characterPosition: [Number(p.x.toFixed(5)), Number(p.y.toFixed(5)), Number(p.z.toFixed(5))],
        skinMatrices: clip !== 'rest' ? computeSkinMatrices() : null,
        boneNames: boneDisplayNames.length ? [...boneDisplayNames] : null,
      },
      camera: {
        position: [
          Number((camera.position.x + p.x).toFixed(5)),
          Number((camera.position.y + p.y).toFixed(5)),
          Number((camera.position.z + p.z).toFixed(5)),
        ],
        target: [
          Number((controls.target.x + p.x).toFixed(5)),
          Number((controls.target.y + p.y).toFixed(5)),
          Number((controls.target.z + p.z).toFixed(5)),
        ],
        fov: FOV,
        viewportWidth: Math.max(1, Math.round(stage.clientWidth)),
        viewportHeight: Math.max(1, Math.round(stage.clientHeight)),
      },
      pause() { setPlaying(false); redraw(); publish(); },
      pickJointAtClient,
      setHighlightedJoint(index) { bonesOverlay.setHighlightedJoint(index); redraw(); },
      capturePng,
    };
  }

  async function restoreTicketView(ticket) {
    if (!ready || !ticket) return;
    if (ticket.pose?.layer && ticket.pose.layer !== layer && (ticket.pose.layer === 'off' || Object.hasOwn(source.layers, ticket.pose.layer))) {
      await setLayer(ticket.pose.layer);
    }
    if (ticket.pose?.clip) {
      const targetClip = ticket.pose.clip;
      if (targetClip === 'rest' || Object.hasOwn(source.clips, targetClip)) {
        const dur = targetClip === 'rest' ? 0 : (clips.find(c => c.id === targetClip)?.duration ?? 0);
        startClip(targetClip, 0);
        if (targetClip !== 'rest' && dur > 0) {
          character.animationTime = Math.min((ticket.pose.pose || 0) * armature().animationDuration, armature().animationDuration - 0.001);
          poseDirty = primeChain = true;
        }
        setPlaying(false);
        evaluatePose(0);
      }
    }
    if (ticket.camera?.position?.length === 3 && ticket.camera?.target?.length === 3) {
      const p = character.getPosition();
      camera.position.set(
        ticket.camera.position[0] - p.x,
        ticket.camera.position[1] - p.y,
        ticket.camera.position[2] - p.z,
      );
      controls.target.set(
        ticket.camera.target[0] - p.x,
        ticket.camera.target[1] - p.y,
        ticket.camera.target[2] - p.z,
      );
      autoFrame = false;
      updateCamera();
      writeCamera();
    }
    redraw();
    publish();
  }

  return {
    view, handle,
    getAnnotationContext,
    restoreTicketView,
    setShowBones(on) { bonesOverlay.setEnabled(on); redraw(); },
    getShowBones: () => bonesOverlay.isEnabled(),
    setHighlightedJoint(index) { bonesOverlay.setHighlightedJoint(index); redraw(); },
    playback: () => ready ? { splat: true, joints: armature().numBones, clips, clip, playing, loop, speed,
      sample: fraction(), status: clip === 'rest' ? 'Splat rest pose' : playing ? 'Splat playing' : 'Splat paused' } : null,
    dispose() {
      abort.abort(); clearTimeout(cameraTimer); ready = false;
      scheduler.dispose(); resizeObserver.disconnect(); orbit.dispose();
      document.removeEventListener('visibilitychange', visibilityChanged);
      bonesOverlay.dispose();
      options?.dispose(); release(); stage.remove();
    },
  };
}
