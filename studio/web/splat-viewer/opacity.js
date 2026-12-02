import {
  ADDRESS_CLAMP_TO_EDGE, BLEND_NONE, CULLFACE_BACK, Entity, FILTER_NEAREST, Mat4,
  Mesh, MeshInstance, PIXELFORMAT_RGBA8, PRIMITIVE_TRIANGLES, SEMANTIC_COLOR,
  SEMANTIC_POSITION, ShaderMaterial, Texture,
} from 'playcanvas';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';

const BG = { r: 0.055, g: 0.065, b: 0.09 };

const CORE_VERTEX_GLSL = `
attribute vec3 aPosition;
attribute vec4 aColor;
uniform mat4 matrix_model;
uniform mat4 matrix_viewProjection;
varying vec3 vColor;
varying vec3 vWorldPos;
void main(void) {
  vColor = aColor.rgb;
  vec4 wp = matrix_model * vec4(aPosition, 1.0);
  vWorldPos = wp.xyz;
  gl_Position = matrix_viewProjection * wp;
}`;

const CORE_FRAGMENT_GLSL = `
uniform float uInspect;
varying vec3 vColor;
varying vec3 vWorldPos;
void main(void) {
  if (uInspect > 0.5) {
    vec3 n = normalize(cross(dFdx(vWorldPos), dFdy(vWorldPos)));
    float key = max(dot(n, normalize(vec3(0.45, 0.72, 0.52))), 0.0);
    float fill = max(dot(n, normalize(vec3(-0.6, 0.25, -0.75))), 0.0);
    vec3 base = max(vColor, vec3(0.14, 0.14, 0.16));
    gl_FragColor = vec4(clamp(base * (0.34 + 0.68 * key + 0.22 * fill) + vec3(0.05, 0.07, 0.10) * (1.0 - key), 0.0, 1.0), 1.0);
  } else {
    gl_FragColor = vec4(vColor, 1.0);
  }
}`;

const BACKFACE_ANCHOR = 'color.a *= texelFetch(splatTintTex, ivec2(1, 0), 0).r;';
const BACKFACE_DECLS = `
uniform highp sampler2D uOpacityNormalsTex;
uniform float uOpacityBackface;
uniform vec3 uOpacityCamPos;
`;
const BACKFACE_SNIPPET = `${BACKFACE_ANCHOR}
    if (uOpacityBackface > 0.5) {
        vec3 nRest = texelFetch(uOpacityNormalsTex, splat.uv, 0).xyz * 2.0 - 1.0;
        float nLen = length(nRest);
        if (nLen > 1e-4) {
            mat4 nPal = getSplatPaletteTransform();
            vec3 nWorld = normalize((matrix_model * nPal * vec4(nRest / nLen, 0.0)).xyz);
            vec3 wCenter = (matrix_model * vec4(center, 1.0)).xyz;
            vec3 vDir = normalize(uOpacityCamPos - wCenter);
            color.a *= smoothstep(-0.35, -0.05, dot(nWorld, vDir));
        }
    }`;

async function loadCoreMesh(uri, scene, signal) {
  const response = await fetch(uri, { signal });
  if (!response.ok) throw new Error(`Core mesh returned ${response.status}.`);
  const gltf = await new GLTFLoader().parseAsync(await response.arrayBuffer(), new URL('.', uri).href);
  let geom = null;
  gltf.scene.traverse(obj => { if (!geom && obj.isMesh && obj.geometry) geom = obj.geometry; });
  if (!geom) throw new Error('Core GLB has no mesh primitive.');
  const posAttr = geom.getAttribute('position');
  const colAttr = geom.getAttribute('color');
  const jntAttr = geom.getAttribute('skinIndex');
  const wgtAttr = geom.getAttribute('skinWeight');
  const idxAttr = geom.getIndex();
  if (!posAttr || !idxAttr) throw new Error('Core GLB mesh requires position and index buffers.');

  const count = posAttr.count;
  const restPos = new Float32Array(count * 3);
  for (let i = 0; i < count; i++) {
    restPos[i * 3] = posAttr.getX(i);
    restPos[i * 3 + 1] = posAttr.getY(i);
    restPos[i * 3 + 2] = posAttr.getZ(i);
  }
  const colors = new Float32Array(count * 4);
  for (let i = 0; i < count; i++) {
    colors[i * 4] = colAttr ? colAttr.getX(i) : 0.08;
    colors[i * 4 + 1] = colAttr ? colAttr.getY(i) : 0.06;
    colors[i * 4 + 2] = colAttr ? colAttr.getZ(i) : 0.05;
    colors[i * 4 + 3] = 1;
  }
  const bones = new Uint16Array(count * 4);
  const weights = new Float32Array(count * 4);
  if (jntAttr && wgtAttr) {
    for (let i = 0; i < count; i++) {
      const s = wgtAttr.getX(i) + wgtAttr.getY(i) + wgtAttr.getZ(i) + wgtAttr.getW(i);
      const inv = s > 1e-6 ? 1 / s : 0;
      bones[i * 4] = jntAttr.getX(i); bones[i * 4 + 1] = jntAttr.getY(i);
      bones[i * 4 + 2] = jntAttr.getZ(i); bones[i * 4 + 3] = jntAttr.getW(i);
      weights[i * 4] = wgtAttr.getX(i) * inv; weights[i * 4 + 1] = wgtAttr.getY(i) * inv;
      weights[i * 4 + 2] = wgtAttr.getZ(i) * inv; weights[i * 4 + 3] = wgtAttr.getW(i) * inv;
    }
  } else {
    for (let i = 0; i < count; i++) weights[i * 4] = 1;
  }
  const indices = idxAttr.array instanceof Uint32Array ? idxAttr.array : new Uint32Array(idxAttr.array);
  const posedPos = new Float32Array(restPos);

  const mesh = new Mesh(scene.graphicsDevice);
  mesh.setPositions(posedPos);
  mesh.setColors(colors);
  mesh.setIndices(indices);
  mesh.update(PRIMITIVE_TRIANGLES, true);

  const material = new ShaderMaterial({
    uniqueName: 'SplatInsetCore',
    attributes: { aPosition: SEMANTIC_POSITION, aColor: SEMANTIC_COLOR },
    vertexGLSL: CORE_VERTEX_GLSL,
    fragmentGLSL: CORE_FRAGMENT_GLSL,
  });
  material.cull = CULLFACE_BACK;
  material.depthTest = true;
  material.depthWrite = true;
  material.blendType = BLEND_NONE;
  material.setParameter('uInspect', 0);
  material.update();

  const entity = new Entity('splatInsetCore', scene.app);
  entity.addComponent('render', { meshInstances: [new MeshInstance(mesh, material)] });
  entity.enabled = false;
  scene.contentRoot.addChild(entity);

  return {
    entity, mesh, material, count, restPos, posedPos, bones, weights,
    invBind: null,
    skinMats: [],
    setVisual(writeColor, inspect) {
      const bs = this.material.blendState.clone();
      bs.setColorWrite(writeColor, writeColor, writeColor, writeColor);
      this.material.blendState = bs;
      this.material.setParameter('uInspect', inspect ? 1 : 0);
      this.material.update();
    },
    captureRest(armature) {
      if (this.invBind) return;
      const n = armature.numBones;
      this.invBind = Array.from({ length: n }, (_, i) => {
        const w = armature.getBoneWorldMatrix(i);
        return w ? w.clone().invert() : new Mat4();
      });
      this.skinMats = Array.from({ length: n }, () => new Mat4());
    },
    updatePose(armature) {
      if (!this.entity.enabled || !this.invBind) return;
      const n = this.invBind.length;
      for (let i = 0; i < n; i++) {
        const w = armature.getBoneWorldMatrix(i);
        if (w) this.skinMats[i].mul2(w, this.invBind[i]);
        else this.skinMats[i].setIdentity();
      }
      const { count: vCount, restPos: rp, posedPos: pp, bones: bi, weights: bw, skinMats } = this;
      for (let v = 0; v < vCount; v++) {
        const x = rp[v * 3], y = rp[v * 3 + 1], z = rp[v * 3 + 2];
        let ox = 0, oy = 0, oz = 0;
        for (let k = 0; k < 4; k++) {
          const w = bw[v * 4 + k];
          if (w <= 0) continue;
          const m = skinMats[bi[v * 4 + k]]?.data;
          if (!m) continue;
          ox += w * (m[0] * x + m[4] * y + m[8] * z + m[12]);
          oy += w * (m[1] * x + m[5] * y + m[9] * z + m[13]);
          oz += w * (m[2] * x + m[6] * y + m[10] * z + m[14]);
        }
        pp[v * 3] = ox; pp[v * 3 + 1] = oy; pp[v * 3 + 2] = oz;
      }
      this.mesh.setPositions(pp);
      this.mesh.update(PRIMITIVE_TRIANGLES, false);
    },
    dispose() {
      this.entity.destroy();
      this.mesh.destroy();
      this.material.destroy();
    },
  };
}

async function loadBackfaceHook(uri, splat, scene, signal) {
  const response = await fetch(uri, { signal });
  if (!response.ok) throw new Error(`Normals file returned ${response.status}.`);
  const bytes = new Uint8Array(await response.arrayBuffer());
  const expected = splat.numSplats * 4;
  if (bytes.length !== expected) {
    throw new Error(`Normals length (${bytes.length}) does not match splat count (${splat.numSplats}).`);
  }
  const { x: width, y: height } = splat.asset.resource.textureDimensions;
  const tex = new Texture(scene.graphicsDevice, {
    name: 'splatOpacityNormals',
    width, height,
    format: PIXELFORMAT_RGBA8,
    mipmaps: false,
    minFilter: FILTER_NEAREST,
    magFilter: FILTER_NEAREST,
    addressU: ADDRESS_CLAMP_TO_EDGE,
    addressV: ADDRESS_CLAMP_TO_EDGE,
  });
  const dst = tex.lock();
  dst.fill(128);
  dst.set(bytes);
  tex.unlock();

  const gsplat = splat.entity.gsplat;
  const baseCode = gsplat._workBufferModifier?.code;
  if (!baseCode || !baseCode.includes(BACKFACE_ANCHOR)) {
    tex.destroy();
    throw new Error('Active splat work-buffer shader does not expose the expected opacity hook.');
  }
  const patched = BACKFACE_DECLS + baseCode.replace(BACKFACE_ANCHOR, BACKFACE_SNIPPET);
  gsplat.setWorkBufferModifier({ glsl: patched });
  const camVec = new Float32Array(3);
  gsplat.setParameter('uOpacityNormalsTex', tex);
  gsplat.setParameter('uOpacityBackface', 0);
  gsplat.setParameter('uOpacityCamPos', camVec);

  return {
    tex, camVec, baseCode, gsplat,
    setEnabled(on) {
      this.gsplat.setParameter('uOpacityBackface', on ? 1 : 0);
    },
    updateCamera(cameraEntity) {
      const p = cameraEntity.getPosition();
      this.camVec[0] = p.x; this.camVec[1] = p.y; this.camVec[2] = p.z;
      this.gsplat.setParameter('uOpacityCamPos', this.camVec);
    },
    dispose() {
      if (this.gsplat && this.baseCode) {
        this.gsplat.setWorkBufferModifier({ glsl: this.baseCode });
      }
      this.tex.destroy();
    },
  };
}

export async function createOpacityController(scene, character, source, { grid, setRenorm, signal }) {
  const issues = [];
  let core = null, backface = null;
  if (source.core) {
    try { core = await loadCoreMesh(source.core, scene, signal); }
    catch (err) { if (signal?.aborted) throw err; issues.push(`Inset core unavailable: ${err.message}`); }
  }
  if (source.normals && character.splat) {
    try { backface = await loadBackfaceHook(source.normals, character.splat, scene, signal); }
    catch (err) { if (signal?.aborted) throw err; issues.push(`Backface normals unavailable: ${err.message}`); }
  }
  let mode = 'off';
  const available = [
    'off',
    ...(core ? ['core', 'core-depth', 'core-inspect'] : []),
    ...(backface ? ['backface'] : []),
  ];
  const splatEntity = character.splat?.entity ?? null;

  return {
    available,
    issues,
    captureRest(armature) {
      core?.captureRest(armature);
    },
    setMode(next) {
      mode = available.includes(next) ? next : 'off';
      const coreActive = mode === 'core' || mode === 'core-depth' || mode === 'core-inspect';
      if (core) {
        core.entity.enabled = coreActive;
        if (coreActive) core.setVisual(mode !== 'core-depth', mode === 'core-inspect');
      }
      if (splatEntity) splatEntity.enabled = mode !== 'core-inspect';
      if (backface) backface.setEnabled(mode === 'backface');
      const useRenorm = mode === 'backface';
      if (grid) grid.enabled = !useRenorm;
      const cam = scene.cameraEntity?.camera;
      if (cam) {
        cam.clearColor.set(useRenorm ? 0 : BG.r, useRenorm ? 0 : BG.g, useRenorm ? 0 : BG.b, useRenorm ? 0 : 1);
      }
      setRenorm(useRenorm);
      return mode;
    },
    updateFrame(armature) {
      if (core && core.entity.enabled) core.updatePose(armature);
      if (mode === 'backface' && backface) backface.updateCamera(scene.cameraEntity);
    },
    dispose() {
      if (splatEntity) splatEntity.enabled = true;
      core?.dispose(); core = null;
      backface?.dispose(); backface = null;
    },
  };
}
