import { Vector3 } from 'three';

/**
 * Crisp, zero-lag 2D skeleton overlay projected through the active splat camera.
 * Drawn synchronously on each splat frame so bones track orbiting & animation at 60fps.
 */
export function createBonesOverlay(hostStage) {
  const canvas = document.createElement('canvas');
  canvas.className = 'wb-bones-canvas hidden';
  hostStage.appendChild(canvas);
  const ctx = canvas.getContext('2d');
  const tmp = new Vector3();

  let enabled = false;
  let highlightedJoint = -1;

  function syncSize() {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.max(1, Math.round(hostStage.clientWidth));
    const h = Math.max(1, Math.round(hostStage.clientHeight));
    const bw = Math.round(w * dpr);
    const bh = Math.round(h * dpr);
    if (canvas.width !== bw || canvas.height !== bh) {
      canvas.width = bw;
      canvas.height = bh;
    }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return { w, h };
  }

  function setEnabled(on) {
    enabled = Boolean(on);
    canvas.classList.toggle('hidden', !enabled);
    if (!enabled) ctx.clearRect(0, 0, canvas.width, canvas.height);
  }

  function setHighlightedJoint(index) {
    highlightedJoint = Number.isInteger(index) ? index : -1;
  }

  function render(armature, worldCam, boneNames, parents) {
    if (!enabled || !armature || !worldCam) return;
    const { w, h } = syncSize();
    ctx.clearRect(0, 0, w, h);

    const numBones = armature.numBones || 0;
    if (numBones === 0) return;

    worldCam.updateMatrixWorld(true);
    worldCam.updateProjectionMatrix();

    const pts = new Array(numBones);
    for (let i = 0; i < numBones; i++) {
      const m = armature.getBoneWorldMatrix(i);
      if (!m) continue;
      const t = m.getTranslation();
      tmp.set(t.x, t.y, t.z).project(worldCam);
      const visible = tmp.z >= -1 && tmp.z <= 1;
      pts[i] = {
        x: (tmp.x * 0.5 + 0.5) * w,
        y: (-tmp.y * 0.5 + 0.5) * h,
        z: tmp.z,
        visible,
      };
    }

    // 1. Draw bone segments (parent -> child) with dark halo + bright cyan core
    ctx.lineCap = 'round';
    for (let i = 0; i < numBones; i++) {
      const pIdx = parents ? parents[i] : -1;
      if (pIdx < 0 || pIdx >= numBones) continue;
      const a = pts[pIdx];
      const b = pts[i];
      if (!a?.visible || !b?.visible) continue;
      const dx = b.x - a.x;
      const dy = b.y - a.y;
      const len = Math.hypot(dx, dy);
      if (len < 1) continue;

      const isHot = i === highlightedJoint || pIdx === highlightedJoint;

      // Dark outline for legibility on bright skin/cloth
      ctx.strokeStyle = 'rgba(10, 13, 18, 0.82)';
      ctx.lineWidth = isHot ? 6 : 4;
      ctx.beginPath();
      ctx.moveTo(a.x, a.y);
      ctx.lineTo(b.x, b.y);
      ctx.stroke();

      // Inner bone shaft
      ctx.strokeStyle = isHot ? '#f59e0b' : 'rgba(56, 189, 248, 0.92)';
      ctx.lineWidth = isHot ? 3 : 2;
      ctx.beginPath();
      ctx.moveTo(a.x, a.y);
      ctx.lineTo(b.x, b.y);
      ctx.stroke();
    }

    // 2. Draw joint circles
    for (let i = 0; i < numBones; i++) {
      const pt = pts[i];
      if (!pt?.visible) continue;
      if (pt.x < -20 || pt.x > w + 20 || pt.y < -20 || pt.y > h + 20) continue;
      const isHot = i === highlightedJoint;
      ctx.beginPath();
      ctx.arc(pt.x, pt.y, isHot ? 5.5 : 3.5, 0, Math.PI * 2);
      ctx.fillStyle = isHot ? '#fbbf24' : '#e0f2fe';
      ctx.fill();
      ctx.lineWidth = 1.5;
      ctx.strokeStyle = 'rgba(10, 13, 18, 0.9)';
      ctx.stroke();
    }

    // 3. Draw readable de-cluttered joint labels (highlighted joint always first)
    ctx.font = '600 10px system-ui, -apple-system, sans-serif';
    ctx.textBaseline = 'middle';
    const placed = [];
    const order = [];
    if (highlightedJoint >= 0 && highlightedJoint < numBones) order.push(highlightedJoint);
    for (let i = 0; i < numBones; i++) {
      if (i !== highlightedJoint) order.push(i);
    }

    for (const i of order) {
      const pt = pts[i];
      if (!pt?.visible) continue;
      if (pt.x < 4 || pt.x > w - 4 || pt.y < 10 || pt.y > h - 10) continue;

      const isHot = i === highlightedJoint;
      const rawName = boneNames?.[i] || `joint-${i}`;
      const label = rawName.startsWith(`joint-${i}`) ? `${i}` : `${i} · ${rawName}`;
      const textW = ctx.measureText(label).width;
      const padX = 4;
      const boxW = textW + padX * 2;
      const boxH = 15;
      const lx = pt.x + 7;
      const ly = pt.y - boxH / 2;

      if (!isHot) {
        let overlaps = false;
        for (const r of placed) {
          if (lx < r.x + r.w + 3 && lx + boxW + 3 > r.x && ly < r.y + r.h + 2 && ly + boxH + 2 > r.y) {
            overlaps = true;
            break;
          }
        }
        if (overlaps) continue;
      }

      placed.push({ x: lx, y: ly, w: boxW, h: boxH });

      ctx.fillStyle = isHot ? 'rgba(245, 158, 11, 0.94)' : 'rgba(15, 18, 24, 0.78)';
      ctx.beginPath();
      ctx.roundRect(lx, ly, boxW, boxH, 3);
      ctx.fill();

      ctx.strokeStyle = isHot ? '#fef3c7' : 'rgba(56, 189, 248, 0.42)';
      ctx.lineWidth = 1;
      ctx.stroke();

      ctx.fillStyle = isHot ? '#111419' : '#e2e8f0';
      ctx.fillText(label, lx + padX, pt.y + 0.5);
    }
  }

  return {
    setEnabled,
    isEnabled: () => enabled,
    setHighlightedJoint,
    render,
    dispose() {
      canvas.remove();
    },
  };
}
