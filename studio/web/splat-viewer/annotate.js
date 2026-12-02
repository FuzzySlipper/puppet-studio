/**
 * Lightweight 60fps 2D mask + 3D joint-anchor annotation overlay for Studio's splat viewer.
 * Captures a durable Repair Ticket (camera, pose, masks, anchors, before/overlay PNGs)
 * so agents can run headless splat repairs on the exact marked surface.
 */
export function mountSplatAnnotator(hostStage, options = {}) {
  const { getContext, getAssetMeta, onSaved, onClose, showToast, submitTicket, ticketsEndpoint = '/api/splat-tickets' } = options;

  const state = {
    tool: 'defect', // 'defect' | 'sample' | 'erase' | 'orbit'
    radius: 22,
    kind: 'color_smear',
    strokes: [], // { tool: 'defect'|'sample'|'erase', radius, points: [[x,y], ...] }
    anchors: [],
    pickedJoint: null,
    lockJoint: false,
    saving: false,
  };

  const root = document.createElement('div');
  root.className = 'splat-anno-root';
  root.innerHTML = `
    <canvas class="splat-anno-canvas"></canvas>
    <div class="splat-anno-cursor hidden"></div>

    <div class="splat-anno-hud">
      <div class="segmented" role="group" aria-label="Mark tool">
        <button class="seg-btn active" data-tool="defect" title="Paint defect region (Red)">● Defect</button>
        <button class="seg-btn" data-tool="sample" title="Paint clean reference to match (Green)">● Sample</button>
        <button class="seg-btn" data-tool="erase" title="Erase strokes">Erase</button>
        <button class="seg-btn" data-tool="orbit" title="Reposition camera">Orbit</button>
      </div>
      <label class="splat-anno-size" title="Brush radius ([ / ])">
        <span>Size</span>
        <input class="anno-radius" type="range" min="6" max="72" value="22" />
        <span class="anno-radius-val">22px</span>
      </label>
      <label class="splat-anno-joint hidden" title="Restrict repair to this skeleton joint">
        <input class="anno-lock-joint" type="checkbox" />
        <span class="anno-joint-label">Joint</span>
      </label>
      <button class="btn btn-compact anno-undo" type="button" title="Undo last stroke (Ctrl+Z)">Undo</button>
      <button class="btn btn-compact anno-clear" type="button" title="Clear strokes">Clear</button>
      <button class="btn btn-compact anno-close" type="button" title="Exit Mark Defect (Esc)">✕</button>
    </div>

    <form class="splat-anno-bar">
      <div class="segmented kind-seg anno-kind-seg" role="group" aria-label="Defect category">
        <button type="button" class="seg-btn" data-kind="floater">Floater</button>
        <button type="button" class="seg-btn active" data-kind="color_smear">Color / Smear</button>
        <button type="button" class="seg-btn" data-kind="hole">Hole</button>
        <button type="button" class="seg-btn" data-kind="seam">Seam</button>
        <button type="button" class="seg-btn" data-kind="skinning">Skinning</button>
      </div>
      <input class="triage-note-input anno-note" type="text" placeholder="Describe fix… e.g. remove green smear, match green sample" autocomplete="off" />
      <button class="btn btn-primary anno-save" type="submit">Save Ticket</button>
    </form>
  `;

  hostStage.appendChild(root);

  const q = (sel) => root.querySelector(sel);
  const canvas = q('.splat-anno-canvas');
  const ctx2d = canvas.getContext('2d');
  const cursor = q('.splat-anno-cursor');
  const radiusInput = q('.anno-radius');
  const radiusVal = q('.anno-radius-val');
  const jointWrap = q('.splat-anno-joint');
  const jointCheckbox = q('.anno-lock-joint');
  const jointLabel = q('.anno-joint-label');
  const noteInput = q('.anno-note');
  const saveBtn = q('.anno-save');

  function syncCanvasSize() {
    const w = Math.max(1, Math.round(hostStage.clientWidth));
    const h = Math.max(1, Math.round(hostStage.clientHeight));
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w;
      canvas.height = h;
      redrawOverlay();
    }
  }

  function drawStrokeList(targetCtx, strokes, filterTool, color) {
    targetCtx.save();
    targetCtx.lineCap = 'round';
    targetCtx.lineJoin = 'round';
    for (const s of strokes) {
      if (s.tool === 'erase') {
        targetCtx.globalCompositeOperation = 'destination-out';
        targetCtx.strokeStyle = 'rgba(0,0,0,1)';
        targetCtx.fillStyle = 'rgba(0,0,0,1)';
      } else if (s.tool === filterTool) {
        targetCtx.globalCompositeOperation = 'source-over';
        targetCtx.strokeStyle = color;
        targetCtx.fillStyle = color;
      } else {
        continue;
      }
      if (s.points.length === 1) {
        const [x, y] = s.points[0];
        targetCtx.beginPath();
        targetCtx.arc(x, y, s.radius, 0, Math.PI * 2);
        targetCtx.fill();
      } else if (s.points.length > 1) {
        targetCtx.lineWidth = s.radius * 2;
        targetCtx.beginPath();
        targetCtx.moveTo(s.points[0][0], s.points[0][1]);
        for (let i = 1; i < s.points.length; i++) {
          targetCtx.lineTo(s.points[i][0], s.points[i][1]);
        }
        targetCtx.stroke();
      }
    }
    targetCtx.restore();
  }

  function renderMaskCanvas(filterTool, color = '#ffffff') {
    const off = document.createElement('canvas');
    off.width = canvas.width;
    off.height = canvas.height;
    const octx = off.getContext('2d');
    drawStrokeList(octx, state.strokes, filterTool, color);
    return off;
  }

  function hasNonEmptyAlpha(offCanvas) {
    const data = offCanvas.getContext('2d').getImageData(0, 0, offCanvas.width, offCanvas.height).data;
    for (let i = 3; i < data.length; i += 4) {
      if (data[i] > 8) return true;
    }
    return false;
  }

  function redrawOverlay() {
    ctx2d.clearRect(0, 0, canvas.width, canvas.height);
    if (state.strokes.length === 0) return;

    const defectLayer = renderMaskCanvas('defect', '#f87171');
    const sampleLayer = renderMaskCanvas('sample', '#34d399');

    ctx2d.save();
    ctx2d.globalAlpha = 0.52;
    ctx2d.drawImage(defectLayer, 0, 0);
    ctx2d.drawImage(sampleLayer, 0, 0);
    ctx2d.restore();
  }

  function setTool(nextTool) {
    state.tool = nextTool;
    root.querySelectorAll('[data-tool]').forEach((b) => {
      b.classList.toggle('active', b.dataset.tool === nextTool);
    });
    const isOrbit = nextTool === 'orbit';
    canvas.classList.toggle('pass-through', isOrbit);
    if (isOrbit) cursor.classList.add('hidden');
  }

  function setRadius(r) {
    state.radius = Math.max(6, Math.min(72, Math.round(r)));
    radiusInput.value = String(state.radius);
    radiusVal.textContent = `${state.radius}px`;
    cursor.style.width = `${state.radius * 2}px`;
    cursor.style.height = `${state.radius * 2}px`;
  }

  function updateCursorVisual(e) {
    if (state.tool === 'orbit') {
      cursor.classList.add('hidden');
      return;
    }
    const rect = canvas.getBoundingClientRect();
    const x = e.clientX - rect.left;
    const y = e.clientY - rect.top;
    cursor.classList.remove('hidden');
    cursor.style.width = `${state.radius * 2}px`;
    cursor.style.height = `${state.radius * 2}px`;
    cursor.style.transform = `translate3d(${x - state.radius}px, ${y - state.radius}px, 0)`;
    cursor.dataset.tool = state.tool;
  }

  function updatePickedJoint(hit) {
    if (!hit) return;
    state.pickedJoint = hit;
    jointWrap.classList.remove('hidden');
    jointLabel.textContent = `Joint: ${hit.jointName}`;
    getContext()?.setHighlightedJoint?.(hit.jointIndex);
  }

  let activeStroke = null;

  canvas.addEventListener('pointerdown', (e) => {
    if (state.tool === 'orbit' || e.button !== 0) return;
    e.stopPropagation();
    const rect = canvas.getBoundingClientRect();
    const x = e.clientX - rect.left;
    const y = e.clientY - rect.top;
    activeStroke = { tool: state.tool, radius: state.radius, points: [[x, y]] };
    state.strokes.push(activeStroke);
    canvas.setPointerCapture(e.pointerId);

    const annoCtx = getContext();
    if (annoCtx && (state.tool === 'defect' || state.tool === 'sample')) {
      const hit = annoCtx.pickJointAtClient(e.clientX, e.clientY);
      if (hit) {
        if (state.tool === 'defect') updatePickedJoint(hit);
        state.anchors.push({
          kind: state.tool,
          world: hit.world,
          jointIndex: hit.jointIndex,
          jointName: hit.jointName,
          radius: Number((state.radius * 0.0025).toFixed(4)),
        });
      }
    }
    redrawOverlay();
  });

  canvas.addEventListener('pointermove', (e) => {
    updateCursorVisual(e);
    if (!activeStroke) return;
    e.stopPropagation();
    const rect = canvas.getBoundingClientRect();
    const x = e.clientX - rect.left;
    const y = e.clientY - rect.top;
    const prev = activeStroke.points[activeStroke.points.length - 1];
    if (!prev || Math.hypot(x - prev[0], y - prev[1]) >= 2) {
      activeStroke.points.push([x, y]);
      redrawOverlay();
    }
  });

  const endStroke = () => { activeStroke = null; };
  canvas.addEventListener('pointerup', endStroke);
  canvas.addEventListener('pointercancel', endStroke);
  canvas.addEventListener('pointerleave', () => cursor.classList.add('hidden'));

  // HUD controls
  root.querySelectorAll('[data-tool]').forEach((btn) => {
    btn.addEventListener('click', () => setTool(btn.dataset.tool));
  });
  root.querySelectorAll('.anno-kind-seg [data-kind]').forEach((btn) => {
    btn.addEventListener('click', () => {
      state.kind = btn.dataset.kind;
      root.querySelectorAll('.anno-kind-seg [data-kind]').forEach((b) => b.classList.toggle('active', b === btn));
    });
  });

  radiusInput.addEventListener('input', () => setRadius(Number(radiusInput.value)));
  jointCheckbox.addEventListener('change', () => { state.lockJoint = jointCheckbox.checked; });

  q('.anno-undo').addEventListener('click', () => {
    state.strokes.pop();
    redrawOverlay();
  });

  q('.anno-clear').addEventListener('click', () => {
    state.strokes = [];
    state.anchors = [];
    redrawOverlay();
  });

  q('.anno-close').addEventListener('click', () => onClose?.());

  async function buildOverlayPng(beforeDataUrl) {
    if (!beforeDataUrl) return null;
    return new Promise((resolve) => {
      const img = new Image();
      img.onload = () => {
        const comp = document.createElement('canvas');
        comp.width = canvas.width;
        comp.height = canvas.height;
        const c = comp.getContext('2d');
        c.drawImage(img, 0, 0, comp.width, comp.height);
        c.drawImage(canvas, 0, 0, comp.width, comp.height);
        try { resolve(comp.toDataURL('image/png')); }
        catch { resolve(null); }
      };
      img.onerror = () => resolve(null);
      img.src = beforeDataUrl;
    });
  }

  q('.splat-anno-bar').addEventListener('submit', async (e) => {
    e.preventDefault();
    if (state.saving) return;

    const annoCtx = getContext();
    const meta = getAssetMeta();
    if (!annoCtx || !meta) {
      showToast?.('Splat viewer is not ready yet.');
      return;
    }

    const defectMaskCanvas = renderMaskCanvas('defect', '#ffffff');
    const sampleMaskCanvas = renderMaskCanvas('sample', '#ffffff');
    const hasDefect = hasNonEmptyAlpha(defectMaskCanvas);
    const hasSample = hasNonEmptyAlpha(sampleMaskCanvas);

    if (!hasDefect && state.anchors.length === 0) {
      showToast?.('Paint over the defect area in red first.');
      return;
    }

    state.saving = true;
    saveBtn.disabled = true;
    saveBtn.textContent = 'Saving…';

    try {
      const beforePng = annoCtx.capturePng();
      const overlayPng = await buildOverlayPng(beforePng);
      const targetMaskPng = hasDefect ? defectMaskCanvas.toDataURL('image/png') : null;
      const sampleMaskPng = hasSample ? sampleMaskCanvas.toDataURL('image/png') : null;

      const payload = {
        root: meta.root,
        assetId: meta.id,
        member: meta.member || null,
        title: meta.title || meta.id,
        bodyUri: annoCtx.bodyUri || null,
        manifestUri: annoCtx.manifestUri || null,
        kind: state.kind,
        note: noteInput.value.trim(),
        pose: annoCtx.pose,
        camera: annoCtx.camera,
        anchors: state.anchors.slice(-16),
        jointFilter: state.pickedJoint
          ? {
              enabled: state.lockJoint,
              jointIndex: state.pickedJoint.jointIndex,
              jointName: state.pickedJoint.jointName,
            }
          : null,
        targetMaskPng,
        sampleMaskPng,
        beforePng,
        overlayPng,
      };

      let ticket = null;
      if (typeof submitTicket === 'function') {
        ticket = await submitTicket(payload);
      } else {
        const res = await fetch(ticketsEndpoint, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(payload),
        });
        const data = await res.json().catch(() => null);
        if (!res.ok || !data?.ticket) throw new Error(data?.error || `HTTP ${res.status}`);
        ticket = data.ticket;
      }

      state.strokes = [];
      state.anchors = [];
      noteInput.value = '';
      redrawOverlay();
      showToast?.(`Saved repair ticket ${ticket?.id || ''}`.trim());
      onSaved?.(ticket);
    } catch (err) {
      showToast?.(`Save failed: ${err.message}`);
    } finally {
      state.saving = false;
      saveBtn.disabled = false;
      saveBtn.textContent = 'Save Ticket';
    }
  });

  function handleKey(e) {
    if (e.key === 'Escape') { e.preventDefault(); onClose?.(); return true; }
    if (e.key === '[') { e.preventDefault(); setRadius(state.radius - 4); return true; }
    if (e.key === ']') { e.preventDefault(); setRadius(state.radius + 4); return true; }
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'z') {
      e.preventDefault();
      state.strokes.pop();
      redrawOverlay();
      return true;
    }
    return false;
  }

  const ro = new ResizeObserver(syncCanvasSize);
  ro.observe(hostStage);
  syncCanvasSize();

  // Pause clip playback on entry so the pose holds rock-steady while tracing contours
  getContext()?.pause?.();

  return {
    handleKey,
    dispose() {
      getContext()?.setHighlightedJoint?.(-1);
      ro.disconnect();
      root.remove();
    },
  };
}
