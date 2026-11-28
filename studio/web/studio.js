/* Puppet Studio — Monkey+Agent Hybrid Review & Direct-Fix UI */
(() => {
  const state = {
    workspace: null,
    characters: [],
    partColors: {},
    partNames: [],
    selectedId: null,
    mode: "anim", // anim | mask | pivots | inspect | sheet
    wallScale: 224,
    playingAll: true,
    playingOne: true,
    frameIdx: 0,
    cacheBust: Date.now(),
    framesCache: new Map(), // charId -> Image[]
    activePart: "forearm_r",
    brushRadius: 20,
    pendingStrokes: [], // {x, y, radius} in source image pixels
    isDrawing: false,
    flagDragStart: null,
    flagBox: null, // [x0, y0, x1, y1] in frame pixels
    dragPivotKey: null,
    editedPivots: {}, // jointKey -> [x, y]
    sourceImg: null,
    overlayImg: null,
    inspectImg: null,
    sheetImg: null,
  };

  const $ = (id) => document.getElementById(id);

  function phaseLabel(i) {
    if (i < 18) return "IDLE";
    if (i < 23) return "WINDUP";
    if (i < 29) return "ATTACK/CAST";
    if (i < 32) return "RECOVER";
    if (i < 40) return "HIT RECOIL";
    return "RECOVER";
  }

  function showToast(msg, isError = false) {
    const t = $("toast");
    t.textContent = msg;
    t.style.background = isError ? "#4a1b20" : "#143527";
    t.style.borderColor = isError ? "#ff6b6b" : "#5be39d";
    t.classList.remove("hidden");
    clearTimeout(showToast._timer);
    showToast._timer = setTimeout(() => t.classList.add("hidden"), 3200);
  }

  async function apiGet(url) {
    const r = await fetch(url);
    if (!r.ok) throw new Error(`${r.status} ${await r.text()}`);
    return r.json();
  }

  async function apiPost(url, payload) {
    const r = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await r.json();
    if (!r.ok || data.error) throw new Error(data.error || `HTTP ${r.status}`);
    return data;
  }

  function loadImage(url) {
    return new Promise((resolve) => {
      const im = new Image();
      im.onload = () => resolve(im);
      im.onerror = () => resolve(null);
      im.src = url;
    });
  }

  async function loadCharacterFrames(char) {
    const n = char.frame_count || 0;
    const arr = new Array(n);
    await Promise.all(
      Array.from({ length: n }, async (_, i) => {
        const pad = String(i).padStart(4, "0");
        arr[i] = await loadImage(
          `/media/${char.id}/baked/combat_reel/frames/f_${pad}.png?t=${state.cacheBust}`
        );
      })
    );
    state.framesCache.set(char.id, arr);
  }

  function badgeHtml(audit) {
    if (!audit || !audit.status) return `<span class="pill info">unbuilt</span>`;
    const out = [];
    out.push(`<span class="pill ${audit.status}">${audit.status.toUpperCase()}</span>`);
    const orp = (audit.orphan_islands || []).length;
    if (orp > 0) out.push(`<span class="pill warn">${orp} orphan${orp > 1 ? "s" : ""}</span>`);
    const folds = (audit.folds || []).length;
    if (folds > 0) out.push(`<span class="pill err">${folds} fold${folds > 1 ? "s" : ""}</span>`);
    else out.push(`<span class="pill ok">0 folds</span>`);
    const clip = (audit.viewport_outside || []).length;
    if (clip > 0) out.push(`<span class="pill warn">${clip} clip</span>`);
    const fl = audit.open_flags || 0;
    if (fl > 0) out.push(`<span class="pill warn">${fl} flag${fl > 1 ? "s" : ""}</span>`);
    return out.join("");
  }

  async function refreshWorkspace() {
    state.cacheBust = Date.now();
    const data = await apiGet("/api/workspace");
    state.workspace = data.workspace;
    state.characters = data.characters;
    state.partColors = data.part_colors;
    state.partNames = data.part_names;
    $("ws-path").textContent = data.workspace;
    await Promise.all(state.characters.map(loadCharacterFrames));
    renderWall();
    if (state.selectedId) {
      await openCharacter(state.selectedId, true);
    }
  }

  function renderWall() {
    const grid = $("wall-grid");
    grid.innerHTML = "";
    let okN = 0, warnN = 0, errN = 0, orphanN = 0, flagN = 0;
    for (const c of state.characters) {
      const a = c.audit || {};
      if (a.status === "ok") okN++;
      else if (a.status === "error") errN++;
      else warnN++;
      orphanN += (a.orphan_islands || []).length;
      flagN += a.open_flags || 0;

      const card = document.createElement("div");
      card.className = "char-card";
      const cw = Math.round((state.wallScale * 384) / 576);
      const ch = state.wallScale;
      card.innerHTML = `
        <div class="char-card-head">
          <strong>${c.name}</strong>
          <span class="muted small">${c.archetype}</span>
        </div>
        <div class="char-card-stage" data-open="${c.id}">
          <canvas id="wall-cv-${c.id}" width="${cw}" height="${ch}"></canvas>
        </div>
        <div class="char-card-foot">
          <div class="badges">${badgeHtml(a)}</div>
          <div class="btn-row">
            <button class="btn primary small" data-open="${c.id}">Inspect / Fix</button>
            ${(a.orphan_islands || []).length > 0 ? `<button class="btn warn small" data-heal="${c.id}">Auto-Heal Orphans</button>` : ""}
          </div>
        </div>
      `;
      grid.appendChild(card);
    }
    $("wall-summary").innerHTML = `
      <span class="pill ok">${okN} clean</span>
      <span class="pill warn">${warnN} warn</span>
      ${errN ? `<span class="pill err">${errN} error</span>` : ""}
      <span class="pill info">${orphanN} orphan islands</span>
      <span class="pill info">${flagN} open flags</span>
    `;
    grid.querySelectorAll("[data-open]").forEach((el) => {
      el.addEventListener("click", () => openCharacter(el.dataset.open));
    });
    grid.querySelectorAll("[data-heal]").forEach((el) => {
      el.addEventListener("click", async (e) => {
        e.stopPropagation();
        el.disabled = true;
        try {
          await apiPost(`/api/characters/${el.dataset.heal}/auto-heal`, { rebake: true });
          showToast(`Auto-healed orphan islands & rebuilt ${el.dataset.heal}`);
          await refreshWorkspace();
        } catch (err) {
          showToast(String(err), true);
        } finally {
          el.disabled = false;
        }
      });
    });
  }

  function currentChar() {
    return state.characters.find((c) => c.id === state.selectedId);
  }

  async function openCharacter(id, keepMode = false) {
    state.selectedId = id;
    const c = currentChar();
    if (!c) return;
    $("wall-view").classList.add("hidden");
    $("inspector-view").classList.remove("hidden");
    $("btn-back-wall").classList.remove("hidden");

    if (!keepMode) {
      state.mode = "anim";
      syncModeButtons();
    }
    state.pendingStrokes = [];
    state.flagBox = null;
    state.editedPivots = {};
    $("btn-apply-brush").disabled = true;
    $("btn-pin-flag").disabled = true;
    $("flag-box-readout").textContent = "No box drawn yet — drag on the animation frame.";

    $("insp-name").textContent = c.name;
    $("insp-badges").innerHTML = badgeHtml(c.audit);
    $("frame-slider").max = Math.max(0, (c.frame_count || 1) - 1);

    // Load editing images
    const [srcIm, ovIm, insIm, shIm] = await Promise.all([
      loadImage(`/media/${c.id}/source_rgba.png?t=${state.cacheBust}`),
      loadImage(`/media/${c.id}/label_overlay.png?t=${state.cacheBust}`),
      loadImage(`/media/${c.id}/build/inspect.png?t=${state.cacheBust}`),
      loadImage(`/media/${c.id}/baked/combat_reel/sheet.png?t=${state.cacheBust}`),
    ]);
    state.sourceImg = srcIm;
    state.overlayImg = ovIm;
    state.inspectImg = insIm;
    state.sheetImg = shIm;

    renderPartPalette();
    renderControls(c);
    renderOrphans(c);
    renderFlags(c);
    renderAuditDetails(c);
    drawInspectorCanvas();
  }

  function renderPartPalette() {
    const pal = $("part-palette");
    pal.innerHTML = "";
    const list = [...state.partNames, "erase"];
    for (const p of list) {
      const col = state.partColors[p] || [160, 160, 160, 200];
      const b = document.createElement("button");
      b.className = "part-btn" + (state.activePart === p ? " active" : "");
      b.innerHTML = `<span class="swatch" style="background: rgb(${col[0]},${col[1]},${col[2]})"></span><span>${p}</span>`;
      b.onclick = () => {
        state.activePart = p;
        renderPartPalette();
      };
      pal.appendChild(b);
    }
  }

  function renderControls(c) {
    const w = c.config.weapon;
    $("weapon-controls").style.display = w ? "flex" : "none";
    $("weapon-controls").style.flexDirection = "column";
    $("weapon-controls").style.gap = "6px";
    if (w) {
      $("w-ox").value = w.offset_x || 0;
      $("w-ox-v").textContent = String(w.offset_x || 0);
      $("w-oy").value = w.offset_y || 0;
      $("w-oy-v").textContent = String(w.offset_y || 0);
      $("w-rot").value = w.rest_rot ?? -0.48;
      $("w-rot-v").textContent = String(w.rest_rot ?? -0.48);
      $("w-scale").value = w.scale ?? 0.95;
      $("w-scale-v").textContent = String(w.scale ?? 0.95);
    }
    const z = c.config.z_order || {};
    $("z-forearm").value = z.forearm_l ?? 3.5;
    $("z-weapon").value = z.weapon_l ?? 3.0;
  }

  function renderOrphans(c) {
    const list = $("orphan-list");
    const orphans = (c.audit && c.audit.orphan_islands) || [];
    if (!orphans.length) {
      list.innerHTML = `<div class="muted small">No orphan pixel islands detected.</div>`;
      return;
    }
    list.innerHTML = orphans
      .map(
        (o) => `
      <div class="orphan-item">
        <strong>${o.part}</strong> island (${o.area_px}px) at [${o.bbox.join(", ")}]
        ${o.suggested_part ? `→ likely <strong>${o.suggested_part}</strong>` : ""}
      </div>`
      )
      .join("");
  }

  function renderFlags(c) {
    const list = $("flags-list");
    const flags = c.flags || [];
    if (!flags.length) {
      list.innerHTML = `<div class="muted small">No spatial flags pinned yet.</div>`;
      return;
    }
    list.innerHTML = flags
      .map(
        (f) => `
      <div class="flag-item ${f.resolved ? "resolved" : ""}">
        ${f.crop ? `<img src="/media/${c.id}/${f.crop}?t=${state.cacheBust}" />` : ""}
        <div class="flag-meta">
          <div><strong>${f.id}</strong> <span class="pill warn">${f.tag}</span> <span class="mono small">f${f.frame}</span></div>
          ${f.part ? `<div class="small muted">part: ${f.part}</div>` : ""}
          ${f.note ? `<div class="small">${f.note}</div>` : ""}
          <button class="btn small" data-resolve="${f.id}" data-next="${!f.resolved}">${f.resolved ? "Reopen" : "Mark Resolved"}</button>
        </div>
      </div>`
      )
      .join("");
    list.querySelectorAll("[data-resolve]").forEach((btn) => {
      btn.onclick = async () => {
        await apiPost(`/api/characters/${c.id}/flag-resolve`, {
          id: btn.dataset.resolve,
          resolved: btn.dataset.next === "true",
        });
        await refreshWorkspace();
      };
    });
  }

  function renderAuditDetails(c) {
    const a = c.audit || {};
    const t = a.timings_s || {};
    const out = (a.viewport_outside || []).map((o) => `${o.node} (${o.frames.length}f)`).join(", ") || "none";
    const passed = (a.assertions && a.assertions.passed) || [];
    $("audit-details").innerHTML = `
      <div>Assertions passed: <strong>${passed.length}</strong> (${passed.join(", ")})</div>
      <div>Mesh folds: <strong>${(a.folds || []).length}</strong> | Viewport clips: <strong>${out}</strong></div>
      <div>Timings: compile ${t.compile ?? "-"}s · inspect ${t.inspect ?? "-"}s · bake ${t.bake ?? "-"}s</div>
      <div>Clips: ${(a.clips || []).join(", ")}</div>
    `;
  }

  function syncModeButtons() {
    $("stage-mode").querySelectorAll("button").forEach((b) => {
      b.classList.toggle("active", b.dataset.mode === state.mode);
    });
    $("scrubber-bar").classList.toggle("hidden", state.mode !== "anim");
    const hints = {
      anim: "Drag a box on any frame to pin a Spatial Flag for an agent.",
      mask: "Paint over stray pixels to reassign them to the selected part. Dashed boxes = auto-detected orphan islands.",
      pivots: "Drag orange joint circles to nudge skeleton pivots, then click Save Pivots/Grip.",
      inspect: "Static headless rig-c-style overlay: cyan Part meshes, amber MeshGroup cage, blue bones, green world (0,0) anchor.",
      sheet: "Native transparent RGBA sprite sheet packed with 2px clamped-edge gutter extrusion + TexturePacker JSON-Hash.",
    };
    $("canvas-hint").textContent = hints[state.mode] || "";
  }

  function getEffectiveJoints(c) {
    const base = Object.assign({}, (c.pose && c.pose.joints) || {});
    Object.assign(base, (c.config && c.config.pivot_overrides) || {});
    Object.assign(base, state.editedPivots);
    return base;
  }

  function drawInspectorCanvas() {
    const c = currentChar();
    if (!c) return;
    const cv = $("main-canvas");
    const ctx = cv.getContext("2d");

    if (state.mode === "anim") {
      const frames = state.framesCache.get(c.id) || [];
      const im = frames[state.frameIdx % Math.max(1, frames.length)];
      if (im) {
        if (cv.width !== im.naturalWidth || cv.height !== im.naturalHeight) {
          cv.width = im.naturalWidth;
          cv.height = im.naturalHeight;
        }
        ctx.fillStyle = "#22262e";
        ctx.fillRect(0, 0, cv.width, cv.height);
        ctx.drawImage(im, 0, 0);
      }
      // Draw existing open flags on this frame
      for (const f of c.flags || []) {
        if (!f.resolved && f.frame === state.frameIdx && f.bbox_px) {
          const [x0, y0, x1, y1] = f.bbox_px;
          ctx.strokeStyle = "#f5b942";
          ctx.lineWidth = 2;
          ctx.strokeRect(x0, y0, x1 - x0, y1 - y0);
          ctx.fillStyle = "#f5b942";
          ctx.font = "12px monospace";
          ctx.fillText(`${f.id}:${f.tag}`, x0 + 2, Math.max(12, y0 - 4));
        }
      }
      if (state.flagBox) {
        const [x0, y0, x1, y1] = state.flagBox;
        ctx.strokeStyle = "#4ecdc4";
        ctx.lineWidth = 2;
        ctx.setLineDash([5, 4]);
        ctx.strokeRect(x0, y0, x1 - x0, y1 - y0);
        ctx.setLineDash([]);
      }
      $("frame-slider").value = state.frameIdx;
      $("frame-label").textContent = `f${String(state.frameIdx).padStart(2, "0")} / ${phaseLabel(state.frameIdx)}`;
    } else if (state.mode === "mask" || state.mode === "pivots") {
      const baseIm = state.mode === "mask" ? state.overlayImg || state.sourceImg : state.sourceImg;
      if (baseIm) {
        if (cv.width !== baseIm.naturalWidth || cv.height !== baseIm.naturalHeight) {
          cv.width = baseIm.naturalWidth;
          cv.height = baseIm.naturalHeight;
        }
        ctx.fillStyle = "#22262e";
        ctx.fillRect(0, 0, cv.width, cv.height);
        ctx.drawImage(baseIm, 0, 0);
      }
      if (state.mode === "mask") {
        // Highlight auto-detected orphan islands!
        const orphans = (c.audit && c.audit.orphan_islands) || [];
        ctx.strokeStyle = "#ffd166";
        ctx.lineWidth = 3;
        ctx.setLineDash([8, 5]);
        for (const o of orphans) {
          const [x0, y0, x1, y1] = o.bbox;
          ctx.strokeRect(x0 - 6, y0 - 6, x1 - x0 + 12, y1 - y0 + 12);
        }
        ctx.setLineDash([]);
        // Draw pending brush strokes
        const col = state.partColors[state.activePart] || [255, 255, 255, 180];
        ctx.fillStyle = `rgba(${col[0]},${col[1]},${col[2]},0.65)`;
        for (const s of state.pendingStrokes) {
          ctx.beginPath();
          ctx.arc(s.x, s.y, s.radius, 0, Math.PI * 2);
          ctx.fill();
        }
      } else {
        // Draw draggable joint pivots
        const joints = getEffectiveJoints(c);
        const editKeys = ["neck", "r_shoulder", "r_elbow", "r_wrist", "l_shoulder", "l_elbow", "l_wrist", "l_fist"];
        for (const k of editKeys) {
          let pt = joints[k];
          if (!pt && k === "l_fist" && joints.l_elbow && joints.l_wrist) {
            pt = [
              joints.l_elbow[0] + (joints.l_wrist[0] - joints.l_elbow[0]) * 1.18,
              joints.l_elbow[1] + (joints.l_wrist[1] - joints.l_elbow[1]) * 1.18,
            ];
          }
          if (!pt) continue;
          ctx.beginPath();
          ctx.arc(pt[0], pt[1], 11, 0, Math.PI * 2);
          ctx.fillStyle = k === state.dragPivotKey ? "#4ecdc4" : "#ff8c28";
          ctx.fill();
          ctx.lineWidth = 3;
          ctx.strokeStyle = "#111";
          ctx.stroke();
          ctx.fillStyle = "#fff";
          ctx.font = "bold 16px monospace";
          ctx.fillText(k, pt[0] + 14, pt[1] + 5);
        }
      }
    } else if (state.mode === "inspect" && state.inspectImg) {
      cv.width = state.inspectImg.naturalWidth;
      cv.height = state.inspectImg.naturalHeight;
      ctx.drawImage(state.inspectImg, 0, 0);
    } else if (state.mode === "sheet" && state.sheetImg) {
      cv.width = state.sheetImg.naturalWidth;
      cv.height = state.sheetImg.naturalHeight;
      ctx.fillStyle = "#181c22";
      ctx.fillRect(0, 0, cv.width, cv.height);
      ctx.drawImage(state.sheetImg, 0, 0);
    }
  }

  function canvasCoords(e) {
    const cv = $("main-canvas");
    const r = cv.getBoundingClientRect();
    return [
      ((e.clientX - r.left) * cv.width) / r.width,
      ((e.clientY - r.top) * cv.height) / r.height,
    ];
  }

  // Canvas interactions: Mask Brush, Pivot Drag, and Spatial Flag Box
  const mainCv = $("main-canvas");
  mainCv.addEventListener("pointerdown", (e) => {
    const c = currentChar();
    if (!c) return;
    const [x, y] = canvasCoords(e);
    if (state.mode === "mask") {
      state.isDrawing = true;
      state.pendingStrokes.push({ x, y, radius: state.brushRadius });
      $("btn-apply-brush").disabled = false;
      drawInspectorCanvas();
    } else if (state.mode === "anim") {
      state.playingOne = false;
      $("btn-play-one").textContent = "Play";
      state.flagDragStart = [x, y];
      state.flagBox = [x, y, x, y];
      drawInspectorCanvas();
    } else if (state.mode === "pivots") {
      const joints = getEffectiveJoints(c);
      const keys = ["neck", "r_shoulder", "r_elbow", "r_wrist", "l_shoulder", "l_elbow", "l_wrist", "l_fist"];
      let best = null, bestD = 26;
      for (const k of keys) {
        let pt = joints[k];
        if (!pt && k === "l_fist" && joints.l_elbow && joints.l_wrist) {
          pt = [
            joints.l_elbow[0] + (joints.l_wrist[0] - joints.l_elbow[0]) * 1.18,
            joints.l_elbow[1] + (joints.l_wrist[1] - joints.l_elbow[1]) * 1.18,
          ];
        }
        if (!pt) continue;
        const d = Math.hypot(pt[0] - x, pt[1] - y);
        if (d < bestD) { bestD = d; best = k; }
      }
      state.dragPivotKey = best;
    }
  });

  mainCv.addEventListener("pointermove", (e) => {
    const [x, y] = canvasCoords(e);
    if (state.mode === "mask" && state.isDrawing) {
      state.pendingStrokes.push({ x, y, radius: state.brushRadius });
      drawInspectorCanvas();
    } else if (state.mode === "anim" && state.flagDragStart) {
      const [sx, sy] = state.flagDragStart;
      state.flagBox = [Math.min(sx, x), Math.min(sy, y), Math.max(sx, x), Math.max(sy, y)];
      drawInspectorCanvas();
    } else if (state.mode === "pivots" && state.dragPivotKey) {
      state.editedPivots[state.dragPivotKey] = [Math.round(x), Math.round(y)];
      drawInspectorCanvas();
    }
  });

  window.addEventListener("pointerup", () => {
    state.isDrawing = false;
    state.dragPivotKey = null;
    if (state.flagDragStart && state.flagBox) {
      const [x0, y0, x1, y1] = state.flagBox.map((v) => Math.round(v));
      if (x1 - x0 >= 6 && y1 - y0 >= 6) {
        state.flagBox = [x0, y0, x1, y1];
        $("flag-box-readout").textContent = `Frame f${state.frameIdx} box: [${x0}, ${y0}, ${x1}, ${y1}]`;
        $("btn-pin-flag").disabled = false;
      } else {
        state.flagBox = null;
      }
      state.flagDragStart = null;
      drawInspectorCanvas();
    }
  });

  // Wire UI buttons
  $("btn-back-wall").onclick = () => {
    state.selectedId = null;
    $("inspector-view").classList.add("hidden");
    $("wall-view").classList.remove("hidden");
    $("btn-back-wall").classList.add("hidden");
  };
  $("btn-reload").onclick = () => refreshWorkspace();
  $("btn-play-all").onclick = () => {
    state.playingAll = !state.playingAll;
    $("btn-play-all").textContent = state.playingAll ? "Pause" : "Play";
  };
  $("btn-play-one").onclick = () => {
    state.playingOne = !state.playingOne;
    $("btn-play-one").textContent = state.playingOne ? "Pause" : "Play";
  };
  $("btn-step-prev").onclick = () => {
    state.playingOne = false;
    $("btn-play-one").textContent = "Play";
    state.frameIdx = (state.frameIdx + 47) % 48;
    drawInspectorCanvas();
  };
  $("btn-step-next").onclick = () => {
    state.playingOne = false;
    $("btn-play-one").textContent = "Play";
    state.frameIdx = (state.frameIdx + 1) % 48;
    drawInspectorCanvas();
  };
  $("frame-slider").oninput = (e) => {
    state.playingOne = false;
    $("btn-play-one").textContent = "Play";
    state.frameIdx = Number(e.target.value);
    drawInspectorCanvas();
  };

  $("scale-group").querySelectorAll("button").forEach((b) => {
    b.onclick = () => {
      state.wallScale = Number(b.dataset.scale);
      $("scale-group").querySelectorAll("button").forEach((x) => x.classList.toggle("active", x === b));
      renderWall();
    };
  });
  $("stage-mode").querySelectorAll("button").forEach((b) => {
    b.onclick = () => {
      state.mode = b.dataset.mode;
      syncModeButtons();
      drawInspectorCanvas();
    };
  });

  $("brush-radius").oninput = (e) => {
    state.brushRadius = Number(e.target.value);
    $("brush-radius-val").textContent = `${state.brushRadius}px`;
  };
  $("btn-clear-brush").onclick = () => {
    state.pendingStrokes = [];
    $("btn-apply-brush").disabled = true;
    drawInspectorCanvas();
  };
  $("btn-apply-brush").onclick = async () => {
    const c = currentChar();
    if (!c || !state.pendingStrokes.length) return;
    $("btn-apply-brush").disabled = true;
    try {
      const res = await apiPost(`/api/characters/${c.id}/mask-brush`, {
        part: state.activePart,
        strokes: state.pendingStrokes,
        rebake: true,
      });
      showToast(`Mask updated (${res.audit.orphan_islands.length} orphans left) in ${res.audit.timings_s.total}s`);
      await refreshWorkspace();
    } catch (err) {
      showToast(String(err), true);
    }
  };
  $("btn-auto-heal").onclick = async () => {
    const c = currentChar();
    if (!c) return;
    try {
      const res = await apiPost(`/api/characters/${c.id}/auto-heal`, { rebake: true });
      showToast(`Auto-healed ${res.audit.healed_islands || 0} island(s) in ${res.audit.timings_s.total}s`);
      await refreshWorkspace();
    } catch (err) {
      showToast(String(err), true);
    }
  };

  for (const [id, vid] of [["w-ox", "w-ox-v"], ["w-oy", "w-oy-v"], ["w-rot", "w-rot-v"], ["w-scale", "w-scale-v"]]) {
    $(id).oninput = (e) => ($(vid).textContent = e.target.value);
  }
  $("btn-apply-controls").onclick = async () => {
    const c = currentChar();
    if (!c) return;
    try {
      const payload = {
        pivot_overrides: state.editedPivots,
        z_order: {
          forearm_l: Number($("z-forearm").value),
          weapon_l: Number($("z-weapon").value),
        },
        rebake: true,
      };
      if (c.config.weapon) {
        payload.weapon = {
          offset_x: Number($("w-ox").value),
          offset_y: Number($("w-oy").value),
          rest_rot: Number($("w-rot").value),
          scale: Number($("w-scale").value),
        };
      }
      const res = await apiPost(`/api/characters/${c.id}/controls`, payload);
      showToast(`Saved pivots/grip & rebuilt in ${res.audit.timings_s.total}s`);
      await refreshWorkspace();
    } catch (err) {
      showToast(String(err), true);
    }
  };
  $("btn-reset-pivots").onclick = async () => {
    const c = currentChar();
    if (!c) return;
    const resets = {};
    for (const k of Object.keys(c.config.pivot_overrides || {})) resets[k] = null;
    await apiPost(`/api/characters/${c.id}/controls`, { pivot_overrides: resets, rebake: true });
    showToast("Reset pivot overrides");
    await refreshWorkspace();
  };

  $("btn-pin-flag").onclick = async () => {
    const c = currentChar();
    if (!c || !state.flagBox) return;
    try {
      const res = await apiPost(`/api/characters/${c.id}/flag`, {
        animation: "combat_reel",
        frame: state.frameIdx,
        tag: $("flag-tag").value,
        part: $("flag-part").value || null,
        bbox_px: state.flagBox,
        note: $("flag-note").value,
      });
      $("flag-note").value = "";
      state.flagBox = null;
      $("btn-pin-flag").disabled = true;
      showToast(`Pinned ${res.flag.id} to review-flags.json with zoomed crop!`);
      await refreshWorkspace();
    } catch (err) {
      showToast(String(err), true);
    }
  };

  // 12fps animation tick for both Triage Wall and Inspector
  let wallTick = 0;
  setInterval(() => {
    if (!state.selectedId && state.playingAll) {
      wallTick = (wallTick + 1) % 48;
      for (const c of state.characters) {
        const cv = document.getElementById(`wall-cv-${c.id}`);
        const frames = state.framesCache.get(c.id);
        if (!cv || !frames || !frames.length) continue;
        const im = frames[wallTick % frames.length];
        if (!im) continue;
        const ctx = cv.getContext("2d");
        ctx.clearRect(0, 0, cv.width, cv.height);
        ctx.drawImage(im, 0, 0, cv.width, cv.height);
      }
    } else if (state.selectedId && state.mode === "anim" && state.playingOne) {
      state.frameIdx = (state.frameIdx + 1) % 48;
      drawInspectorCanvas();
    }
  }, 1000 / 12);

  refreshWorkspace().catch((err) => showToast(String(err), true));
})();
