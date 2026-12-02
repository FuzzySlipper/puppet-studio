/* Puppet Studio — Splat Character Pipeline Strip, Pre-Bake Rig Gate & Embedded Splat Viewer */
(() => {
  const $ = (id) => document.getElementById(id);
  const STAGES = [
    { key: "source", label: "1. Source", desc: "Mesh + orbit cutouts" },
    { key: "rig", label: "2. Rig", desc: "Laplacian heat skin + gate" },
    { key: "prep", label: "3. Prep", desc: "Edge-inpaint + harmonic init" },
    { key: "bake", label: "4. Bake", desc: "Bound 3DGS on GPU" },
    { key: "export", label: "5. Export", desc: "Bind + clips + playable" },
  ];

  const st = {
    characters: [],
    selectedId: null,
    detail: null, // { pipeline, viewer_url, tickets, active_job }
    panel: "viewer", // viewer | rig | recipe | tickets
    mode: "fast",
    gpu: "gpu-lab",
    pollTimer: null,
    viewerSrc: null,
    logText: "",
    logStage: "bake",
  };

  function esc(v) {
    return String(v ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
  }

  function toast(msg, isError = false) {
    const t = $("toast");
    if (!t) return;
    t.textContent = msg;
    t.style.background = isError ? "#4a1b20" : "#143527";
    t.style.borderColor = isError ? "#ff6b6b" : "#5be39d";
    t.classList.remove("hidden");
    clearTimeout(toast.timer);
    toast.timer = setTimeout(() => t.classList.add("hidden"), 3400);
  }

  function fmtSecs(s) {
    if (s == null || Number.isNaN(Number(s))) return "—";
    const n = Number(s);
    if (n < 60) return `${n.toFixed(1)}s`;
    return `${(n / 60).toFixed(1)}m`;
  }

  function stageSummary(key, info) {
    const m = info?.metrics || {};
    if (info?.error) return info.error.slice(0, 64);
    if (key === "source" && info?.status === "done") return "inputs ready";
    if (key === "rig" && m.vertices) {
      const unw = m.unweighted_after_heat ?? 0;
      return `${unw} unw · ${m.gate_passed ? "PASS" : "WARN"}`;
    }
    if (key === "prep" && m.alignment_iou != null) {
      return `IoU ${Number(m.alignment_iou).toFixed(3)} · 0% grey`;
    }
    if (key === "bake" && m.heldout_psnr != null) {
      return `${Number(m.heldout_psnr).toFixed(2)} dB (${m.mode || "?"})`;
    }
    if (key === "export" && Array.isArray(m.modes)) {
      return `${m.modes.join("+")} · ${(m.clips || []).length} clips`;
    }
    return info?.status || "pending";
  }

  async function apiJson(relUrl, opts) {
    const res = await fetch(relUrl, opts);
    const data = await res.json().catch(() => ({}));
    if (!res.ok || data.error) throw new Error(data.error || `HTTP ${res.status}`);
    return data;
  }

  async function loadCharacters(selectFirst = false) {
    const data = await apiJson("api/splat/characters");
    st.characters = data.characters || [];
    if (!st.selectedId || !st.characters.some((c) => c.id === st.selectedId)) {
      st.selectedId = st.characters[0]?.id || null;
      st.viewerSrc = null;
    }
    renderList();
    if (st.selectedId) {
      await loadDetail(st.selectedId, { keepViewer: !selectFirst });
    } else {
      st.detail = null;
      renderDetail();
    }
    return st.characters;
  }

  async function loadDetail(cid, { keepViewer = true } = {}) {
    const c = st.characters.find((x) => x.id === cid);
    const key = c?.dir && c.dir !== "." ? c.dir : cid;
    const data = await apiJson(`api/splat/${encodeURIComponent(key)}/pipeline`);
    st.detail = data;
    const rec = data.pipeline?.recipe || {};
    if (!keepViewer) {
      st.mode = rec.bake_mode || "fast";
      st.gpu = rec.gpu_host || "gpu-lab";
      st.panel = data.viewer_url ? "viewer" : (c?.has_rig_gate ? "rig" : "recipe");
    }
    renderDetail({ keepViewer });
    syncPolling();
  }

  function syncPolling() {
    const pipe = st.detail?.pipeline;
    const anyRunning =
      Boolean(st.detail?.active_job?.running) ||
      Object.values(pipe?.stages || {}).some((s) => s.status === "running");
    if (anyRunning && !st.pollTimer) {
      st.pollTimer = setInterval(async () => {
        if ($("splats-view")?.classList.contains("hidden")) return;
        try {
          await loadCharacters(false);
          if (st.panel === "recipe") await fetchLog();
        } catch {
          // ignore transient poll error
        }
      }, 3000);
    } else if (!anyRunning && st.pollTimer) {
      clearInterval(st.pollTimer);
      st.pollTimer = null;
    }
  }

  async function fetchLog() {
    if (!st.selectedId) return;
    const c = st.characters.find((x) => x.id === st.selectedId);
    const key = c?.dir && c.dir !== "." ? c.dir : st.selectedId;
    try {
      const res = await apiJson(`api/splat/${encodeURIComponent(key)}/log?stage=${encodeURIComponent(st.logStage)}&mode=${encodeURIComponent(st.mode)}`);
      st.logText = res.tail || "(no log output yet)";
      const pre = $("splat-log-pre");
      if (pre) pre.textContent = st.logText;
    } catch (err) {
      st.logText = String(err);
    }
  }

  async function triggerStage(stage) {
    if (!st.selectedId) return;
    const c = st.characters.find((x) => x.id === st.selectedId);
    const key = c?.dir && c.dir !== "." ? c.dir : st.selectedId;
    try {
      await apiJson(`api/splat/${encodeURIComponent(key)}/run`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ stage, mode: st.mode, gpu: st.gpu }),
      });
      toast(`Started '${stage}' stage for ${st.selectedId} (${stage === "bake" ? st.gpu : "local"})`);
      await loadDetail(st.selectedId, { keepViewer: true });
    } catch (err) {
      toast(String(err), true);
    }
  }

  async function toggleResolveTicket(tid, resolved) {
    if (!st.selectedId) return;
    const c = st.characters.find((x) => x.id === st.selectedId);
    const key = c?.dir && c.dir !== "." ? c.dir : st.selectedId;
    try {
      await apiJson(`api/splat/${encodeURIComponent(key)}/tickets/${encodeURIComponent(tid)}/resolve`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ resolved }),
      });
      toast(resolved ? `Resolved ${tid}` : `Reopened ${tid}`);
      await loadDetail(st.selectedId, { keepViewer: true });
    } catch (err) {
      toast(String(err), true);
    }
  }

  function renderList() {
    const listEl = $("splat-char-list");
    if (!listEl) return;
    if (!st.characters.length) {
      listEl.innerHTML = `<div class="splat-empty-side muted small">No splat characters yet.<br/>Run <code>puppet-studio splat adopt</code> or <code>init</code> in this workspace.</div>`;
      return;
    }
    listEl.innerHTML = st.characters
      .map((c) => {
        const active = c.id === st.selectedId ? " active" : "";
        const dots = STAGES.map((s) => {
          const status = c.stages?.[s.key] || "pending";
          return `<span class="splat-dot st-${status}" title="${s.label}: ${status}"></span>`;
        }).join("");
        return `
          <button class="splat-char-item${active}" data-cid="${esc(c.id)}" type="button">
            <div class="splat-char-top">
              <strong>${esc(c.id)}</strong>
              <span class="splat-pill">${esc(c.bake_mode || "fast")}</span>
            </div>
            <div class="splat-char-sub">
              <span class="muted small">${esc(c.project_profile || "generic")}</span>
              <span class="splat-dots">${dots}</span>
            </div>
          </button>`;
      })
      .join("");
    listEl.querySelectorAll("[data-cid]").forEach((btn) => {
      btn.onclick = () => {
        st.selectedId = btn.dataset.cid;
        st.viewerSrc = null;
        renderList();
        loadDetail(st.selectedId, { keepViewer: false });
      };
    });
  }

  function renderDetail({ keepViewer = true } = {}) {
    const mainEl = $("splat-main");
    if (!mainEl) return;
    if (!st.detail) {
      mainEl.innerHTML = `
        <div class="splat-empty-main">
          <h3>No Splat Characters in Workspace</h3>
          <p class="muted">Adopt an existing character or initialize a new one from the CLI:</p>
          <pre class="splat-code">puppet-studio splat adopt &lt;workspace&gt;/creature-010 --from-dagger /path/to/creature-010 --mode fast</pre>
        </div>`;
      return;
    }

    const pipe = st.detail.pipeline;
    const stages = pipe.stages || {};
    const tickets = st.detail.tickets || [];
    const openTickets = tickets.filter((t) => t.status !== "resolved").length;
    const running = Boolean(st.detail.active_job?.running) || Object.values(stages).some((s) => s.status === "running");
    const cMeta = st.characters.find((x) => x.id === st.selectedId);
    const mediaKey = cMeta?.dir && cMeta.dir !== "." ? cMeta.dir : st.selectedId;

    // Header + action controls
    const headHtml = `
      <div class="splat-head">
        <div class="splat-head-title">
          <h2>${esc(pipe.id)}</h2>
          <span class="splat-pill">${esc(pipe.project_profile || "generic")}</span>
          ${running ? `<span class="splat-badge st-running">Running ${esc(st.detail.active_job?.stage || "stage")}…</span>` : ""}
        </div>
        <div class="splat-actions">
          <label class="splat-ctl">Mode
            <select id="splat-mode-sel">
              <option value="fast"${st.mode === "fast" ? " selected" : ""}>fast (r0 · 8m)</option>
              <option value="r1"${st.mode === "r1" ? " selected" : ""}>r1 (315f · 13m)</option>
            </select>
          </label>
          <label class="splat-ctl">GPU
            <select id="splat-gpu-sel">
              <option value="gpu-lab"${st.gpu === "gpu-lab" ? " selected" : ""}>gpu-lab (5090)</option>
              <option value="den-m5"${st.gpu === "den-m5" ? " selected" : ""}>den-m5 (Halo)</option>
              <option value="den-nimo"${st.gpu === "den-nimo" ? " selected" : ""}>den-nimo (Halo)</option>
              <option value="local"${st.gpu === "local" ? " selected" : ""}>local</option>
            </select>
          </label>
          <button class="btn small" data-run="rig"${running ? " disabled" : ""}>Run Rig</button>
          <button class="btn small" data-run="prep"${running ? " disabled" : ""}>Run Prep</button>
          <button class="btn small primary" data-run="bake"${running ? " disabled" : ""}>Run Bake</button>
          <button class="btn small" data-run="export"${running ? " disabled" : ""}>Run Export</button>
        </div>
      </div>`;

    // 5-stage pipeline strip
    const stripHtml = `
      <div class="splat-strip">
        ${STAGES.map((s) => {
          const info = stages[s.key] || { status: "pending" };
          const status = info.status || "pending";
          const targetPanel = s.key === "rig" ? "rig" : (s.key === "bake" || s.key === "export" ? "viewer" : "recipe");
          return `
            <button class="splat-stage-card st-${status}" data-open-panel="${targetPanel}" type="button" title="${esc(s.desc)}">
              <div class="splat-stage-top">
                <span class="splat-stage-name">${esc(s.label)}</span>
                <span class="splat-badge st-${status}">${esc(status)}</span>
              </div>
              <div class="splat-stage-metric mono small">${esc(stageSummary(s.key, info))}</div>
              <div class="splat-stage-meta muted small">${esc(info.host || "—")} · ${esc(fmtSecs(info.seconds))}</div>
            </button>`;
        }).join("")}
      </div>`;

    // Sub-tabs for the workspace inspection area
    const subTabsHtml = `
      <div class="splat-subbar">
        <div class="seg" id="splat-panel-seg">
          <button data-panel="viewer" class="${st.panel === "viewer" ? "active" : ""}">3D Splat Viewer</button>
          <button data-panel="rig" class="${st.panel === "rig" ? "active" : ""}">Pre-Bake Rig Gate</button>
          <button data-panel="tickets" class="${st.panel === "tickets" ? "active" : ""}">Defect Tickets${openTickets ? ` (${openTickets})` : ""}</button>
          <button data-panel="recipe" class="${st.panel === "recipe" ? "active" : ""}">Recipe &amp; Log</button>
        </div>
        ${st.detail.viewer_url ? `<a class="btn small" href="${esc(st.detail.viewer_url)}" target="_blank" rel="noopener">Open Fullscreen ↗</a>` : ""}
      </div>`;

    // Preserve live WebGL2 iframe when polling updates if we're already viewing the same viewer_url!
    const existingFrame = mainEl.querySelector("#splat-embed-frame");
    const reuseViewer = keepViewer && st.panel === "viewer" && existingFrame && st.viewerSrc === st.detail.viewer_url;
    if (reuseViewer) {
      // Only refresh top header, strip, and sub-tabs without destroying the live WebGL canvas!
      const topSlot = mainEl.querySelector("#splat-top-slot");
      if (topSlot) {
        topSlot.innerHTML = headHtml + stripHtml + subTabsHtml;
        wireDetailEvents(mainEl);
        return;
      }
    }

    let bodyHtml = "";
    if (st.panel === "viewer") {
      if (st.detail.viewer_url) {
        st.viewerSrc = st.detail.viewer_url;
        bodyHtml = `<div class="splat-viewer-wrap"><iframe id="splat-embed-frame" src="${esc(st.detail.viewer_url)}" title="Interactive Splat Character Viewer"></iframe></div>`;
      } else {
        bodyHtml = `<div class="splat-empty-panel"><p class="muted">No playable <code>playable/character.json</code> exported yet. Run <strong>Rig → Prep → Bake → Export</strong> to inspect live in WebGL2.</p></div>`;
      }
    } else if (st.panel === "rig") {
      const rigInfo = stages.rig || {};
      const rigImg = rigInfo.artifacts?.rig_check_png;
      bodyHtml = `
        <div class="splat-rig-panel">
          ${rigImg
            ? `<div class="splat-gate-img-wrap"><img src="media/${encodeURIComponent(mediaKey)}/${esc(rigImg)}?t=${Date.now()}" alt="Pre-bake rig & weight verification gate" /></div>`
            : `<p class="muted">No pre-bake rig gate image yet. Click <strong>Run Rig</strong> to generate <code>rig/rig_check.png</code>.</p>`}
          <pre class="splat-code">${esc(JSON.stringify(rigInfo.metrics || {}, null, 2))}</pre>
        </div>`;
    } else if (st.panel === "tickets") {
      if (!tickets.length) {
        bodyHtml = `<div class="splat-empty-panel"><p class="muted">No spatial splat defect tickets yet. Open <strong>3D Splat Viewer</strong> and press <strong>Mark Defect (D)</strong> to paint a region and save a ticket.</p></div>`;
      } else {
        bodyHtml = `
          <div class="splat-tickets-grid">
            ${tickets.map((t) => `
              <div class="splat-ticket-card ${t.status === "resolved" ? "resolved" : ""}">
                ${t.files?.overlayPng ? `<img src="media/${encodeURIComponent(mediaKey)}/${esc(t.files.overlayPng)}" alt="Ticket overlay" />` : ""}
                <div class="splat-ticket-body">
                  <div class="splat-stage-top">
                    <strong class="mono small">${esc(t.id)}</strong>
                    <span class="splat-badge ${t.status === "resolved" ? "st-done" : "st-stale"}">${esc(t.status || "open")}</span>
                  </div>
                  <div class="small"><strong>${esc(t.kind)}</strong>${t.jointFilter?.jointName ? ` · <code>${esc(t.jointFilter.jointName)}</code>` : ""}</div>
                  <p class="muted small">${esc(t.note || "(no note)")}</p>
                  <button class="btn small" data-resolve-tid="${esc(t.id)}" data-resolve-next="${t.status === "resolved" ? "0" : "1"}">${t.status === "resolved" ? "Reopen" : "Mark Resolved"}</button>
                </div>
              </div>`).join("")}
          </div>`;
      }
    } else {
      bodyHtml = `
        <div class="splat-recipe-grid">
          <div class="tool-card">
            <h3>Explicit Recipe (<code>splat_pipeline.json</code>)</h3>
            <pre class="splat-code">${esc(JSON.stringify({ inputs: pipe.inputs, recipe: pipe.recipe }, null, 2))}</pre>
          </div>
          <div class="tool-card">
            <div class="splat-stage-top" style="margin-bottom:8px;">
              <h3 style="margin:0;">Stage Log Tail</h3>
              <div class="seg">
                <button class="${st.logStage === "bake" ? "active" : ""}" data-log-stage="bake">bake.log</button>
                <button class="${st.logStage === "rig" ? "active" : ""}" data-log-stage="rig">rig.log</button>
              </div>
            </div>
            <pre class="splat-code splat-log" id="splat-log-pre">${esc(st.logText || "Loading log…")}</pre>
          </div>
        </div>`;
    }

    mainEl.innerHTML = `<div id="splat-top-slot">${headHtml}${stripHtml}${subTabsHtml}</div><div class="splat-panel-body">${bodyHtml}</div>`;
    wireDetailEvents(mainEl);
    if (st.panel === "recipe") fetchLog();
  }

  function wireDetailEvents(mainEl) {
    const modeSel = $("splat-mode-sel");
    if (modeSel) modeSel.onchange = () => { st.mode = modeSel.value; };
    const gpuSel = $("splat-gpu-sel");
    if (gpuSel) gpuSel.onchange = () => { st.gpu = gpuSel.value; };

    mainEl.querySelectorAll("[data-run]").forEach((btn) => {
      btn.onclick = () => triggerStage(btn.dataset.run);
    });
    mainEl.querySelectorAll("[data-open-panel]").forEach((btn) => {
      btn.onclick = () => {
        st.panel = btn.dataset.openPanel;
        renderDetail({ keepViewer: false });
      };
    });
    mainEl.querySelectorAll("#splat-panel-seg button").forEach((btn) => {
      btn.onclick = () => {
        st.panel = btn.dataset.panel;
        renderDetail({ keepViewer: false });
      };
    });
    mainEl.querySelectorAll("[data-log-stage]").forEach((btn) => {
      btn.onclick = () => {
        st.logStage = btn.dataset.logStage;
        renderDetail({ keepViewer: false });
      };
    });
    mainEl.querySelectorAll("[data-resolve-tid]").forEach((btn) => {
      btn.onclick = () => toggleResolveTicket(btn.dataset.resolveTid, btn.dataset.resolveNext === "1");
    });
  }

  // Expose loader hook so drafts.js view switcher & Refresh button can activate Splats cleanly
  window.PuppetStudioSplats = {
    load: () => loadCharacters(false),
    peek: async () => {
      try {
        const d = await apiJson("api/splat/characters");
        return d.characters || [];
      } catch {
        return [];
      }
    },
  };
})();
