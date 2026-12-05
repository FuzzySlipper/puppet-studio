/* Puppet Studio — Unified Asset Pipeline Lineage View (VDTM + Splats) */
(() => {
  const $ = (id) => document.getElementById(id);

  const st = {
    assets: [],
    stagesRegistry: [],
    splatCatalog: [],
    splatStatus: null,
    splatToolTab: "normal", // normal | optional | check | fix
    filter: "all", // all | vdtm | splat
    search: "",
    selectedId: null,
    selectedStage: null,
    lastStripCharId: null,
    detail: null,
    logText: "",
    showLog: false,
    pollTimer: null,
    jsonCache: new Map(), // url -> text
    initialDeepLinkApplied: false,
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
    toast.timer = setTimeout(() => t.classList.add("hidden"), 3600);
  }

  function fmtBytes(n) {
    const b = Number(n || 0);
    if (b < 1024) return `${b} B`;
    if (b < 1024 * 1024) return `${(b / 1024).toFixed(1)} KB`;
    return `${(b / (1024 * 1024)).toFixed(2)} MB`;
  }

  function fmtSecs(s) {
    if (s == null || s === 0) return "—";
    const n = Number(s);
    return n < 60 ? `${n.toFixed(1)}s` : `${(n / 60).toFixed(1)}m`;
  }

  async function apiJson(relUrl, opts) {
    const res = await fetch(relUrl, opts);
    const data = await res.json().catch(() => ({}));
    if (!res.ok || data.error) throw new Error(data.error || `HTTP ${res.status}`);
    return data;
  }

  function stageHeadlineMetric(id, info) {
    if (!info) return "pending";
    if (info.error) return info.error.slice(0, 48);
    if (info.stale) return `STALE: ${info.stale_why || "upstream changed"}`;
    const m = info.metrics || {};
    if (id === "concept") return info.args?.style || (info.outputs?.length ? "prompt ready" : "pending");
    if (id === "reference") return m.candidates ? `${m.candidates} drafts` : (info.outputs?.length ? `${info.outputs.length} imgs` : "pending");
    if (id === "mannequin") {
      const parts = [];
      if (info.args?.source === "rusty-human") {
        parts.push("rusty-human");
        if (info.args?.preset) parts.push(info.args.preset);
        return parts.join(" · ");
      }
      if (m.archetype || info.args?.archetype) parts.push(m.archetype || info.args.archetype);
      if (m.pitch_deg != null) parts.push(`${Math.round(Number(m.pitch_deg))}°`);
      if (m.extra_primitives) parts.push(`+${m.extra_primitives} prims`);
      return parts.join(" · ") || (info.status || "pending");
    }
    if (id === "orbit-guide") {
      if (info.args?.source === "rusty-human") {
        const surf = info.args?.surface || "mannequin";
        return m.frames ? `rusty-human (${surf}) · ${m.frames}f` : `rusty-human · ${surf}`;
      }
      return m.frames ? `${m.frames}f · ${m.pitch_deg ?? 25}°` : (info.status || "pending");
    }
    if (id === "orbit-bank") return m.views ? `${m.views} views · ${m.cutouts || 0} cut` : (m.raw_frames ? `${m.raw_frames} raw f` : (info.status || "pending"));
    if (id === "proxy-mesh") {
      const parts = [];
      if (info.args?.source === "rusty-human") {
        parts.push("rusty-human");
        if (info.args?.quality) parts.push(info.args.quality);
        if (m.mean_iou != null) parts.push(`IoU ${Number(m.mean_iou).toFixed(2)}`);
        return parts.join(" · ");
      }
      if (m.voxel_div) parts.push(`h/${Math.round(m.voxel_div)}`);
      if (m.mean_iou != null) parts.push(`IoU ${Number(m.mean_iou).toFixed(2)}`);
      if (m.perforation_holes != null) parts.push(`${Number(m.perforation_holes).toFixed(1)} holes`);
      return parts.join(" · ") || info.status || "pending";
    }
    if (id === "rig") {
      const parts = [];
      if (info.args?.rig) parts.push(info.args.rig);
      if (m.cloth_pieces) parts.push(`${m.cloth_pieces} cloth`);
      if (m.vertices) parts.push(`${m.vertices}v`);
      return parts.join(" · ") || info.status || "pending";
    }
    if (id === "vdtm-pack") {
      if (m.walk_stretch_pct != null) return `walk ${m.walk_stretch_pct}% · io ${m.walk_inside_out_pct ?? "?"}%`;
      return info.outputs?.length ? `${info.outputs.length} files` : (info.status || "pending");
    }
    if (id === "splat-bake" && m.heldout_psnr != null) return `${Number(m.heldout_psnr).toFixed(2)} dB`;
    if (id === "splat-prep" && m.alignment_iou != null) return `IoU ${Number(m.alignment_iou).toFixed(3)}`;
    if (info.outputs?.length) return `${info.outputs.length} file${info.outputs.length === 1 ? "" : "s"}`;
    return info.status || "pending";
  }

  function statusClass(info) {
    if (!info) return "st-pending";
    if (info.status === "running") return "st-running";
    if (info.status === "failed") return "st-failed";
    if (info.stale) return "st-stale";
    if (info.status === "warn" || info.gate === "warn") return "st-stale";
    if (info.status === "done") return "st-done";
    return "st-pending";
  }

  function statusText(info) {
    if (!info) return "pending";
    if (info.status === "running") return "running";
    if (info.status === "failed") return "failed";
    if (info.stale) return "stale";
    if (info.gate === "warn") return "warn";
    return info.status || "pending";
  }

  function renderSidebar() {
    const list = $("lineage-char-list");
    if (!list) return;
    const q = (st.search || "").trim().toLowerCase();
    const filtered = st.assets.filter((a) => {
      if (st.filter === "vdtm" && !(a.kind === "vdtm-character" || a.kind === "hybrid-character")) return false;
      if (st.filter === "splat" && !(a.kind === "splat-character" || a.kind === "hybrid-character")) return false;
      if (q) {
        const hay = `${a.id} ${a.name || ""} ${a.rig || ""}`.toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    });
    if (!filtered.length) {
      list.innerHTML = `<div class="muted small" style="padding:14px;">No characters found in this workspace.<br/><br/>Run <code>puppet adopt --all workspace</code> to scan existing VDTM or Splat assets.</div>`;
      return;
    }
    list.innerHTML = filtered.map((a) => {
      const active = a.id === st.selectedId ? " active" : "";
      const done = a.stage_counts?.done || 0;
      const total = Object.values(a.stage_counts || {}).reduce((acc, x) => acc + Number(x || 0), 0) || 1;
      const pct = Math.round((done / total) * 100);
      const kindTag = a.kind === "splat-character" ? "SPLAT" : (a.kind === "hybrid-character" ? "HYBRID" : "VDTM");
      const thumbHtml = a.thumbnail_path
        ? `<img class="lin-thumb" src="media/${encodeURI(a.thumbnail_path)}" alt="" />`
        : `<div class="lin-thumb lin-thumb-empty">${esc(a.id.slice(0, 2).toUpperCase())}</div>`;
      return `
        <button class="lin-char-item${active}" data-id="${esc(a.id)}">
          ${thumbHtml}
          <div class="lin-char-meta">
            <div class="lin-char-top">
              <strong>${esc(a.id)}</strong>
              <span class="lin-kind-pill kind-${kindTag.toLowerCase()}">${kindTag}</span>
            </div>
            <div class="lin-char-sub muted small">
              ${esc(a.rig || "humanoid")}${a.cloth?.length ? ` · ${a.cloth.length} cloth` : ""}
              ${a.stale_count ? ` · <span class="lin-stale-txt">${a.stale_count} stale</span>` : ""}
            </div>
            <div class="lin-prog-bar"><div class="lin-prog-fill" style="width:${pct}%"></div></div>
          </div>
        </button>`;
    }).join("");

    list.querySelectorAll(".lin-char-item").forEach((btn) => {
      btn.onclick = () => selectAsset(btn.dataset.id);
    });
  }

  function openLightbox(url, label) {
    let lb = $("lin-lightbox");
    if (!lb) {
      lb = document.createElement("div");
      lb.id = "lin-lightbox";
      lb.className = "lin-lightbox";
      lb.onclick = () => lb.classList.add("hidden");
      document.body.appendChild(lb);
    }
    lb.innerHTML = `
      <div class="lin-lightbox-inner" onclick="event.stopPropagation()">
        <div class="lin-lightbox-head">
          <strong>${esc(label)}</strong>
          <button class="btn small" id="lin-lb-close">Close</button>
        </div>
        <img src="${esc(url)}" alt="${esc(label)}" />
      </div>`;
    lb.classList.remove("hidden");
    $("lin-lb-close").onclick = () => lb.classList.add("hidden");
  }

  function renderArtifactCard(art) {
    const sizeStr = fmtBytes(art.bytes);
    const hashStr = art.sha256 ? `<span class="mono muted">${esc(art.sha256.slice(0, 10))}</span>` : "";
    const dlLink = art.url ? `<a class="btn small" href="${esc(art.url)}" target="_blank" rel="noopener">Raw</a>` : "";

    if ((art.kind === "image" || art.kind === "contact_sheet") && art.url) {
      const imgUrl = art.sha256 ? `${art.url}?h=${encodeURIComponent(art.sha256)}` : art.url;
      return `
        <div class="lin-art-card lin-art-visual ${art.kind === "contact_sheet" ? "lin-art-wide" : ""}">
          <div class="lin-art-head">
            <strong>${esc(art.label)}</strong>
            <span class="muted small">${sizeStr}</span>
          </div>
          <div class="lin-art-imgwrap" data-lb-url="${esc(imgUrl)}" data-lb-label="${esc(art.label)}">
            <img src="${esc(imgUrl)}" alt="${esc(art.label)}" loading="lazy" />
          </div>
          <div class="lin-art-foot">
            <code class="small">${esc(art.path)}</code>
            ${hashStr}
          </div>
        </div>`;
    }

    if (art.kind === "video" && art.url) {
      return `
        <div class="lin-art-card lin-art-visual">
          <div class="lin-art-head">
            <strong>${esc(art.label)}</strong>
            <span class="muted small">${sizeStr}</span>
          </div>
          <div class="lin-art-imgwrap">
            <video src="${esc(art.url)}" controls muted loop playsinline></video>
          </div>
          <div class="lin-art-foot">
            <code class="small">${esc(art.path)}</code>
            ${hashStr}
          </div>
        </div>`;
    }

    if (art.kind === "rvdtm") {
      return `
        <div class="lin-art-card lin-art-wide">
          <div class="lin-art-head">
            <strong>${esc(art.label)}</strong>
            <div class="lin-art-actions">
              <button class="btn small primary" data-open-vdtm="${esc(art.vdtm_file || "")}">Open in 3D VDTM Viewer</button>
              ${dlLink}
            </div>
          </div>
          <div class="lin-art-foot">
            <code class="small">${esc(art.path)}</code>
            <span>${sizeStr} · ${hashStr}</span>
          </div>
        </div>`;
    }

    if ((art.kind === "json" || art.kind === "report" || art.kind === "text") && art.url) {
      const cached = st.jsonCache.get(art.url);
      return `
        <div class="lin-art-card lin-art-wide">
          <div class="lin-art-head">
            <strong>${esc(art.label)}</strong>
            <div class="lin-art-actions">
              <button class="btn small" data-preview-json="${esc(art.url)}">${cached != null ? "Hide" : "Inspect"}</button>
              ${dlLink}
            </div>
          </div>
          ${cached != null ? `<pre class="splat-code lin-json-pre">${esc(cached)}</pre>` : ""}
          <div class="lin-art-foot">
            <code class="small">${esc(art.path)}</code>
            <span>${sizeStr} · ${hashStr}</span>
          </div>
        </div>`;
    }

    return `
      <div class="lin-art-card">
        <div class="lin-art-head">
          <strong>${esc(art.label)}</strong>
          ${dlLink}
        </div>
        <div class="lin-art-foot">
          <code class="small">${esc(art.path)}</code>
          <span>${sizeStr} · ${hashStr}</span>
        </div>
      </div>`;
  }

  function renderDetail() {
    const main = $("lineage-main");
    if (!main) return;
    const d = st.detail;
    if (!d) {
      main.innerHTML = `<div class="muted" style="padding:28px;">Select a character on the left to inspect its prompt, stages, raw outputs, metrics, and reproducible CLI commands.</div>`;
      return;
    }

    const order = d.stage_order || [];
    if (!st.selectedStage || !d.stages?.[st.selectedStage]) {
      // Pick the first stale/failed stage, or the last completed stage, or first stage.
      const flagged = order.find((s) => d.stages[s.id]?.stale || d.stages[s.id]?.status === "failed");
      const lastDone = [...order].reverse().find((s) => d.stages[s.id]?.status === "done");
      st.selectedStage = (flagged || lastDone || order[0])?.id || null;
    }

    const c = d.concept || {};
    const activeJob = d.active_job?.status === "running" ? d.active_job : null;
    const selIdx = order.findIndex((s) => s.id === st.selectedStage);
    const selDef = selIdx >= 0 ? order[selIdx] : null;
    const prevDef = selIdx > 0 ? order[selIdx - 1] : null;
    const nextDef = selIdx >= 0 && selIdx < order.length - 1 ? order[selIdx + 1] : null;
    const selInfo = st.selectedStage ? d.stages[st.selectedStage] : null;
    const regSpec = st.stagesRegistry.find((r) => r.def.id === st.selectedStage);
    const cliSnippet = selInfo?.command?.length
      ? selInfo.command.join(" ")
      : `puppet run workspace/${d.id} ${st.selectedStage || "<stage>"}`;

    const prevStrip = main.querySelector(".lin-strip-wrap");
    const prevStripScroll = prevStrip && st.lastStripCharId === d.id ? prevStrip.scrollLeft : null;

    // Build clickable pipeline strip with directional arrows
    const stripHtml = order.map((def, i) => {
      const info = d.stages[def.id];
      const cls = statusClass(info);
      const selected = def.id === st.selectedStage ? " selected" : "";
      const arrow = i > 0 ? `<div class="lin-arrow">→</div>` : "";
      const trackBadge = def.track !== "shared" ? `<span class="lin-track-tag tr-${def.track}">${def.track}</span>` : "";
      return `
        ${arrow}
        <button class="lin-stage-node ${cls}${selected}" data-stage="${esc(def.id)}">
          <div class="lin-stage-top">
            <span class="lin-stage-title">${esc(def.label)}</span>
            ${trackBadge}
          </div>
          <div class="lin-stage-mid">
            <span class="splat-badge ${cls}">${esc(statusText(info))}</span>
            ${info?.gate ? `<span class="splat-badge ${info.gate === "pass" ? "st-done" : "st-stale"}">${esc(info.gate)}</span>` : ""}
          </div>
          <div class="lin-stage-metric mono small">${esc(stageHeadlineMetric(def.id, info))}</div>
        </button>`;
    }).join("");

    const rh = d.rusty_human || { enabled: false, available: false };
    const isVdtmTrack = (d.tracks || []).includes("vdtm") || d.kind === "vdtm-character" || d.kind === "hybrid-character";
    const rhEnabled = Boolean(rh.enabled);
    const rhVer = encodeURIComponent(rh.config?.updated_at || "1");
    const refArts = [
      ...(d.stages?.reference?.outputs || []),
      ...(d.stages?.["orbit-guide"]?.outputs || []),
    ];
    const refArt =
      refArts.find((a) => a.key === "source" && a.url) ||
      refArts.find((a) => a.key === "ref_front" && a.url);
    const refQuery = refArt
      ? `&ref=${encodeURIComponent("../" + refArt.url.replace(/^\/+/, ""))}`
      : "";
    const rhFrameUrl = (role) =>
      `rusty-human/index.html?embed=puppet-studio&char=${encodeURIComponent(d.id)}&role=${role}${refQuery}&v=${rhVer}`;

    // Concept provenance header
    const pills = [
      d.kind,
      rhEnabled ? "rusty-human: ON" : null,
      c.rig ? `rig: ${c.rig}` : null,
      c.template ? `template: ${c.template}` : null,
      c.style ? `style: ${c.style}` : null,
      c.model ? `model: ${c.model}` : null,
      c.seed != null ? `seed: ${c.seed}` : null,
      c.cloth?.length ? `cloth: ${c.cloth.join(", ")}` : "cloth: none",
    ].filter(Boolean).map((p) => `<span class="splat-pill">${esc(p)}</span>`).join("");

    const promptHtml = c.prompt
      ? `<div class="lin-prompt-box"><span class="lin-prompt-lbl">PROMPT</span><p>${esc(c.prompt)}</p></div>`
      : `<div class="lin-prompt-box muted small"><span class="lin-prompt-lbl">PROMPT</span><p>No prompt recorded in generation.json or orbit/prompt.txt for this asset.</p></div>`;

    // Selected stage metrics & args pills
    const metricEntries = Object.entries(selInfo?.metrics || {});
    const argEntries = Object.entries(selInfo?.args || {});
    const kvHtml = (entries, emptyTxt) => entries.length
      ? entries.map(([k, v]) => `<div class="lin-kv"><span class="muted small">${esc(k)}</span><code class="small">${esc(typeof v === "object" ? JSON.stringify(v) : v)}</code></div>`).join("")
      : `<span class="muted small">${emptyTxt}</span>`;

    const outs = selInfo?.outputs || [];
    const outsHtml = outs.length
      ? `<div class="lin-art-grid">${outs.map(renderArtifactCard).join("")}</div>`
      : `<div class="muted small" style="padding:12px 0;">No output artifacts recorded yet for this stage.</div>`;

    const history = selInfo?.history || [];
    const historyHtml = history.length
      ? `<div class="lin-history">${[...history].reverse().map((h) => `
          <div class="lin-hist-row">
            <span class="splat-badge st-${esc(h.status)}">${esc(h.status)}</span>
            <code class="small">${esc(h.run_id)}</code>
            <span class="muted small">${fmtSecs(h.duration_s)} · ${esc(h.host || "local")}</span>
            <code class="small muted lin-hist-cmd">${esc((h.command || []).join(" "))}</code>
          </div>`).join("")}</div>`
      : `<div class="muted small">No CLI runs recorded in pipeline.json yet (stage discovered via adopt).</div>`;

    main.innerHTML = `
      <div class="lin-header">
        <div class="lin-header-row">
          <div>
            <h2>${esc(d.name || d.id)} <span class="muted mono small">(${esc(d.id)})</span></h2>
            <div class="lin-pills">${pills}</div>
          </div>
          <div class="lin-header-actions">
            ${activeJob ? `<span class="splat-badge st-running">running ${esc(activeJob.current_stage)}…</span>` : ""}
            ${isVdtmTrack ? `
              <button class="btn small ${rhEnabled ? "lin-rh-on" : ""}" id="lin-btn-rusty-human"
                title="Toggle Rusty Human parametric studio for this VDTM character's Mannequin and Proxy Mesh views">
                Rusty Human: ${rhEnabled ? "ON" : "OFF"}
              </button>
            ` : ""}
            <button class="btn small" id="lin-btn-adopt" title="Rescan disk files and refresh pipeline.json">Rescan / Adopt</button>
          </div>
        </div>
        ${promptHtml}
      </div>

      <div class="lin-strip-wrap">
        <div class="lin-strip">${stripHtml}</div>
      </div>

      ${selDef && selInfo ? `
        <section class="lin-stage-detail">
          <div class="lin-stage-detail-head">
            <div>
              <h3>${esc(selDef.label)} <span class="splat-badge ${statusClass(selInfo)}">${esc(statusText(selInfo))}</span></h3>
              <p class="muted small">${esc(regSpec?.description || selDef.summary)}</p>
              ${selInfo.stale ? `<div class="lin-stale-banner">Stale: ${esc(selInfo.stale_why)}</div>` : ""}
              ${selInfo.error ? `<div class="lin-err-banner">Error: ${esc(selInfo.error)}</div>` : ""}
            </div>
            <div class="lin-stage-actions">
              <div class="lin-stage-nav" role="group" aria-label="Stage navigation">
                <button class="btn small" id="lin-prev-stage" ${prevDef ? "" : "disabled"} title="${prevDef ? esc(`Previous stage: ${prevDef.label}`) : "First stage"}">← Prev</button>
                <button class="btn small" id="lin-next-stage" ${nextDef ? "" : "disabled"} title="${nextDef ? esc(`Next stage: ${nextDef.label}`) : "Last stage"}">Next →</button>
              </div>
              ${regSpec?.runnable ? `
                <button class="btn small primary" id="lin-run-stage" ${activeJob ? "disabled" : ""}>Run Stage</button>
                <button class="btn small" id="lin-run-downstream" ${activeJob ? "disabled" : ""}>Run Downstream</button>
              ` : ""}
              <button class="btn small" id="lin-copy-cli">Copy CLI</button>
              <button class="btn small" id="lin-toggle-log">${st.showLog ? "Hide Log" : "View Log"}</button>
            </div>
          </div>

          <div class="lin-cmd-bar">
            <span class="muted small">CLI</span>
            <code class="small">${esc(cliSnippet)}</code>
            <span class="muted small" style="margin-left:auto;">
              ${selInfo.host ? `host: ${esc(selInfo.host)} · ` : ""}
              ${selInfo.duration_s ? `${fmtSecs(selInfo.duration_s)} · ` : ""}
              ${selInfo.input_hash ? `in#${esc(selInfo.input_hash.slice(0, 8))}` : ""}
            </span>
          </div>

          ${st.showLog ? `<pre class="splat-code" id="lin-log-pre">${esc(st.logText || "(no log captured for this stage yet)")}</pre>` : ""}

          ${selDef.id === "mannequin" ? (rhEnabled ? `
            <div class="lin-rusty-panel">
              <div class="lin-rusty-toolbar">
                <div>
                  <strong>Rusty Human — Mannequin Pose Guide</strong>
                  <span class="muted small"> · Same live 123-bone rig &amp; pose shared with Proxy Mesh (${esc(rh.config?.preset || "mpfb-paladin")})</span>
                </div>
                <div class="lin-rusty-actions">
                  <a class="btn small" href="${rhFrameUrl("mannequin")}" target="_blank" rel="noopener">Open Fullscreen</a>
                  <button class="btn small" data-toggle-rusty="off">Use Legacy Mannequin</button>
                </div>
              </div>
              ${rh.available ? `
                <div class="lin-rusty-wrap">
                  <iframe class="lin-rusty-frame" src="${rhFrameUrl("mannequin")}" title="Rusty Human Pose Guide Studio"></iframe>
                </div>
              ` : `
                <div class="lin-stale-banner" style="margin:12px;">
                  Rusty Human studio bundle not found. Run <code>pnpm build</code> in <code>experiments/rusty-human</code> (or set <code>RUSTY_HUMAN_DIST</code>).
                </div>
              `}
            </div>
          ` : `
            <div class="lin-mannequin-wrap">
              <iframe class="lin-mannequin-frame" src="mannequin-editor/embed.html?char=${encodeURIComponent(d.id)}" title="Interactive 3D Mannequin &amp; Framing Editor"></iframe>
            </div>
          `) : ""}

          ${selDef.id === "proxy-mesh" && rhEnabled ? `
            <div class="lin-rusty-panel">
              <div class="lin-rusty-toolbar">
                <div>
                  <strong>Rusty Human — Styled Proxy Mesh &amp; Sliders</strong>
                  <span class="muted small"> · Live anatomical proportions, wardrobe, armor &amp; hair on the locked pose (${esc(rh.config?.preset || "mpfb-paladin")})</span>
                </div>
                <div class="lin-rusty-actions">
                  <a class="btn small" href="${rhFrameUrl("proxy")}" target="_blank" rel="noopener">Open Fullscreen</a>
                  <button class="btn small" data-toggle-rusty="off">Disable Rusty Human</button>
                </div>
              </div>
              ${rh.available ? `
                <div class="lin-rusty-wrap">
                  <iframe class="lin-rusty-frame" src="${rhFrameUrl("proxy")}" title="Rusty Human Proxy Mesh Studio"></iframe>
                </div>
              ` : `
                <div class="lin-stale-banner" style="margin:12px;">
                  Rusty Human studio bundle not found. Run <code>pnpm build</code> in <code>experiments/rusty-human</code> (or set <code>RUSTY_HUMAN_DIST</code>).
                </div>
              `}
            </div>
          ` : ""}

          ${selDef.id === "rig" ? `
            <div class="lin-rig-panel" id="lin-rig-panel">
              <div class="lin-rig-toolbar">
                <strong>3D Bone &amp; Skinning Check</strong>
                <div class="lin-rig-presets" id="lin-rig-presets">
                  <button class="btn small active" data-rig-mode="shaded">Shaded + Bones</button>
                  <button class="btn small" data-rig-mode="weights">Skin Weights + Bones</button>
                  <button class="btn small" data-rig-mode="attack">Attack + Bones</button>
                  <button class="btn small" data-rig-mode="face">Face + Bones</button>
                  <button class="btn small" id="lin-rig-open-full" style="margin-left:auto;">Open Fullscreen 3D Orbit</button>
                </div>
              </div>
              <div class="lin-rig-grid">
                <div class="lin-rig-viewport" id="lin-rig-viewport">
                  <div class="muted small" style="padding:24px;">Loading bone &amp; skinning check…</div>
                </div>
                <div class="lin-rig-table-wrap" id="lin-rig-table">
                  <div class="muted small" style="padding:12px;">Loading bone allocation…</div>
                </div>
              </div>
            </div>
          ` : ""}

          <div class="lin-meta-cols">
            <div class="lin-meta-card">
              <h4>Arguments / Config</h4>
              <div class="lin-kv-grid">${kvHtml(argEntries, "Default stage parameters")}</div>
            </div>
            <div class="lin-meta-card">
              <h4>Quality &amp; Stage Metrics</h4>
              <div class="lin-kv-grid">${kvHtml(metricEntries, "No metrics recorded yet")}</div>
            </div>
          </div>

          <div class="lin-section">
            <h4>Produced Artifacts (${outs.length})</h4>
            ${outsHtml}
          </div>

          <div class="lin-section">
            <h4>Run History</h4>
            ${historyHtml}
          </div>
        </section>
      ` : ""}

      ${(d.kind === "splat-character" || d.kind === "hybrid-character") ? renderSplatToolbox(d) : ""}
    `;

    // Center the horizontal stage strip on the currently selected stage
    const stripWrap = main.querySelector(".lin-strip-wrap");
    const selBtn = stripWrap?.querySelector(".lin-stage-node.selected");
    if (stripWrap && selBtn) {
      if (prevStripScroll !== null) {
        stripWrap.scrollLeft = prevStripScroll;
      }
      const wrapRect = stripWrap.getBoundingClientRect();
      const btnRect = selBtn.getBoundingClientRect();
      const btnCenterInStrip = (btnRect.left - wrapRect.left) + stripWrap.scrollLeft + btnRect.width / 2;
      const targetLeft = btnCenterInStrip - wrapRect.width / 2;
      const maxScroll = Math.max(0, stripWrap.scrollWidth - stripWrap.clientWidth);
      const clamped = Math.max(0, Math.min(targetLeft, maxScroll));
      const smooth = prevStripScroll !== null;
      requestAnimationFrame(() => {
        stripWrap.scrollTo({ left: clamped, behavior: smooth ? "smooth" : "auto" });
      });
    }
    st.lastStripCharId = d.id;

    // Wire events
    const goToStage = (stageId) => {
      if (!stageId || stageId === st.selectedStage) return;
      st.selectedStage = stageId;
      st.showLog = false;
      renderDetail();
    };

    main.querySelectorAll(".lin-stage-node").forEach((b) => {
      b.onclick = () => goToStage(b.dataset.stage);
    });

    const btnPrev = $("lin-prev-stage");
    if (btnPrev && prevDef) btnPrev.onclick = () => goToStage(prevDef.id);
    const btnNext = $("lin-next-stage");
    if (btnNext && nextDef) btnNext.onclick = () => goToStage(nextDef.id);

    const btnAdopt = $("lin-btn-adopt");
    const toggleRustyHuman = async (nextEnabled) => {
      try {
        await apiJson(`api/pipeline/${encodeURIComponent(d.id)}/rusty-human`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ enabled: Boolean(nextEnabled) }),
        });
        toast(`Rusty Human ${nextEnabled ? "enabled" : "disabled"} for ${d.id}`);
        await loadAssets(false);
        await loadDetail(d.id);
      } catch (err) {
        toast(String(err), true);
      }
    };
    const btnRusty = $("lin-btn-rusty-human");
    if (btnRusty) btnRusty.onclick = () => toggleRustyHuman(!rhEnabled);
    main.querySelectorAll("[data-toggle-rusty]").forEach((btn) => {
      btn.onclick = () => toggleRustyHuman(btn.dataset.toggleRusty === "on");
    });

    if (btnAdopt) {
      btnAdopt.onclick = async () => {
        try {
          await apiJson(`api/pipeline/${encodeURIComponent(d.id)}/adopt`, { method: "POST" });
          toast(`Rescanned & saved pipeline.json for ${d.id}`);
          await loadAssets(false);
          await loadDetail(d.id);
        } catch (err) {
          toast(String(err), true);
        }
      };
    }

    const btnCopy = $("lin-copy-cli");
    if (btnCopy) {
      btnCopy.onclick = async () => {
        try {
          await navigator.clipboard.writeText(cliSnippet);
          toast("Copied CLI command");
        } catch {
          toast(cliSnippet);
        }
      };
    }

    const btnLog = $("lin-toggle-log");
    if (btnLog) {
      btnLog.onclick = async () => {
        st.showLog = !st.showLog;
        if (st.showLog && st.selectedStage) {
          try {
            const res = await apiJson(`api/pipeline/${encodeURIComponent(d.id)}/log?stage=${encodeURIComponent(st.selectedStage)}`);
            st.logText = res.log || "";
          } catch (err) {
            st.logText = String(err);
          }
        }
        renderDetail();
      };
    }

    const runFn = async (downstream) => {
      try {
        await apiJson(`api/pipeline/${encodeURIComponent(d.id)}/run`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ stage: st.selectedStage, downstream }),
        });
        toast(`Started ${st.selectedStage}${downstream ? " (+ downstream)" : ""} for ${d.id}`);
        st.showLog = true;
        await loadDetail(d.id);
        startPolling();
      } catch (err) {
        toast(String(err), true);
      }
    };
    const btnRun = $("lin-run-stage");
    if (btnRun) btnRun.onclick = () => runFn(false);
    const btnDown = $("lin-run-downstream");
    if (btnDown) btnDown.onclick = () => runFn(true);

    main.querySelectorAll("[data-lb-url]").forEach((el) => {
      el.onclick = () => openLightbox(el.dataset.lbUrl, el.dataset.lbLabel);
    });

    main.querySelectorAll("[data-preview-json]").forEach((btn) => {
      btn.onclick = async () => {
        const u = btn.dataset.previewJson;
        if (st.jsonCache.has(u)) {
          st.jsonCache.delete(u);
          renderDetail();
          return;
        }
        try {
          const res = await fetch(u);
          const raw = await res.text();
          let formatted = raw;
          try { formatted = JSON.stringify(JSON.parse(raw), null, 2); } catch {}
          st.jsonCache.set(u, formatted.slice(0, 12000));
          renderDetail();
        } catch (err) {
          toast(String(err), true);
        }
      };
    });

    main.querySelectorAll("[data-open-vdtm]").forEach((btn) => {
      btn.onclick = () => {
        const f = btn.dataset.openVdtm;
        const bonesQ = btn.dataset.openBones ? "&bones=1" : "";
        const vdtmBtn = document.querySelector('#view-group button[data-view="vdtm"]');
        const frame = $("vdtm-frame");
        if (frame && f) frame.src = `vdtm.html?embed=1&file=${encodeURIComponent(f)}${bonesQ}`;
        if (vdtmBtn) vdtmBtn.click();
      };
    });

    if (selDef && selDef.id === "rig") {
      loadRigBonePanel(d.id);
    }

    main.querySelectorAll("[data-splat-tab]").forEach((btn) => {
      btn.onclick = () => {
        st.splatToolTab = btn.dataset.splatTab;
        renderDetail();
      };
    });
    main.querySelectorAll("[data-copy-splat]").forEach((btn) => {
      btn.onclick = async () => {
        const cmd = btn.dataset.copySplat;
        try {
          await navigator.clipboard.writeText(cmd);
          toast(`Copied: ${cmd}`);
        } catch {
          toast(cmd);
        }
      };
    });
  }

  function renderSplatToolbox(d) {
    const tools = st.splatCatalog || [];
    if (!tools.length) return "";
    const statusMap = new Map((st.splatStatus?.steps || []).map((s) => [s.id, s]));
    const charPath = st.splatStatus?.char_dir || `workspace/${d.id}`;
    const nextStep = st.splatStatus?.next_normal_step || "";
    const cls = st.splatStatus?.class || d.recipe?.class || "static";

    const tabs = [
      ["normal", "Normal Pipeline"],
      ["optional", "Optional Refinements"],
      ["check", "Checks"],
      ["fix", "Fix / Special-Handling"],
    ];
    const items = tools.filter((t) => t.kind === st.splatToolTab);
    const cliVerb = st.splatToolTab === "fix" ? "fix" : (st.splatToolTab === "check" ? "check" : "run");

    const rows = items.map((t) => {
      const sInfo = statusMap.get(t.id);
      const isNext = nextStep && t.id === nextStep;
      const badge = sInfo
        ? (sInfo.done
          ? `<span class="splat-badge st-done">done</span>`
          : (isNext ? `<span class="splat-badge st-running">next</span>` : `<span class="splat-badge st-pending">pending</span>`))
        : `<span class="lin-tool-tag tag-${esc(t.kind)}">${esc(t.kind)}</span>`;
      const cmd = `puppet splat ${cliVerb} ${charPath} ${t.id}${t.example_args ? ` -- ${t.example_args}` : ""}`;
      return `
        <div class="lin-tool-row${isNext ? " is-next" : ""}">
          <div class="lin-tool-main">
            <div class="lin-tool-head">
              <code>${esc(t.id)}</code>
              <strong>${esc(t.label)}</strong>
              ${badge}
              <span class="muted xs">${esc(t.applies_to)} · ${esc(t.host)}</span>
            </div>
            <div class="small">${esc(t.summary)}</div>
            ${t.when_to_use ? `<div class="muted xs">When to use: ${esc(t.when_to_use)}</div>` : ""}
          </div>
          <div class="lin-tool-act">
            <button class="btn small" data-copy-splat="${esc(cmd)}" title="${esc(cmd)}">Copy CLI</button>
          </div>
        </div>`;
    }).join("");

    return `
      <section class="lin-stage-detail lin-toolbox">
        <div class="lin-stage-detail-head">
          <div>
            <h3>Go Splat CLI &amp; Script Organization <span class="splat-pill">${esc(cls)}</span></h3>
            <p class="muted small">Clear separation between standard green-path pipeline steps and optional / diagnostic / special-handling repair scripts.</p>
          </div>
          <div class="seg">
            ${tabs.map(([k, lbl]) => `<button data-splat-tab="${k}" class="${st.splatToolTab === k ? "active" : ""}">${lbl}</button>`).join("")}
          </div>
        </div>
        <div class="lin-tool-list">${rows}</div>
      </section>`;
  }

  async function loadRigBonePanel(charId) {
    const vpWrap = $("lin-rig-viewport");
    const tblWrap = $("lin-rig-table");
    const openFull = $("lin-rig-open-full");
    const presetsEl = $("lin-rig-presets");
    if (!vpWrap || !tblWrap) return;
    try {
      const data = await apiJson(`api/pipeline/${encodeURIComponent(charId)}/bones`);
      if (st.selectedId !== charId || st.selectedStage !== "rig") return;

      const makeVdtmUrl = (mode) => {
        const base = `vdtm.html?embed=1&compact=1&standalone=1&bones=1&file=${encodeURIComponent(data.rvdtm_rel)}`;
        if (mode === "weights") return `${base}&debug=5&clip=rest&pause=1`;
        if (mode === "attack") return `${base}&clip=attack&t=0.35&pause=1`;
        if (mode === "face") return `${base}&preset=face&clip=rest&pause=1`;
        return `${base}&debug=0&clip=idle`;
      };

      if (data.has_rvdtm && data.rvdtm_rel) {
        vpWrap.innerHTML = `<iframe id="lin-rig-iframe" class="lin-rig-iframe" src="${makeVdtmUrl("shaded")}" title="Interactive 3D Bone &amp; Skinning Check"></iframe>`;
        if (presetsEl) {
          presetsEl.querySelectorAll("[data-rig-mode]").forEach((b) => {
            b.onclick = () => {
              presetsEl.querySelectorAll("[data-rig-mode]").forEach((o) => o.classList.remove("active"));
              b.classList.add("active");
              const ifr = $("lin-rig-iframe");
              if (ifr) ifr.src = makeVdtmUrl(b.dataset.rigMode);
            };
          });
        }
        if (openFull) {
          openFull.onclick = () => {
            const vdtmBtn = document.querySelector('#view-group button[data-view="vdtm"]');
            const frame = $("vdtm-frame");
            if (frame) frame.src = `vdtm.html?embed=1&bones=1&file=${encodeURIComponent(data.rvdtm_rel)}`;
            if (vdtmBtn) vdtmBtn.click();
          };
        }
      } else {
        vpWrap.innerHTML = `<div class="muted small" style="padding:20px;">Pack a <code>.rvdtm</code> asset (Stage <code>8a. VDTM Pack</code>) to enable live 3D bone &amp; skin-weight preview here. Rest joints from the guide are shown on the right.</div>`;
        if (openFull) openFull.disabled = true;
      }

      const bones = data.bones || [];
      const sockets = data.sockets || [];
      const cloth = data.cloth || [];
      const warnCount = bones.filter((b) => b.warning).length;
      const rowsHtml = bones.map((b) => {
        const hasCounts = typeof b.primary_verts === "number";
        const pct = hasCounts ? `${b.pct.toFixed(1)}%` : "—";
        const yStr = Array.isArray(b.y_range) ? `y ${b.y_range[0].toFixed(2)}..${b.y_range[1].toFixed(2)}m` : "";
        const pivStr = Array.isArray(b.pivot) ? `(${b.pivot.map((x) => Number(x).toFixed(2)).join(", ")})` : "";
        return `
          <tr class="${b.warning ? "lin-bone-warn" : ""}">
            <td><code>${esc(b.name)}</code>${b.parent_name ? `<div class="muted xs">↳ ${esc(b.parent_name)}</div>` : ""}</td>
            <td class="mono xs">${hasCounts ? `${b.primary_verts.toLocaleString()} <span class="muted">(${pct})</span>` : pivStr}</td>
            <td class="mono xs muted">${b.warning ? `<span class="lin-bone-warn-tag">⚠ ${esc(b.warning)}</span>` : esc(yStr || pivStr)}</td>
          </tr>`;
      }).join("");

      const sockHtml = sockets.length
        ? `<div class="lin-bone-sub"><strong>Sockets (${sockets.length}):</strong> ${sockets.map((s) => `<span class="splat-pill">${esc(s.name)}</span>`).join(" ")}</div>`
        : "";
      const clothHtml = cloth.length
        ? `<div class="lin-bone-sub"><strong>Cloth Pieces (${cloth.length}):</strong> ${cloth.map((c) => `<span class="splat-pill">${esc(typeof c === "string" ? c : (c.id || c.type || "cloth"))}</span>`).join(" ")}</div>`
        : "";

      tblWrap.innerHTML = `
        <div class="lin-bone-head">
          <span><strong>${bones.length} Bones</strong>${data.vertex_count ? ` · ${data.vertex_count.toLocaleString()} verts` : ""}</span>
          ${warnCount ? `<span class="splat-badge st-warn">${warnCount} skinning warning${warnCount > 1 ? "s" : ""}</span>` : `<span class="splat-badge st-done">balanced</span>`}
        </div>
        ${sockHtml}${clothHtml}
        <table class="lin-bone-table">
          <thead><tr><th>Bone</th><th>${data.has_rvdtm ? "Primary Verts" : "Rest Pivot"}</th><th>Span / Check</th></tr></thead>
          <tbody>${rowsHtml || `<tr><td colspan="3" class="muted small">No skeleton data found.</td></tr>`}</tbody>
        </table>
      `;
    } catch (err) {
      tblWrap.innerHTML = `<div class="lin-err-banner">${esc(String(err))}</div>`;
    }
  }

  function startPolling() {
    clearInterval(st.pollTimer);
    st.pollTimer = setInterval(async () => {
      if (!st.selectedId) return;
      await loadDetail(st.selectedId);
      if (st.showLog && st.selectedStage) {
        try {
          const res = await apiJson(`api/pipeline/${encodeURIComponent(st.selectedId)}/log?stage=${encodeURIComponent(st.selectedStage)}`);
          st.logText = res.log || "";
          const pre = $("lin-log-pre");
          if (pre) pre.textContent = st.logText;
        } catch {}
      }
      if (!st.detail?.active_job || st.detail.active_job.status !== "running") {
        clearInterval(st.pollTimer);
        await loadAssets(false);
      }
    }, 1800);
  }

  async function selectAsset(id) {
    st.selectedId = id;
    st.selectedStage = null;
    st.showLog = false;
    st.logText = "";
    renderSidebar();
    await loadDetail(id);
  }

  async function loadDetail(id) {
    try {
      st.detail = await apiJson(`api/pipeline/${encodeURIComponent(id)}`);
      if (st.detail?.kind === "splat-character" || st.detail?.kind === "hybrid-character") {
        st.splatStatus = await apiJson(`api/pipeline/${encodeURIComponent(id)}/splat-status`).catch(() => null);
      } else {
        st.splatStatus = null;
      }
      renderDetail();
      if (st.detail?.active_job?.status === "running") startPolling();
    } catch (err) {
      toast(String(err), true);
    }
  }

  async function loadAssets(selectFirst = true) {
    try {
      if (!st.stagesRegistry.length) {
        const reg = await apiJson("api/pipeline/stages").catch(() => ({ stages: [] }));
        st.stagesRegistry = reg.stages || [];
      }
      if (!st.splatCatalog.length) {
        const cat = await apiJson("api/splat/catalog").catch(() => ({ tools: [] }));
        st.splatCatalog = cat.tools || [];
      }
      const data = await apiJson("api/pipeline/assets");
      st.assets = data.assets || [];
      const wsEl = $("ws-path");
      if (wsEl && data.workspace) wsEl.textContent = data.workspace;

      if (!st.initialDeepLinkApplied) {
        st.initialDeepLinkApplied = true;
        const qp = new URLSearchParams(window.location.search);
        const wantChar = qp.get("char");
        const wantStage = qp.get("stage");
        if (wantChar && st.assets.some((a) => a.id === wantChar)) {
          st.selectedId = wantChar;
          if (wantStage) st.selectedStage = wantStage;
        }
      }

      if (!st.selectedId || !st.assets.some((a) => a.id === st.selectedId)) {
        st.selectedId = selectFirst ? (st.assets[0]?.id || null) : null;
      }
      renderSidebar();
      if (st.selectedId) await loadDetail(st.selectedId);
      else renderDetail();
    } catch (err) {
      toast(String(err), true);
    }
  }

  document.querySelectorAll("#lineage-filter button").forEach((btn) => {
    btn.onclick = () => {
      st.filter = btn.dataset.filter;
      document.querySelectorAll("#lineage-filter button").forEach((b) => b.classList.toggle("active", b === btn));
      renderSidebar();
    };
  });

  const searchInput = $("lineage-search");
  if (searchInput) {
    searchInput.addEventListener("input", () => {
      st.search = searchInput.value || "";
      renderSidebar();
    });
  }

  window.addEventListener("message", async (ev) => {
    if (ev.data?.type === "mannequin-saved" && ev.data.charId === st.selectedId) {
      const gateStr = ev.data.gate?.gate ? ` · gate ${String(ev.data.gate.gate).toUpperCase()}` : "";
      toast(`Saved mannequin.json for ${ev.data.charId}${gateStr}`);
      await loadAssets(false);
      await loadDetail(st.selectedId);
    } else if (ev.data?.type === "rusty-human-saved" && ev.data.charId === st.selectedId) {
      toast(`Saved Rusty Human config for ${ev.data.charId}`);
      if (st.detail?.rusty_human) {
        st.detail.rusty_human.enabled = true;
        st.detail.rusty_human.exists = true;
        if (ev.data.config) st.detail.rusty_human.config = ev.data.config;
      }
      await loadAssets(false);
    }
  });

  window.PuppetStudioLineage = {
    load: () => loadAssets(true),
    focus: async (charId, stageId = null) => {
      if (!st.assets.length) await loadAssets(false);
      if (charId && st.assets.some((a) => a.id === charId)) {
        st.selectedId = charId;
        st.selectedStage = stageId || null;
        renderSidebar();
        await loadDetail(charId);
      }
    },
  };
})();
