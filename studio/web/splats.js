/* Puppet Studio — Splats: the bound splat route as `puppet splat` runs it (2026-12-02).
 *
 * The characters are the workspace's dagger-characters folders (00-brief/npc.json). Each shows its route (static, walker,
 * creature), what is done on disk and the next step (splat.InspectStatus), the steps, checks and fix tools that apply to it
 * (internal/splat's catalog), its final or playable in the splat viewer, and its run logs. Run, check and fix go through the same
 * planning as the CLI: rusty-dagger static-npc for the settled steps, Puppet Studio's mannequin for mannequin/guide, the
 * asset-pipeline tools for the creature route, the checks and the fixes. Dry run shows the command without running it.
 */
(() => {
  const $ = (id) => document.getElementById(id);

  const st = {
    characters: [],
    filter: "",
    selected: null, // the character's key (its folder name)
    detail: null, // GET api/splat/KEY/status
    panel: "steps", // steps | tools | viewer | runs
    composer: null, // { kind, tool, args, gpu, legacy, plan, error }
    viewer: 0,
    logPath: null,
    logText: "",
    pollTimer: null,
  };

  const KIND_LABEL = { normal: "Steps", optional: "Optional", check: "Checks", fix: "Fixes" };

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
    toast.timer = setTimeout(() => t.classList.add("hidden"), 4200);
  }

  async function apiJson(relUrl, opts) {
    const res = await fetch(relUrl, opts);
    const data = await res.json().catch(() => ({}));
    if (!res.ok || data.error) throw new Error(data.error || `HTTP ${res.status}`);
    return data;
  }

  // Shell-like split: spaces separate, single or double quotes group, a backslash escapes the next character.
  function splitArgs(s) {
    const out = [];
    let cur = "", q = null, any = false;
    for (let i = 0; i < s.length; i++) {
      const c = s[i];
      if (c === "\\" && i + 1 < s.length && q !== "'") { cur += s[++i]; any = true; continue; }
      if (q) { if (c === q) q = null; else cur += c; continue; }
      if (c === '"' || c === "'") { q = c; any = true; continue; }
      if (/\s/.test(c)) { if (any) out.push(cur); cur = ""; any = false; continue; }
      cur += c; any = true;
    }
    if (q) throw new Error("unclosed quote in the arguments");
    if (any) out.push(cur);
    return out;
  }

  function quoteArg(a) {
    return /^[\w@%+=:,./-]+$/.test(a) ? a : `'${a.replace(/'/g, `'\\''`)}'`;
  }

  function ago(iso) {
    const s = (Date.now() - new Date(iso).getTime()) / 1000;
    if (s < 90) return `${Math.round(s)}s ago`;
    if (s < 5400) return `${Math.round(s / 60)} min ago`;
    if (s < 129600) return `${Math.round(s / 3600)} h ago`;
    return new Date(iso).toLocaleDateString();
  }

  const key = () => encodeURIComponent(st.selected);

  // --- loading ---

  async function loadCharacters() {
    const data = await apiJson("api/splat/characters");
    st.characters = data.characters || [];
    if (!st.selected || !st.characters.some((c) => c.key === st.selected)) {
      st.selected = st.characters.find((c) => !c.legacy)?.key || st.characters[0]?.key || null;
      st.composer = null;
      st.logPath = null;
    }
    renderList();
    if (st.selected) await loadDetail();
    else { st.detail = null; renderDetail(); }
    return st.characters;
  }

  async function loadDetail() {
    const c = st.characters.find((x) => x.key === st.selected);
    if (c?.legacy) {
      const data = await apiJson(`api/splat/${key()}/pipeline`);
      st.detail = { legacy: true, ...data };
    } else {
      st.detail = await apiJson(`api/splat/${key()}/status`);
      const job = st.detail.job;
      if (job?.running && !st.logPath) st.logPath = job.log_path;
    }
    renderDetail();
    syncPolling();
  }

  function running() {
    return Boolean(st.detail?.job?.running);
  }

  function syncPolling() {
    if (running() && !st.pollTimer) {
      st.pollTimer = setInterval(async () => {
        if ($("splats-view")?.classList.contains("hidden")) return;
        try {
          const wasRunning = running();
          st.detail = await apiJson(`api/splat/${key()}/status`);
          if (st.panel === "runs") await fetchLog();
          if (wasRunning && !running()) {
            const j = st.detail.job;
            toast(j?.ok ? `${j.tool} finished` : `${j?.tool} failed: ${j?.error || "see its log"}`, !j?.ok);
            await loadCharacters();
            return;
          }
          renderDetail({ keepViewer: true });
        } catch {
          // a transient poll error
        }
        syncPolling();
      }, 3000);
    } else if (!running() && st.pollTimer) {
      clearInterval(st.pollTimer);
      st.pollTimer = null;
    }
  }

  async function fetchLog() {
    if (!st.logPath) return;
    try {
      const res = await apiJson(`api/splat/${key()}/log?path=${encodeURIComponent(st.logPath)}`);
      st.logText = (res.truncated ? "…\n" : "") + (res.tail || "(empty so far)");
    } catch (err) {
      st.logText = String(err.message || err);
    }
    const pre = $("splat-log-pre");
    if (pre) {
      const atEnd = pre.scrollTop + pre.clientHeight >= pre.scrollHeight - 30;
      pre.textContent = st.logText;
      if (atEnd) pre.scrollTop = pre.scrollHeight;
    }
  }

  // --- the run composer ---

  function specFor(kind, tool) {
    const d = st.detail;
    if (!d) return null;
    if (kind === "check") return d.checks.find((t) => t.id === tool);
    if (kind === "fix") return d.fixes.find((t) => t.id === tool);
    return d.step_specs?.[tool] || null;
  }

  // A step static-npc runs on a GPU host takes --gpu; npc.json gpu_host is its default.
  function takesGpu(spec) {
    return spec && (spec.kind === "normal" || spec.kind === "optional") && spec.host !== "local" && spec.script?.startsWith("rusty-dagger:");
  }

  function openComposer(kind, tool) {
    st.composer = { kind, tool, args: "", gpu: "", legacy: false, plan: null, error: null };
    st.panel = kind === "run" ? "steps" : "tools";
    renderDetail();
    $("splat-args-in")?.focus();
  }

  async function submitComposer(dryRun) {
    const c = st.composer;
    if (!c) return;
    let args;
    try {
      args = splitArgs(c.args);
    } catch (err) {
      c.error = err.message; renderDetail(); return;
    }
    if (!dryRun && c.kind === "run" && c.tool === "ship" && !args.includes("--said")) {
      c.error = "Ship records Patch's words as the approval: add --said \"his words\" (only after his look).";
      renderDetail();
      return;
    }
    try {
      const res = await apiJson(`api/splat/${key()}/run`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ kind: c.kind, tool: c.tool, args, gpu: c.gpu, legacy_blender: c.legacy, dry_run: dryRun }),
      });
      if (dryRun) {
        c.plan = res.plan; c.error = null;
        renderDetail();
        return;
      }
      toast(`Started ${c.tool} for ${st.selected}`);
      st.composer = null;
      st.logPath = res.log_path;
      st.panel = "runs";
      await loadDetail();
      await fetchLog();
    } catch (err) {
      c.error = String(err.message || err);
      c.plan = null;
      renderDetail();
    }
  }

  async function stopJob() {
    try {
      await apiJson(`api/splat/${key()}/stop`, { method: "POST" });
      toast("Stopping… (a job already sent to a remote GPU host may keep running there: check art-tools status)");
    } catch (err) {
      toast(String(err.message || err), true);
    }
  }

  function composerHtml() {
    const c = st.composer;
    if (!c) return "";
    const spec = specFor(c.kind, c.tool);
    if (!spec) return "";
    const cfg = st.detail.status.config || {};
    const gpu = takesGpu(spec);
    const haloOnly = (spec.host || "").includes("halo");
    let warn = "";
    if (gpu && haloOnly && !c.gpu && (cfg.gpu_host || "gpu-lab") === "gpu-lab") {
      warn = `npc.json has gpu_host ${esc(cfg.gpu_host || "gpu-lab")}: the GPU lab is ComfyUI-only for splat work, so static-npc refuses this step there. Pick a Halo (or put --gpu runpod-…/colab-… in the arguments; never Colab for nude or bawdy figures).`;
    }
    if (c.kind === "run" && c.tool === "ship") {
      warn = "Ship only after Patch's look: --said records his words as the approval.";
    }
    if (c.kind === "run" && c.tool === "mannequin") {
      warn = "The Studio mannequin is the new standard guide (Patch, 2026-12-02) and is still being proven: check the keys-SIZE framing, the orthographic --pitch camera and the lighting on the first new character (rusty-dagger splat README).";
    }
    const cmd = c.plan ? c.plan.command.map(quoteArg).join(" ") : "";
    return `
      <div class="tool-card sp-composer">
        <div class="sp-row">
          <h3>${esc(c.kind)} · ${esc(spec.label)} <span class="mono small muted">${esc(spec.id)}</span></h3>
          <button class="btn small" data-act="close-composer">Close</button>
        </div>
        <p class="small">${esc(spec.summary)}</p>
        ${spec.when_to_use ? `<p class="small muted">When: ${esc(spec.when_to_use)}</p>` : ""}
        <p class="small muted mono">${esc(spec.script)}${(spec.tools || []).length > 1 ? ` — name the tool first: ${esc(spec.tools.map((t) => t.split("/").pop()).join(", "))}` : ""}</p>
        <label class="sp-field">Arguments
          <input id="splat-args-in" class="mono" type="text" value="${esc(c.args)}" placeholder="${esc(spec.example_args || "")}" spellcheck="false" />
        </label>
        <div class="sp-row sp-left">
          ${gpu ? `<label class="splat-ctl">GPU
            <select id="splat-gpu-sel">
              <option value=""${c.gpu === "" ? " selected" : ""}>npc.json (${esc(cfg.gpu_host || "gpu-lab")})</option>
              <option value="den-m5"${c.gpu === "den-m5" ? " selected" : ""}>den-m5 (Halo)</option>
              <option value="den-nimo"${c.gpu === "den-nimo" ? " selected" : ""}>den-nimo (Halo)</option>
              ${haloOnly ? "" : `<option value="gpu-lab"${c.gpu === "gpu-lab" ? " selected" : ""}>gpu-lab (ComfyUI steps)</option>`}
            </select></label>` : ""}
          ${c.tool === "guide" ? `<label class="splat-ctl"><input type="checkbox" id="splat-legacy-cb"${c.legacy ? " checked" : ""}/> legacy Blender guide</label>` : ""}
          <button class="btn small" data-act="dry-run">Dry run</button>
          <button class="btn small primary" data-act="run"${running() ? " disabled title=\"a job is running\"" : ""}>Run</button>
        </div>
        ${warn ? `<p class="sp-warn small">${warn}</p>` : ""}
        ${c.error ? `<p class="sp-err small">${esc(c.error)}</p>` : ""}
        ${c.plan ? `<pre class="splat-code">cd ${esc(c.plan.work_dir)}\n${esc(cmd)}${c.plan.env && Object.keys(c.plan.env).length ? `\n# env ${esc(Object.entries(c.plan.env).map(([k, v]) => `${k}=${v}`).join(" "))}` : ""}</pre>` : ""}
      </div>`;
  }

  // --- rendering ---

  function renderList() {
    const listEl = $("splat-char-list");
    if (!listEl) return;
    if (!st.characters.length) {
      listEl.innerHTML = `<div class="splat-empty-side muted small">No splat characters here. Open the Studio on rusty-dagger's
        <code>local/art/generated/people/dagger-characters</code>, or start one with <code>static-npc init</code>.</div>`;
      return;
    }
    const f = st.filter.toLowerCase();
    const shown = st.characters.filter((c) => !f || `${c.id} ${c.name || ""} ${c.class}`.toLowerCase().includes(f));
    listEl.innerHTML = `
      <input id="splat-filter" class="sp-filter" type="search" placeholder="Filter ${st.characters.length}…" value="${esc(st.filter)}" />
      ${shown.map((c) => {
        const active = c.key === st.selected ? " active" : "";
        const dots = (c.steps || []).map((s) => `<span class="splat-dot ${s.done ? "st-done" : ""}" title="${esc(s.id)}"></span>`).join("");
        const state = c.legacy ? `<span class="splat-badge st-stale">old fast route</span>`
          : c.running ? `<span class="splat-badge st-running">running</span>`
          : c.shipped ? `<span class="splat-badge st-done">shipped</span>`
          : c.next ? `<span class="splat-badge">next: ${esc(c.next)}</span>` : "";
        return `
          <button class="splat-char-item${active}" data-key="${esc(c.key)}" type="button">
            <div class="sp-item">
              ${c.thumb ? `<img class="sp-thumb" src="${esc(c.thumb)}" alt="" loading="lazy" />` : `<span class="sp-thumb"></span>`}
              <div class="sp-item-text">
                <div class="splat-char-top"><strong>${esc(c.id)}</strong><span class="splat-pill">${esc(c.class)}</span></div>
                ${c.name ? `<div class="muted small sp-ellipsis">${esc(c.name)}</div>` : ""}
                <div class="splat-char-sub">${state}<span class="splat-dots">${dots}</span></div>
              </div>
            </div>
          </button>`;
      }).join("")}`;
    const fi = $("splat-filter");
    fi.oninput = () => {
      st.filter = fi.value;
      const pos = fi.selectionStart;
      renderList();
      const again = $("splat-filter");
      again.focus();
      again.setSelectionRange(pos, pos);
    };
    listEl.querySelectorAll("[data-key]").forEach((btn) => {
      btn.onclick = () => {
        st.selected = btn.dataset.key;
        st.composer = null;
        st.logPath = null;
        st.viewer = 0;
        if (st.pollTimer) { clearInterval(st.pollTimer); st.pollTimer = null; }
        renderList();
        loadDetail().catch((err) => toast(String(err.message || err), true));
      };
    });
  }

  function stepsHtml() {
    const d = st.detail;
    const rows = (kind) => d.status.steps.filter((s) => s.kind === kind).map((s) => {
      const spec = d.step_specs?.[s.id] || {};
      const isNext = s.id === d.status.next_normal_step;
      const stale = /stale/.test(s.note || "");
      const cls = s.done ? "st-done" : stale ? "st-stale" : isNext ? "st-running" : "";
      return `
        <tr class="${isNext ? "sp-next" : ""}">
          <td><span class="splat-dot ${cls}"></span></td>
          <td><strong>${esc(s.label)}</strong><div class="mono small muted">${esc(s.id)} · ${esc(spec.host || "")}</div></td>
          <td class="small">${esc(spec.summary || "")}${s.note ? `<div class="${stale ? "sp-warn" : "muted"} small">${esc(s.note)}</div>` : ""}</td>
          <td class="mono small muted sp-path">${esc(s.output)}</td>
          <td><button class="btn small${isNext ? " primary" : ""}" data-compose="run" data-tool="${esc(s.id)}">${s.done ? "Rerun…" : "Run…"}</button></td>
        </tr>`;
    }).join("");
    return `
      <table class="sp-table">
        <thead><tr><th></th><th>${KIND_LABEL.normal}</th><th>What it does</th><th>Output</th><th></th></tr></thead>
        <tbody>${rows("normal")}</tbody>
        <thead><tr><th></th><th>${KIND_LABEL.optional}</th><th></th><th></th><th></th></tr></thead>
        <tbody>${rows("optional")}</tbody>
      </table>`;
  }

  function toolsHtml() {
    const d = st.detail;
    const cards = (kind, list) => list.map((t) => `
      <div class="tool-card sp-tool">
        <div class="sp-row"><strong>${esc(t.label)}</strong><button class="btn small" data-compose="${kind}" data-tool="${esc(t.id)}">Use…</button></div>
        <p class="small">${esc(t.summary)}</p>
        ${t.when_to_use ? `<p class="small muted">When: ${esc(t.when_to_use)}</p>` : ""}
        <p class="mono small muted">${esc(t.id)} · ${esc(t.script)}</p>
      </div>`).join("");
    return `
      <p class="small muted">Measure before fixing: the order for a fitted walker is in rusty-dagger's splat README, "Binding on a fitted rig: measure, then fix".</p>
      <h3>${KIND_LABEL.check}</h3><div class="sp-tools">${cards("check", d.checks)}</div>
      <h3>${KIND_LABEL.fix}</h3><div class="sp-tools">${cards("fix", d.fixes)}</div>`;
  }

  function viewerHtml() {
    const vs = st.detail.viewers || [];
    if (!vs.length) return `<div class="splat-empty-panel"><p class="muted">Nothing to view yet: the viewer opens the shipped final or the Workbench playable once publish has made one.</p></div>`;
    const v = vs[Math.min(st.viewer, vs.length - 1)];
    st.viewerSrc = v.url;
    return `
      <div class="sp-row sp-left">
        <div class="seg">${vs.map((x, i) => `<button data-viewer="${i}" class="${x === v ? "active" : ""}">${esc(x.label)}</button>`).join("")}</div>
        <span class="mono small muted">${esc(v.manifest)}</span>
        <a class="btn small" href="${esc(v.url)}" target="_blank" rel="noopener">Open fullscreen ↗</a>
      </div>
      <div class="splat-viewer-wrap"><iframe id="splat-embed-frame" src="${esc(v.url)}" title="Splat character viewer"></iframe></div>`;
  }

  function runsHtml() {
    const d = st.detail;
    const runs = d.runs || [];
    if (!st.logPath && runs.length) st.logPath = runs[0].path;
    return `
      <div class="sp-runs">
        <div class="sp-run-list">
          ${runs.length ? runs.map((r) => `
            <button class="sp-run${r.path === st.logPath ? " active" : ""}" data-log="${esc(r.path)}">
              <span class="mono small">${esc(r.path.replace(/^runs\/splat-/, "").replace(/\.log$/, ""))}</span>
              <span class="muted small">${esc(ago(r.modified))}</span>
            </button>`).join("") : `<p class="muted small">No runs from the Studio yet (runs/splat-*.log). static-npc's own logs stay in its stage folders.</p>`}
        </div>
        <pre class="splat-code splat-log" id="splat-log-pre">${esc(st.logText || (st.logPath ? "Loading…" : ""))}</pre>
      </div>`;
  }

  function renderDetail({ keepViewer = false } = {}) {
    const mainEl = $("splat-main");
    if (!mainEl) return;
    const d = st.detail;
    if (!d) {
      mainEl.innerHTML = `<div class="splat-empty-main"><h3>No splat character selected</h3></div>`;
      return;
    }
    if (d.legacy) {
      mainEl.innerHTML = `
        <div class="splat-empty-main">
          <h3>${esc(st.selected)}: an old fast-route folder</h3>
          <p class="muted">This folder came from <code>puppet-studio splat adopt</code> (the fast-bound route: r0 bake and distil),
          which Patch found too blurry (2026-11-22). Characters are made on the bound route now, in rusty-dagger's
          dagger-characters folders; this one is shown read-only.</p>
          ${(d.viewers || []).map((v) => `<a class="btn small" href="${esc(v.url)}" target="_blank" rel="noopener">View ${esc(v.label)} ↗</a>`).join(" ")}
          <pre class="splat-code">${esc(JSON.stringify({ inputs: d.pipeline?.inputs, recipe: d.pipeline?.recipe }, null, 2))}</pre>
        </div>`;
      return;
    }
    const s = d.status;
    const cfg = s.config || {};
    const job = d.job;
    const guideLine = s.class === "creature"
      ? "creature route: the clay mesh is its guide; its own rig, motion and playable"
      : s.has_mannequin ? `Studio mannequin guide (gate ${esc(s.mannequin_gate || "not run")})`
      : s.steps.some((x) => x.id === "guide" && x.done) ? "legacy Blender guide" : "guide: the Studio mannequin (new standard)";
    const head = `
      <div class="splat-head">
        <div class="splat-head-title">
          <h2>${esc(s.id)}</h2>
          ${cfg.name ? `<span class="muted">${esc(cfg.name)}</span>` : ""}
          <span class="splat-pill">${esc(s.class)}</span>
          ${s.shipped ? `<span class="splat-badge st-done">shipped</span>` : s.next_normal_step ? `<span class="splat-badge st-running">next: ${esc(s.next_normal_step)}</span>` : ""}
          ${job?.running ? `<span class="splat-badge st-running">running ${esc(job.tool)} · ${esc(ago(job.started))}</span> <button class="btn small warn" data-act="stop">Stop</button>`
            : job ? `<span class="splat-badge ${job.ok ? "st-done" : "st-failed"}">${esc(job.tool)} ${job.ok ? "ok" : "failed"}</span>` : ""}
        </div>
        <div class="small muted">run ${esc(s.run_id)} · gpu ${esc(cfg.gpu_host)} · cpu ${esc(cfg.cpu_host)} · size ${esc(cfg.size)} · ${guideLine}${cfg.rigid_prop ? ` · rigid prop ${esc(cfg.rigid_prop)}` : ""}${cfg.skirt ? " · skirt" : ""}</div>
      </div>
      <div class="splat-subbar">
        <div class="seg" id="splat-panel-seg">
          <button data-panel="steps" class="${st.panel === "steps" ? "active" : ""}">Steps</button>
          <button data-panel="tools" class="${st.panel === "tools" ? "active" : ""}">Checks &amp; fixes</button>
          <button data-panel="viewer" class="${st.panel === "viewer" ? "active" : ""}">Viewer</button>
          <button data-panel="runs" class="${st.panel === "runs" ? "active" : ""}">Runs &amp; logs${job?.running ? " ●" : ""}</button>
        </div>
      </div>`;

    // Keep a live viewer (its WebGL canvas) across polls: only the head is redrawn.
    const frame = mainEl.querySelector("#splat-embed-frame");
    if (keepViewer && st.panel === "viewer" && frame) {
      const top = mainEl.querySelector("#splat-top-slot");
      if (top) { top.innerHTML = head; wire(mainEl); return; }
    }
    // Keep what is being typed in the composer across polls.
    if (keepViewer && st.composer && document.activeElement?.id === "splat-args-in") {
      const top = mainEl.querySelector("#splat-top-slot");
      if (top) { top.innerHTML = head; wire(mainEl); return; }
    }
    const body = st.panel === "tools" ? composerHtml() + toolsHtml()
      : st.panel === "viewer" ? viewerHtml()
      : st.panel === "runs" ? runsHtml()
      : composerHtml() + stepsHtml();
    mainEl.innerHTML = `<div id="splat-top-slot">${head}</div><div class="splat-panel-body">${body}</div>`;
    wire(mainEl);
    if (st.panel === "runs") fetchLog();
  }

  function wire(mainEl) {
    mainEl.querySelectorAll("#splat-panel-seg button").forEach((b) => {
      b.onclick = () => { st.panel = b.dataset.panel; renderDetail(); };
    });
    mainEl.querySelectorAll("[data-compose]").forEach((b) => {
      b.onclick = () => openComposer(b.dataset.compose, b.dataset.tool);
    });
    mainEl.querySelectorAll("[data-viewer]").forEach((b) => {
      b.onclick = () => { st.viewer = Number(b.dataset.viewer); renderDetail(); };
    });
    mainEl.querySelectorAll("[data-log]").forEach((b) => {
      b.onclick = () => { st.logPath = b.dataset.log; st.logText = ""; renderDetail(); };
    });
    mainEl.querySelectorAll("[data-act]").forEach((b) => {
      const act = b.dataset.act;
      b.onclick = () => {
        if (act === "stop") stopJob();
        else if (act === "close-composer") { st.composer = null; renderDetail(); }
        else if (act === "dry-run") submitComposer(true);
        else if (act === "run") submitComposer(false);
      };
    });
    const args = $("splat-args-in");
    if (args) {
      args.oninput = () => { st.composer.args = args.value; };
      args.onkeydown = (e) => { if (e.key === "Enter") submitComposer(true); };
    }
    const gpu = $("splat-gpu-sel");
    if (gpu) gpu.onchange = () => { st.composer.gpu = gpu.value; renderDetail(); };
    const legacy = $("splat-legacy-cb");
    if (legacy) legacy.onchange = () => { st.composer.legacy = legacy.checked; };
  }

  // The view switcher (drafts.js) and Refresh call load; peek feeds the menu's count.
  window.PuppetStudioSplats = {
    load: () => loadCharacters().catch((err) => toast(String(err.message || err), true)),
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
