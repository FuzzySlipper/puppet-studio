/* Puppet Studio — Drafts: Patch reviews each round of an agent's drafts and picks one to follow. */
(() => {
  const $ = (id) => document.getElementById(id);
  const MARKS = [
    ["good", "Good", "1"],
    ["maybe", "Maybe", "2"],
    ["bad", "Bad", "3"],
  ];
  // `touched`: characters Patch gave a verdict on here, which stay open when a pick settles them.
  // `saving`: one save at a time, in order, so two quick verdicts never race on the record.
  const drafts = { characters: [], hovered: null, bust: Date.now(), touched: new Set(), saving: Promise.resolve() };
  const NOTE_DELAY_MS = 700;

  function esc(text) {
    return String(text ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
  }

  function toast(msg, isError = false) {
    const t = $("toast");
    t.textContent = msg;
    t.style.background = isError ? "#4a1b20" : "#143527";
    t.style.borderColor = isError ? "#ff6b6b" : "#5be39d";
    t.classList.remove("hidden");
    clearTimeout(toast.timer);
    toast.timer = setTimeout(() => t.classList.add("hidden"), 3200);
  }

  async function post(url, payload) {
    const rel = typeof url === "string" && url.startsWith("/") ? url.slice(1) : url;
    const r = await fetch(rel, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload) });
    const data = await r.json();
    if (!r.ok || data.error) throw new Error(data.error || r.statusText);
    return data;
  }

  // --- Views: the Triage Wall, the inspector (opened from the wall) and Drafts ------------------

  function showView(view) {
    const onLineage = view === "lineage";
    const onDrafts = view === "drafts";
    const onVdtm = view === "vdtm";
    const onSplats = view === "splats";
    if ($("lineage-view")) $("lineage-view").classList.toggle("hidden", !onLineage);
    $("drafts-view").classList.toggle("hidden", !onDrafts);
    if ($("vdtm-view")) $("vdtm-view").classList.toggle("hidden", !onVdtm);
    if ($("splats-view")) $("splats-view").classList.toggle("hidden", !onSplats);
    $("wall-view").classList.toggle("hidden", onLineage || onDrafts || onVdtm || onSplats);
    $("inspector-view").classList.add("hidden");
    $("btn-back-wall").classList.add("hidden");
    document.querySelectorAll("#view-group button").forEach((b) => b.classList.toggle("active", b.dataset.view === view));
    if (onLineage) {
      if (location.hash && location.hash !== "#lineage") history.replaceState(null, "", location.pathname);
      window.PuppetStudioLineage?.load?.();
    } else if (onDrafts) {
      if (!location.hash.startsWith("#drafts")) history.replaceState(null, "", "#drafts");
      load();
    } else if (onVdtm) {
      if (!location.hash.startsWith("#vdtm")) history.replaceState(null, "", "#vdtm");
      const frame = $("vdtm-frame");
      if (frame && !frame.src) frame.src = "vdtm.html?embed=1";
    } else if (onSplats) {
      if (!location.hash.startsWith("#splats")) history.replaceState(null, "", "#splats");
      window.PuppetStudioSplats?.load?.();
    } else if (view === "wall") {
      if (!location.hash.startsWith("#wall")) history.replaceState(null, "", "#wall");
    }
  }

  async function load() {
    const r = await fetch("api/drafts");
    const data = await r.json();
    drafts.characters = data.characters || [];
    drafts.bust = Date.now();
    render();
    const target = decodeURIComponent(location.hash.split("/")[1] || "");
    if (target) document.getElementById(`drafts-${target}`)?.scrollIntoView();
  }

  // --- Rendering ---------------------------------------------------------------------------

  function media(c, rel) {
    return rel ? `media/${encodeURIComponent(c.id)}/${rel}?v=${drafts.bust}` : "";
  }

  function auditPill(audit) {
    if (!audit) return "";
    if (audit.status === "ok") return `<span class="pill ok" title="The rough rig passes its audits">rig ok</span>`;
    const pills = (audit.warnings || []).map((code) =>
      `<span class="pill warn" title="Rough rig audit warning (the pipeline skill's audit table says what it means and how to fix it)">${esc(code)}</span>`);
    const islands = audit.orphan_islands || 0;
    if (islands) {
      pills.push(`<span class="pill warn" title="Stray paint not joined to any part; auto-heal fixes it when the draft is built">${islands} stray speck${islands > 1 ? "s" : ""}</span>`);
    }
    return pills.join("") || `<span class="pill warn">${esc(audit.status)}</span>`;
  }

  function draftCard(c, round, d) {
    const marks = MARKS.map(([value, label, key]) =>
      `<button data-mark="${value}" class="${d.mark === value ? "active " + value : ""}" title="${label} (key ${key})">${label}</button>`).join("");
    const painting = d.image
      ? `<a href="${media(c, d.image)}" target="_blank" title="The painting at full size"><img class="draft-paint" src="${media(c, d.image)}" alt="draft ${d.seed}" /></a>`
      : `<div class="draft-missing muted small" title="Pruned after a pick, or not on this disk; generate --from-record paints it again">not kept</div>`;
    const moving = d.preview
      ? `<img class="draft-anim" src="${media(c, d.preview)}" alt="draft ${d.seed} moving" title="A rough rig of this draft playing the combat reel" />`
      : `<div class="draft-missing muted small">no preview yet</div>`;
    return `
      <div class="draft-card ${d.chosen ? "chosen" : ""} ${d.mark === "bad" ? "dim" : ""}" data-char="${esc(c.id)}" data-seed="${d.seed}">
        <div class="draft-stage">${painting}${moving}</div>
        <div class="draft-foot">
          <div class="draft-line">
            <span class="mono small">seed ${d.seed}</span>
            ${auditPill(d.audit)}
            ${c.picked === d.seed ? `<span class="pill info" title="The rig is built from this draft">built</span>` : ""}
          </div>
          <div class="draft-line">
            <div class="seg marks">${marks}</div>
            <button class="btn small pick ${d.chosen ? "primary" : ""}" title="Follow this draft: the next round starts from it (key P)">${d.chosen ? "★ Picked" : "Pick"}</button>
          </div>
          <div class="note-line">
            <input class="draft-note" type="text" value="${esc(d.note)}" placeholder="Note on this draft (saved as you type)" />
            <span class="saved muted small"></span>
          </div>
        </div>
      </div>`;
  }

  function roundHead(round) {
    const origin = round.from == null
      ? "from the template mannequin"
      : `from draft ${round.from} at strength ${round.strength}`;
    const subject = round.subject ? `<div class="muted small round-subject" title="What the drafts were asked to show">${esc(round.subject)}</div>` : "";
    const note = round.note ? `<div class="round-agent-note">${esc(round.note)}</div>` : "";
    return `<div class="round-head"><strong>Round ${round.round}</strong> <span class="muted small">${origin} · ${round.drafts.length} drafts</span>${note}${subject}</div>`;
  }

  function roundHtml(c, round) {
    const close = round.chosen != null
      ? ""
      : `<button class="btn small close-round" data-char="${esc(c.id)}" data-round="${round.round}"
           title="${round.closed ? "Open this round again" : "None of these: the next round starts from the template again, following your notes"}">
           ${round.closed ? "Reopen round" : "Close round without a pick"}</button>`;
    return `
      ${roundHead(round)}
      <div class="draft-grid">${round.drafts.map((d) => draftCard(c, round, d)).join("")}</div>
      <textarea class="round-note" data-char="${esc(c.id)}" data-round="${round.round}" rows="3"
        placeholder="What should the next round change? (saved as you type)">${esc(round.review_note)}</textarea>
      <div class="round-foot"><span class="saved muted small"></span>${close}</div>`;
  }

  function render() {
    const root = $("drafts-list");
    if (!drafts.characters.length) {
      root.innerHTML = `<p class="muted">No drafts in this workspace yet. An agent makes a round with <code>puppet-studio generate</code>.</p>`;
      return;
    }
    const waiting = drafts.characters.filter((c) => !c.settled);
    const settled = drafts.characters.filter((c) => c.settled);
    root.innerHTML = waiting.map(characterHtml).join("")
      + (settled.length ? `<h3 class="muted settled-head">Settled: a draft is picked or built, or the round is closed</h3>` : "")
      + settled.map((c) => `<details class="settled" id="drafts-${esc(c.id)}" ${drafts.touched.has(c.id) ? "open" : ""}><summary>${esc(c.name)} ${statusPill(c)}</summary>${characterHtml(c)}</details>`).join("");
    wire(root);
  }

  function statusPill(c) {
    const latest = c.rounds[c.rounds.length - 1];
    if (latest.chosen != null) return `<span class="pill ok">picked ${latest.chosen}</span>`;
    if (latest.built != null) return `<span class="pill info">built from ${latest.built}</span>`;
    if (latest.closed) return `<span class="pill info">closed without a pick</span>`;
    return `<span class="pill warn">waiting for your pick</span>`;
  }

  function roundSummary(r) {
    const bits = [`Round ${r.round}`];
    if (r.chosen != null) bits.push(`picked ${r.chosen}`);
    if (r.built != null) bits.push(`built from ${r.built}`);
    if (r.closed) bits.push("closed without a pick");
    return bits.join(" · ");
  }

  function characterHtml(c) {
    const [latest, ...older] = [...c.rounds].reverse();
    return `
      <section class="draft-char" ${c.settled ? "" : `id="drafts-${esc(c.id)}"`}>
        <h2>${esc(c.name)} <span class="muted small">${esc(c.id)} · ${esc(c.template || "")}</span> ${statusPill(c)}</h2>
        <div class="round">${roundHtml(c, latest)}</div>
        ${older.map((r) => `<details class="round"><summary>${roundSummary(r)}</summary>${roundHtml(c, r)}</details>`).join("")}
      </section>`;
  }


  // --- Verdicts ----------------------------------------------------------------------------

  function findDraft(charId, seed) {
    const c = drafts.characters.find((x) => x.id === charId);
    for (const r of c?.rounds || []) {
      const d = r.drafts.find((x) => x.seed === seed);
      if (d) return { c, r, d };
    }
    return {};
  }

  function save(url, payload) {
    const run = drafts.saving.then(() => post(url, payload));
    drafts.saving = run.catch(() => {});
    return run;
  }

  function settle(c) {
    const newest = c.rounds[c.rounds.length - 1];
    c.settled = newest.chosen != null || newest.built != null || !!newest.closed;
  }

  // Copy a round's saved review into the page's own state, so a redraw shows what is saved.
  function applyReview(c, r, review) {
    r.chosen = review.chosen ?? null;
    r.closed = !!review.closed;
    r.review_note = review.note || "";
    for (const d of r.drafts) {
      d.mark = (review.marks || {})[String(d.seed)] || null;
      d.note = (review.notes || {})[String(d.seed)] || "";
      d.chosen = r.chosen === d.seed;
    }
    settle(c);
  }

  async function verdict(card, payload) {
    const charId = card.dataset.char;
    const seed = Number(card.dataset.seed);
    drafts.touched.add(charId);
    try {
      const { review } = await save(`/api/characters/${encodeURIComponent(charId)}/draft`, { seed, ...payload });
      const { c, r } = findDraft(charId, seed);
      if (r) applyReview(c, r, review);
      render();
      if (payload.chosen) toast(`Picked ${c.name} draft ${seed}: the next round starts from it.`);
    } catch (err) {
      toast(String(err.message || err), true);
    }
  }

  function setMark(card, value) {
    const { d } = findDraft(card.dataset.char, Number(card.dataset.seed));
    verdict(card, { mark: d && d.mark === value ? "" : value });
  }

  function togglePick(card) {
    const { d } = findDraft(card.dataset.char, Number(card.dataset.seed));
    verdict(card, { chosen: !(d && d.chosen) });
  }

  /** A note box saves a moment after typing stops and when it loses focus; `keep` writes the
   *  text into the page's state at once, so a redraw in between never empties the box. */
  function wireNote(box, status, keep, send) {
    let timer = null;
    let sent = box.value;
    const flush = async () => {
      clearTimeout(timer);
      timer = null;
      if (box.value === sent) return;
      const text = box.value;
      sent = text;
      status.textContent = "saving…";
      try {
        await send(text);
        status.textContent = "saved";
      } catch (err) {
        sent = null;
        status.textContent = "not saved";
        toast(String(err.message || err), true);
      }
    };
    box.addEventListener("input", () => {
      keep(box.value);
      status.textContent = "";
      clearTimeout(timer);
      timer = setTimeout(flush, NOTE_DELAY_MS);
    });
    box.addEventListener("blur", flush);
  }

  function wire(root) {
    root.querySelectorAll(".draft-card").forEach((card) => {
      card.addEventListener("mouseenter", () => { drafts.hovered = card; });
      card.addEventListener("mouseleave", () => { if (drafts.hovered === card) drafts.hovered = null; });
      card.querySelectorAll("[data-mark]").forEach((b) => { b.onclick = () => setMark(card, b.dataset.mark); });
      card.querySelector(".pick").onclick = () => togglePick(card);
      const charId = card.dataset.char;
      const seed = Number(card.dataset.seed);
      wireNote(card.querySelector(".draft-note"), card.querySelector(".saved"),
        (text) => { const { d } = findDraft(charId, seed); if (d) d.note = text; },
        async (text) => {
          drafts.touched.add(charId);
          const { review } = await save(`/api/characters/${encodeURIComponent(charId)}/draft`, { seed, note: text });
          const { c, r } = findDraft(charId, seed);
          if (r) {
            // Keep what is in the box now: more may have been typed while this saved.
            const typed = r.drafts.find((x) => x.seed === seed)?.note;
            applyReview(c, r, review);
            const d = r.drafts.find((x) => x.seed === seed);
            if (d && typed !== undefined) d.note = typed;
          }
        });
    });
    root.querySelectorAll(".round-note").forEach((box) => {
      const charId = box.dataset.char;
      const number = Number(box.dataset.round);
      const round = () => drafts.characters.find((x) => x.id === charId)?.rounds.find((x) => x.round === number);
      wireNote(box, box.nextElementSibling.querySelector(".saved"),
        (text) => { const r = round(); if (r) r.review_note = text; },
        (text) => save(`/api/characters/${encodeURIComponent(charId)}/round-note`, { round: number, note: text }));
    });
    root.querySelectorAll(".close-round").forEach((b) => {
      b.onclick = async () => {
        const c = drafts.characters.find((x) => x.id === b.dataset.char);
        const r = c?.rounds.find((x) => x.round === Number(b.dataset.round));
        if (!r) return;
        drafts.touched.add(c.id);
        try {
          const { review } = await save(`/api/characters/${encodeURIComponent(c.id)}/round-close`, { round: r.round, closed: !r.closed });
          applyReview(c, r, review);
          render();
          toast(r.closed ? `Closed ${c.name} round ${r.round}: the next round starts from the template, following your notes.` : `Reopened ${c.name} round ${r.round}.`);
        } catch (err) {
          toast(String(err.message || err), true);
        }
      };
    });
  }

  window.addEventListener("keydown", (e) => {
    if ($("drafts-view").classList.contains("hidden") || !drafts.hovered) return;
    if (["INPUT", "SELECT", "TEXTAREA"].includes(e.target.tagName) || e.ctrlKey || e.metaKey || e.altKey) return;
    const mark = MARKS.find(([, , key]) => key === e.key);
    if (mark) setMark(drafts.hovered, mark[0]);
    else if (e.key === "p" || e.key === "P") togglePick(drafts.hovered);
  });

  // The wall's display-size buttons size the drafts too.
  document.querySelectorAll("#scale-group button").forEach((b) => {
    b.addEventListener("click", () => document.documentElement.style.setProperty("--draft-h", `${Number(b.dataset.scale) + 76}px`));
  });
  document.querySelectorAll("#view-group button").forEach((b) => { b.onclick = () => showView(b.dataset.view); });
  $("btn-reload").addEventListener("click", () => {
    if ($("lineage-view") && !$("lineage-view").classList.contains("hidden")) {
      window.PuppetStudioLineage?.load?.();
    }
    if (!$("drafts-view").classList.contains("hidden")) load();
    if ($("splats-view") && !$("splats-view").classList.contains("hidden")) {
      window.PuppetStudioSplats?.load?.();
    }
    if ($("vdtm-view") && !$("vdtm-view").classList.contains("hidden")) {
      const f = $("vdtm-frame");
      if (f) f.src = "vdtm.html?embed=1&t=" + Date.now();
    }
  });
  if (location.hash.startsWith("#drafts")) showView("drafts");
  else if (location.hash.startsWith("#vdtm")) showView("vdtm");
  else if (location.hash.startsWith("#splats")) showView("splats");
  else if (location.hash.startsWith("#wall")) showView("wall");
  else showView("lineage");
})();
