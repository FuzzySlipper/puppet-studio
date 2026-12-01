/* Puppet Studio — Drafts: Patch reviews each round of an agent's drafts and picks one to follow. */
(() => {
  const $ = (id) => document.getElementById(id);
  const MARKS = [
    ["good", "Good", "1"],
    ["maybe", "Maybe", "2"],
    ["bad", "Bad", "3"],
  ];
  // `touched`: characters Patch gave a verdict on here, which stay open when a pick settles them.
  const drafts = { characters: [], hovered: null, bust: Date.now(), touched: new Set() };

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
    const r = await fetch(url, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload) });
    const data = await r.json();
    if (!r.ok || data.error) throw new Error(data.error || r.statusText);
    return data;
  }

  // --- Views: the Triage Wall, the inspector (opened from the wall) and Drafts ------------------

  function showView(view) {
    const onDrafts = view === "drafts";
    $("drafts-view").classList.toggle("hidden", !onDrafts);
    $("wall-view").classList.toggle("hidden", onDrafts);
    $("inspector-view").classList.add("hidden");
    $("btn-back-wall").classList.add("hidden");
    document.querySelectorAll("#view-group button").forEach((b) => b.classList.toggle("active", b.dataset.view === view));
    if (onDrafts) {
      if (!location.hash.startsWith("#drafts")) history.replaceState(null, "", "#drafts");
      load();
    } else if (location.hash.startsWith("#drafts")) {
      history.replaceState(null, "", location.pathname);
    }
  }

  async function load() {
    const r = await fetch("/api/drafts");
    const data = await r.json();
    drafts.characters = data.characters || [];
    drafts.bust = Date.now();
    render();
    const target = decodeURIComponent(location.hash.split("/")[1] || "");
    if (target) document.getElementById(`drafts-${target}`)?.scrollIntoView();
  }

  // --- Rendering ---------------------------------------------------------------------------

  function media(c, rel) {
    return rel ? `/media/${encodeURIComponent(c.id)}/${rel}?v=${drafts.bust}` : "";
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
          <input class="draft-note" type="text" value="${esc(d.note)}" placeholder="Note on this draft (saved as you leave the box)" />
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
    return `
      ${roundHead(round)}
      <div class="draft-grid">${round.drafts.map((d) => draftCard(c, round, d)).join("")}</div>
      <textarea class="round-note" data-char="${esc(c.id)}" data-round="${round.round}" rows="2"
        placeholder="What should the next round change? (saved as you leave the box)">${esc(round.review_note)}</textarea>`;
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
      + (settled.length ? `<h3 class="muted settled-head">Settled: a draft is picked or built</h3>` : "")
      + settled.map((c) => `<details class="settled" id="drafts-${esc(c.id)}" ${drafts.touched.has(c.id) ? "open" : ""}><summary>${esc(c.name)} ${statusPill(c)}</summary>${characterHtml(c)}</details>`).join("");
    wire(root);
  }

  function statusPill(c) {
    const latest = c.rounds[c.rounds.length - 1];
    if (latest.chosen != null) return `<span class="pill ok">picked ${latest.chosen}</span>`;
    if (latest.built != null) return `<span class="pill info">built from ${latest.built}</span>`;
    return `<span class="pill warn">waiting for your pick</span>`;
  }

  function roundSummary(r) {
    const bits = [`Round ${r.round}`];
    if (r.chosen != null) bits.push(`picked ${r.chosen}`);
    if (r.built != null) bits.push(`built from ${r.built}`);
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

  async function verdict(card, payload) {
    const charId = card.dataset.char;
    const seed = Number(card.dataset.seed);
    drafts.touched.add(charId);
    try {
      const { review } = await post(`/api/characters/${encodeURIComponent(charId)}/draft`, { seed, ...payload });
      const { c, r } = findDraft(charId, seed);
      if (r) {
        r.chosen = review.chosen ?? null;
        const newest = c.rounds[c.rounds.length - 1];
        c.settled = newest.chosen != null || newest.built != null;
        for (const d of r.drafts) {
          d.mark = (review.marks || {})[String(d.seed)] || null;
          d.note = (review.notes || {})[String(d.seed)] || "";
          d.chosen = r.chosen === d.seed;
        }
      }
      if (payload.note === undefined) render(); // re-rendering while typing would drop the caret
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

  function wire(root) {
    root.querySelectorAll(".draft-card").forEach((card) => {
      card.addEventListener("mouseenter", () => { drafts.hovered = card; });
      card.addEventListener("mouseleave", () => { if (drafts.hovered === card) drafts.hovered = null; });
      card.querySelectorAll("[data-mark]").forEach((b) => { b.onclick = () => setMark(card, b.dataset.mark); });
      card.querySelector(".pick").onclick = () => togglePick(card);
      const note = card.querySelector(".draft-note");
      note.onchange = () => verdict(card, { note: note.value });
    });
    root.querySelectorAll(".round-note").forEach((box) => {
      box.onchange = async () => {
        try {
          await post(`/api/characters/${encodeURIComponent(box.dataset.char)}/round-note`, { round: Number(box.dataset.round), note: box.value });
          toast("Saved your note for the next round.");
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
  $("btn-reload").addEventListener("click", () => { if (!$("drafts-view").classList.contains("hidden")) load(); });
  if (location.hash.startsWith("#drafts")) showView("drafts");
})();
