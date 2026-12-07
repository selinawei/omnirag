/* OmniRAG web UI: "Ask" streams live answers (SSE from /api/chat), "Replay" steps through saved traces.
   Plain JavaScript, no build step. All text from the server is inserted as text nodes, never as HTML. */
"use strict";

// ================================================================== constants
const STATUS = {
  verified: { icon: "✓", label: "verified", help: "Every number was recomputed independently and the text is supported by the cited evidence." },
  revised: { icon: "✎", label: "revised", help: "The draft failed a check and was rewritten; the rewrite passed verification." },
  unchecked: { icon: "○", label: "unchecked", help: "Not verified: verification is off, or part of the claim could not be checked." },
  removed: { icon: "✕", label: "removed", help: "Failed verification and could not be fixed, so it was removed from the answer." },
};
const STATUS_ORDER = ["verified", "revised", "unchecked", "removed"];
const ID_RE = /^(?:row:[a-z0-9_]+:\d+|chunk:[a-z0-9_]+:c\d+|page:[a-z0-9_]+:\d+|sec:[a-z0-9_]+:\d+|img:[a-z0-9_]+|sql:[0-9a-f]{12}|calc:[0-9a-f]{12})$/;
const ID_PREFIX_RE = /^(?:row|chunk|page|sec|img|sql|calc):/;
const KIND_LABEL = { row: "table row", sql: "SQL result", chunk: "passage", page: "page", sec: "section", img: "image", calc: "calculation" };
const STAGES = {
  answer: "question", planner: "plan", plan: "plan", router: "route", agent: "agent", research: "research",
  self_check: "self-check", reflect: "reflection", reflection: "reflection", verify: "verification",
  "verify:numeric": "number check", "verify:text": "text check", "verify:revise": "revision",
  retrieve: "retrieval", index: "index", ingest: "ingest", cards: "source card", vision: "image reading",
  parsergen: "parser generation",
};
const GLYPH = { llm: "◇", tool: "▸", step: "▪" };
const REASONS = { not_in_data: "not in the data", conflict: "the sources conflict", out_of_range: "outside the data's time range", unverifiable: "no claim could be verified" };
const DETAIL_CHARS = 3000; // longest string shown in a step's input/output
const SQL_ROWS = 20; // result rows shown for sql: evidence
const SHOW_ROWS = 5; // lineage rows fetched per table by "show source rows"
const HISTORY_TURNS = 8;

// ================================================================== small helpers
const byId = (id) => document.getElementById(id);

function h(tag, attrs, ...kids) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v == null || v === false) continue;
    if (k === "class") el.className = v;
    else if (k === "text") el.textContent = v;
    else if (k.startsWith("on") && typeof v === "function") el.addEventListener(k.slice(2), v);
    else el.setAttribute(k, v === true ? "" : String(v));
  }
  for (const kid of kids.flat(Infinity)) {
    if (kid == null || kid === false) continue;
    el.append(kid instanceof Node ? kid : String(kid));
  }
  return el;
}

function fmtSeconds(s) {
  if (typeof s !== "number" || !isFinite(s)) return "";
  return s < 1 ? `${Math.round(s * 1000)} ms` : `${s.toFixed(s < 10 ? 2 : 1)} s`;
}
const fmtInt = (n) => Math.round(Number(n) || 0).toLocaleString("en-US");
const plural = (n, word) => `${fmtInt(n)} ${word}${Number(n) === 1 ? "" : "s"}`;
function shorten(s, n) {
  s = String(s ?? "");
  return s.length <= n ? s : s.slice(0, n - 1) + "…";
}
const kindOf = (id) => String(id).split(":", 1)[0];

function detailText(detail) {
  if (typeof detail === "string") return detail;
  if (Array.isArray(detail)) return detail.map((d) => (d && d.msg) || JSON.stringify(d)).join("; ");
  return detail ? JSON.stringify(detail) : "";
}

function compactValue(v, chars) {
  if (typeof v === "string") return v.length > chars ? `${v.slice(0, chars)} … [${v.length - chars} more chars]` : v;
  if (Array.isArray(v)) {
    const out = v.slice(0, 60).map((x) => compactValue(x, chars));
    if (v.length > 60) out.push(`… [${v.length - 60} more items]`);
    return out;
  }
  if (v && typeof v === "object") {
    const o = {};
    for (const [k, x] of Object.entries(v)) o[k] = compactValue(x, chars);
    return o;
  }
  return v;
}
const prettyJSON = (v) => (typeof v === "string" ? compactValue(v, DETAIL_CHARS) : JSON.stringify(compactValue(v, DETAIL_CHARS), null, 2));

/** A model call's input with its message list reduced to the count and the last message (as the server does). */
function displayInput(r) {
  const inp = r.input;
  if (r.kind === "llm" && inp && typeof inp === "object" && Array.isArray(inp.messages)) {
    return { ...inp, messages: { count: inp.messages.length, last: inp.messages[inp.messages.length - 1] ?? null } };
  }
  return inp;
}

// ================================================================== cards (evidence, claim checks)
/** The slot (card container) that follows the block holding `el`. */
function slotFor(el) {
  const blk = el.closest(".blk");
  const next = blk && blk.nextElementSibling;
  if (next && next.classList.contains("slot")) return next;
  const slot = h("div", { class: "slot" });
  (blk || el).after(slot);
  return slot;
}

/** Open the card `key` in `slot` (built by `build(close)`), or close it if it is open. */
function toggleCard(slot, key, trigger, build) {
  const open = [...slot.children].find((c) => c.dataset.key === key);
  if (open) {
    open.remove();
    if (open._trigger) open._trigger.setAttribute("aria-expanded", "false");
    trigger.setAttribute("aria-expanded", "false");
    return;
  }
  let card = null;
  const close = () => {
    if (card) card.remove();
    trigger.setAttribute("aria-expanded", "false");
    trigger.focus();
  };
  card = build(close);
  card.dataset.key = key;
  card._trigger = trigger;
  slot.append(card);
  trigger.setAttribute("aria-expanded", "true");
}

function cardHead(close, ...parts) {
  return h("div", { class: "card-head" }, ...parts,
    h("button", { type: "button", class: "close", "aria-label": "Close", title: "Close", onclick: close }, "×"));
}

const evidenceCache = new Map();
function fetchEvidence(id) {
  if (!evidenceCache.has(id)) {
    const p = fetch(`/api/evidence/${encodeURIComponent(id)}`).then(async (r) => {
      if (!r.ok) {
        const j = await r.json().catch(() => ({}));
        throw new Error(detailText(j.detail) || `HTTP ${r.status}`);
      }
      return r.json();
    });
    p.catch(() => evidenceCache.delete(id)); // a failed lookup is retried next time
    evidenceCache.set(id, p);
  }
  return evidenceCache.get(id);
}

/** Evidence for `id`: from the server's index, or the text saved with the answer (ctx.saved). Replays of other runs
    prefer the saved text, since the server's index may differ from the one the run used. */
async function loadEvidence(id, ctx) {
  const saved = ctx && ctx.saved ? ctx.saved[id] : undefined;
  if (saved != null && ctx.preferSaved) return { id, kind: kindOf(id), text: saved, savedOnly: true, note: "Text as saved with this run." };
  try {
    const ev = await fetchEvidence(id);
    return ctx && ctx.preferSaved ? { ...ev, note: "From the server's current index (the run may have used another index)." } : ev;
  } catch (e) {
    if (saved != null) return { id, kind: kindOf(id), text: saved, savedOnly: true, note: `Saved text (${e.message}).` };
    throw e;
  }
}

function evidenceCard(id, ctx, close) {
  const kind = kindOf(id);
  const src = h("span", { class: "src" });
  const body = h("div", { class: "card-body" }, h("span", { class: "muted" }, "loading…"));
  const card = h("div", { class: "card ev", role: "region", "aria-label": `Evidence ${id}` },
    cardHead(close, h("span", { class: "kind" }, KIND_LABEL[kind] || kind), h("code", { text: id }), src), body);
  loadEvidence(id, ctx)
    .then((ev) => {
      if (ev.source) src.textContent = ev.source;
      fillEvidence(body, ev);
    })
    .catch((e) => body.replaceChildren(h("span", { class: "muted" }, `Evidence not available: ${e.message}`)));
  return card;
}

function dataTable(columns, rows) {
  const table = h("table", { class: "data" },
    h("thead", null, h("tr", null, columns.map((c) => h("th", null, String(c))))),
    h("tbody", null, rows.map((row) => h("tr", null, row.map((v) => h("td", null, v == null ? "" : String(v)))))));
  return h("div", { class: "table-wrap" }, table);
}

function fillEvidence(body, ev) {
  body.replaceChildren();
  const d = ev.data;
  const text = ev.text || "";
  if (ev.savedOnly || !d) {
    body.append(h("pre", { class: "ev-text", text }));
  } else if (ev.kind === "row") {
    const row = d.row || {};
    body.append(dataTable(Object.keys(row), [Object.values(row)]),
      h("div", { class: "ev-meta" }, `table ${d.table}, row ${d.rid}`));
  } else if (ev.kind === "sql") {
    sqlEvidence(body, d);
  } else if (ev.kind === "chunk") {
    const where = [d.page != null ? `page ${d.page}` : null, d.section ? `section “${d.section}”` : null,
      d.kind && d.kind !== "text" ? d.kind.replace(/_/g, " ") : null].filter(Boolean);
    if (where.length) body.append(h("div", { class: "ev-meta" }, where.join(" · ")));
    body.append(h("div", { class: "ev-text", text: d.text ?? text }));
  } else if (ev.kind === "page" || ev.kind === "sec") {
    const [first, ...rest] = text.split("\n");
    body.append(h("div", { class: "ev-meta", text: first }), h("div", { class: "ev-text", text: rest.join("\n") }));
  } else if (ev.kind === "calc") {
    body.append(h("div", { class: "calc", text: `${d.expression} = ${d.value}` }));
  } else if (ev.kind === "img") {
    for (const url of d.image_urls || []) {
      body.append(h("img", { class: "ev-img", src: url, alt: `Image from ${ev.source || ev.id}`, loading: "lazy" }));
    }
    const caption = text.split("\n").slice(1).filter((l) => !l.startsWith("image file:")).join("\n");
    if (caption.trim()) body.append(h("div", { class: "ev-text", text: caption }));
  } else {
    body.append(h("pre", { class: "ev-text", text }));
  }
  if (ev.note) body.append(h("div", { class: "ev-meta" }, ev.note));
}

function sqlEvidence(body, d) {
  const rows = Array.isArray(d.rows) ? d.rows : [];
  const total = d.row_count ?? rows.length;
  const shown = rows.slice(0, SQL_ROWS);
  body.append(h("pre", { class: "sql", text: d.sql || "" }));
  if ((d.columns || []).length) body.append(dataTable(d.columns, shown));
  body.append(h("div", { class: "ev-meta" }, plural(total, "result row") + (shown.length < total ? ` (showing ${shown.length})` : "")));
  const counts = Object.entries(d.lineage_counts || {});
  if (!counts.length) {
    body.append(h("div", { class: "ev-meta" }, "Lineage: none" + (d.lineage_note ? ` (${d.lineage_note})` : "")));
    return;
  }
  const exact = d.lineage_exact ? "exact" : "approximate";
  body.append(h("div", { class: "ev-meta" },
    `Lineage (${exact}): ` + counts.map(([t, n]) => `${t}: ${plural(n, "source row")}`).join(", ")));
  if (d.lineage_note) body.append(h("div", { class: "ev-meta" }, `Note: ${d.lineage_note}`));
  const ids = Object.entries(d.lineage || {}).flatMap(([t, rids]) => (rids || []).slice(0, SHOW_ROWS).map((r) => `row:${t}:${r}`));
  if (!ids.length) return;
  const slot = h("div");
  const label = `show ${plural(ids.length, "source row")}`;
  const btn = h("button", { type: "button", class: "linkish", "aria-expanded": "false" }, label);
  btn.addEventListener("click", () => {
    const open = btn.getAttribute("aria-expanded") === "true";
    btn.setAttribute("aria-expanded", String(!open));
    btn.textContent = open ? label : "hide source rows";
    if (open) slot.replaceChildren();
    else showRows(slot, ids);
  });
  body.append(h("div", null, btn), slot);
}

async function showRows(slot, ids) {
  slot.replaceChildren(h("span", { class: "muted" }, "loading rows…"));
  const got = await Promise.allSettled(ids.map((id) => fetchEvidence(id)));
  const tables = new Map();
  for (const g of got) {
    if (g.status !== "fulfilled" || !g.value.data) continue;
    const { table, rid, row } = g.value.data;
    if (!tables.has(table)) tables.set(table, { source: g.value.source, rows: [] });
    tables.get(table).rows.push({ rid, ...row });
  }
  slot.replaceChildren();
  if (!tables.size) slot.append(h("span", { class: "muted" }, "Rows not available from this index."));
  for (const [table, t] of tables) {
    const cols = Object.keys(t.rows[0]);
    slot.append(h("div", { class: "ev-meta" }, `${table}${t.source ? ` (${t.source})` : ""}`),
      dataTable(cols, t.rows.map((r) => cols.map((c) => r[c]))));
  }
}

function idChip(id, ctx, slot) {
  const b = h("button", { type: "button", class: "chip-id", title: `Show evidence ${id}`, "aria-expanded": "false" }, id);
  b.addEventListener("click", () => toggleCard(slot, `ev-${id}`, b, (close) => evidenceCard(id, ctx, close)));
  return b;
}

function claimCard(st, claim, status, close) {
  const S = STATUS[status];
  const inner = h("div", { class: "slot" });
  const body = h("div", { class: "card-body" }, h("div", null, S.help));
  if (claim.original && claim.original !== claim.text) {
    body.append(h("div", null, h("span", { class: "muted" }, "Draft before revision: "), inline(st, claim.original, false)));
  }
  if (status === "removed") body.append(h("div", null, h("span", { class: "muted" }, "Removed text: "), inline(st, claim.text || "", false)));
  const numbers = Array.isArray(claim.numbers) ? claim.numbers : [];
  if (numbers.length) {
    const rows = numbers.map((n) => {
      const r = n.recomputed || null;
      const value = r && r.value != null ? `${r.value}${r.unit ? ` ${r.unit}` : ""}${r.period ? ` (${r.period})` : ""}` : "—";
      const ids = r && Array.isArray(r.evidence_ids) ? r.evidence_ids : [];
      return h("tr", null, h("td", null, String(n.draft ?? "")), h("td", null, String(n.outcome ?? "")),
        h("td", null, value, ids.length ? h("div", { class: "chips" }, ids.map((id) => idChip(id, st.ctx, inner))) : null),
        h("td", null, String(n.reason ?? "")));
    });
    body.append(h("div", { class: "table-wrap" }, h("table", { class: "data" },
      h("thead", null, h("tr", null, ["number", "outcome", "independent recomputation", "reason"].map((c) => h("th", null, c)))),
      h("tbody", null, rows))));
  }
  const tc = claim.text_check;
  if (tc && tc.verdict) {
    body.append(h("div", null, h("span", { class: "muted" }, "Text check: "), h("strong", null, tc.verdict),
      tc.reason ? ` — ${tc.reason}` : ""));
    if (tc.quote) body.append(h("div", { class: "ev-text" }, `“${tc.quote}”`));
  }
  const notes = (claim.notes || []).filter((n) => typeof n === "string" && n);
  if (notes.length) body.append(h("ul", { class: "notes" }, notes.map((n) => h("li", null, n))));
  const cited = claim.evidence_ids || [];
  if (cited.length) body.append(h("div", null, h("span", { class: "muted" }, "Cited: "), h("span", { class: "chips" }, cited.map((id) => idChip(id, st.ctx, inner)))));
  const vids = (claim.verifier_evidence_ids || []).filter((id) => !cited.includes(id));
  if (vids.length) body.append(h("div", null, h("span", { class: "muted" }, "Found by the verifier: "), h("span", { class: "chips" }, vids.map((id) => idChip(id, st.ctx, inner)))));
  body.append(inner);
  return h("div", { class: "card claim-card", role: "region", "aria-label": `Claim check: ${S.label}` },
    cardHead(close, h("span", { class: `s-${status}` }, h("span", { class: "status" }, `${S.icon} ${S.label}`)), h("span", { class: "kind" }, "claim")),
    body);
}

// ================================================================== answer rendering (claims + citations)
const BULLET_RE = /^(\s*)([-*+•]|\d{1,3}[.)])\s+/;
const TABLE_SEP_RE = /^\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?$/;
const HEADING_RE = /^\s*(#{1,6})\s+/;
const FENCE_RE = /^\s*```/;
const HR_RE = /^\s*(?:-{3,}|\*{3,}|_{3,})\s*$/;
const INLINE_SRC = String.raw`(\[[^\[\]\n]*\]|【[^【】\n]*】)|\*\*([^*\n]+)\*\*|__([^_\n]+)__|` + "`([^`\\n]+)`";

/** Inline markdown of `s`: citation groups become numbered buttons, plus **bold** and `code`. */
function inline(st, s, numbered = true) {
  const frag = document.createDocumentFragment();
  const re = new RegExp(INLINE_SRC, "g");
  let last = 0;
  let m;
  while ((m = re.exec(s))) {
    if (m.index > last) frag.append(s.slice(last, m.index));
    if (m[1]) frag.append(citationGroup(st, m[1], numbered));
    else if (m[2] || m[3]) frag.append(h("strong", null, inline(st, m[2] || m[3], numbered)));
    else if (m[4]) frag.append(h("code", { text: m[4] }));
    last = m.index + m[0].length;
  }
  if (last < s.length) frag.append(s.slice(last));
  return frag;
}

function citationGroup(st, group, numbered) {
  const inner = group.slice(1, -1).trim();
  if (!ID_PREFIX_RE.test(inner)) return document.createTextNode(group);
  const frag = document.createDocumentFragment();
  for (const tok of inner.split(/[,;，；\s]+/).filter(Boolean)) {
    if (!ID_RE.test(tok)) frag.append(h("span", { class: "cite bad", title: "not a valid evidence id" }, tok));
    else if (numbered) frag.append(citeButton(st, tok));
    else frag.append(h("code", { class: "muted" }, `[${tok}]`));
  }
  return frag;
}

function citeButton(st, id) {
  if (!st.cites.has(id)) st.cites.set(id, st.cites.size + 1);
  const n = st.cites.get(id);
  const b = h("button", { type: "button", class: "cite", title: id, "aria-expanded": "false", "aria-label": `Evidence ${n}: ${id}` }, String(n));
  b.addEventListener("click", () => toggleCard(slotFor(b), `ev-${id}`, b, (close) => evidenceCard(id, st.ctx, close)));
  return b;
}

const statusOf = (claim) => (claim && STATUS[claim.status] ? claim.status : "unchecked");

function markButton(st, ci) {
  const claim = st.claims[ci];
  const status = statusOf(claim);
  const S = STATUS[status];
  const b = h("button", { type: "button", class: "mark", title: `${S.label}: ${S.help}`, "aria-expanded": "false", "aria-label": `${S.label}: show the checks of this claim` }, S.icon);
  b.addEventListener("click", () => toggleCard(slotFor(b), `claim-${ci}`, b, (close) => claimCard(st, claim, status, close)));
  return b;
}

function claimSpan(st, ci, raw) {
  const claim = st.claims[ci];
  return h("span", { class: `claim s-${statusOf(claim)}`, "data-ci": ci },
    inline(st, raw != null ? raw : claim.text || ""), markButton(st, ci));
}

/** Render text[a, b): claims placed in that range become status spans; removed claims anchored there are inserted
    (hidden unless "show removed" is on) when `anchorFrom` is given. */
function renderRange(st, a, b, parent, anchorFrom) {
  const events = [];
  for (const p of st.placements) if (p.start >= a && p.end <= b) events.push({ pos: p.start, p });
  if (anchorFrom != null) {
    for (const an of st.anchors) if (!an.used && an.pos >= anchorFrom && an.pos <= b) events.push({ pos: Math.max(an.pos, a), an });
  }
  events.sort((x, y) => x.pos - y.pos || (x.an ? -1 : 1));
  let pos = a;
  for (const e of events) {
    if (e.pos > pos) {
      parent.append(inline(st, st.text.slice(pos, e.pos)));
      pos = e.pos;
    }
    if (e.p) {
      if (e.p.start < pos) continue;
      parent.append(claimSpan(st, e.p.ci, st.text.slice(e.p.start, e.p.end)));
      pos = e.p.end;
    } else {
      e.an.used = true;
      parent.append(" ", claimSpan(st, e.an.ci, null), " ");
    }
  }
  if (pos < b) parent.append(inline(st, st.text.slice(pos, b)));
}

function renderTable(st, header, rows) {
  const cells = (raw) => raw.trim().replace(/^\|/, "").replace(/\|$/, "").split("|").map((c) => c.trim());
  const body = rows.map((r) => {
    const tds = cells(r.raw).map((c) => h("td", null, inline(st, c)));
    const tr = h("tr", null, tds);
    const p = st.placements.find((x) => x.start >= r.start && x.end <= r.end);
    if (p) {
      tr.className = `claim-row s-${statusOf(st.claims[p.ci])}`;
      tds[tds.length - 1].append(" ", markButton(st, p.ci));
    }
    return tr;
  });
  return h("div", { class: "table-wrap blk" }, h("table", { class: "data" },
    h("thead", null, h("tr", null, cells(header.raw).map((c) => h("th", null, inline(st, c))))), h("tbody", null, body)));
}

function renderBlocks(st, root) {
  const lines = [];
  for (let s = 0; ; ) {
    const i = st.text.indexOf("\n", s);
    const end = i < 0 ? st.text.length : i;
    lines.push({ start: s, end, raw: st.text.slice(s, end) });
    if (i < 0) break;
    s = i + 1;
  }
  const add = (el) => root.append(el, h("div", { class: "slot" }));
  const tableAt = (k) => lines[k].raw.includes("|") && k + 1 < lines.length && TABLE_SEP_RE.test(lines[k + 1].raw.trim());
  const blockAt = (k) => HEADING_RE.test(lines[k].raw) || BULLET_RE.test(lines[k].raw) || FENCE_RE.test(lines[k].raw) || HR_RE.test(lines[k].raw) || tableAt(k);
  let i = 0;
  while (i < lines.length) {
    const L = lines[i];
    if (!L.raw.trim()) { i++; continue; }
    if (FENCE_RE.test(L.raw)) {
      const code = [];
      for (i++; i < lines.length && !FENCE_RE.test(lines[i].raw); i++) code.push(lines[i].raw);
      i++;
      add(h("pre", { class: "blk" }, h("code", { text: code.join("\n") })));
      continue;
    }
    if (HR_RE.test(L.raw)) { root.append(h("hr")); i++; continue; }
    const hm = HEADING_RE.exec(L.raw);
    if (hm) {
      const el = h(`h${Math.min(4, hm[1].length + 1)}`, { class: "blk" });
      renderRange(st, L.start + hm[0].length, L.end, el, null);
      add(el);
      i++;
      continue;
    }
    if (tableAt(i)) {
      const header = L;
      const rows = [];
      for (i += 2; i < lines.length && lines[i].raw.trim() && lines[i].raw.includes("|"); i++) rows.push(lines[i]);
      add(renderTable(st, header, rows));
      continue;
    }
    const bm = BULLET_RE.exec(L.raw);
    if (bm) {
      const ordered = /\d/.test(bm[2]);
      const list = h(ordered ? "ol" : "ul", ordered && parseInt(bm[2], 10) !== 1 ? { start: parseInt(bm[2], 10) } : null);
      for (; i < lines.length && BULLET_RE.test(lines[i].raw); i++) {
        const m = BULLET_RE.exec(lines[i].raw);
        const content = h("div", { class: "blk" });
        renderRange(st, lines[i].start + m[0].length, lines[i].end, content, lines[i].start);
        const indent = Math.min(4, Math.floor(m[1].length / 2));
        const li = h("li", null, content, h("div", { class: "slot" }));
        if (indent) li.style.marginLeft = `${indent}em`; // CSSOM, allowed by the CSP (a style attribute is not)
        list.append(li);
      }
      root.append(list);
      continue;
    }
    const p = h("p", { class: "blk" });
    for (let first = true; i < lines.length && lines[i].raw.trim() && (first || !blockAt(i)); i++, first = false) {
      if (!first) p.append(h("br"));
      renderRange(st, lines[i].start, lines[i].end, p, lines[i].start);
    }
    add(p);
  }
}

/** The answer text with each claim marked by its status; claims are matched to the text in order. */
function renderAnswer(result, ctx) {
  const text = String(result.answer || "");
  const claims = Array.isArray(result.claims) ? result.claims : [];
  const st = { text, claims, ctx, cites: new Map(), placements: [], anchors: [], unplaced: [] };
  let cursor = 0;
  claims.forEach((c, ci) => {
    const t = (c && c.text) || "";
    if (statusOf(c) === "removed") { st.anchors.push({ pos: cursor, ci, used: false }); return; }
    const at = t ? text.indexOf(t, cursor) : -1;
    if (at < 0) { st.unplaced.push(ci); return; }
    st.placements.push({ start: at, end: at + t.length, ci });
    cursor = at + t.length;
  });
  const root = h("div", { class: "answer" });
  renderBlocks(st, root);
  const left = st.anchors.filter((a) => !a.used);
  if (left.length) {
    root.append(h("ul", { class: "removed-list", "aria-label": "Removed claims" },
      left.map((a) => h("li", null, h("div", { class: "blk" }, claimSpan(st, a.ci, null)), h("div", { class: "slot" })))));
  }
  if (st.unplaced.length) {
    root.append(h("p", { class: "muted" }, "Claims checked separately:"),
      h("ul", null, st.unplaced.map((ci) => h("li", null, h("div", { class: "blk" }, claimSpan(st, ci, null)), h("div", { class: "slot" })))));
  }
  return root;
}

function statusCounts(claims) {
  const out = { verified: 0, revised: 0, unchecked: 0, removed: 0 };
  for (const c of claims || []) out[statusOf(c)] += 1;
  return out;
}

/** The neutral note under the claim counts when the text check had no independent model (null otherwise). */
function textCheckNote(result) {
  const s = result && result.verification_summary;
  if (!s || s.text_check_independent !== false) return null;
  return "text check: same model family (no independent checker configured)";
}

/** Answer, claim counts (with the removed-claims toggle) and the meta line of one result. */
function resultView(result, ctx, opts = {}) {
  const wrap = h("div", { class: "result" });
  const answer = renderAnswer(result, ctx);
  wrap.append(answer);
  if (result.abstained) {
    wrap.append(h("p", { class: "abstain" }, h("strong", null, "Abstained"), `: ${REASONS[result.abstain_reason] || result.abstain_reason || "no answer in the data"}.`));
  }
  const claims = Array.isArray(result.claims) ? result.claims : [];
  if (claims.length) {
    const counts = statusCounts(claims);
    const row = h("div", { class: "counts", "aria-label": "Claim statuses" });
    for (const s of STATUS_ORDER) {
      if (counts[s]) row.append(h("span", { class: `s-${s}` }, h("span", { class: "icon", "aria-hidden": "true" }, STATUS[s].icon), `${counts[s]} ${STATUS[s].label}`));
    }
    if (counts.unchecked === claims.length && info && info.components && info.components.verification === false) {
      row.append(h("span", null, "(verification is off)"));
    }
    if (counts.removed) {
      const btn = h("button", { type: "button", class: "linkish", "aria-pressed": "false" }, "show removed");
      btn.addEventListener("click", () => {
        const on = answer.classList.toggle("show-removed");
        btn.textContent = on ? "hide removed" : "show removed";
        btn.setAttribute("aria-pressed", String(on));
      });
      row.append(btn);
    }
    wrap.append(row);
  }
  const note = textCheckNote(result);
  if (note) wrap.append(h("p", { class: "muted text-check-note" }, note));
  if (opts.meta !== false) wrap.append(metaLine(result, opts));
  return wrap;
}

function metaLine(result, opts) {
  const u = result.usage || {};
  const tools = (result.steps || []).filter((s) => s && s.tool).length;
  const parts = [result.mode, fmtSeconds(result.latency_s),
    u.prompt_tokens != null ? `${fmtInt(u.prompt_tokens)} in / ${fmtInt(u.completion_tokens)} out tokens` : null,
    u.cost_usd ? `$${Number(u.cost_usd).toFixed(4)}` : null,
    u.gpu_s ? `${Number(u.gpu_s).toFixed(1)} GPU s` : null,
    result.steps ? plural(tools, "tool call") : null].filter(Boolean);
  const line = h("div", { class: "meta" }, parts.map((p) => h("span", null, p)));
  if (opts.replayLink && result.qid) {
    line.append(h("button", { type: "button", class: "linkish", onclick: () => openReplay(CURRENT_RUN, result.qid) }, "replay"));
  }
  return line;
}

// ================================================================== step graph (from trace records)
function producedIds(r) {
  const o = r.output;
  if (!o || typeof o !== "object") return [];
  for (const k of ["evidence_ids", "verifier_evidence_ids"]) {
    if (Array.isArray(o[k])) return o[k].filter((x) => typeof x === "string");
  }
  return [];
}

const isLoop = (r) => typeof r.name === "string" && r.name.startsWith("loop:");

function nodeTitle(r) {
  const c = String(r.component || "?");
  if (r.kind === "tool") return r.name || c.replace(/^tool:/, "");
  if (r.kind === "llm") return c === "retrieve" || c === "index" ? "embedding" : "model call";
  if (isLoop(r)) {
    const who = r.name.slice(5);
    return `${STAGES[c] || c} loop${who && who !== "main" ? ` (${who})` : ""}`;
  }
  const base = STAGES[c] || (c.startsWith("reflect") ? "reflection" : c.startsWith("plan") ? "plan" : c);
  const name = r.name && r.name !== c && r.name !== base && !["answer", "verify", "self_check"].includes(r.name) ? r.name : "";
  return name ? `${base} · ${name}` : base;
}

function argsSummary(a) {
  if (a == null) return "";
  if (typeof a !== "object") return shorten(String(a).replace(/\s+/g, " "), 160);
  for (const k of ["query", "sql", "expression", "question", "statement", "task", "source_id", "relpath", "path"]) {
    if (typeof a[k] === "string") return shorten(a[k].replace(/\s+/g, " "), 160);
  }
  return shorten(Object.entries(a).filter(([, v]) => v != null && typeof v !== "object").map(([k, v]) => `${k}=${v}`).join(" "), 160);
}

function nodeSummary(r) {
  const inp = r.input && typeof r.input === "object" ? r.input : null;
  const out = r.output && typeof r.output === "object" ? r.output : null;
  const c = String(r.component || "");
  if (r.kind === "tool") return argsSummary(r.input);
  if (r.kind === "llm") {
    const u = r.usage || {};
    const parts = [inp && inp.model];
    if (u.prompt_tokens || u.completion_tokens) parts.push(`${fmtInt(u.prompt_tokens)} in / ${fmtInt(u.completion_tokens)} out`);
    if (inp && (inp.n_texts || (inp.texts && inp.texts.count))) parts.push(plural(inp.n_texts || inp.texts.count, "text"));
    const calls = out && Array.isArray(out.tool_calls) ? out.tool_calls.map((t) => t && t.name).filter(Boolean) : [];
    if (calls.length) parts.push(`→ ${calls.join(", ")}`);
    else if (out && typeof out.content === "string" && out.content.trim()) parts.push(`→ “${shorten(out.content.replace(/\s+/g, " "), 70)}”`);
    return parts.filter(Boolean).join(" · ");
  }
  if (c === "answer") return inp && inp.question ? shorten(inp.question, 120) : "";
  if (isLoop(r) && out) return `${plural(out.turns || 0, "turn")}, ${plural(out.tool_calls || 0, "tool call")}${out.forced ? `, stopped: ${out.forced}` : ""}`;
  if (c === "verify" && out) return STATUS_ORDER.filter((s) => out[s]).map((s) => `${out[s]} ${s}`).join(", ") || (out.abstained ? "abstained" : "");
  if (c === "verify:numeric" && out && Array.isArray(out.numbers)) return out.numbers.map((n) => `${n.draft}: ${n.outcome}`).join(", ");
  if (c === "verify:text" && out && out.verdict) return `verdict: ${out.verdict}`;
  if (c === "verify:revise" && out) return out.revised ? `→ “${shorten(String(out.revised), 70)}”` : "could not support the claim";
  return argsSummary(r.input);
}

function errorOf(r) {
  if (r.error && typeof r.error === "object") return `${r.error.type || "error"}: ${r.error.message || ""}`;
  if (r.kind === "tool" && r.output && typeof r.output === "object" && r.output.error) return String(r.output.error);
  return null;
}

/** Spans as a forest by parent_id, children by start time. Spans whose parent has not arrived (a step still running
    in a live stream, or a cut trace) are grouped under a placeholder "in progress" node for that parent. */
function buildForest(records) {
  const nodes = new Map();
  records.forEach((r, i) => { if (r && r.span_id) nodes.set(r.span_id, { r, i, kids: [] }); });
  const roots = [];
  const pending = new Map();
  for (const n of nodes.values()) {
    const pid = n.r.parent_id;
    const parent = pid != null ? nodes.get(pid) : null;
    if (parent && parent !== n) {
      parent.kids.push(n);
    } else if (pid != null) {
      if (!pending.has(pid)) {
        pending.set(pid, { r: { span_id: `pending:${pid}`, parent_id: null, kind: "step", component: "", name: "", t_start: n.r.t_start, pending: true }, i: n.i, kids: [] });
      }
      const p = pending.get(pid);
      p.kids.push(n);
      if ((n.r.t_start ?? Infinity) < (p.r.t_start ?? Infinity)) p.r.t_start = n.r.t_start;
    } else {
      roots.push(n);
    }
  }
  roots.push(...pending.values());
  const byStart = (a, b) => (a.r.t_start ?? 0) - (b.r.t_start ?? 0) || a.i - b.i;
  for (const n of [...nodes.values(), ...pending.values()]) n.kids.sort(byStart);
  return roots.sort(byStart);
}

/** An agent loop's children as turns: each model call starts a turn, the tool calls after it belong to it. */
function groupTurns(kids) {
  const pre = [];
  const turns = [];
  for (const k of kids) {
    if (k.r.kind === "llm") turns.push({ llm: k, items: [] });
    else if (turns.length) turns[turns.length - 1].items.push(k);
    else pre.push(k);
  }
  return { pre, turns };
}

function nodeDetail(r, ctx, t0) {
  const box = h("div", { class: "node-body" });
  const u = r.usage || {};
  const facts = [
    ["component", r.component], ["kind", r.kind], r.name ? ["name", r.name] : null,
    t0 != null && r.t_start != null ? ["started", `+${fmtSeconds(Math.max(0, r.t_start - t0)) || "0 ms"}`] : null,
    ["latency", fmtSeconds(r.latency_s)],
    u.prompt_tokens || u.completion_tokens ? ["tokens", `${fmtInt(u.prompt_tokens)} in / ${fmtInt(u.completion_tokens)} out${u.cached_tokens ? ` (${fmtInt(u.cached_tokens)} cached)` : ""}`] : null,
    r.cost_usd ? ["cost", `$${Number(r.cost_usd).toFixed(5)}`] : null,
    r.gpu_s ? ["GPU", `${Number(r.gpu_s).toFixed(2)} s`] : null,
  ].filter(Boolean);
  box.append(h("dl", { class: "kv" }, facts.map(([k, v]) => [h("dt", null, k), h("dd", null, String(v ?? ""))])));
  const ids = producedIds(r);
  if (ids.length) {
    const slot = h("div", { class: "slot" });
    box.append(h("h4", null, `evidence ids (${ids.length})`), h("div", { class: "chips" }, ids.slice(0, 60).map((id) => idChip(id, ctx, slot))), slot);
  }
  const err = errorOf(r);
  if (err) box.append(h("h4", null, "error"), h("pre", { class: "json", text: err }));
  if (r.input != null) box.append(h("h4", null, "input"), h("pre", { class: "json", text: prettyJSON(displayInput(r)) }));
  if (r.output != null) box.append(h("h4", null, "output"), h("pre", { class: "json", text: prettyJSON(r.output) }));
  return box;
}

/** One node of the step graph. opts: {ctx, open: Set of expanded span ids, current, onPick, t0}. */
function renderNode(n, opts, stage, label, kids) {
  const r = n.r;
  stage = stage && r.kind === "step";
  const li = h("li", { class: `node k-${r.kind || "step"}${stage ? " stage" : ""}${opts.current === r.span_id ? " current" : ""}`, "data-span": r.span_id });
  const summary = r.pending ? "" : nodeSummary(r);
  const ids = r.pending ? [] : producedIds(r);
  const slot = h("div", { class: "slot" });
  const err = r.pending ? null : errorOf(r);
  const expanded = !opts.onPick && opts.open.has(r.span_id);
  const toggle = h(r.pending ? "span" : "button", r.pending ? { class: "node-toggle" } : { type: "button", class: "node-toggle", "aria-expanded": opts.onPick ? null : String(expanded) },
    h("span", { class: "glyph", "aria-hidden": "true" }, r.pending ? "…" : GLYPH[r.kind] || "·"),
    h("span", { class: "title" }, label || (r.pending ? "in progress" : nodeTitle(r))),
    summary ? h("span", { class: "summary", title: summary }, summary) : null);
  let idsEl = null;
  if (ids.length && r.kind === "tool") {
    idsEl = h("span", { class: "chips" }, h("span", { class: "ids", "aria-hidden": "true" }, "→"), ids.slice(0, 3).map((id) => idChip(id, opts.ctx, slot)),
      ids.length > 3 ? h("span", { class: "ids" }, `+${ids.length - 3}`) : null);
  } else if (ids.length) {
    idsEl = h("span", { class: "ids" }, `→ ${plural(ids.length, "id")}`);
  }
  const head = h("div", { class: "node-head blk" }, toggle, idsEl,
    err ? h("span", { class: "err", title: err }, "! error") : null,
    h("span", { class: "lat" }, fmtSeconds(r.latency_s)));
  li.append(head, slot);
  const body = expanded && !r.pending ? nodeDetail(r, opts.ctx, opts.t0) : null;
  if (body) li.append(body);
  if (!r.pending) toggle.addEventListener("click", () => {
    if (opts.onPick) return opts.onPick(r.span_id);
    const open = toggle.getAttribute("aria-expanded") === "true";
    toggle.setAttribute("aria-expanded", String(!open));
    if (open) {
      opts.open.delete(r.span_id);
      const b = li.querySelector(":scope > .node-body");
      if (b) b.remove();
    } else {
      opts.open.add(r.span_id);
      slot.after(nodeDetail(r, opts.ctx, opts.t0));
    }
  });
  const children = kids || n.kids;
  const ul = h("ul");
  const childStage = r.component === "answer" || !!r.pending;
  if (isLoop(r) || (r.pending && children.some((k) => k.r.kind === "llm") && children.some((k) => k.r.kind === "tool"))) {
    const { pre, turns } = groupTurns(children);
    for (const k of pre) ul.append(renderNode(k, opts, false));
    turns.forEach((t, i) => ul.append(renderNode(t.llm, opts, false, `turn ${i + 1}`, [...t.llm.kids, ...t.items])));
  } else {
    for (const k of children) ul.append(renderNode(k, opts, childStage));
  }
  if (ul.childElementCount) li.append(ul);
  return li;
}

function renderGraph(container, records, opts) {
  container.replaceChildren();
  if (!records.length) {
    container.append(h("p", { class: "graph-empty" }, "No steps recorded yet."));
    return;
  }
  const t0 = Math.min(...records.map((r) => (typeof r.t_start === "number" ? r.t_start : Infinity)));
  const o = { open: new Set(), ...opts, t0: isFinite(t0) ? t0 : null };
  const roots = buildForest(records);
  container.append(h("ul", { class: "tree" }, roots.map((n) => renderNode(n, o, n.r.component !== "answer" && !n.r.pending))));
}

function describe(r) {
  const ids = producedIds(r);
  return [nodeTitle(r), nodeSummary(r), r.kind === "tool" && ids.length ? `→ ${plural(ids.length, "evidence id")}` : "", fmtSeconds(r.latency_s)]
    .filter(Boolean).join(" · ");
}

// ================================================================== Ask tab
const CURRENT_RUN = "_current";
let info = null;
const chat = { history: [], busy: false, conversationId: newConversationId() };

function newConversationId() {
  const c = globalThis.crypto;
  if (c && typeof c.randomUUID === "function") return c.randomUUID();
  return `c-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 10)}`;
}

/** One SSE frame as {event, data}; null for a frame without data; {event, bad} when its data is not JSON. */
function parseFrame(frame) {
  let event = "message";
  const data = [];
  for (const line of frame.split("\n")) {
    if (line.startsWith("event:")) event = line.slice(6).trim();
    else if (line.startsWith("data:")) data.push(line.slice(5).replace(/^ /, ""));
  }
  if (!data.length) return null;
  try {
    return { event, data: JSON.parse(data.join("\n")) };
  } catch (e) {
    return { event, bad: e.message };
  }
}

async function streamChat(body, onEvent) {
  const resp = await fetch("/api/chat", {
    method: "POST",
    headers: { "Content-Type": "application/json", Accept: "text/event-stream" },
    body: JSON.stringify(body),
  });
  if (!resp.ok || !resp.body) {
    const j = await resp.json().catch(() => ({}));
    throw new Error(detailText(j.detail) || `HTTP ${resp.status}`);
  }
  const reader = resp.body.getReader();
  const decoder = new TextDecoder();
  let buf = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (value) buf += decoder.decode(value, { stream: true });
    for (let k = buf.indexOf("\n\n"); k >= 0; k = buf.indexOf("\n\n")) {
      const ev = parseFrame(buf.slice(0, k));
      buf = buf.slice(k + 2);
      if (ev && ev.bad != null) {
        console.warn(`skipped a malformed "${ev.event}" event: ${ev.bad}`);
        onEvent("malformed", { event: ev.event, message: ev.bad });
      } else if (ev) onEvent(ev.event, ev.data);
    }
    if (done) break;
  }
}

function processSection(records, ctx) {
  const graph = h("div", { class: "graph" });
  const count = h("span", { class: "muted" });
  const det = h("details", { class: "process" }, h("summary", null, "Process ", count), graph);
  const open = new Set();
  let pending = false;
  let context = ctx;
  const draw = () => {
    pending = false;
    count.textContent = records.length ? `· ${plural(records.length, "step")}` : "";
    if (det.open) renderGraph(graph, records, { ctx: context, open });
  };
  det.addEventListener("toggle", draw);
  return {
    el: det,
    update() {
      if (!pending) { pending = true; requestAnimationFrame(draw); }
    },
    setContext(c) { context = c; draw(); },
  };
}

async function ask(question, mode) {
  byId("intro").hidden = true;
  const turn = h("div", { class: "turn" }, h("p", { class: "q", text: question }));
  const now = h("span", { class: "now" }, "starting…");
  const clock = h("span", { class: "muted" });
  const live = h("div", { class: "live" }, h("span", { class: "spinner", "aria-hidden": "true" }), now, clock);
  const answerBox = h("div");
  const records = [];
  const proc = processSection(records, { saved: {}, preferSaved: false });
  turn.append(live, answerBox, proc.el);
  byId("log").append(turn);
  live.scrollIntoView({ block: "nearest", behavior: "smooth" });
  const started = Date.now();
  const timer = setInterval(() => { clock.textContent = `${Math.round((Date.now() - started) / 1000)} s`; }, 1000);
  const history = chat.history.slice(-2 * HISTORY_TURNS);
  try {
    let answer = null;
    let meta = null;
    let skipped = 0;
    await streamChat({ question, history, mode, stream: true, conversation_id: chat.conversationId }, (event, data) => {
      if (event === "step") {
        records.push(data);
        now.textContent = describe(data);
        proc.update();
      } else if (event === "answer") answer = data;
      else if (event === "meta") meta = data;
      else if (event === "malformed") {
        skipped += 1;
        now.textContent = `skipped ${plural(skipped, "malformed event")} (${data.event})`;
      }
      else if (event === "error") throw new Error(data && data.message ? data.message : "the question failed");
    });
    if (!answer) throw new Error("the stream ended without an answer");
    const result = { ...answer, ...(meta || {}) };
    const ctx = { saved: result.evidence || {}, preferSaved: false };
    answerBox.append(resultView(result, ctx, { replayLink: true }));
    const proposals = info && info.memory_writes === false ? null : memoryProposals(result.memory_proposals);
    if (proposals) answerBox.append(proposals);
    proc.setContext(ctx);
    chat.history.push({ role: "user", content: question }, { role: "assistant", content: String(result.answer || "") });
  } catch (e) {
    answerBox.append(h("div", { class: "error", role: "alert" }, h("strong", null, "Error:"), e.message));
  } finally {
    clearInterval(timer);
    live.remove();
    proc.update();
  }
}

function setupComposer() {
  const form = byId("composer");
  const q = byId("question");
  const send = byId("send");
  const grow = () => { q.style.height = "auto"; q.style.height = `${Math.min(q.scrollHeight, 160)}px`; };
  q.addEventListener("input", grow);
  q.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
      e.preventDefault();
      form.requestSubmit();
    }
  });
  form.addEventListener("submit", async (e) => {
    e.preventDefault();
    const question = q.value.trim();
    if (!question || chat.busy) return;
    chat.busy = true;
    send.disabled = true;
    q.value = "";
    grow();
    try {
      await ask(question, byId("mode").value);
    } finally {
      chat.busy = false;
      send.disabled = false;
      q.focus();
    }
  });
  byId("reset").addEventListener("click", () => {
    if (chat.busy) return;
    chat.history = [];
    chat.conversationId = newConversationId();
    byId("log").replaceChildren();
    byId("intro").hidden = false;
    q.focus();
  });
}

async function loadInfo() {
  const el = byId("corpus");
  try {
    const r = await fetch("/api/info");
    info = await r.json();
  } catch (e) {
    el.textContent = `Could not reach the server: ${e.message}`;
    return;
  }
  if (!info.has_index) {
    el.textContent = "No index is loaded yet: run `omnirag ingest <dir> --index <dir>` and restart the server.";
    return;
  }
  const formats = new Map();
  for (const s of info.sources) formats.set(s.format, (formats.get(s.format) || 0) + 1);
  const fmt = [...formats.entries()].sort((a, b) => b[1] - a[1]).map(([f, n]) => `${n} ${f}`).join(", ");
  const verify = info.components && info.components.verification === false ? "verification off" : "verification on";
  el.replaceChildren(`Indexed: ${plural(info.sources.length, "file")}${fmt ? ` (${fmt})` : ""} · ${verify}. `);
  el.append(sourcesPanel());
  if (info.components && info.components.memory) el.append(memoryPanel());
}

// ================================================================== Sources panel (files, versions, diffs)
const MAX_FILES = 300;
const DIFF_MARK = { added: "+", removed: "−", modified: "~" };

function sourcesPanel() {
  const body = h("div", { class: "sources-body" }, h("p", { class: "muted" }, "Loading…"));
  const det = h("details", { class: "sources" }, h("summary", null, "Sources"), body);
  let loaded = false;
  det.addEventListener("toggle", () => {
    if (!det.open || loaded) return;
    loaded = true;
    loadSources(body);
  });
  return det;
}

async function loadSources(body) {
  let files;
  try {
    const r = await fetch("/api/sources");
    if (!r.ok) throw new Error(detailText((await r.json().catch(() => ({}))).detail) || r.statusText);
    files = (await r.json()).files || [];
  } catch (e) {
    body.replaceChildren(h("p", { class: "muted" }, `Could not load the sources: ${e.message}`));
    return;
  }
  if (!files.length) {
    body.replaceChildren(h("p", { class: "muted" }, "No files indexed."));
    return;
  }
  const list = h("ul", { class: "source-list" });
  for (const f of files.slice(0, MAX_FILES)) list.append(sourceItem(f));
  const more = files.length > MAX_FILES ? h("p", { class: "muted" }, `… ${files.length - MAX_FILES} more files`) : null;
  body.replaceChildren(list, more);
}

function sourceItem(f) {
  const vs = f.versions || [];
  const last = vs[vs.length - 1] || {};
  const badges = [];
  if (vs.length > 1 || (last.version || 1) > 1) badges.push(h("span", { class: "badge" }, `v${last.version}`));
  if (!f.current) badges.push(h("span", { class: "badge" }, "removed"));
  const li = h("li", null, h("code", null, f.relpath), " ", badges);
  if (vs.length > 1) {
    const slot = h("div", { class: "diff-slot" });
    let open = false;
    const btn = h("button", { type: "button", class: "linkish", "aria-expanded": "false" }, "changes");
    btn.addEventListener("click", async () => {
      open = !open;
      btn.setAttribute("aria-expanded", String(open));
      if (!open) { slot.replaceChildren(); return; }
      slot.replaceChildren(h("p", { class: "muted" }, "Loading…"));
      slot.replaceChildren(await diffView(last.source_id));
    });
    li.append(" ", btn, slot);
  }
  return li;
}

function versionLabel(v) {
  if (v.current) return `v${v.version} (current)`;
  const day = String(v.superseded_at || "").slice(0, 10);
  return `v${v.version} (${v.successor ? "superseded" : "removed"}${day ? " " + day : ""})`;
}

function countsText(c) {
  return ["added", "removed", "modified"].map((k) => `${(c && c[k]) || 0} ${k}`).join(", ");
}

async function diffView(sourceId) {
  let data;
  try {
    const r = await fetch(`/api/versions/${encodeURIComponent(sourceId)}`);
    if (!r.ok) throw new Error(detailText((await r.json().catch(() => ({}))).detail) || r.statusText);
    data = await r.json();
  } catch (e) {
    return h("p", { class: "muted" }, `Could not load the changes: ${e.message}`);
  }
  const box = h("div", { class: "diff" });
  box.append(h("p", { class: "muted" }, "Versions: ", (data.versions || []).map(versionLabel).join(" · ")));
  const d = data.diff;
  if (!d) return box;
  const s = d.summary || {};
  box.append(h("p", { class: "muted" }, `v${d.from_version} → v${d.to_version}: paragraphs ${countsText(s.text)}; rows ${countsText(s.rows)}`
    + (s.changes > (d.changes || []).length ? ` (first ${d.changes.length} of ${s.changes} shown)` : "")));
  const list = h("ol", { class: "diff-list" });
  for (const c of d.changes || []) {
    const where = c.unit === "row" ? ` row of ${c.table_new || c.table_old}${c.key ? ` (${c.key}=${c.key_value})` : ""}` : "";
    const ids = [...(c.old_ids || []), ...(c.new_ids || [])];
    const item = h("li", { class: `diff-${c.kind}` },
      h("div", { class: "diff-head" }, h("span", { class: "diff-mark", "aria-hidden": "true" }, DIFF_MARK[c.kind] || "·"),
        ` ${c.kind}${where}`, c.columns && c.columns.length ? ` · changed: ${c.columns.join(", ")}` : "",
        ids.length ? h("span", { class: "diff-ids" }, " ", ids.slice(0, 6).map((i) => h("code", null, i)), ids.length > 6 ? ` +${ids.length - 6}` : "") : null));
    if (c.old_text) item.append(h("div", { class: "diff-old" }, h("span", { class: "sr-only" }, "old: "), c.old_text));
    if (c.new_text) item.append(h("div", { class: "diff-new" }, h("span", { class: "sr-only" }, "new: "), c.new_text));
    list.append(item);
  }
  if (!(d.changes || []).length) box.append(h("p", { class: "muted" }, "No changes in the stored content."));
  box.append(list);
  return box;
}

// ================================================================== Confirmed memory (proposals, conflicts, panel)
const memoryState = { refresh: null };

/** The POST /api/memory body for a proposal, with the user's resolution of a conflict (and its conflicting ids). */
function memoryBody(proposal, resolution, conflicts) {
  const body = { text: proposal.text, kind: proposal.kind, quote: proposal.quote || "" };
  if (proposal.qid) body.qid = proposal.qid;
  if (proposal.conversation_id) body.conversation_id = proposal.conversation_id;
  if (resolution) body.resolution = resolution;
  if (resolution && Array.isArray(conflicts)) body.conflicts = conflicts;
  return body;
}

async function memoryFetch(url, init) {
  const r = await fetch(url, init);
  const j = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(detailText(j.detail) || r.statusText);
  return j;
}

const postMemory = (body) => memoryFetch("/api/memory", {
  method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
});

/** "Remember this?" chips under an answer (null without proposals): confirm or dismiss each item. */
function memoryProposals(proposals) {
  if (!Array.isArray(proposals) || !proposals.length) return null;
  const box = h("div", { class: "memory-proposals", "aria-label": "Memory proposals" },
    h("span", { class: "muted" }, "Remember this?"));
  for (const p of proposals) box.append(memoryChip(p));
  return box;
}

function memoryChip(p) {
  const chip = h("div", { class: "memory-chip" });
  const status = h("span", { class: "muted", role: "status" });
  const done = (text) => chip.replaceChildren(h("span", { class: "muted" }, text, ": "), p.text);
  const confirm = h("button", { type: "button", class: "linkish" }, "remember");
  const dismiss = h("button", { type: "button", class: "linkish" }, "dismiss");
  dismiss.addEventListener("click", () => chip.remove());
  const settle = (out) => {
    if (out.status === "stored") {
      done("remembered");
      if (memoryState.refresh) memoryState.refresh();
    } else if (out.status === "discarded") done("kept the existing information");
  };
  confirm.addEventListener("click", async () => {
    confirm.disabled = true;
    status.textContent = "checking…";
    try {
      const out = await postMemory(memoryBody(p));
      status.textContent = "";
      if (out.status === "conflict") chip.append(conflictBox(p, out, settle));
      else settle(out);
    } catch (e) {
      status.textContent = `could not remember: ${e.message}`;
      confirm.disabled = false;
    }
  });
  chip.append(h("span", { class: "memory-kind" }, p.kind), " ", h("span", null, p.text), " ",
    h("span", { class: "muted" }, `(“${shorten(p.quote, 80)}”)`), " ", confirm, " · ", dismiss, " ", status);
  return chip;
}

/** The conflict dialog: the conflicting passages and the three choices (keep new, keep existing, keep both). */
function conflictBox(p, out, settle) {
  const ids = (out.existing || []).map((e) => e.evidence_id);
  const box = h("div", { class: "memory-conflict", role: "group", "aria-label": "Memory conflict" },
    h("p", null, "This conflicts with:"),
    h("ul", null, (out.existing || []).map((e) => h("li", null, h("code", null, e.evidence_id), ` (${e.source}) `, shorten(e.text, 240)))));
  const note = h("span", { class: "muted", role: "status" });
  const choices = [["keep_new", "Keep new"], ["keep_existing", "Keep existing"], ["keep_both", "Keep both"]];
  const row = h("div", { class: "memory-choices" });
  for (const [value, label] of choices) {
    const b = h("button", { type: "button", class: "btn" }, label);
    b.addEventListener("click", async () => {
      for (const x of row.querySelectorAll("button")) x.disabled = true;
      try {
        settle(await postMemory(memoryBody(p, value, ids)));
        box.remove();
      } catch (e) {
        note.textContent = `failed: ${e.message}`;
        for (const x of row.querySelectorAll("button")) x.disabled = false;
      }
    });
    row.append(b, " ");
  }
  box.append(row, note);
  return box;
}

/** The Memory panel (collapsed): every confirmed item, each with a delete button. */
function memoryPanel() {
  const body = h("div", { class: "sources-body" }, h("p", { class: "muted" }, "Loading…"));
  const det = h("details", { class: "sources memory" }, h("summary", null, "Memory"), body);
  let loaded = false;
  memoryState.refresh = () => { if (loaded) loadMemory(body); };
  det.addEventListener("toggle", () => {
    if (!det.open || loaded) return;
    loaded = true;
    loadMemory(body);
  });
  return det;
}

async function loadMemory(body) {
  let items;
  try {
    items = (await memoryFetch("/api/memory")).items || [];
  } catch (e) {
    body.replaceChildren(h("p", { class: "muted" }, `Could not load the memory: ${e.message}`));
    return;
  }
  if (!items.length) {
    body.replaceChildren(h("p", { class: "muted" }, "Nothing remembered yet."));
    return;
  }
  const list = h("ul", { class: "source-list" });
  for (const it of items) {
    const del = info && info.memory_writes === false ? null : h("button", { type: "button", class: "linkish" }, "delete");
    const li = h("li", null, h("span", { class: "memory-kind" }, it.kind), " ", it.text, " ",
      h("span", { class: "muted" }, `${String(it.created_at || "").slice(0, 10)} · `), h("code", null, it.evidence_id),
      (it.disputed_with || []).length ? h("span", { class: "badge" }, "disputed") : null,
      (it.overrides || []).length ? h("span", { class: "badge" }, "overrides a passage") : null, " ", del);
    if (del) del.addEventListener("click", async () => {
      del.disabled = true;
      try {
        await memoryFetch(`/api/memory/${encodeURIComponent(it.evidence_id)}`, { method: "DELETE" });
        loadMemory(body);
      } catch (e) {
        del.disabled = false;
        li.append(h("span", { class: "muted" }, ` could not delete: ${e.message}`));
      }
    });
    list.append(li);
  }
  body.replaceChildren(list);
}

// ================================================================== Replay tab
const replay = { records: [], questions: [], results: [], live: false, order: [], pos: 0, timer: null, result: null, recs: [],
  runId: null, resultCache: new Map() };

function summarizeQuestions(records) {
  const qs = new Map();
  for (const r of records) {
    const key = r.qid ?? null;
    if (!qs.has(key)) qs.set(key, { qid: key, question: null, spans: 0, t_start: r.t_start });
    const q = qs.get(key);
    q.spans += 1;
    if (r.component === "answer" && r.input && typeof r.input === "object" && q.question == null) q.question = r.input.question ?? null;
  }
  return [...qs.values()];
}

function setStatus(text) { byId("replay-status").textContent = text; }

async function loadRuns() {
  const sel = byId("run-select");
  try {
    const r = await fetch("/api/runs");
    const j = await r.json();
    sel.replaceChildren(h("option", { value: CURRENT_RUN }, "This server session"));
    for (const run of j.runs || []) {
      if (run.current) continue;
      const when = new Date(run.mtime * 1000).toLocaleString();
      sel.append(h("option", { value: run.run_id }, `${run.run_id} · ${when}`));
    }
  } catch (e) {
    sel.replaceChildren(h("option", { value: CURRENT_RUN }, "This server session"));
    setStatus(`Could not list runs: ${e.message}`);
  }
}

async function loadRun(runId, qid) {
  stopPlay();
  setStatus(`Loading ${runId === CURRENT_RUN ? "this session" : runId}…`);
  try {
    const path = runId.split("/").map(encodeURIComponent).join("/");
    const r = await fetch(`/api/trace/${path}`);
    const j = await r.json().catch(() => ({}));
    if (!r.ok) throw new Error(detailText(j.detail) || `HTTP ${r.status}`);
    setReplayData({ records: j.records || [], questions: j.questions || summarizeQuestions(j.records || []), results: [],
      live: runId === CURRENT_RUN, runId, resultCache: new Map() }, qid);
    setStatus(`${runId === CURRENT_RUN ? "This session" : runId}: ${plural((j.records || []).length, "step")}${j.truncated ? " (truncated)" : ""}.`);
  } catch (e) {
    setStatus(`Could not load the run: ${e.message}`);
  }
}

async function readResultFiles(files) {
  const out = [];
  for (const f of files) {
    const text = await f.text();
    const add = (o) => { if (o && typeof o === "object" && "answer" in o) out.push({ file: f.name, ...o }); };
    try {
      const parsed = JSON.parse(text);
      (Array.isArray(parsed) ? parsed : [parsed]).forEach(add);
    } catch {
      for (const line of text.split("\n")) {
        try { if (line.trim()) add(JSON.parse(line)); } catch { /* not JSON */ }
      }
    }
  }
  return out;
}

async function loadFiles() {
  stopPlay();
  const traceFile = byId("trace-file").files[0];
  const resultFiles = [...byId("result-file").files];
  if (!traceFile) {
    if (resultFiles.length) setStatus("Choose a trace.jsonl as well; the result JSON is shown next to its trace.");
    return;
  }
  const records = [];
  let bad = 0;
  for (const line of (await traceFile.text()).split("\n")) {
    if (!line.trim()) continue;
    try {
      const r = JSON.parse(line);
      if (r && typeof r === "object") records.push(r);
      else bad++;
    } catch { bad++; }
  }
  const results = await readResultFiles(resultFiles);
  setReplayData({ records, questions: summarizeQuestions(records), results, live: false, runId: null, resultCache: new Map() });
  setStatus(`${traceFile.name}: ${plural(records.length, "step")}${bad ? `, ${plural(bad, "unreadable line")}` : ""}${results.length ? `, ${plural(results.length, "saved result")}` : ""}.`);
}

function setReplayData(data, qid) {
  Object.assign(replay, data);
  const sel = byId("qid-select");
  const isQuestion = (q) => q.qid != null && q.qid !== "ingest";
  const ordered = [...replay.questions.filter(isQuestion), ...replay.questions.filter((q) => !isQuestion(q))];
  replay.questions = ordered;
  sel.replaceChildren(...ordered.map((q, i) => h("option", { value: String(i) },
    `${q.question ? shorten(q.question, 90) : q.qid == null ? "(spans outside a question)" : q.qid} · ${plural(q.spans, "step")}`)));
  byId("replay-body").hidden = !ordered.length;
  if (!ordered.length) { setStatus("The trace has no spans."); return; }
  const pick = Math.max(0, ordered.findIndex((q) => q.qid === qid));
  sel.value = String(pick);
  selectQuestion(pick);
}

/** The saved answer of a server run's question: /api/trace/<run>?qid= returns it (results are not sent in bulk). */
async function fetchResult(runId, q) {
  const path = runId.split("/").map(encodeURIComponent).join("/");
  try {
    const r = await fetch(`/api/trace/${path}?${new URLSearchParams({ qid: q.qid })}`);
    const j = await r.json();
    return r.ok && Array.isArray(j.results) && j.results.length ? j.results[0] : null;
  } catch {
    return null;
  }
}

function findResult(q) {
  if (replay.runId) return replay.resultCache.get(q.qid) || null;
  const rs = replay.results || [];
  return rs.find((r) => q.qid != null && r.qid === q.qid) || rs.find((r) => r.file === `${q.qid}.json`)
    || (q.question ? rs.find((r) => r.question === q.question) : null)
    || (rs.length === 1 && replay.questions.filter((x) => x.qid != null && x.qid !== "ingest").length === 1 ? rs[0] : null);
}

function selectQuestion(i) {
  stopPlay();
  const q = replay.questions[i];
  if (!q) return;
  replay.recs = replay.records.filter((r) => (r.qid ?? null) === q.qid);
  replay.order = replay.recs.map((r, k) => ({ r, k }))
    .sort((a, b) => (a.r.t_start ?? 0) - (b.r.t_start ?? 0) || a.k - b.k).map((x) => x.r);
  replay.pos = 0;
  const show = () => {
    replay.result = findResult(q);
    replay.ctx = { saved: (replay.result && replay.result.evidence) || {}, preferSaved: !replay.live };
    renderReplay();
  };
  show();
  if (replay.runId && q.qid != null && !replay.resultCache.has(q.qid)) {
    const runId = replay.runId;
    fetchResult(runId, q).then((res) => {
      if (replay.runId !== runId) return; // another run was loaded meanwhile
      replay.resultCache.set(q.qid, res);
      if (replay.questions[Number(byId("qid-select").value)] === q && res) show();
    });
  }
}

/** The answer of a question from its trace alone (the `answer` span's output), for runs without a saved result. */
function answerFromTrace(recs) {
  const root = recs.find((r) => r.component === "answer" && r.parent_id == null) || recs.find((r) => r.component === "answer");
  const out = root && root.output && typeof root.output === "object" ? root.output : null;
  if (!out || typeof out.answer !== "string") return null;
  return { question: root.input && root.input.question, answer: out.answer, claims: [], abstained: !!out.abstained, abstain_reason: null, evidence: {} };
}

function renderReplay() {
  const n = replay.order.length;
  const pos = Math.min(Math.max(replay.pos, 0), Math.max(n - 1, 0));
  replay.pos = pos;
  const cur = replay.order[pos];
  byId("step-pos").textContent = n ? `step ${pos + 1} of ${n}` : "no steps";
  const range = byId("step-range");
  range.max = String(Math.max(n - 1, 0));
  range.value = String(pos);
  byId("step-first").disabled = byId("step-prev").disabled = pos === 0;
  byId("step-last").disabled = byId("step-next").disabled = pos >= n - 1;

  const graph = byId("replay-graph");
  renderGraph(graph, replay.order.slice(0, pos + 1), { ctx: replay.ctx, current: cur && cur.span_id, onPick: (sid) => goTo(replay.order.findIndex((r) => r.span_id === sid)) });
  const node = graph.querySelector(".node.current");
  if (node && replay.timer) node.scrollIntoView({ block: "nearest" });

  const panel = byId("replay-current");
  panel.replaceChildren();
  if (cur) {
    const t0 = replay.order.length && typeof replay.order[0].t_start === "number" ? replay.order[0].t_start : null;
    panel.append(h("div", { class: "cs-title" }, `${GLYPH[cur.kind] || "·"} ${nodeTitle(cur)}`));
    const sum = nodeSummary(cur);
    if (sum) panel.append(h("div", { class: "muted mono" }, sum));
    panel.append(nodeDetail(cur, replay.ctx, t0));
  }

  const box = byId("replay-answer");
  box.replaceChildren();
  if (pos < n - 1) {
    box.append(h("p", { class: "muted" }, "The answer appears at the last step. ",
      h("button", { type: "button", class: "linkish", onclick: () => goTo(n - 1) }, "Jump to the end")));
    return;
  }
  const result = replay.result || answerFromTrace(replay.recs);
  if (!result) {
    box.append(h("p", { class: "muted" }, "No answer in this trace (the question may have failed, or this is not a question)."));
    return;
  }
  if (!replay.result) box.append(h("p", { class: "muted" }, "Answer text from the trace; claim statuses need the saved result JSON."));
  box.append(resultView(result, replay.ctx, {}));
}

function goTo(i) {
  if (i < 0 || !replay.order.length) return;
  replay.pos = Math.min(i, replay.order.length - 1);
  renderReplay();
}

function stopPlay() {
  if (replay.timer) clearInterval(replay.timer);
  replay.timer = null;
  const b = byId("step-play");
  b.textContent = "Play";
  b.setAttribute("aria-pressed", "false");
}

function togglePlay() {
  if (replay.timer) { stopPlay(); return; }
  if (replay.pos >= replay.order.length - 1) replay.pos = 0;
  const b = byId("step-play");
  b.textContent = "Pause";
  b.setAttribute("aria-pressed", "true");
  replay.timer = setInterval(() => {
    if (replay.pos >= replay.order.length - 1) { stopPlay(); return; }
    goTo(replay.pos + 1);
  }, 800);
  renderReplay();
}

function setupReplay() {
  byId("run-load").addEventListener("click", () => loadRun(byId("run-select").value || CURRENT_RUN));
  byId("trace-file").addEventListener("change", loadFiles);
  byId("result-file").addEventListener("change", loadFiles);
  byId("qid-select").addEventListener("change", (e) => selectQuestion(Number(e.target.value)));
  byId("step-first").addEventListener("click", () => { stopPlay(); goTo(0); });
  byId("step-prev").addEventListener("click", () => { stopPlay(); goTo(replay.pos - 1); });
  byId("step-next").addEventListener("click", () => { stopPlay(); goTo(replay.pos + 1); });
  byId("step-last").addEventListener("click", () => { stopPlay(); goTo(replay.order.length - 1); });
  byId("step-play").addEventListener("click", togglePlay);
  byId("step-range").addEventListener("input", (e) => { stopPlay(); goTo(Number(e.target.value)); });
  document.addEventListener("keydown", (e) => {
    if (byId("view-replay").hidden || !replay.order.length) return;
    if (e.target.closest && e.target.closest("input, textarea, select, button")) return;
    if (e.key === "ArrowRight") { stopPlay(); goTo(replay.pos + 1); }
    else if (e.key === "ArrowLeft") { stopPlay(); goTo(replay.pos - 1); }
    else if (e.key === "Home") { stopPlay(); goTo(0); }
    else if (e.key === "End") { stopPlay(); goTo(replay.order.length - 1); }
    else return;
    e.preventDefault();
  });
}

async function openReplay(runId, qid) {
  showTab("replay");
  await runsLoaded;
  const sel = byId("run-select");
  if (![...sel.options].some((o) => o.value === runId)) sel.append(h("option", { value: runId }, runId));
  sel.value = runId;
  await loadRun(runId, qid);
}

// ================================================================== tabs and start-up
let runsLoaded = null;

function showTab(name) {
  for (const t of ["ask", "replay"]) {
    const on = t === name;
    const tab = byId(`tab-${t}`);
    tab.setAttribute("aria-selected", String(on));
    tab.tabIndex = on ? 0 : -1;
    byId(`view-${t}`).hidden = !on;
  }
  byId("composer").hidden = name !== "ask";
  if (name === "replay" && !runsLoaded) runsLoaded = loadRuns();
  if (name !== "replay") stopPlay();
}

function setupTabs() {
  const tabs = ["ask", "replay"];
  for (const t of tabs) {
    const tab = byId(`tab-${t}`);
    tab.addEventListener("click", () => showTab(t));
    tab.addEventListener("keydown", (e) => {
      if (e.key !== "ArrowRight" && e.key !== "ArrowLeft") return;
      const next = tabs[(tabs.indexOf(t) + (e.key === "ArrowRight" ? 1 : tabs.length - 1)) % tabs.length];
      showTab(next);
      byId(`tab-${next}`).focus();
    });
  }
}

setupTabs();
setupComposer();
setupReplay();
loadInfo();
