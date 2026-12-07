/* OmniRAG Playground: files as icons (left), the answer with citations (right), the replayed run as a timeline (bottom).
 * Hovering anything (a tool call, a claim, a citation, a file) highlights the same evidence in the other two views.
 * Data: window.PG_SPACES (playground/spaces/*.js, written by playground/build.py from recorded runs). Nothing is generated here. */
(function () {
  const SP = window.PG_SPACES || {};
  const ORDER = ['team', 'oolong', 'newformats'].filter((k) => SP[k]);
  const { icon, fileIcon, fmtLabel, fmtColor } = window.Icons;
  const $ = (s) => document.querySelector(s);
  function h(tag, props, ...kids) {
    const e = document.createElement(tag);
    for (const [k, v] of Object.entries(props || {})) {
      if (v == null || v === false) continue;
      if (k === 'class') e.className = v; else if (k === 'html') e.innerHTML = v; else if (k === 'text') e.textContent = v;
      else if (k.startsWith('on')) e[k] = v; else if (k === 'style') e.style.cssText = v; else e.setAttribute(k, v);
    }
    for (const c of kids.flat()) if (c != null && c !== false) e.append(c.nodeType ? c : document.createTextNode(String(c)));
    return e;
  }
  const MARK = /\s*\[[A-Za-z0-9_.\-]+:[^\]\s]*\]/g;  // evidence markers such as [sql:8eb6…] or [policies__travel_policy_pdf:1]
  const clean = (s) => (s || '').replace(MARK, '');
  const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
  const md = (s) => esc(clean(s)).replace(/\*\*(.+?)\*\*/g, '<b>$1</b>').replace(/`([^`]+)`/g, '$1');
  const base = (p) => p.split('/').pop();
  const stem = (p) => base(p).replace(/\.[^.]+$/, '');
  const fmtT = (s) => (s < 60 ? `${s.toFixed(s < 10 ? 1 : 0)} s` : `${Math.floor(s / 60)} min ${String(Math.round(s % 60)).padStart(2, '0')} s`);
  const cut = (s, n) => { s = clean(s || '').trim(); return s.length > n ? s.slice(0, n).trimEnd() + '…' : s; };
  const kb = (n) => (n < 1024 * 1024 ? `${(n / 1024).toFixed(n < 10240 ? 1 : 0)} KB` : `${(n / 1048576).toFixed(1)} MB`);

  const TOOL = { SQL: ['sql', 'SQL query'], card: ['card', 'Source card'], search: ['search', 'Search'], read: ['read', 'Read source'], calc: ['calc', 'Calculate'] };
  const LLM = { findings: 'Writes its findings', draft: 'Writes the draft', result: 'Reports the recomputed numbers' };
  const STATUS = { verified: 'verified', revised: 'revised', removed: 'removed', unchecked: 'not checked', failed_kept: 'kept unverified' };
  const STAGES = [['index', 'Index', 'folder'], ['route', 'Route', 'route'], ['plan', 'Plan', 'plan'], ['tasks', 'Sub-agents', 'agent'],
                  ['draft', 'Draft', 'llm'], ['verify', 'Verify', 'shield'], ['answer', 'Answer', 'answer']];
  const LW = 118, LH = 30;  // timeline label column, lane height

  let space = ORDER[0], qi = 0, fmtFilter = null, speed = 1, R = null;
  const S = () => SP[space];
  const Q = () => S().questions[qi];
  const corpusOf = (q) => S().corpora.find((c) => c.id === q.corpus) || S().corpora[0];
  const files = () => corpusOf(Q()).files;
  const fileById = (id) => files().find((f) => f.id === id) || S().corpora.flatMap((c) => c.files).find((f) => f.id === id);

  /* ======================================================== the run as lanes and events */
  function model(q) {
    const lanes = [], by = {}, pre = [];
    let cur = null;
    const L = (key, label, kind, ic) => by[key] || (by[key] = (lanes.push({ key, label, kind, ic, items: [] }), lanes[lanes.length - 1]));
    const ctl = L('ctl', 'Control', 'ctl', 'route');
    const visit = (p) => {
      if (['question', 'file', 'stage'].includes(p.kind)) { pre.push(p); return; }
      if (p.kind === 'agent') {
        let m;
        if ((m = p.label.match(/^sub-agent n(\d+)/))) cur = L('n' + m[1], 'Task ' + m[1], 'task', 'agent');
        else if ((m = p.label.match(/^verifier (\d+)/))) cur = L('v' + m[1], 'Check ' + m[1], 'check', 'shield');
        else cur = L('main', 'Answer', 'main', 'answer');
        cur.items.push(p); return;
      }
      if (p.kind === 'verify' && /^text/.test(p.label)) { L('text', 'Text check', 'check', 'shield').items.push(p); return; }
      if (p.kind === 'step' || p.kind === 'answer' || (p.kind === 'verify' && p.label === 'verify')) { ctl.items.push(p); cur = null; return; }
      (cur || ctl).items.push(p);
    };
    const walk = (items) => items.forEach((it) => { if (it.type === 'pill') visit(it); else it.lanes.forEach((l) => { cur = null; walk(l); cur = null; }); });
    walk(q.omni.flow);
    const rank = { ctl: 0, task: 1, main: 2, check: 3 };
    lanes.sort((a, b) => rank[a.kind] - rank[b.kind] || (a.key === 'text') - (b.key === 'text') || (parseInt(a.key.slice(1)) || 0) - (parseInt(b.key.slice(1)) || 0));
    let nc = 0;
    lanes.forEach((l) => { if (l.kind === 'check' && l.key !== 'text') l.label = 'Check ' + ++nc; });
    const events = [];
    let T = q.omni.latency || 0;
    lanes.forEach((ln) => {
      let last = 0;
      ln.start = Infinity; ln.end = 0;
      ln.items.forEach((p) => {
        const t = p.t != null ? p.t : last; last = t;
        const end = t + (p.dur || 0);
        ln.start = Math.min(ln.start, t); ln.end = Math.max(ln.end, end); T = Math.max(T, end);
        const e = { p, lane: ln, t, dur: p.dur || 0, stage: stageOf(p, ln) };
        if (p.kind === 'agent') return;  // an agent is its lane
        if (p.kind === 'llm') Object.assign(e, { type: 'bar', name: LLM[p.label] || p.label });
        else if (p.kind === 'tool') { const [c, n] = TOOL[p.label] || ['read', p.label]; Object.assign(e, { type: 'box', cls: c, ic: c, name: n }); }
        else if (p.kind === 'step') {
          const k = p.label.startsWith('route') ? 'route' : p.label.startsWith('plan') ? 'plan' : 'llm';
          Object.assign(e, { type: 'box', cls: /✗/.test(p.label) ? 'warn' : 'step', ic: k, name: p.label[0].toUpperCase() + p.label.slice(1) });
        } else if (p.kind === 'answer') Object.assign(e, { type: 'res', cls: 'step', ic: 'answer', name: 'Final answer' });
        else if (p.kind === 'verify' && p.label === 'verify') Object.assign(e, { type: 'box', cls: 'step', ic: 'shield', name: 'Start verification' });
        else if (p.kind === 'verify') {
          const ok = p.status === 'ok', bad = /not|✗|contradict|unsupported/.test(p.label);
          Object.assign(e, { type: 'res', cls: ok ? 'ok' : bad ? 'bad' : 'warn', ic: ok ? 'check' : 'x', name: p.label });
        } else Object.assign(e, { type: 'box', cls: 'read', ic: 'read', name: p.label });
        events.push(e);
      });
    });
    lanes.forEach((l) => { if (!isFinite(l.start)) l.start = 0; });
    events.sort((a, b) => a.t - b.t);
    const live = lanes.filter((l) => l.items.length);
    return { q, lanes: live, events, pre, T: Math.max(T, 1), now: 0, shown: 0, playing: false, done: false, started: false, touched: new Map(), cur: null };
  }

  function stageOf(p, ln) {
    if (ln.kind === 'task') return 'tasks';
    if (ln.kind === 'main') return 'draft';
    if (ln.kind === 'check') return 'verify';
    if (p.kind === 'answer') return 'answer';
    if (p.kind === 'verify') return 'verify';
    if (p.label.startsWith('route')) return 'route';
    if (p.label.startsWith('plan')) return 'plan';
    return 'draft';
  }

  /* ======================================================== spaces and questions */
  function renderSpaces() {
    $('#spaces').replaceChildren(...ORDER.map((k) => h('button', { class: k === space ? 'on' : '', onclick: () => { space = k; qi = 0; selectQuestion(); } }, SP[k].name)));
  }
  function renderChips() {
    $('#chips').replaceChildren(...S().questions.map((q, i) => h('button', { class: 'chip' + (i === qi ? ' on' : ''), role: 'tab', title: q.text, onclick: () => { qi = i; selectQuestion(); } }, q.short || q.qid)));
    $('#qtext').textContent = Q().text;
  }

  /* ======================================================== files */
  function renderFiles() {
    const fs = files(), counts = {};
    fs.forEach((f) => (counts[f.format] = (counts[f.format] || 0) + 1));
    const PRI = ['sqlite', 'xlsx', 'csv', 'parquet', 'xml', 'pptx', 'pdf', 'docx', 'image', 'md', 'text'];
    const pr = (k) => (PRI.indexOf(k) + 1) || 99;
    const order = Object.keys(counts).sort((a, b) => pr(a) - pr(b));
    if (fmtFilter && !counts[fmtFilter]) fmtFilter = null;
    $('#fcount').textContent = `${fs.length} file${fs.length > 1 ? 's' : ''}`;
    $('#fmtbar').replaceChildren(...(order.length > 1 ? order.map((k) => h('button', { class: 'fchip' + (fmtFilter === k ? ' on' : ''), style: `--c:${fmtColor(k)}`,
      onclick: () => { fmtFilter = fmtFilter === k ? null : k; renderFiles(); } }, h('i'), `${fmtLabel(k)} ${counts[k]}`)) : []));
    const shown = fs.filter((f) => !fmtFilter || f.format === fmtFilter).sort((a, b) => order.indexOf(a.format) - order.indexOf(b.format) || a.path.localeCompare(b.path));
    const GROUP = { sqlite: 'Databases', xlsx: 'Spreadsheets', csv: 'CSV tables', parquet: 'Parquet tables', xml: 'XML exports', pptx: 'Slides', pdf: 'PDFs', docx: 'Word documents', image: 'Images', md: 'Markdown notes', text: 'Text files' };
    const kids = [];
    shown.forEach((f, i) => {
      if (!i || shown[i - 1].format !== f.format) kids.push(h('div', { class: 'ghead' }, GROUP[f.format] || fmtLabel(f.format), h('span', {}, String(counts[f.format]))));
      kids.push(f);
    });
    $('#grid').replaceChildren(...kids.map((f) => {
      if (f.nodeType) return f;
      const n = R.touched.get(f.id) || 0;
      const t = h('button', { class: 'tile' + (n ? ' read' : ''), 'data-id': f.id, html: fileIcon(f, 40), onclick: () => openInspector(f.id) },
        h('span', { class: 'nm', text: stem(f.path) }), h('span', { class: 'cnt', text: n || '' }));
      hoverFile(t, f);
      return t;
    }));
    renderTray();
  }
  function renderTray() {
    const ids = [...R.touched.keys()].filter((id) => fileById(id));
    const tray = $('#tray');
    tray.classList.toggle('show', ids.length > 0);
    tray.replaceChildren(h('span', {}, 'Read'), ...ids.map((id) => {
      const f = fileById(id), b = h('button', { html: fileIcon(f, 28), 'aria-label': f.path, onclick: () => openInspector(id) }, h('span', { class: 'cnt', text: R.touched.get(id) }));
      hoverFile(b, f);
      return b;
    }));
  }
  function hoverFile(node, f) {
    node.onmouseenter = (ev) => {
      const out = outputsOf(f).map((o) => `${o.n} ${o.label}`).join(' · ');
      tip(ev, `<b>${esc(f.path)}</b><span class="m">${fmtLabel(f.format)} · ${kb(f.size)}${out ? ' → ' + esc(out) : ''}</span>`);
      const evs = Object.entries(R.q.omni.evidence).filter(([, e]) => (e.files || []).includes(f.id)).map(([k]) => k);
      focus({ files: [f.id], ev: evs, byFiles: true });
    };
    node.onmouseleave = () => { untip(); unfocus(); };
  }
  function touch(ids, anim) {
    for (const id of ids || []) {
      R.touched.set(id, (R.touched.get(id) || 0) + 1);
      const t = document.querySelector(`#grid .tile[data-id="${CSS.escape(id)}"]`);
      if (t) {
        t.classList.add('read'); t.querySelector('.cnt').textContent = R.touched.get(id);
        if (anim) { t.classList.remove('flash'); void t.offsetWidth; t.classList.add('flash'); }
      }
    }
  }

  /* ======================================================== timeline */
  function drawTimeline() {
    const wrap = $('#tl-wrap'), tl = $('#tl'), W = Math.max(520, wrap.clientWidth - 24), px = (W - LW - 24) / R.T;
    const x = (t) => LW + t * px;
    tl.replaceChildren(); tl.style.width = W + 'px';
    const H = 24 + R.lanes.length * LH;
    tl.style.height = H + 'px';
    const axis = h('div', { class: 'axis', title: 'Click to jump' });
    const step = [1, 2, 5, 10, 15, 30, 60, 120, 300].find((s) => R.T / s <= 8) || 600;
    for (let t = 0; t <= R.T + 1e-6; t += step) axis.append(h('span', { class: 'tick', style: `left:${x(t)}px` }, t ? fmtT(t) : '0'));
    axis.onclick = (e) => { const r = tl.getBoundingClientRect(); seek(Math.max(0, Math.min(R.T, (e.clientX - r.left - LW) / px))); };
    tl.append(axis);
    R.lanes.forEach((ln, i) => {
      const lane = h('div', { class: 'lane lk-' + ln.kind, style: `top:${24 + i * LH}px` });
      ln.el = h('div', { class: 'lane-l' }, h('span', { class: 'lchip', html: icon(ln.ic) }, ln.label));
      if (ln.kind !== 'ctl') {
        const goal = (ln.items.find((p) => p.kind === 'agent') || {}).sub;
        if (goal) { ln.el.onmouseenter = (ev) => tip(ev, `<b>${esc(ln.label)}</b>${esc(cut(goal, 260))}`); ln.el.onmouseleave = untip; }
        ln.spanEl = h('div', { class: 'span', style: `left:${x(ln.start)}px` });
        lane.append(ln.spanEl);
      }
      lane.append(ln.el);
      ln.row = lane; ln.right = 0;
      tl.append(lane);
    });
    for (const e of R.events) {
      let left = x(e.t), node;
      if (e.type === 'bar') node = h('div', { class: 'ev bar', style: `left:${left}px;width:${Math.max(4, e.dur * px)}px` });
      else {
        const w = e.type === 'box' ? 20 : 18;
        left = Math.max(left - w / 2, e.lane.right + 2); e.lane.right = left + w;
        node = h('div', { class: `ev ${e.type} c-${e.cls}`, style: `left:${left}px`, html: icon(e.ic) });
      }
      node.onmouseenter = (ev) => {
        tip(ev, `<b>${esc(e.name)}</b><span class="m">${esc(e.lane.label)} · +${fmtT(e.t)}${e.dur > 0.5 ? ` · takes ${fmtT(e.dur)}` : ''}</span>${e.p.sub ? '<div>' + esc(cut(e.p.sub, 220)) + '</div>' : ''}`);
        focus({ files: e.p.files, ev: e.p.ev, pills: [e.p.id] });
      };
      node.onmouseleave = () => { untip(); unfocus(); };
      node.onclick = () => openDrawer(e.p, e.name, e.lane);
      e.el = node;
      e.lane.row.append(node);
    }
    R.px = px;
    R.head = h('div', { class: 'playhead' });
    tl.append(R.head);
    const leg = [['sql', 'SQL'], ['card', 'Source card'], ['search', 'Search'], ['read', 'Read'], ['calc', 'Calculate']]
      .filter(([c]) => R.events.some((e) => e.cls === c)).map(([c, n]) => h('span', {}, h('i', { class: 'c-' + c }), n));
    leg.push(h('span', {}, h('i', { class: 'bar' }), 'model writing'), h('span', {}, h('i', { class: 'c-ok', style: 'border-radius:50%' }), 'number re-checked'));
    $('#tl-wrap').querySelector('.tl-legend')?.remove();
    $('#tl-wrap').append(h('div', { class: 'tl-legend' }, leg));
    paint(false);
  }

  /** Bring the timeline, stages, files and answer in line with R.now. */
  function paint(anim) {
    let k = 0;
    for (const e of R.events) {
      const vis = R.started && e.t <= R.now + 1e-9;
      e.el.classList.toggle('fut', !vis);
      if (vis) k++;
    }
    R.head.style.left = (LW + R.now * R.px) + 'px';
    R.head.style.display = R.started ? '' : 'none';
    R.lanes.forEach((ln) => {
      const on = R.started && ln.start <= R.now;
      ln.el.style.opacity = on ? 1 : 0.55;
      if (ln.spanEl) ln.spanEl.style.width = on ? Math.max(4, (Math.min(R.now, ln.end) - ln.start) * R.px) + 'px' : '0';
    });
    R.shown = k;
    renderStages();
    const counts = [0, 0];
    R.events.slice(0, k).forEach((e) => { if (e.p.kind === 'tool') counts[0]++; if (e.p.kind === 'llm' || e.p.kind === 'step') counts[1]++; });
    const agents = R.lanes.filter((l) => l.kind !== 'ctl' && l.key !== 'text' && R.started && l.start <= R.now).length;
    $('#counter').textContent = R.started ? `${counts[0]} tool calls · ${agents} agent${agents === 1 ? '' : 's'} · ${fmtT(R.now)}` : '';
  }

  function advance(anim) {
    while (R.shown < R.events.length && R.events[R.shown].t <= R.now) {
      const e = R.events[R.shown++];
      e.el.classList.remove('fut');
      if (anim) { e.el.classList.remove('pop'); void e.el.offsetWidth; e.el.classList.add('pop'); }
      if (e.p.files && e.p.files.length) touch(e.p.files, anim);
      if (e.type !== 'bar' || !R.cur) R.cur = e;
    }
    paint(anim);
    renderTray();
    if (!R.done) renderWorking();
  }

  /* ======================================================== stages */
  function renderStages() {
    const box = $('#stages'), q = R.q;
    const has = new Set(R.events.map((e) => e.stage));
    const lastDone = new Set(), seen = new Set();
    R.events.forEach((e) => { if (R.started && e.t <= R.now) seen.add(e.stage); });
    const curStage = R.done ? null : (R.cur && R.started ? R.cur.stage : null);
    const val = {
      index: (R.pre.find((p) => p.kind === 'question') || {}).label,
      route: (R.events.find((e) => e.p.label && e.p.label.startsWith('route')) || { p: {} }).p.label?.replace('route: ', ''),
      plan: (R.events.find((e) => e.p.label && e.p.label.startsWith('plan')) || { p: {} }).p.label?.replace('plan: ', ''),
      tasks: R.lanes.filter((l) => l.kind === 'task').length || '',
      draft: (() => { const n = R.lanes.find((l) => l.key === 'main')?.items.filter((p) => p.kind === 'agent').length || 0; return n > 1 ? `${n} rounds` : ''; })(),
      verify: (() => { const st = q.omni.statuses || {}, n = q.omni.claims.length; return n ? `${st.verified || 0}/${n} ✓` : ''; })(),
      answer: fmtT(R.T),
    };
    const kids = [];
    STAGES.forEach(([k, label, ic], i) => {
      let cls = 'stage';
      if (k === 'index') cls += R.started ? ' done' : '';
      else if (!has.has(k)) cls += ' skip';
      else if (k === curStage) cls += ' active';
      else if (seen.has(k) || R.done) cls += ' done';
      if (i) kids.push(h('span', { class: 'sep' + (cls.includes('done') || cls.includes('active') ? ' done' : '') }));
      const b = h('button', { class: cls, html: `<span class="sc">${icon(ic)}</span>`, onclick: () => openStage(k) }, label, val[k] && !cls.includes('skip') ? h('small', {}, String(val[k])) : null);
      kids.push(b);
    });
    box.replaceChildren(...kids);
  }

  function openStage(k) {
    if (k === 'index') {
      const b = $('#d-body'); b.replaceChildren();
      $('#d-title').textContent = 'Index: done once per folder, before any question';
      const st = R.pre.find((p) => p.kind === 'stage');
      if (st) b.append(blk('', h('div', { class: 't' }, st.detail[0]?.text || st.sub)));
      R.pre.filter((p) => p.kind === 'file').forEach((p) => b.append(blk(p.label, h('div', { class: 't' }, p.detail.map((d) => d.text).join('\n')))));
      if (st) b.append(blk('Result', h('div', { class: 't' }, st.sub)));
      showDrawer(); return;
    }
    const e = R.events.find((x) => x.stage === k && (k !== 'draft' || x.p.kind === 'llm')) || R.events.find((x) => x.stage === k);
    if (k === 'tasks') { const p = R.events.find((x) => x.p.label && x.p.label.startsWith('plan')); if (p) return openDrawer(p.p, 'Plan', p.lane); }
    if (k === 'draft') { const a = R.lanes.find((l) => l.key === 'main'); if (a) return openDrawer(a.items[0], 'Main agent', a); }
    if (e) openDrawer(e.p, e.name, e.lane);
  }

  /* ======================================================== playback */
  const BASE = () => 10 + 10 * Math.min(1, R.T / 300);  // seconds of wall time for the whole run at 1×
  function play() {
    if (R.done) restart();
    R.started = true; R.playing = true; R.last = performance.now();
    renderRun(); renderWorking(); paint(false);
    const loop = () => {
      if (!R.playing) return;
      const t = performance.now(), dt = (t - R.last) / 1000; R.last = t;
      R.now = Math.min(R.T, R.now + dt * R.T / BASE() * speed);
      advance(true);
      if (R.now >= R.T) { finish(); return; }
      R.raf = requestAnimationFrame(loop);
    };
    R.raf = requestAnimationFrame(loop);
  }
  function pause() { R.playing = false; cancelAnimationFrame(R.raf); renderRun(); }
  function toggle() { if (R.playing) pause(); else play(); }
  function restart() {
    pause();
    R.now = 0; R.shown = 0; R.done = false; R.cur = null; R.touched = new Map(); R.started = false;
    renderFiles(); drawTimeline(); renderAnswer(); renderRun();
  }
  function seek(t) {
    pause();
    R.started = true; R.now = t; R.shown = 0; R.done = false; R.cur = null; R.touched = new Map();
    renderFiles();
    R.events.forEach((e) => e.el.classList.add('fut'));
    advance(false);
    if (t >= R.T - 1e-6) finish(); else { renderWorking(); renderRun(); }
  }
  function finish() {
    pause();
    R.started = true;
    if (R.shown < R.events.length) { R.now = R.T; advance(false); }
    R.now = R.T; R.done = true; R.cur = null;
    paint(false); renderAnswer(); renderRun();
  }
  function renderRun() {
    const b = $('#run');
    b.innerHTML = R.playing ? icon('pause') + 'Pause' : R.done ? icon('restart') + 'Replay' : R.started ? icon('play') + 'Resume' : icon('play') + 'Run';
  }

  /* ======================================================== answer */
  function renderWorking() {
    const a = $('#abody');
    const e = R.cur;
    const now = e ? h('div', { class: 'now' }, h('span', { class: 'nb c-' + (e.cls || 'step'), html: icon(e.ic || 'llm') }),
      h('div', {}, h('b', {}, `${e.lane.label} · ${e.name}`), h('span', {}, cut(e.p.sub || '', 200)))) : null;
    a.replaceChildren(h('div', { class: 'working' }, h('span', { class: 'dots' }, h('i'), h('i'), h('i')), `Working · ${R.shown} of ${R.events.length} steps`),
      now, h('div', { class: 'skel', style: 'width:92%' }), h('div', { class: 'skel', style: 'width:78%' }), h('div', { class: 'skel', style: 'width:60%' }));
    $('#astat').replaceChildren();
  }

  function renderAnswer() {
    const a = $('#abody'), q = R.q, o = q.omni;
    $('#astat').replaceChildren();
    if (!R.done) {
      a.replaceChildren(h('div', { class: 'empty' },
        h('button', { class: 'big', html: icon('play'), 'aria-label': 'Run', onclick: play }),
        h('b', { style: 'color:var(--ink)' }, 'Replay how OmniRAG answered'),
        h('span', {}, 'Watch which files it reads, which agents it starts, and how every number is checked before the answer is shown.'),
        h('div', { class: 'facts' },
          h('div', {}, h('strong', {}, fmtT(R.T)), h('span', {}, 'on one local GPU')),
          h('div', {}, h('strong', {}, String(R.lanes.filter((l) => l.kind === 'task' || l.kind === 'check' && l.key !== 'text').length + 1)), h('span', {}, 'agents')),
          h('div', {}, h('strong', {}, String(R.events.filter((e) => e.p.kind === 'tool').length)), h('span', {}, 'tool calls')))));
      return;
    }
    // status chips
    const st = o.statuses || {};
    Object.entries(STATUS).forEach(([k, w]) => {
      if (!st[k]) return;
      const c = k === 'verified' ? 'ok' : k === 'removed' ? 'bad' : 'na';
      $('#astat').append(h('span', { class: 'verd ' + c, html: k === 'verified' ? icon('check') : '' }, `${st[k]} ${w}`));
    });
    // sources
    const cited = new Set();
    o.claims.forEach((c) => c.ev.forEach((id) => (o.evidence[id]?.files || []).forEach((f) => cited.add(f))));
    const srcIds = (cited.size ? [...cited] : o.files).filter((id) => fileById(id));
    const srcs = h('div', { class: 'srcs' }, srcIds.map((id) => {
      const f = fileById(id), b = h('button', { class: 'src', 'data-id': id, html: fileIcon(f, 18), onclick: () => openInspector(id) }, h('span', {}, base(f.path)));
      hoverFile(b, f);
      return b;
    }));
    // claims with numbered citations
    const num = {}; let n = 0;
    o.claims.forEach((c) => c.ev.forEach((id) => { if (!(id in num)) num[id] = ++n; }));
    const list = h('ol', { class: 'claims' }, o.claims.map((c) => {
      const li = h('li', { class: 'claim st-' + c.status + (c === o.claims[0] ? ' lead' : ''), 'data-ev': c.ev.join(' ') },
        h('span', { class: 'dot', title: STATUS[c.status] || c.status, html: c.status === 'verified' || c.status === 'revised' ? icon('check') : c.status === 'removed' ? icon('x') : '' }));
      const body = h('div', { class: 'ctext', html: md(c.text) });
      [...new Set(c.ev)].forEach((id) => {
        const b = h('button', { class: 'cite', 'data-ev': id, onclick: (ev) => { ev.stopPropagation(); openEvidence(id); } }, String(num[id]));
        b.onmouseenter = (ev) => { tip(ev, evidenceTip(id)); focus({ ev: [id], files: o.evidence[id]?.files }); };
        b.onmouseleave = () => { untip(); unfocus(); };
        body.append(b);
      });
      li.append(body);
      li.onmouseenter = () => focus({ ev: c.ev, files: c.ev.flatMap((id) => o.evidence[id]?.files || []) });
      li.onmouseleave = unfocus;
      return li;
    }));
    const kids = [];
    if (srcIds.length) kids.push(srcs);
    if (o.claims.length) kids.push(list); else kids.push(h('div', { class: 'plain', html: md(o.answer) }));
    const present = Object.keys(STATUS).filter((k) => st[k]);
    if (present.length) kids.push(h('div', { class: 'legend' }, present.map((k) => h('span', {}, h('i', { style: `background:${{ verified: 'var(--good)', revised: 'var(--warn)', removed: 'var(--bad)' }[k] || 'transparent'};${k === 'unchecked' || k === 'failed_kept' ? 'border:2px solid var(--none)' : ''}` }), STATUS[k]))));
    kids.push(compare(q));
    a.replaceChildren(...kids);
  }

  function verdict(b) {
    if (!b) return h('span', { class: 'verd na' }, 'not run');
    if (b.status) return h('span', { class: 'verd na', title: b.status }, /too large/.test(b.status) ? 'too large' : /read|import/.test(b.status) ? 'can’t read files' : 'can’t run');
    return h('span', { class: 'verd ' + (b.correct ? 'ok' : 'bad'), html: icon(b.correct ? 'check' : 'x') }, b.correct ? 'correct' : 'wrong');
  }
  function compare(q) {
    const box = h('div', { class: 'vs' }), more = h('div');
    const sys = (name, desc, b, key) => {
      const c = h('button', { class: 'sys', onclick: () => {
        const on = c.classList.contains('on');
        box.querySelectorAll('.sys').forEach((x) => x.classList.remove('on'));
        if (on || !b) { more.replaceChildren(); return; }
        c.classList.add('on');
        more.replaceChildren(h('div', { class: 'bans', html: b.status && !b.answer ? esc(`Could not run: ${b.status}.`) : md(b.answer || '') }));
      } }, h('span', { class: 'n' }, name, verdict(b)), h('span', { class: 'd' }, desc));
      if (key === 'omni') c.onclick = null;
      return c;
    };
    const o = q.omni;
    box.append(h('div', { class: 'gold' }, 'Correct answer: ', h('b', {}, String(q.gold))),
      h('div', { class: 'vs-row' },
        sys('OmniRAG', `local Qwen3.6 · ${fmtT(o.latency)}`, { correct: o.correct }, 'omni'),
        sys('Full read', `Claude Haiku 5.5 · all files in one prompt${q.haiku?.latency ? ' · ' + fmtT(q.haiku.latency) : ''}`, q.haiku),
        sys('RAGFlow', `local RAG · same Qwen3.6 · top-6 chunks${q.ragflow?.latency ? ' · ' + fmtT(q.ragflow.latency) : ''}`, q.ragflow)),
      more);
    return box;
  }

  function evidenceTip(id) {
    const e = R.q.omni.evidence[id];
    if (!e) return `<b>${esc(id)}</b><span class="m">not recorded</span>`;
    const src = (e.files || []).map((f) => fileById(f)).filter(Boolean).map((f) => base(f.path)).join(', ');
    if (e.kind === 'sql' || e.cols) {
      const cols = (e.cols || []).slice(0, 5), rows = (e.rows || []).slice(0, 5);
      const tbl = `<div class="tblwrap"><table><tr>${cols.map((c) => `<th>${esc(c)}</th>`).join('')}</tr>${rows.map((r) => `<tr>${r.slice(0, 5).map((v) => `<td>${esc(v ?? '')}</td>`).join('')}</tr>`).join('')}</table></div>`;
      return `<b>SQL result · ${e.n ?? rows.length} row${e.n === 1 ? '' : 's'}</b><span class="m">${src ? 'from ' + esc(src) : ''}</span>${tbl}`;
    }
    if (e.kind === 'calc') return `<b>Calculation</b><pre>${esc(e.text)}</pre>`;
    if (e.kind === 'chunk') return `<b>Passage</b><span class="m">${esc(base(e.file || ''))}${e.where ? ' · ' + esc(e.where) : ''}</span><div>“${esc(cut(e.text, 320))}”</div>`;
    return `<b>${esc(e.kind)}</b><pre>${esc(cut(e.text, 400))}</pre>`;
  }

  /* ======================================================== linked highlighting */
  function focus({ files = [], ev = [], pills = [], byFiles = false }) {
    const F = new Set(files || []), E = new Set(ev || []), P = new Set(pills || []);
    if (R.started) {
      R.events.forEach((e) => {
        const hit = P.has(e.p.id) || (e.p.ev || []).some((x) => E.has(x)) || (byFiles && (e.p.files || []).some((x) => F.has(x)));
        e.el.classList.toggle('hl', hit);
      });
      $('#tl').classList.add('hl-mode');
    }
    if (F.size) {
      document.querySelectorAll('#grid .tile').forEach((t) => t.classList.toggle('hl', F.has(t.dataset.id)));
      $('#grid').classList.add('hl-mode');
      const first = $('#grid .tile.hl');  // bring the file into view (Markdown files sit low in a big folder)
      if (first) first.scrollIntoView({ block: 'nearest', behavior: 'smooth' });
      document.querySelectorAll('.src').forEach((s) => s.classList.toggle('hl', F.has(s.dataset.id)));
    }
    document.querySelectorAll('.claim').forEach((c) => c.classList.toggle('hl', c.dataset.ev.split(' ').some((x) => E.has(x))));
    document.querySelectorAll('.cite').forEach((c) => c.classList.toggle('hl', E.has(c.dataset.ev)));
  }
  function unfocus() {
    document.querySelectorAll('.hl').forEach((x) => x.classList.remove('hl'));
    document.querySelectorAll('.hl-mode').forEach((x) => x.classList.remove('hl-mode'));
  }

  /* ======================================================== tooltip */
  function tip(ev, html) {
    const t = $('#tip'); t.innerHTML = html; t.classList.add('show');
    const r = ev.currentTarget.getBoundingClientRect(), w = t.offsetWidth, hgt = t.offsetHeight;
    let x = Math.min(window.innerWidth - w - 8, Math.max(8, r.left + r.width / 2 - w / 2));
    let y = r.top - hgt - 8; if (y < 8) y = r.bottom + 8;
    t.style.left = x + 'px'; t.style.top = y + 'px';
  }
  function untip() { $('#tip').classList.remove('show'); }

  /* ======================================================== details: drawer and file inspector */
  function table(cols, rows, max = 12) {
    return h('div', { class: 'tblwrap' }, h('table', {}, h('tr', {}, cols.map((c) => h('th', {}, String(c)))),
      (rows || []).slice(0, max).map((r) => h('tr', {}, r.map((c) => h('td', { title: c == null ? '' : String(c) }, c == null ? '' : String(c)))))));
  }
  function blk(title, content) { return cell('info', title, content); }
  function showDrawer() { untip(); $('#drawer').classList.add('open'); $('#drawer').setAttribute('aria-hidden', 'false'); }
  function closeDrawer() { $('#drawer').classList.remove('open'); $('#drawer').setAttribute('aria-hidden', 'true'); }
  /* A detail section: a cell whose coloured tag says where its content comes from. */
  const ROLES = {
    input: ['Given to it', 'agent'], think: ['Model reasoning', 'llm'], call: ['Tool call', 'code'],
    data: ['Read from the files', 'table'], tool: ['Computed by the tool', 'calc'], model: ['Model output', 'llm'], check: ['System check', 'shield'], info: ['', 'read'],
  };
  function cell(role, title, content, extra, style) {
    const [tag, ic] = ROLES[role] || ROLES.info;
    return h('section', { class: 'cell r-' + role, style },
      tag || title || extra ? h('header', {}, tag ? h('span', { class: 'tag', html: icon(ic) }, tag) : null, title ? h('b', {}, title) : null, extra ? h('span', { class: 'x' }, extra) : null) : null,
      h('div', { class: 'cbody' }, content));
  }
  function fileChip(id, size) {
    const f = fileById(id);
    if (!f) return h('span', { class: 'fchipb' }, h('span', {}, id));
    const b = h('button', { class: 'fchipb', html: fileIcon(f, size || 20), onclick: () => openInspector(id) }, h('span', {}, base(f.path)));
    hoverFile(b, f);
    return b;
  }
  function fileLinks(ids) { return h('div', { class: 'fchips' }, (ids || []).filter((id) => fileById(id)).map((id) => fileChip(id))); }

  const citedIds = () => new Set(R.q.omni.claims.flatMap((c) => c.ev));
  const KIND = { text: 'text', table_text: 'table', image_caption: 'image caption', ocr: 'OCR', memory: 'memory' };

  /** Search hits as the model received them: one block per passage, headed by its file icon. */
  function passages(code) {
    const parts = code.split(/\n\n(?=\[(?:chunk|page|sec|img|row):)/);
    const head = parts.shift();
    const cited = citedIds();
    const list = parts.map((pt) => {
      const nl = pt.indexOf('\n'), first = nl < 0 ? pt : pt.slice(0, nl), body = nl < 0 ? '' : pt.slice(nl + 1);
      const m = first.match(/^\[([^\]]+)\]\s*(.*)$/), id = m ? m[1] : '';
      let loc = m ? m[2] : first;
      const again = /^\(already returned/.test(loc);
      const km = loc.match(/\(([a-z_]+)\)\s*$/), kind = km ? km[1] : '';
      if (km) loc = loc.slice(0, km.index).trim();
      return { id, sid: id.split(':')[1], loc, kind, body, again };
    });
    const nodes = list.map((x) => {
      const f = fileById(x.sid);
      const fb = f ? h('button', { class: 'fbtn', html: fileIcon(f, 22), onclick: () => openInspector(f.id) }) : null;
      if (fb) hoverFile(fb, f);
      const [path, ...rest] = (x.again ? (f ? f.path : x.sid) : x.loc).split(', ');
      const loc = h('span', { class: 'loc' }, h('b', {}, base(path || '')), rest.length ? ' · ' + rest.join(', ').replace(/^section /, '') : '');
      const badge = x.again ? h('span', { class: 'kb' }, 'seen before') : cited.has(x.id) ? h('span', { class: 'kb cited' }, 'cited in answer') : x.kind ? h('span', { class: 'kb' }, KIND[x.kind] || x.kind) : null;
      const box = h('div', { class: 'psg' + (x.again ? ' again' : '') }, h('header', {}, fb, loc, badge), x.again ? null : h('div', { class: 'ptxt' }, x.body));
      if (f) { box.onmouseenter = () => focus({ files: [f.id], ev: [x.id] }); box.onmouseleave = unfocus; }
      return box;
    });
    const files = new Set(list.map((x) => x.sid));
    return { title: `${list.length} passage${list.length === 1 ? '' : 's'} from ${files.size} file${files.size === 1 ? '' : 's'}`, node: h('div', {}, nodes), head };
  }
  /** An SQL result as the model received it (markdown table + row count + lineage) as a real table. */
  function sqlResult(code, p) {
    const lines = code.split('\n'), tl = lines.filter((l) => /^\|/.test(l));
    const cells = (l) => l.replace(/^\|\s?|\s?\|$/g, '').split(' | ').map((x) => x.trim());
    const other = lines.filter((l) => !/^\|/.test(l) && l.trim() && !/^evidence:/.test(l));
    const rowsLine = other.find((l) => /^rows:/.test(l)) || '', lin = other.find((l) => /^lineage:/.test(l)) || '';
    const n = (rowsLine.match(/rows:\s*([\d,]+)/) || [])[1];
    const kids = [];
    if (tl.length >= 2) kids.push(table(cells(tl[0]), tl.slice(2).map(cells), 40));
    else kids.push(h('pre', {}, code));
    const foot = h('div', { class: 'foot' });
    if (lin) foot.append(h('span', {}, 'Rows come from ' + lin.replace(/^lineage:\s*/, '') + ' in'), ...(p.files || []).map((id) => fileChip(id, 18)));
    else if (p.files && p.files.length) foot.append(h('span', {}, 'From'), ...p.files.map((id) => fileChip(id, 18)));
    const err = other.filter((l) => !/^rows:|^lineage:/.test(l));
    if (err.length) kids.push(h('div', { class: 'foot' }, err.join(' ')));
    kids.push(foot);
    return { title: n ? `${n} row${n === '1' ? '' : 's'} returned` : 'Result', node: h('div', {}, kids) };
  }
  function calcResult(code) {
    const rows = code.split('\n').map((l) => l.match(/^\[(calc:[^\]]+)\]\s*([^=]+?)\s*=\s*(.+?)\s*=\s*([^=]+)$/)).filter(Boolean).map((m) => [m[2], m[3], m[4]]);
    return rows.length ? { title: `${rows.length} value${rows.length === 1 ? '' : 's'} computed`, node: table(['name', 'expression', 'result'], rows, 60) } : { title: 'Result', node: h('pre', {}, code) };
  }

  /** Map one recorded detail section to (role, title). */
  function sectionOf(p, x) {
    const H = x.h || '';
    if (/^Model call/.test(H)) return null;
    if (/reasoning/i.test(H)) return ['think', p.kind === 'tool' ? 'Why it makes this call' : 'Its reasoning'];
    if (H === 'Text') return ['model', { draft: 'The draft it writes', result: 'The numbers it reports', findings: 'The findings it writes' }[p.label] || 'What it writes'];
    if (/^Goal$/.test(H)) return ['input', 'Its task'];
    if (/Claim as the verifier sees it/.test(H)) return ['input', 'The claim, numbers hidden'];
    if (/^Statement$/.test(H)) return ['input', 'The statement checked'];
    if (/^Question$/.test(H)) return ['input', 'Question'];
    if (/^SQL$/.test(H)) return ['call', 'run_sql'];
    if (/^Expressions$/.test(H)) return ['call', 'calculate'];
    if (/Result returned/.test(H)) return ['data', 'Result'];
    if (/Quote found/.test(H)) return ['data', 'Quote found in the evidence'];
    if (/Recomputed vs draft/.test(H)) return ['check', 'Recomputed vs draft'];
    if (/Draft it wrote|Findings it returned|Router decision|^Plan|^Verdict|^Reason$|^Answer$|Every sentence/.test(H)) return ['model', H.replace(/\s*\(.*\)$/, '')];
    return ['info', H];
  }
  const RANK = { input: 0, think: 1, call: 2, data: 3, tool: 3, check: 4, model: 5, info: 6 };
  const TOOLFN = { search: 'search', card: 'read_source_card', read: 'read_source', SQL: 'run_sql', calc: 'calculate' };
  const TOOLC = { search: 'var(--t-search)', card: 'var(--t-card)', read: 'var(--t-read)', SQL: 'var(--t-sql)', calc: 'var(--t-calc)' };

  function openDrawer(p, name, lane) {
    $('#d-title').textContent = name || p.label;
    const b = $('#d-body'); b.replaceChildren();
    // header line: which agent, when, which model call
    const call = (p.detail || []).find((d) => /^Model call/.test(d.h || ''));
    b.append(h('div', { class: 'dmeta' },
      lane ? h('span', { class: 'lchip lk-' + lane.kind, html: icon(lane.ic) }, lane.label) : null,
      p.t != null ? h('span', { class: 'm' }, `at +${fmtT(p.t)}` + (p.dur > 0.5 ? ` · takes ${fmtT(p.dur)}` : '')) : null,
      call ? h('span', { class: 'm', title: 'The model call that produced this step' }, call.text.replace(/^role \w+ · /, 'Qwen3.6 · ')) : null));
    const cells = [];
    const isTool = p.kind === 'tool';
    // the call itself when the record has no code block for it (search, card, read)
    if (isTool && !(p.detail || []).some((d) => /^SQL$|^Expressions$/.test(d.h || ''))) {
      let body;
      if (p.label === 'search') body = h('div', { class: 'qline' }, h('q', {}, (p.sub.match(/“(.*)”/) || [0, p.sub])[1]));
      else if (p.label === 'card' || p.label === 'read') body = p.files && p.files.length ? fileLinks(p.files) : h('div', {}, clean(p.sub));
      else body = h('div', {}, clean(p.sub));
      cells.push({ r: 'call', el: cell('call', TOOLFN[p.label] || p.label, body, null, `--rc:${TOOLC[p.label] || 'var(--t-read)'}`) });
    } else if (!isTool && p.sub && !(p.detail || []).some((d) => d.text === p.sub)) {
      cells.push({ r: 'info', el: cell('info', '', h('div', { style: 'white-space:pre-wrap' }, clean(p.sub))) });
    }
    for (const x of p.detail || []) {
      const sec = sectionOf(p, x);
      if (!sec) continue;
      let [role, title] = sec, extra = null, content;
      if (role === 'data' && p.label === 'calc') role = 'tool';
      if ((role === 'data' || role === 'tool') && x.code != null && isTool) {
        const r = p.label === 'search' ? passages(x.code) : p.label === 'SQL' ? sqlResult(x.code, p) : p.label === 'calc' ? calcResult(x.code) : null;
        if (r) { title = r.title; content = r.node; }
        else if (p.label === 'card') { title = 'Source card'; extra = 'guidance for the agent, not citable'; content = h('pre', {}, x.code.replace(/^source card for [^\n]*\n/, '')); }
        else content = h('pre', {}, x.code);
      } else {
        content = h('div');
        if (x.text != null) content.append(h('div', { style: 'white-space:pre-wrap' }, role === 'model' || role === 'think' ? clean(x.text) : x.text));
        if (x.code != null) content.append(h('pre', {}, x.code));
        if (x.img) content.append(h('img', { src: x.img }));
        if (x.cols) content.append(table(x.cols, x.rows, 40));
      }
      const style = role === 'call' ? `--rc:${TOOLC[p.label] || 'var(--t-read)'}` : null;
      cells.push({ r: role, el: cell(role, title, content, extra, style) });
    }
    if (!isTool && p.files && p.files.length) cells.push({ r: 'data', el: cell('data', 'Files behind it', fileLinks(p.files)) });
    cells.sort((a, c) => RANK[a.r] - RANK[c.r]);
    const present = [...new Set(cells.map((c) => c.r))].filter((r) => ROLES[r][0]);
    const rc = (r) => (r === 'call' ? TOOLC[p.label] || 'var(--t-read)' : r === 'tool' ? 'var(--t-calc)' : `var(--r-${r})`);
    if (present.length > 1) b.append(h('div', { class: 'rolekey' }, present.map((r) => h('span', {}, h('i', { style: `background:${rc(r)}` }), ROLES[r][0]))));
    cells.forEach((c) => b.append(c.el));
    showDrawer();
  }

  function openEvidence(id) {
    const e = R.q.omni.evidence[id];
    $('#d-title').textContent = 'Evidence ' + id;
    const b = $('#d-body'); b.replaceChildren();
    if (!e) b.append(h('div', { class: 'muted' }, 'not recorded'));
    else {
      if (e.sql) b.append(cell('call', 'run_sql', h('pre', {}, e.sql), null, '--rc:var(--t-sql)'));
      if (e.cols) {
        const lin = Object.entries(e.lineage || {}).map(([t, k]) => `${k} row${k === 1 ? '' : 's'} of ${t}`).join(', ');
        b.append(cell('data', `${e.n} row${e.n === 1 ? '' : 's'} returned`, h('div', {}, table(e.cols, e.rows, 25),
          lin ? h('div', { class: 'foot' }, 'Rows come from ' + lin + ' in', ...(e.files || []).map((id) => fileChip(id, 18))) : null)));
      }
      if (e.kind === 'chunk') b.append(cell('data', 'Passage', h('div', {}, h('div', { class: 'foot', style: 'margin:0 0 8px' }, ...(e.files || []).map((id) => fileChip(id, 18)), e.where ? h('span', {}, e.where) : null), h('div', { style: 'white-space:pre-wrap' }, e.text))));
      else if (e.text) b.append(cell(e.kind === 'calc' ? 'tool' : 'data', e.kind === 'calc' ? 'Calculation' : 'Content', h('pre', {}, e.text)));
      if (e.files && e.files.length && e.kind !== 'chunk' && !e.cols) b.append(cell('data', 'Source files', fileLinks(e.files)));
      const by = R.events.filter((x) => (x.p.ev || []).includes(id));
      if (by.length) b.append(blk('Produced by', h('div', {}, by.map((x) => h('button', { class: 'linkish', onclick: () => openDrawer(x.p, x.name, x.lane) }, `${x.lane.label} · ${x.name} · +${fmtT(x.t)}`)))));
    }
    showDrawer();
  }

  function outputsOf(f) {
    const out = [];
    if (f.tables && f.tables.length) out.push({ k: 'tables', n: f.tables.length, label: f.tables.length > 1 ? 'SQL tables' : 'SQL table', ic: 'table', c: 'sql',
      sub: `${f.tables.reduce((a, t) => a + (t.n || 0), 0).toLocaleString()} rows` });
    if (f.chunks) out.push({ k: 'chunks', n: f.chunks.n, label: f.chunks.n > 1 ? 'text chunks' : 'text chunk', ic: 'chunks', c: 'search', sub: 'BM25 + embeddings' });
    if (f.vision) out.push({ k: 'vision', n: 1, label: 'vision read-out', ic: 'eye', c: 'step', sub: f.vision.table ? 'chart → table' : 'caption + OCR' });
    if (f.card) out.push({ k: 'card', n: 1, label: 'source card', ic: 'card', c: 'card', sub: 'what the agent sees first' });
    if (f.parsergen) {
      const P = S().parsers[f.parsergen.hash];
      out.push({ k: 'parser', n: P ? `${P.checks.filter((c) => c.passed).length}/${P.checks.length}` : '✓', label: 'checks passed', ic: 'code', c: 'calc',
        sub: f.parsergen.outcome === 'generated' ? 'parser written at ingest' : 'parser reused' });
    }
    return out;
  }

  function openInspector(fid) {
    const f = fileById(fid); if (!f) return;
    untip();
    $('#ins-icon').innerHTML = fileIcon(f, 34);
    $('#ins-title').textContent = base(f.path);
    const reader = f.parsergen ? (f.parsergen.outcome === 'generated' ? 'parser written by OmniRAG' : 'parser reused') : 'built-in reader';
    $('#ins-meta').textContent = `${f.path} · ${kb(f.size)}`;
    $('#ins-arrow').innerHTML = icon('arrow') + `<span class="small muted" style="writing-mode:vertical-rl;transform:rotate(180deg)">${esc(reader)}</span>`;
    const O = $('#ins-orig'); O.replaceChildren();
    const pv = f.preview || { kind: 'text', text: '(no preview)' };
    if (pv.note) O.append(h('div', { class: 'muted small', style: 'margin-bottom:6px' }, pv.note));
    if (pv.kind === 'image') O.append(h('img', { class: 'orig-img', src: pv.img, alt: f.path }));
    else if (pv.kind === 'table') { O.append(table(pv.cols, pv.rows, 13)); if (pv.more) O.append(h('div', { class: 'muted small' }, `… ${pv.more.toLocaleString()} more rows`)); }
    else if (pv.kind === 'db') pv.tables.forEach((t) => O.append(h('div', { class: 'tname' }, `${t.name} · ${t.n.toLocaleString()} rows`), table(t.cols, t.rows, 6)));
    else O.append(h('pre', { style: 'max-height:60vh' }, pv.text));
    const outs = outputsOf(f), D = $('#ins-detail');
    const show = (k) => {
      document.querySelectorAll('#ins-outs .out').forEach((b) => b.classList.toggle('on', b.dataset.k === k));
      D.replaceChildren(...detailOf(f, k));
    };
    $('#ins-outs').replaceChildren(...outs.map((o) => h('button', { class: 'out', 'data-k': o.k, onclick: () => show(o.k) },
      h('span', { class: 'oi c-' + o.c, html: icon(o.ic) }), h('div', {}, h('b', {}, String(o.n)), h('span', {}, o.label)))));
    if (outs.length) show(outs[0].k); else D.replaceChildren(h('div', { class: 'muted' }, 'nothing extracted'));
    $('#inspector').classList.add('open'); $('#inspector').setAttribute('aria-hidden', 'false');
  }
  function detailOf(f, k) {
    if (k === 'tables') return f.tables.map((t) => h('div', {}, h('div', { class: 'tname' }, `${t.name} · ${t.n.toLocaleString()} rows · ${t.origin}`), table(t.cols, t.rows, 8)));
    if (k === 'chunks') return f.chunks.sample.map((c) => blk(c.kind.replace('_', ' '), h('div', { class: 't', style: 'font-size:13px' }, c.text)))
      .concat(f.chunks.n > f.chunks.sample.length ? [h('div', { class: 'muted small' }, `+ ${f.chunks.n - f.chunks.sample.length} more`)] : []);
    if (k === 'card') return [h('pre', { style: 'max-height:55vh' }, f.card)];
    if (k === 'vision') {
      const out = [blk('Caption', h('div', { style: 'font-size:13px' }, f.vision.caption || ''))];
      if (f.vision.table) out.push(blk('Table read from the image → SQL', table(f.vision.table.columns, f.vision.table.rows, 30)));
      if (f.vision.ocr) out.push(blk('OCR text', h('pre', {}, f.vision.ocr)));
      return out;
    }
    if (k === 'parser') {
      const P = S().parsers[f.parsergen.hash];
      const out = [h('div', { class: 'small muted', style: 'margin-bottom:8px' }, f.parsergen.outcome === 'generated'
        ? `No built-in reader for this format. OmniRAG wrote this parser, ran it on the full file in a sandbox and checked the output against the file (${P ? P.attempts : '?'} attempt${P && P.attempts === 1 ? '' : 's'}).`
        : 'Reused: the parser written for a file of the same shape ran again and passed the same checks.')];
      if (P) {
        out.push(blk('Checks', h('ul', { class: 'checks' }, P.checks.map((c) => h('li', { class: c.passed ? '' : 'bad', title: c.detail, html: icon(c.passed ? 'check' : 'x') }, c.name)))));
        out.push(blk(`parser.py · ${P.code.split('\n').length} lines`, h('pre', { class: 'code' }, P.code)));
      }
      return out;
    }
    return [];
  }
  function closeInspector() { $('#inspector').classList.remove('open'); $('#inspector').setAttribute('aria-hidden', 'true'); }

  /* ======================================================== wiring */
  function selectQuestion() {
    if (R) pause();
    R = model(Q());
    fmtFilter = null;
    renderSpaces(); renderChips(); renderFiles(); drawTimeline(); renderAnswer(); renderRun();
    closeDrawer();
  }

  $('#ask-ic').innerHTML = icon('search');
  document.querySelectorAll('h2[data-ic]').forEach((e) => e.insertAdjacentHTML('afterbegin', icon(e.dataset.ic)));
  $('#theme').innerHTML = icon('sun');
  $('#restart').innerHTML = icon('restart');
  $('#skip').innerHTML = icon('skip');
  $('#ins-close').innerHTML = icon('close');
  $('#d-close').innerHTML = icon('close');
  $('#speed').replaceChildren(...[0.5, 1, 2, 4].map((s) => h('button', { class: s === speed ? 'on' : '', onclick: (e) => {
    speed = s; document.querySelectorAll('#speed button').forEach((b) => b.classList.toggle('on', b === e.currentTarget)); } }, s + '×')));
  $('#run').onclick = toggle;
  $('#restart').onclick = () => { restart(); play(); };
  $('#skip').onclick = finish;
  $('#theme').onclick = () => { const r = document.documentElement; const dark = r.dataset.theme ? r.dataset.theme === 'dark' : matchMedia('(prefers-color-scheme: dark)').matches; r.dataset.theme = dark ? 'light' : 'dark'; };
  $('#d-close').onclick = closeDrawer;
  $('#ins-close').onclick = closeInspector;
  $('#inspector').onclick = (e) => { if (e.target.id === 'inspector') closeInspector(); };
  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape') { closeDrawer(); closeInspector(); }
    else if (e.key === ' ' && !/INPUT|TEXTAREA|BUTTON/.test(e.target.tagName)) { e.preventDefault(); toggle(); }
  });
  let rz; window.addEventListener('resize', () => { clearTimeout(rz); rz = setTimeout(() => { const t = R.now, st = R.started, d = R.done; drawTimeline(); if (d) finish(); else if (st) seek(t); }, 150); });

  if (!ORDER.length) { document.body.append(h('p', { class: 'empty' }, 'No data: run uv run python playground/build.py --stage DIR')); return; }
  selectQuestion();
})();
