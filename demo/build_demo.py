"""Poster demo: one question, three systems, replayed from the recorded runs as flowcharts.

Builds demo/omnirag_demo.html, one self-contained page (no server, no network). For two test questions it replays what
Claude Haiku 5.5 full read, RAGFlow and OmniRAG did, each drawn as a flowchart of pills: preprocessing of the corpus,
every model call, sub-agent and tool call, where the work forks into parallel lanes and merges again, then the answer
and whether it was right. Clicking a pill shows its recorded inputs and outputs.

Nothing is re-run. The inputs are copied into demo/inputs/ (runs/ and data/ are not in git):
  OmniRAG    trace_<q>.jsonl (the question's spans, cut from runs/<label>/omnirag/<rep>/trace.jsonl), omnirag_<q>.json
             (the saved result), the corpus index as index_meta.json (files, SQL tables, chunk counts, source cards) and
             the vision cache
  full read  fullread_<q>.json (runs/<label>/fullread/1/<qid>.json) and fullread_prompt_<q>.json (the structure of the
             recorded prompt: chars per file, where the evidence sits)
  RAGFlow    ragflow_<q>.json (runs/<label>/ragflow/1/<qid>.json: rejected files, retrieved chunks, raw answer)
  grading    analysis/<label>/raw.json (judge verdicts) and eval/gold/*.jsonl, both tracked
The "stated steps" of the two baselines are read off their own answers (they make no tool calls); each one quotes or
paraphrases what the answer says and is checked against the corpus.

Samples: OOLONG bench_oolong_heldout-036 (T8_oolong_omnirag, H_oolong_fullread_haiku, H_oolong_ragflow) and mixed-format
core_hard-02 (F7_core_omnirag rep 2, all three reps correct; F_core_fullread_haiku; F_core_ragflow).

    uv run python demo/build_demo.py
"""
from __future__ import annotations

import base64
import collections
import json
import sqlite3
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
DATA = HERE / 'inputs'


def cut(s, n=1400):
    s = '' if s is None else str(s)
    return s if len(s) <= n else s[:n].rstrip() + ' …'


def num(n):
    return f'{n:,}'


def pl(n, word):
    return f'{n} {word}' + ('' if n == 1 else 's')


def gold_of(qid):
    for f in (REPO / 'eval/gold').glob('*.jsonl'):
        for line in open(f):
            q = json.loads(line)
            if q['id'] == qid:
                return q
    raise KeyError(qid)


def verdict(label, qid, rep=1):
    for r in json.load(open(REPO / f'analysis/{label}/raw.json'))['records']:
        if r['qid'] == qid and str(r.get('rep', 1)) == str(rep):
            return bool(r['correct'])
    raise KeyError((label, qid))


# ------------------------------------------------------------------ flow items
_ids = 0


def pill(label, kind, sub='', detail=None, status=None, dashed=False, t=None, dur=None, llm=0, tool=0, agent=0):
    """One node of a flowchart. kind sets the colour; status ok | bad | warn draws the border; dashed marks a step the
    system only states in its answer (no tool ran)."""
    global _ids
    _ids += 1
    return {'type': 'pill', 'id': f'p{_ids}', 'label': label, 'kind': kind, 'sub': sub, 'detail': detail or [],
            'status': status, 'dashed': dashed, 't': t, 'dur': dur, 'c': [llm, tool, agent]}


def fork(lanes, caption=''):
    """Parallel lanes (lists of items) that start from the previous pill and merge into the next one."""
    lanes = [l for l in lanes if l]
    if len(lanes) == 1:
        return lanes[0]
    return [{'type': 'fork', 'caption': caption, 'lanes': lanes}]


def txt(h, s, n=1400):
    return {'h': h, 'text': cut(s, n)}


def code(h, s, n=1800):
    return {'h': h, 'code': cut(s, n)}


def tbl(h, cols, rows):
    return {'h': h, 'cols': cols, 'rows': rows}


FMT = {'image': 'img', 'sqlite': '.db'}


def fmt_name(f):
    return FMT.get(f, f'.{f}')


# ------------------------------------------------------------------ OmniRAG: preprocessing from the index
READER = {'csv': 'CSV reader → SQL table', 'xlsx': 'Excel reader → one SQL table per sheet',
          'sqlite': 'SQLite reader → every table copied as SQL', 'pdf': 'PDF reader → text chunks; tables → SQL',
          'docx': 'Word reader → text chunks; tables → SQL', 'md': 'Markdown reader → text chunks; tables → SQL',
          'image': 'Vision model (Qwen3.6, read once, cached) → caption + OCR + data table → SQL'}


def index_meta(index_dir: Path) -> dict:
    """Files, SQL tables, chunk counts and source cards of an index. Read from index_meta.json (tracked); written from
    the index's omni.sqlite when that file is present (*.sqlite is gitignored)."""
    out = index_dir / 'index_meta.json'
    db_path = index_dir / 'omni.sqlite'
    if db_path.exists():
        db = sqlite3.connect(db_path)
        meta = {'sources': db.execute('select source_id, relpath, format from sources where current = 1').fetchall(),
                'tables': db.execute('select table_name, source_id, origin, n_rows from tables').fetchall(),
                'chunks': db.execute('select source_id, count(*) from chunks group by source_id').fetchall(),
                'cards': db.execute('select source_id, short, body from cards').fetchall()}
        out.write_text(json.dumps(meta, ensure_ascii=False, indent=0))
    return json.loads(out.read_text())


def corpus_formats(index_dir: Path) -> dict:
    by = collections.Counter(f for _, _, f in index_meta(index_dir)['sources'])
    return dict(sorted(by.items(), key=lambda x: -x[1]))


def omni_preprocess(index_dir: Path, focus: list[str], image):
    meta = index_meta(index_dir)
    src = meta['sources']
    tables = collections.defaultdict(list)
    for t, sid, origin, n in meta['tables']:
        tables[sid].append((t, origin, n))
    chunks = dict(meta['chunks'])
    cards = {s: (short, body) for s, short, body in meta['cards']}
    by_fmt = collections.defaultdict(list)
    for sid, rel, fmt in src:
        by_fmt[fmt].append((sid, rel))
    lanes = []
    for fmt in sorted(by_fmt, key=lambda f: -len(by_fmt[f])):
        files = by_fmt[fmt]
        nt = sum(len(tables[s]) for s, _ in files)
        nc = sum(chunks.get(s, 0) for s, _ in files)
        det = [txt('Reader', READER[fmt]), txt('Output', ', '.join(filter(None, [pl(nt, 'SQL table') if nt else '', pl(nc, 'text chunk') if nc else ''])))]
        if image and fmt == 'image':
            det += [{'h': f'Example: {image[3]}', 'img': image[1]}, txt('What the vision model read (caption)', image[2]['caption'], 600),
                    tbl('… and the data table it extracted (now an SQL table)', image[2]['data_table']['columns'], image[2]['data_table']['rows'])]
        for sid, rel in files:
            if sid in focus:
                det.append(tbl(f'{rel} (used by this question)', ['SQL table', 'from', 'rows'], [[t, o, num(n)] for t, o, n in tables[sid]] or [['–', 'text only', '–']]))
                if sid in cards:
                    det.append(code(f'Source card of {rel} (statistics computed from the data, shown to the agent)', cards[sid][1], 1400))
        key = any(sid in focus for sid, _ in files)
        lanes.append([pill(f'{fmt_name(fmt)}·{len(files)}', 'file', f'{pl(len(files), "file")} · {READER[fmt]}', det, status='key' if key else None)])
    n_tab = sum(len(v) for v in tables.values())
    merge = pill(f'{n_tab} tables · {sum(chunks.values())} chunks', 'stage',
                 f"{pl(n_tab, 'SQL table')}, {pl(sum(chunks.values()), 'text chunk')}, {pl(len(cards), 'source card')} · BM25 + dense index",
                 [txt('What happens', 'Every file goes to a reader chosen by its format. Anything tabular (spreadsheets, database '
                      'tables, tables inside PDFs and Word files, charts read by the vision model) becomes an SQL table, prose '
                      'becomes searchable chunks, and each file gets a source card whose statistics and example queries are '
                      'computed from the data. Done once per folder, before any question.')])
    return fork(lanes, 'read every file by its format') + [merge]


# ------------------------------------------------------------------ OmniRAG: the question's trace as a flowchart
TOOL = {'run_sql': 'SQL', 'read_source_card': 'card', 'read_source': 'read', 'search': 'search', 'calculate': 'calc', 'research': 'research'}


def llm_detail(s):
    i, o, u = s['input'], s['output'] or {}, s.get('usage') or {}
    det = [txt('Model call that chose this step', f"role {i.get('role')} · {num(u.get('prompt_tokens', 0))} tokens in "
               f"({num(u.get('cached_tokens', 0))} cached) · {num(u.get('completion_tokens', 0))} out · {s['latency_s']:.1f} s")]
    if o.get('reasoning'):
        det.append(txt('Its reasoning (excerpt)', o['reasoning'], 700))
    return det


def tool_pill(s, t0, pending):
    i, o = s['input'] or {}, s['output'] or {}
    name = s['name']
    if name == 'run_sql':
        sub, det = cut(i.get('query'), 160), [code('SQL', i.get('query'))]
    elif name in ('read_source_card', 'read_source'):
        sub, det = f"{'source card of' if name == 'read_source_card' else 'read'} {i.get('source', '')}", []
    elif name == 'search':
        sub, det = f"search “{i.get('query')}”", []
    elif name == 'calculate':
        ex = i.get('expressions') or {}
        sub, det = cut('; '.join(f'{k} = {v}' for k, v in ex.items()), 160), [code('Expressions', '\n'.join(f'{k} = {v}' for k, v in ex.items()))]
    else:
        sub, det = name, [code('Input', json.dumps(i, ensure_ascii=False))]
    out = o.get('content') or o.get('error') or ''
    if name == 'run_sql' and len(out) > 4000:  # long result: keep its head and its row count / lineage lines
        tail = [ln for ln in out.splitlines() if ln.startswith(('rows:', 'lineage:'))]
        out = out[:3600].rsplit('\n', 1)[0] + '\n' + '\n'.join(tail)
    det.append(code('Result returned to the model', out, 6000 if name == 'search' else 4000))  # every passage a search returned
    p = pill(TOOL.get(name, name), 'tool', sub, (pending or []) + det, t=s['t_start'] - t0, dur=s['latency_s'], llm=1 if pending else 0, tool=1)
    p['touch'] = {'source': i.get('source'), 'sql': i.get('query'), 'evidence': o.get('evidence_ids') or []}  # what the call read (playground links it to files)
    return p


def omni_flow(trace: Path, result: dict):
    S = [json.loads(line) for line in open(trace)]
    by = {s['span_id']: s for s in S}
    kids = collections.defaultdict(list)
    for s in S:
        kids[s['parent_id']].append(s)
    for k in kids.values():
        k.sort(key=lambda x: x['t_start'])
    root = next(s for s in S if s['parent_id'] not in by)
    t0 = root['t_start']
    T = lambda s: s['t_start'] - t0
    n_llm = lambda s: sum(1 for k in kids[s['span_id']] if k['kind'] == 'llm' and k['input'].get('role') != 'embed')

    def rows(loop, reply_label):
        """Turns of one agent loop: a pill per tool call; a model turn that ends in text becomes a reply pill."""
        out, pending = [], None
        for k in kids[loop['span_id']]:
            if k['kind'] == 'llm':
                if k['input'].get('role') == 'embed':
                    continue
                o = k['output'] or {}
                if o.get('tool_calls'):
                    pending = llm_detail(k)
                else:
                    out.append(pill(reply_label, 'llm', cut(o.get('content'), 160), llm_detail(k) + [txt('Text', o.get('content'), 1400)], t=T(k), dur=k['latency_s'], llm=1))
            elif k['kind'] == 'tool':
                out.append(tool_pill(k, t0, pending))
                pending = None
            elif k['name'].startswith('loop:'):
                out += rows(k, reply_label)
        return out

    def loop_of(s):
        return next((k for k in kids[s['span_id']] if k['name'].startswith('loop:')), None)

    def overlap_groups(spans):
        groups = []
        for s in spans:
            if groups and s['t_start'] < max(x['t_start'] + x['latency_s'] for x in groups[-1]) - 0.05:
                groups[-1].append(s)
            else:
                groups.append([s])
        return groups

    flow, mains = [], 0
    children = kids[root['span_id']]
    i = 0
    while i < len(children):
        s = children[i]
        name, o, inp = s['name'], s['output'] or {}, s['input'] or {}
        if name == 'planner:route':
            flow.append(pill(f"route: {o.get('complexity')}", 'step', o.get('reason'), [txt('Router decision', o.get('reason'))], t=T(s), dur=s['latency_s'], llm=n_llm(s)))
        elif name == 'planner:plan':
            ns = o.get('nodes') or []
            flow.append(pill(f'plan: {len(ns)} tasks', 'step', ' · '.join(f"{n['id']}: {cut(n['goal'], 70)}" for n in ns),
                             [tbl('Plan (a small DAG)', ['id', 'goal', 'depends on'], [[n['id'], n['goal'], ', '.join(n.get('depends_on') or []) or '–'] for n in ns])],
                             t=T(s), dur=s['latency_s'], llm=n_llm(s)))
        elif name.startswith('planner:node:'):
            j = i
            while j < len(children) and children[j]['name'].startswith('planner:node:'):
                j += 1
            for g in overlap_groups(children[i:j]):
                lanes = []
                for n in sorted(g, key=lambda n: n['input'].get('id', '')):
                    ni, no = n['input'], n['output'] or {}
                    head = pill(f"sub-agent {ni.get('id')}", 'agent', ni.get('goal'), [txt('Goal', ni.get('goal')), txt('Findings it returned', no.get('findings'), 1200)],
                                t=T(n), dur=n['latency_s'], agent=1)
                    lp = loop_of(n)
                    lanes.append([head] + (rows(lp, 'findings') if lp else []))
                flow += fork(lanes, 'sub-agents (own context each)')
            i = j
            continue
        elif name == 'loop:main':
            mains += 1
            label = 'main agent' if mains == 1 else f'main agent (round {mains})'
            flow.append(pill(label, 'agent', f"{o.get('turns')} turn(s), {o.get('tool_calls')} tool call(s) · tools: {', '.join(inp.get('tools', []))}",
                             [txt('Draft it wrote', o.get('text'), 1200)], t=T(s), dur=s['latency_s'], agent=1))
            flow += rows(s, 'draft')
        elif name.startswith('reflect:'):
            ok = o.get('sufficient')
            flow.append(pill('reflect ✓' if ok else 'reflect ✗', 'step',
                             ('sufficient' if ok else 'not sufficient: ' + '; '.join(o.get('missing') or [])) + f" (decided by {o.get('decided_by')})",
                             [txt('Verdict', json.dumps(o.get('verdict') or o, ensure_ascii=False))], status=None if ok else 'warn', t=T(s), dur=s['latency_s'], llm=n_llm(s)))
        elif name == 'verify':
            flow.append(pill('verify', 'verify', f"{o.get('claims', '')} claims · numbers go to verifier sub-agents that see the claim with each number blanked out",
                             [txt('How', 'Each numeric claim is rewritten with its numbers replaced by placeholders and handed to a fresh '
                                  'verifier agent with the same tools but no access to the draft numbers. It recomputes them; a claim is '
                                  'marked verified only if every recomputed number matches. Non-numeric claims get a text check against '
                                  'the evidence they cite.')], t=T(s), dur=s['latency_s']))
            lanes = collections.OrderedDict()
            for c in kids[s['span_id']]:
                if not c['name'].startswith('claim['):
                    continue
                idx = int(c['name'][6:c['name'].index(']')])
                lane = lanes.setdefault(idx, [])
                ci, co = c['input'] or {}, c['output'] or {}
                if c['component'] == 'verify:numeric':
                    nums = co.get('numbers') or []
                    lane.append(pill(f'verifier {idx + 1}', 'agent', ci.get('statement'), [txt('Claim as the verifier sees it', ci.get('statement'))], t=T(c), agent=1, llm=n_llm(c)))
                    for lp in [k for k in kids[c['span_id']] if k['name'].startswith('loop:')]:
                        lane += rows(lp, 'result')
                    ok = nums and all(n['outcome'] == 'match' for n in nums)
                    lane.append(pill('✓ match' if ok else 'not confirmed', 'verify', ', '.join(f"{n['draft']}: {n['outcome']}" for n in nums),
                                     [tbl('Recomputed vs draft', ['draft number', 'outcome', 'note'], [[n['draft'], n['outcome'], n.get('reason') or ''] for n in nums])],
                                     status='ok' if ok else 'warn', t=T(c) + c['latency_s']))
                else:
                    ok = co.get('verdict') == 'supported'
                    lane.append(pill('text ✓' if ok else f"text: {co.get('verdict')}", 'verify', ci.get('statement'),
                                     [txt('Statement', ci.get('statement')), txt('Quote found in the evidence', co.get('quote')), txt('Reason', co.get('reason'))],
                                     status='ok' if ok else 'warn', t=T(c), dur=c['latency_s'], llm=n_llm(c)))
            flow += fork([lanes[k] for k in sorted(lanes)], 'verifiers run in parallel')
        i += 1
    claims = [[c['status'], c['text']] for c in result['claims']]
    vs = (result.get('verification_summary') or {}).get('statuses') or {}
    flow.append(pill('answer ✓', 'answer', result['answer'], [txt('Answer', result['answer'], 2000), tbl('Every sentence is a claim with a status', ['status', 'claim'], claims)],
                     status='ok', t=root['latency_s']))
    return flow, root['latency_s'], vs


# ------------------------------------------------------------------ baselines
def fullread_flow(rec, prompt, fmts, steps, answer_label):
    u = rec['usage']
    lanes = [[pill(f'{fmt_name(f)}·{n}', 'file', ('attached as images' if f == 'image' else 'converted to plain text and pasted in'))] for f, n in fmts.items()]
    files = sorted(prompt['files'], key=lambda x: -x['chars'])
    marks = [{'pct': k['pct'], 'label': k['key'], 'bad': 'missed' in k['key'] or 'true' in k['key']} for k in prompt['keys']]
    for lab, pcts in (prompt.get('scatter') or {}).items():
        marks += [{'pct': p, 'label': lab, 'bad': 'true' in lab, 'tick': True} for p in pcts]
    det = [txt('Prompt', f"{num(prompt['total_chars'])} characters of text ({num(u['prompt_tokens'])} tokens{' with the images' if prompt['images'] else ''}): "
               f"instructions, then {pl(len(prompt['files']), 'file')} as “=== FILE path ===” sections"
               + (f", then {pl(len(prompt['images']), 'image')}" if prompt['images'] else '') + ', then the question.'),
           {'h': 'Where the evidence sits in the prompt', 'strip': marks},
           tbl('Largest files in the prompt', ['file', 'characters'], [[f['file'], num(f['chars'])] for f in files[:8]])]
    if prompt['keys']:
        det.insert(2, tbl('The evidence lines', ['what', 'position', 'file', 'line in the prompt'], [[k['key'], f"{k['pct']}%", k['file'], k['line']] for k in prompt['keys']]))
    flow = [pill(f'{sum(fmts.values())} files', 'question', 'the folder the question is about')]
    flow += fork(lanes, 'every file as text')
    flow.append(pill(f"prompt {round(u['prompt_tokens'] / 1000)}K tok", 'stage', f"one prompt, {num(u['prompt_tokens'])} tokens: every file pasted in full", det))
    flow.append(pill('question', 'question', rec['question'], [txt('Question (appended after the files)', rec['question'])]))
    flow.append(pill(f"Haiku · {rec['latency_s']:.0f} s", 'llm', f"{rec['model']}: one generation, no tools, {num(u['completion_tokens'])} tokens out, ${u['cost_usd']:.4f}",
                     [txt('Call', f"{num(u['prompt_tokens'])} tokens in ({num(rec.get('cached_tokens') or 0)} from cache), {num(u['completion_tokens'])} out, "
                          f"{rec['latency_s']:.1f} s, ${u['cost_usd']:.4f}. No tools: finding, counting and adding rows happens inside one generation.")], llm=1))
    for label, sub, status in steps:
        flow.append(pill(label, 'step', sub, [txt('Stated in its answer', sub)], status=status, dashed=True))
    flow.append(pill(answer_label, 'answer', rec['answer'], [txt('Answer', rec['answer'], 2000), txt('Citations', 'none: nothing in the answer points back to a file or row')], status='bad'))
    return flow


def ragflow_flow(rec, fmts, steps, answer_label, cfg):
    u = rec['usage']
    rej = rec.get('unsupported_files') or []
    fm = dict(fmts)
    lanes = []
    for r in rej:
        f = {'db': 'sqlite'}.get(r['file'].rsplit('.', 1)[-1], r['file'].rsplit('.', 1)[-1])
        fm[f] = fm.get(f, 1) - 1
    for f, n in fm.items():
        if n > 0:
            lanes.append([pill(f'{fmt_name(f)}·{n}', 'file', 'uploaded, parsed and chunked by RAGFlow’s “general” parser')])
    for r in rej:
        lanes.append([pill('rejected', 'file', f"{r['file']}: {r['reason']}", [txt('RAGFlow said', r['reason'])], status='bad')])
    ev = sorted((rec.get('evidence_texts') or {}).values(), key=lambda v: v['ref'])
    chunk_lanes = []
    for v, r in zip(ev, rec['retrieved']):
        stem = v['file'].rsplit('/', 1)[-1].rsplit('.', 1)[0]
        stem = {'travel_policy_rev': 'policy rev', 'travel_policy': 'policy', 'expenses_2026': 'expenses', 'fx_monthly_2026': 'fx rates'}.get(stem, stem)
        chunk_lanes.append([pill(stem, 'chunk', f"{v['file']} · similarity {r['score']:.3f}" + (' · cited' if v['cited'] else ' · not cited'),
                                 [txt('Chunk', f"{v['file']} (similarity {r['score']:.3f}, {'cited' if v['cited'] else 'not cited'} in the answer)"), code('Text', v['text'], 1600)],
                                 status=None if v['cited'] else 'dim')])
    flow = [pill(f'{sum(fmts.values())} files', 'question', 'the folder the question is about')]
    flow += fork(lanes, 'upload every file')
    flow.append(pill('chunk + embed', 'stage', 'text chunks embedded with Qwen3-Embedding-0.6B (the same endpoint OmniRAG uses)',
                     [txt('What happens', 'RAGFlow v1.0.0 parses each uploaded file into text chunks and embeds them. It uses the same local Qwen '
                          'model and the same embedding endpoint as OmniRAG, so the difference is the system design.')]))
    flow.append(pill('question', 'question', rec['question'], [txt('Question', rec['question'])]))
    flow.append(pill('embed query', 'tool', 'the question is embedded once'))
    flow.append(pill('hybrid search', 'tool', f"vector + keyword search, keep the top {cfg['top_n']}",
                     [tbl('Retrieval settings (RAGFlow defaults)', ['setting', 'value'], [['top_n (chunks kept)', cfg['top_n']], ['similarity_threshold', cfg['similarity_threshold']],
                          ['keywords_similarity_weight', cfg['keywords_similarity_weight']], ['top_k (candidates)', cfg['top_k']]])]))
    flow += fork(chunk_lanes, f'top {len(chunk_lanes)} chunks')
    flow.append(pill(f"Qwen3.6 · {rec['latency_s']:.0f} s", 'llm', f"one call on the question plus {len(ev)} chunks: {num(u['prompt_tokens'])} tokens in, {num(u['completion_tokens'])} out",
                     [txt('Prompt template', cfg['naive_prompt']), txt('Raw answer (with chunk markers)', rec.get('raw_answer'), 1600)], llm=1))
    for label, sub, status in steps:
        flow.append(pill(label, 'step', sub, [txt('Stated in its answer', sub)], status=status, dashed=True))
    flow.append(pill(answer_label, 'answer', rec['answer'], [txt('Answer', rec['answer'], 2000)], status='bad'))
    return flow


# ------------------------------------------------------------------ samples
def image_example(index_dir: Path, png: Path):
    vis = json.load(open(index_dir / 'vision_cache.json'))
    stem = png.name.replace('_eval_curve.png', '')
    entry = next(v for v in vis.values() if stem in (v.get('caption', '') + v.get('ocr_text', '')))
    return (None, 'data:image/png;base64,' + base64.b64encode(png.read_bytes()).decode(), entry, png.name)


def ragflow_cfg():
    import yaml
    return yaml.safe_load(open(REPO / 'configs/default.yaml'))['baselines']['ragflow']


def sample(sid, title, blurb, qid, omni, fullread, ragflow, index_dir, focus, image, short, fr_steps, rf_steps):
    g = gold_of(qid)
    res = json.load(open(omni['result']))
    fmts = corpus_formats(index_dir)
    pre = omni_preprocess(index_dir, focus, image)
    trace, lat, vs = omni_flow(omni['trace'], res)
    fr = json.load(open(fullread['record']))
    rf = json.load(open(ragflow['record']))
    gv = g['answer']['value']
    o_flow = [pill(f'{sum(fmts.values())} files', 'question', 'the folder the question is about')] + pre + [pill('question', 'question', res['question'], [txt('Question', res['question'])])] + trace
    return {
        'id': sid, 'title': title, 'blurb': blurb, 'qid': qid, 'question': res['question'],
        'gold': gv if not isinstance(gv, list) else ', '.join(gv), 'formats': fmts,
        'systems': [
            {'key': 'fullread', 'name': 'Full read', 'model': 'Claude Haiku 5.5 · frontier API', 'shape': ['all files → one prompt', '1 generation'],
             'flow': fullread_flow(fr, json.load(open(fullread['prompt'])), fmts, fr_steps, short['fullread']),
             'correct': verdict(fullread['label'], qid), 'short': short['fullread'], 'cites': 'no', 'verified': 'no', 'time': f"{fr['latency_s']:.0f} s"},
            {'key': 'ragflow', 'name': 'RAGFlow', 'model': 'local RAG · same Qwen3.6 + embeddings', 'shape': ['chunk + embed', 'top-6 chunks', '1 generation'],
             'flow': ragflow_flow(rf, fmts, rf_steps, short['ragflow'], ragflow_cfg()),
             'correct': verdict(ragflow['label'], qid), 'short': short['ragflow'], 'cites': 'chunks', 'verified': 'no', 'time': f"{rf['latency_s']:.0f} s"},
            {'key': 'omnirag', 'name': 'OmniRAG', 'model': 'ours · local Qwen3.6-35B-A3B', 'shape': ['readers → SQL + chunks', 'plan · sub-agents · tools', 'independent verifiers'],
             'flow': o_flow, 'correct': verdict(omni['label'], qid, omni.get('rep', 1)), 'short': short['omnirag'],
             'cites': f"{len(res['evidence_ids'])} evidence ids", 'verified': f"{vs['verified']} of {sum(vs.values())} claims ✓", 'time': f'{lat:.0f} s'},
        ]}


def main():
    core_idx = DATA / 'core_hard_index'
    oo_idx = DATA / 'oolong'
    S = [
        sample('oolong', 'OOLONG · 2,433 records', 'Public long-context aggregation benchmark (128K tokens): one CSV of 2,433 labelled texts plus a README.',
               'bench_oolong_heldout-036',
               {'trace': DATA / 'trace_oolong-036.jsonl', 'result': DATA / 'omnirag_oolong-036.json', 'label': 'T8_oolong_omnirag'},
               {'record': DATA / 'fullread_oolong-036.json', 'prompt': DATA / 'fullread_prompt_oolong-036.json', 'label': 'H_oolong_fullread_haiku'},
               {'record': DATA / 'ragflow_oolong-036.json', 'label': 'H_oolong_ragflow'},
               oo_idx, ['data_csv', 'readme_md'], None,
               {'fullread': '72935', 'ragflow': '4-way tie (44725, 98003, …)', 'omnirag': '65954'},
               [('reads by eye', 'No tools: it tallies informal rows per user while reading 2,433 rows (“I counted by scanning the rows manually, so the count is approximate”).', 'warn'),
                ('72935: 11 rows', 'Its tally for 72935 is right (11 informal rows), but it puts the rivals at “about 9”: 65954 has 12, spread from 5% to 94% of the prompt.', 'bad')],
               [('sees 48 rows', 'Its 5 retrieved data.csv chunks hold 48 of the 2,433 rows (2%), plus the README.', 'bad'),
                ('counts those', 'Within those 48 rows four users have 2 informal rows each, so it reports a 4-way tie.', 'bad')]),
        sample('mixed', 'Team folder · 120 files, 7 formats', 'Our mixed-format test set: a lab’s files (Markdown, Word, charts, PDF, CSV, Excel, SQLite). The answer needs two PDF policy editions and two CSVs.',
               'core_hard-02',
               {'trace': DATA / 'trace_core_hard-02.jsonl', 'result': DATA / 'omnirag_core_hard-02.json', 'label': 'F7_core_omnirag', 'rep': 2},
               {'record': DATA / 'fullread_core_hard-02.json', 'prompt': DATA / 'fullread_prompt_core_hard-02.json', 'label': 'F_core_fullread_haiku'},
               {'record': DATA / 'ragflow_core_hard-02.json', 'label': 'F_core_ragflow'},
               core_idx, ['policies__travel_policy_pdf', 'policies__travel_policy_rev_pdf', 'finance__expenses_2026_csv', 'finance__fx_monthly_2026_csv'],
               image_example(core_idx, DATA / 'PLT-OSPREY_eval_curve.png'),
               {'fullread': 'EXP-0043, EXP-0057', 'ragflow': 'EXP-0043, EXP-0047', 'omnirag': 'EXP-0043, EXP-0047, EXP-0057'},
               [('cap = USD 1,100', 'Picks the January policy edition: the June revision is not in force yet. Correct.', 'ok'),
                ('finds 4 of 5', 'Lists EXP-0038, -0042, -0043 and -0057 as the Jan–Feb registrations. EXP-0047 (USD 1,372.40) sits next to them in the prompt, 30% deep, and is missed.', 'bad'),
                ('EUR → USD', 'Converts EXP-0057, EUR 1,037.25 at the February rate 1.1163, to about USD 1,157.9: over the cap. Correct.', 'ok')],
               [('caps 1,100 / 1,300', 'Retrieves the cap tables of both policy editions but does not settle which one was in force (“effective dates … are not provided”).', 'warn'),
                ('sees 8 expenses', 'Its only cited expense chunk holds EXP-0041 to EXP-0048, all February (“only February expenses are present”). EXP-0057 is in a chunk it never retrieved.', 'bad')]),
    ]
    html = (HERE / 'template.html').read_text()
    stamp = f"built {datetime.now():%Y-%m-%d %H:%M} from recorded runs"
    out = html.replace('/*@DATA@*/null', json.dumps(S, ensure_ascii=False)).replace('<!--@STAMP@-->', stamp)
    assert '@DATA@' not in out
    (HERE / 'omnirag_demo.html').write_text(out)
    print('wrote', HERE / 'omnirag_demo.html', f'{len(out) / 1e6:.2f} MB')


if __name__ == '__main__':
    main()
