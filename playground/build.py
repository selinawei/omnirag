"""OmniRAG Playground: export the data the static playground needs.

The playground (playground/index.html) replays recorded OmniRAG runs over three spaces of files: the team folder of the
mixed-format test set (120 files, 7 formats), OOLONG (one 2,433-row CSV) and new formats that OmniRAG had never seen
(parquet, Apple Health XML, pptx: parsers written by parsergen). For every file it shows the original next to what
OmniRAG made of it (SQL tables, chunks, source card, vision read-out, generated parser and its checks). For every
prepared question it replays the run as a timeline (one lane per agent) and shows the answer, each claim's verification status, the
evidence behind each citation, and what full read (Claude Haiku 5.5) and RAGFlow answered.

Nothing is re-run. Sources:
  team folder   data/index/core_hard@86a8439e, data/corpora/core_hard/files, runs/F7_core_omnirag/omnirag/<rep>/,
                runs/F_core_fullread_haiku, runs/F_core_ragflow
  OOLONG / new  copied from the M1 Pro (runs and indexes live there) into STAGE: data/index/oolong_128k_formality@5a1da1b3,
                data/index_af8/allformat_*@5a1da1b3 (with parsers/), runs/T8_oolong_omnirag, runs/H_oolong_ragflow,
                runs/AF_allformat_omnirag, trace_oolong.jsonl, trace_af.jsonl; local runs/H_oolong_fullread_haiku,
                runs/allformat_fullread_haiku, runs/AF_allformat_ragflow
  verdicts      analysis/<label>/raw.json, gold in eval/gold
Writes playground/spaces/<space>.js (each sets window.PG_SPACES[...]) so the page opens from disk without a server.

    uv run python playground/build.py [--stage DIR]
"""
from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import io
import json
import re
import sqlite3
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO / 'demo'))
sys.path.insert(0, str(REPO))
import build_demo as bd  # noqa: E402  (the flowchart builder shared with the poster demo)

TEXT_MAX = 2600


def cut(s, n):
    s = '' if s is None else str(s)
    return s if len(s) <= n else s[:n].rstrip() + ' …'


def verdict(label, qid, rep=1):
    for r in json.load(open(REPO / f'analysis/{label}/raw.json'))['records']:
        if r['qid'] == qid and str(r.get('rep', 1)) == str(rep):
            return r
    return None


def gold_of(qid):
    for f in (REPO / 'eval/gold').glob('*.jsonl'):
        for line in open(f):
            q = json.loads(line)
            if q['id'] == qid:
                return q
    raise KeyError(qid)


# ------------------------------------------------------------------ files: the original and what OmniRAG made of it
def preview(path: Path, fmt: str):
    suf = path.suffix.lower()
    try:
        if fmt == 'image' or suf in ('.png', '.jpg', '.jpeg'):
            mime = 'image/png' if suf == '.png' else 'image/jpeg'
            return {'kind': 'image', 'img': f'data:{mime};base64,' + base64.b64encode(path.read_bytes()).decode()}
        if suf == '.csv':
            rows = list(csv.reader(io.StringIO(path.read_text(errors='replace'))))
            return {'kind': 'table', 'cols': rows[0], 'rows': rows[1:13], 'more': max(0, len(rows) - 13)}
        if suf == '.parquet':
            import pyarrow.parquet as pq
            t = pq.read_table(path)
            df = t.slice(0, 12).to_pylist()
            cols = t.column_names
            return {'kind': 'table', 'cols': cols, 'rows': [[str(r[c]) for c in cols] for r in df], 'more': max(0, t.num_rows - 12),
                    'note': f'binary file: {t.num_rows:,} rows × {len(cols)} columns (shown here with pyarrow; a text reader sees bytes)'}
        if suf in ('.db', '.sqlite'):
            db = sqlite3.connect(path)
            out = []
            for (name,) in db.execute("select name from sqlite_master where type='table'"):
                cur = db.execute(f'select * from "{name}" limit 6')
                n = db.execute(f'select count(*) from "{name}"').fetchone()[0]
                out.append({'name': name, 'n': n, 'cols': [d[0] for d in cur.description], 'rows': [[str(v) for v in r] for r in cur.fetchall()]})
            return {'kind': 'db', 'tables': out}
        if suf in ('.pdf', '.docx', '.xlsx', '.pptx'):
            from eval.corpus_gen.util import extract_text
            return {'kind': 'text', 'text': cut(extract_text(path), TEXT_MAX), 'note': 'text extracted from the file for display'}
        return {'kind': 'text', 'text': cut(path.read_bytes()[:TEXT_MAX * 2].decode('utf-8', errors='replace'), TEXT_MAX)}
    except Exception as e:  # a preview never blocks the build
        return {'kind': 'text', 'text': f'(no preview: {type(e).__name__}: {e})'}


GEN = 'no built-in reader: a parser written by OmniRAG at ingest (sandboxed, checked, reused for same-shape files) → SQL tables + chunks'
bd.READER.update(text='Plain-text reader → text chunks', parquet=GEN, xml=GEN, pptx=GEN, eml=GEN, epub=GEN, gpx=GEN, ipynb=GEN)
READER = bd.READER


def files_of(index_dir: Path, corpus_dir: Path, focus: set[str]):
    db = sqlite3.connect(index_dir / 'omni.sqlite')
    rec = sqlite3.connect(index_dir / 'records.sqlite')
    tables = {}
    for t, sid, origin, n, cols in db.execute('select table_name, source_id, origin, n_rows, columns from tables'):
        try:
            cur = rec.execute(f'select * from "{t}" limit 8')
            names = [d[0] for d in cur.description]
            rows = [[cut(v, 60) for v in r] for r in cur.fetchall()]
        except sqlite3.Error:
            names, rows = [c['name'] for c in json.loads(cols)], []
        keep = [i for i, c in enumerate(names) if not c.startswith('_')]
        tables.setdefault(sid, []).append({'name': t, 'origin': origin, 'n': n, 'cols': [names[i] for i in keep], 'rows': [[r[i] for i in keep] for r in rows]})
    chunks = {}
    for sid, n in db.execute('select source_id, count(*) from chunks group by source_id'):
        sample = [{'kind': k, 'text': cut(t, 420)} for k, t in db.execute('select kind, text from chunks where source_id = ? order by ord limit 3', (sid,))]
        chunks[sid] = {'n': n, 'sample': sample}
    cards = {s: b for s, b in db.execute('select source_id, body from cards')}
    vis = {}
    vc = index_dir / 'vision_cache.json'
    if vc.exists():
        for k, v in json.load(open(vc)).items():
            vis[k.split(':')[0]] = v
    parsers = {}
    out = []
    for sid, rel, fmt, parser, size, meta in db.execute('select source_id, relpath, format, parser, size_bytes, meta from sources where current = 1 order by relpath'):
        path = corpus_dir / rel
        meta = json.loads(meta or '{}')
        f = {'id': sid, 'path': rel, 'format': fmt, 'parser': parser, 'size': size, 'key': sid in focus,
             'tables': tables.get(sid, []), 'chunks': chunks.get(sid), 'card': cut(cards.get(sid), 2200)}
        if path.exists():
            f['preview'] = preview(path, fmt)
            if fmt == 'image':
                v = vis.get(hashlib.sha256(path.read_bytes()).hexdigest())
                if v:
                    f['vision'] = {'caption': v.get('caption'), 'ocr': cut(v.get('ocr_text'), 800), 'table': v.get('data_table')}
        pg = meta.get('parsergen')
        if pg:
            h = pg.get('signature_hash')
            pdir = index_dir / 'parsers' / h
            if h not in parsers and pdir.exists():
                m = json.load(open(pdir / 'meta.json'))
                parsers[h] = {'code': (pdir / 'parser.py').read_text(), 'attempts': m.get('attempts'),
                              'checks': [{'name': c['name'], 'passed': c['passed'], 'detail': c['detail']} for c in (m.get('checks') or {}).get('checks', [])]}
            f['parsergen'] = {'outcome': pg.get('outcome'), 'hash': h}
        out.append(f)
    return out, parsers


# ------------------------------------------------------------------ questions: the replay, the answer and its evidence
def evidence_map(index_dir: Path, spans: list[dict], ids: set[str]):
    db = sqlite3.connect(index_dir / 'omni.sqlite')
    ev = {}
    for i in ids:
        if i.startswith('chunk:'):
            r = db.execute('select c.text, s.relpath, c.section, c.page from chunks c join sources s on s.source_id = c.source_id where c.chunk_id = ?', (i,)).fetchone()
            if r:
                ev[i] = {'kind': 'chunk', 'file': r[1], 'where': ' · '.join(str(x) for x in (r[2], f'page {r[3]}' if r[3] else None) if x), 'text': cut(r[0], 1500)}
            continue
        r = db.execute('select kind, payload from evidence where evidence_id = ?', (i,)).fetchone()
        if r:
            p = json.loads(r[1])
            if r[0] == 'sql':
                ev[i] = {'kind': 'sql', 'cols': p.get('columns'), 'rows': [[cut(v, 60) for v in row] for row in (p.get('rows') or [])[:25]],
                         'n': p.get('row_count'), 'lineage': p.get('lineage_counts') or {}}
            elif r[0] == 'calc':
                ev[i] = {'kind': 'calc', 'text': f"{p.get('expression')} = {p.get('value')}"}
            else:
                ev[i] = {'kind': r[0], 'text': cut(json.dumps(p, ensure_ascii=False), 1500)}
    # the tool calls that produced an id: their query, and anything the evidence table does not hold
    for s in spans:
        if s['kind'] != 'tool':
            continue
        o, inp = s['output'] or {}, s['input'] or {}
        content = o.get('content') or ''
        for i in o.get('evidence_ids') or []:
            if i in ids:
                e = ev.setdefault(i, {'kind': 'tool', 'text': cut(content, 1500)})
                if inp.get('query') and s['name'] == 'run_sql':
                    e['sql'] = inp['query']
        for m in re.finditer(r'^\[(calc:[0-9a-f]+)\] (.+)$', content, re.M):
            if m.group(1) in ids and m.group(1) not in ev:
                ev[m.group(1)] = {'kind': 'calc', 'text': m.group(2)}
    return ev


def table_owner(index_dir: Path):
    db = sqlite3.connect(index_dir / 'omni.sqlite')
    return {t: s for t, s in db.execute('select table_name, source_id from tables')}


def link_touches(flow, owners: dict, ev_sources: dict):
    """Give every tool pill the ids of the files it read, so the library can light them up during a replay."""
    names = sorted(owners, key=len, reverse=True)

    def walk(items):
        for it in items:
            if it['type'] == 'fork':
                for lane in it['lanes']:
                    walk(lane)
                continue
            t = it.pop('touch', None)
            if not t:
                continue
            src = set()
            if t.get('source'):
                src.add(t['source'])
            if t.get('sql'):
                q = t['sql']
                for n in names:
                    if re.search(rf'\b{re.escape(n)}\b', q):
                        src.add(owners[n])
            for e in t.get('evidence') or []:
                if e in ev_sources:
                    src.add(ev_sources[e])
                elif e.startswith(('chunk:', 'page:', 'sec:')):  # a passage names its file: <kind>:<source_id>:<n>
                    src.add(e.split(':')[1])
            it['files'] = sorted(src)
            it['ev'] = sorted(t.get('evidence') or [])
    walk(flow)


def baseline(label, rec_path: Path, qid):
    if not rec_path.exists():
        return None
    rec = json.load(open(rec_path))
    v = verdict(label, qid) or {}
    err = rec.get('error') or v.get('error')
    status = None
    if err:
        e = str(err)
        status = 'too large for its context' if 'overflow' in e else ('could not import the files' if 'prepare' in e else e[:60])
    elif rec.get('skipped_files') and not rec.get('corpus_chars'):
        status = f"could not read the files ({len(rec['skipped_files'])} skipped: not text)"
    return {'answer': rec.get('answer') or '', 'correct': bool(v.get('correct')) if not status else None, 'status': status,
            'latency': rec.get('latency_s'), 'judge': v.get('judge_reason')}


SHORT = {'core_easy-16': 'Osprey GPU cost, Jul–Sep', 'core_hard-02': 'Registrations over the cap', 'core_hard-26': 'Cache budget left in Q2',
         'core_hard-28': 'Runs owned by a project lead', 'core_hard-19': 'Chart vs report: Speech spend', 'core_hard-06': 'Not in the data: abstain',
         'bench_oolong_heldout-036': 'Top user for “informal”', 'bench_oolong_heldout-029': 'How many are “informal”', 'bench_oolong_heldout-034': 'One user’s “formal” count',
         'allformat-parquet-01': 'Taxi tips in a zone', 'allformat-health-01': 'April running heart rate', 'allformat-pptx-04': 'Who presents a slide'}


def question(q, index_dir: Path, spans_all: list[dict], result_path: Path, label: str, rep: int, haiku, rag, tags, note=''):
    spans = [s for s in spans_all if s['qid'] == q]
    tmp = HERE / '.tmp_trace.jsonl'
    tmp.write_text('\n'.join(json.dumps(s) for s in spans))
    res = json.load(open(result_path))
    flow, lat, vs = bd.omni_flow(tmp, res)
    tmp.unlink()
    ids = set(res.get('evidence_ids') or [])
    for c in res['claims']:
        ids |= set(c.get('evidence_ids') or [])
    ev = evidence_map(index_dir, spans, ids)
    owners = table_owner(index_dir)
    db = sqlite3.connect(index_dir / 'omni.sqlite')
    ev_src = {}
    for i, e in ev.items():
        if i.startswith('chunk:'):
            ev_src[i] = i.split(':')[1]
        for t in (e.get('lineage') or {}):
            if t in owners:
                ev_src[i] = owners[t]
    link_touches(flow, owners, ev_src)
    for i, e in ev.items():
        e['files'] = sorted({owners[t] for t in (e.get('lineage') or {}) if t in owners} | ({i.split(':')[1]} if i.startswith('chunk:') else set()))
    # the flow starts from the folder: how each format was read, then the question (same shape as the poster demo)
    n_files = sum(bd.corpus_formats(index_dir).values())
    flow[:0] = ([bd.pill(f'{n_files} files', 'question', 'the folder the question is about')] + bd.omni_preprocess(index_dir, sorted(files_used(flow)), None)
                + [bd.pill('question', 'question', res['question'], [bd.txt('Question', res['question'])])])
    g = gold_of(q)
    gv = g['answer'].get('value')
    v = verdict(label, q, rep) or {}
    files = set()

    def collect(items):
        for it in items:
            if it['type'] == 'fork':
                for lane in it['lanes']:
                    collect(lane)
            else:
                files.update(it.get('files') or [])
    collect(flow)
    return {'qid': q, 'short': SHORT.get(q, q), 'text': res['question'], 'gold': ', '.join(gv) if isinstance(gv, list) else (gv if gv is not None else 'should abstain (not in the data)'),
            'abstain_gold': g['answer'].get('type') == 'abstain', 'tags': tags, 'note': note,
            'omni': {'flow': flow, 'answer': res['answer'], 'abstained': res.get('abstained'), 'latency': lat, 'statuses': vs, 'correct': bool(v.get('correct')),
                     'claims': [{'text': c['text'], 'status': c['status'], 'ev': c.get('evidence_ids') or []} for c in res['claims']],
                     'evidence': ev, 'files': sorted(files), 'rep': rep, 'label': label},
            'haiku': haiku, 'ragflow': rag}


def files_used(flow):
    out = set()
    for it in flow:
        if it['type'] == 'fork':
            for lane in it['lanes']:
                out |= files_used(lane)
        else:
            out.update(it.get('files') or [])
    return out


def load_spans(path: Path, qids: set[str]):
    out = []
    with open(path) as f:
        for line in f:
            if '"qid"' in line and any(f'"qid": "{q}"' in line for q in qids):
                out.append(json.loads(line))
    return out


def write_space(space):
    (HERE / 'spaces').mkdir(exist_ok=True)
    js = f"window.PG_SPACES = window.PG_SPACES || {{}};\nwindow.PG_SPACES[{json.dumps(space['id'])}] = {json.dumps(space, ensure_ascii=False)};\n"
    (HERE / 'spaces' / f"{space['id']}.js").write_text(js)
    print(f"wrote spaces/{space['id']}.js {len(js) / 1e6:.2f} MB: {sum(len(c['files']) for c in space['corpora'])} files, {len(space['questions'])} questions")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', default=None, help='folder with the files copied from the M1 Pro (OOLONG and new-format runs and indexes)')
    a = ap.parse_args()
    stage = Path(a.stage) if a.stage else None

    # ---- team folder
    idx = REPO / 'data/index/core_hard@86a8439e'
    picks = [('core_hard-02', 2, ['pdf', 'csv'], 'Both baselines miss one of the three.'),
             ('core_hard-26', 2, ['xlsx', 'sqlite', 'pdf', 'md'], 'Four formats; the verifier removes one wrong side claim.'),
             ('core_hard-28', 1, ['md', 'sqlite'], 'An alias in the wiki, then a count in the database.'),
             ('core_hard-19', 1, ['png chart', 'docx'], 'A number read off a chart, compared with a report.'),
             ('core_hard-06', 3, ['sqlite', 'png chart'], 'Not in the data: the right answer is to abstain.')]
    qs = []
    # the poster example (section 3.4): same team folder, the snapshot used by the easy split
    idx_e = REPO / 'data/index/core_easy@86a8439e'
    spans = load_spans(REPO / 'runs/F7_core_omnirag/omnirag/3/trace.jsonl', {'core_easy-16'})
    x = question('core_easy-16', idx_e, spans, REPO / 'runs/F7_core_omnirag/omnirag/3/core_easy-16.json', 'F7_core_omnirag', 3,
                 baseline('F_core_fullread_haiku', REPO / 'runs/F_core_fullread_haiku/fullread/1/core_easy-16.json', 'core_easy-16'),
                 baseline('F_core_ragflow', REPO / 'runs/F_core_ragflow/ragflow/1/core_easy-16.json', 'core_easy-16'), ['md', 'sqlite', 'xlsx', 'pdf'], '')
    x['corpus'] = 'core_easy'
    qs.append(x)
    files_e, parsers_e = files_of(idx_e, REPO / 'data/corpora/core_easy/files', set(x['omni']['files']))
    for q, rep, tags, note in picks:
        spans = load_spans(REPO / f'runs/F7_core_omnirag/omnirag/{rep}/trace.jsonl', {q})
        qs.append(question(q, idx, spans, REPO / f'runs/F7_core_omnirag/omnirag/{rep}/{q}.json', 'F7_core_omnirag', rep,
                           baseline('F_core_fullread_haiku', REPO / f'runs/F_core_fullread_haiku/fullread/1/{q}.json', q),
                           baseline('F_core_ragflow', REPO / f'runs/F_core_ragflow/ragflow/1/{q}.json', q), tags, note))
    focus = set().union(*[set(x['omni']['files']) for x in qs[1:]])
    files, parsers = files_of(idx, REPO / 'data/corpora/core_hard/files', focus)
    write_space({'id': 'team', 'name': 'Team folder', 'blurb': 'A research lab’s shared folder: wiki pages, meeting minutes, reports, charts, policies, '
                 'finance sheets and the experiment database. 120 files in 7 formats (our mixed-format test set).',
                 'corpora': [{'id': 'core_hard', 'name': 'Team folder', 'files': files}, {'id': 'core_easy', 'name': 'Team folder', 'files': files_e}],
                 'parsers': {**parsers_e, **parsers}, 'questions': qs})

    if not stage:
        print('no --stage: OOLONG and new-format spaces skipped')
        return

    # ---- OOLONG
    idx = stage / 'data/index/oolong_128k_formality@5a1da1b3'
    spans_all = load_spans(stage / 'trace_oolong.jsonl', {'bench_oolong_heldout-029', 'bench_oolong_heldout-034', 'bench_oolong_heldout-036'})
    qs = []
    for q, tags, note in [('bench_oolong_heldout-036', ['csv', '2,433 rows'], 'Group by user and count: SQL over every row.'),
                          ('bench_oolong_heldout-029', ['csv', '2,433 rows'], 'A count over the whole file.'),
                          ('bench_oolong_heldout-034', ['csv', 'filter + count'], 'Filter one user, then count.')]:
        qs.append(question(q, idx, spans_all, stage / f'runs/T8_oolong_omnirag/omnirag/1/{q}.json', 'T8_oolong_omnirag', 1,
                           baseline('H_oolong_fullread_haiku', REPO / f'runs/H_oolong_fullread_haiku/fullread/1/{q}.json', q),
                           baseline('H_oolong_ragflow', stage / f'runs/H_oolong_ragflow/ragflow/1/{q}.json', q), tags, note))
    files, parsers = files_of(idx, REPO / 'data/corpora/oolong_128k_formality/files', {'data_csv', 'readme_md'})
    write_space({'id': 'oolong', 'name': 'OOLONG', 'blurb': 'Public long-context aggregation benchmark (128K tokens): 2,433 short texts labelled formal or informal, '
                 'with a date and a user id, plus a README.', 'corpora': [{'id': 'oolong', 'name': 'OOLONG 128K (formality)', 'files': files}],
                 'parsers': parsers, 'questions': qs})

    # ---- new formats
    spans_all = load_spans(stage / 'trace_af.jsonl', {'allformat-parquet-01', 'allformat-health-01', 'allformat-pptx-04'})
    corpora, parsers, qs = [], {}, []
    for fmt, q, name, tags, note in [('parquet', 'allformat-parquet-01', 'NYC taxi trips (.parquet)', ['parquet', 'binary'], 'A binary format: no built-in reader, so OmniRAG writes one.'),
                                     ('health', 'allformat-health-01', 'Apple Health export (.xml)', ['xml', '10 MB'], 'A 10 MB XML export: too large to read in full.'),
                                     ('pptx', 'allformat-pptx-04', 'Slide decks (.pptx)', ['pptx'], 'Slides: tables and bullet points inside a zip.')]:
        idx = stage / f'data/index_af8/allformat_{fmt}@5a1da1b3'
        fl, ps = files_of(idx, REPO / f'data/corpora/allformat_{fmt}/files', set())
        parsers.update(ps)
        corpora.append({'id': fmt, 'name': name, 'files': fl})
        x = question(q, idx, spans_all, stage / f'runs/AF_allformat_omnirag/omnirag/1/{q}.json', 'AF_allformat_omnirag', 1,
                     baseline('allformat_fullread_haiku', REPO / f'runs/allformat_fullread_haiku/fullread/1/{q}.json', q),
                     baseline('AF_allformat_ragflow', REPO / f'runs/AF_allformat_ragflow/ragflow/1/{q}.json', q), tags, note)
        x['corpus'] = fmt
        for f in fl:
            f['key'] = f['id'] in x['omni']['files']
        qs.append(x)
    write_space({'id': 'newformats', 'name': 'New formats', 'blurb': 'Formats OmniRAG has no built-in reader for. At ingest it writes a parser, runs it in a '
                 'sandbox, checks it against the file and keeps it for files of the same shape.', 'corpora': corpora, 'parsers': parsers, 'questions': qs})


if __name__ == '__main__':
    main()
