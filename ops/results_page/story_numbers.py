"""Recompute the measured blocks of analysis/story_numbers.json from analysis/*/raw.json (judged labels); hand-entered
blocks (dev checks, ablations, P4, prices) are kept from the existing file. Run from the repo root."""
import json, os, sys
sys.path.insert(0, '.')
from eval.stats import mcnemar_p

P = 'analysis/story_numbers.json'
out = json.load(open(P))


def L(l):
    try:
        return {r['qid']: r for r in json.load(open(f'analysis/{l}/raw.json'))['records'] if r.get('rep', 1) == 1}
    except FileNotFoundError:
        return None


def ok(r):
    return r['correct'] is not None and not r.get('error')


sub = {q for q, r in L('T8_officeqa_omnirag').items() if ok(r)}
SETS = {'oolong': ('H_oolong', 'T8_oolong_omnirag', 75), 'databench': ('H_databench', 'T8_databench_omnirag', 91),
        'large': ('L_large', 'T8_large_omnirag', 60), 'finlong': ('FL_finlong', 'T8_finlong_omnirag', 100),
        'officeqa': ('O_officeqa', 'T8_officeqa_omnirag', 54)}
METH = {'omnirag': None, 'bm25rag': 'bm25rag', 'ragflow': 'ragflow', 'llamaindex_vector': 'llamaindex_vector',
        'llamaindex_sql': 'llamaindex_sql', 'lightrag': 'lightrag', 'haiku': 'fullread_haiku', 'luna': 'fullread_luna'}
out['matrix'], out['paired'] = {}, {}
for s, (p, o, n) in SETS.items():
    O = L(o)
    for m, suf in METH.items():
        D = O if suf is None else L(f'{p}_{suf}')
        if D is None:
            continue
        if s == 'officeqa':
            D = {q: r for q, r in D.items() if q in sub}
        sc = [r for r in D.values() if ok(r)]
        if len(sc) < 0.85 * n:
            out['matrix'].setdefault(s, {})[m] = {'status': 'incomplete', 'done': len(sc)}
            continue
        out['matrix'].setdefault(s, {})[m] = {'acc': round(sum(bool(r['correct']) for r in sc) / len(sc), 3), 'n': len(sc),
                                             'not_run': sum(1 for r in D.values() if r.get('error'))}
    for m in ['bm25rag', 'ragflow', 'llamaindex_vector', 'llamaindex_sql', 'lightrag', 'haiku', 'luna']:
        D = L(f'{p}_{METH[m]}')
        if D is None:
            continue
        qs = [q for q in O if q in D and ok(O[q]) and ok(D[q]) and (s != 'officeqa' or q in sub)]
        if len(qs) < 0.85 * n:
            continue
        w = sum(1 for q in qs if O[q]['correct'] and not D[q]['correct'])
        l = sum(1 for q in qs if D[q]['correct'] and not O[q]['correct'])
        out['paired'].setdefault(s, {})[m] = {'n': len(qs), 'omni': round(sum(bool(O[q]['correct']) for q in qs) / len(qs), 3),
                                             'other': round(sum(bool(D[q]['correct']) for q in qs) / len(qs), 3),
                                             'omni_wins': w, 'other_wins': l, 'mcnemar_p': round(mcnemar_p(w, l), 4)}
va = {}
for s in ['oolong', 'databench', 'large', 'finlong']:
    D = L(f'VA_{s}_ragflow')
    if D is None:
        continue
    R = [r for r in D.values() if r['correct'] is not None and r.get('draft_correct') is not None]
    if len(R) < 50:
        continue
    va[s] = {'n': len(R), 'before': round(sum(bool(r['draft_correct']) for r in R) / len(R), 3),
             'after': round(sum(bool(r['correct']) for r in R) / len(R), 3),
             'wrong_to_right': sum(1 for r in R if r.get('draft_transition') == 'wrong_to_right'),
             'right_to_wrong': sum(1 for r in R if r.get('draft_transition') == 'right_to_wrong')}
out['verification_replay_ragflow'] = va
out['cost'] = json.load(open('analysis/cost_freeze8.json'))

# ---- modality breakdown on the core set (freeze-7 OmniRAG, 3 repeats) and the large synthetic set ----------------
MOD = {'png': 'image', 'pptx': 'slides', 'pdf': 'pdf', 'docx': 'doc', 'md': 'doc', 'eml': 'email', 'csv': 'sheet',
       'xlsx': 'sheet', 'db': 'db', 'sqlite': 'db'}
def _gold(sets):
    g = {}
    for s_ in sets:
        for line in open(f'eval/gold/{s_}.jsonl'):
            q = json.loads(line)
            ev = q['evidence'] if isinstance(q['evidence'], list) else [q['evidence']]
            fs = {MOD[e['file'].rsplit('.', 1)[-1].lower()] for e in ev if isinstance(e, dict) and '.' in (e.get('file') or '')
                  and e['file'].rsplit('.', 1)[-1].lower() in MOD}
            g[q['id']] = (sorted(fs), q['answer'].get('type') == 'abstain')
    return g
def _per_q(label):
    recs = json.load(open(f'analysis/{label}/raw.json'))['records']
    per, bad = {}, set()
    for r in recs:
        if r.get('error'):
            bad.add(r['qid']); continue
        if r.get('score') is not None:
            per.setdefault(r['qid'], []).append(r['score'])
    return {q: sum(v) / len(v) for q, v in per.items() if q not in bad}, bad
def _mod_block(sets, labels):
    g = _gold(sets)
    A, BAD = {}, {}
    for k, l in labels.items():
        A[k], BAD[k] = _per_q(l)
    allq = {k: _per_q(l)[0] for k, l in labels.items()}
    common = [q for q in g if all(q in a for a in A.values())]
    mean = lambda k, qs: round(sum(A[k][q] for q in qs) / len(qs), 3) if qs else None
    groups = {}
    for q in common:
        fs, unans = g[q]
        if unans:
            continue
        for f in fs:
            groups.setdefault(f, []).append(q)
        groups.setdefault('k%d' % min(len(fs), 3), []).append(q)
    out_ = {'n_common': len(common), 'overall': {k: mean(k, common) for k in labels},
            'groups': {gn: {'n': len(qs), **{k: mean(k, qs) for k in labels}} for gn, qs in groups.items()}}
    return out_, g, BAD
mc, gcore, badcore = _mod_block(['core_easy', 'core_hard', 'core_public'],
    {'omnirag': 'F7_core_omnirag', 'haiku': 'F_core_fullread_haiku', 'luna': 'F_core_fullread_luna',
     'ragflow': 'F_core_ragflow', 'bm25rag': 'F_core_bm25rag'})
# questions full read cannot take (context overflow): per public source, every system's accuracy where it ran
over = sorted(badcore['haiku'])
src = {}
for q in over:
    f = json.loads([l for l in open('eval/gold/core_public.jsonl') if json.loads(l)['id'] == q][0])['evidence'][0]['file']
    src.setdefault('bird' if f.endswith('.sqlite') else 'financebench', []).append(q)
oq = {}
for k, l in {'omnirag': 'F7_core_omnirag', 'ragflow': 'F_core_ragflow', 'bm25rag': 'F_core_bm25rag'}.items():
    a, bad = _per_q(l)
    for sname, qs in src.items():
        ran = [q for q in qs if q in a]
        oq.setdefault(sname, {'n': len(qs)})[k] = round(sum(a[q] for q in ran) / len(ran), 3) if ran else None
mc['fullread_overflow'] = oq
ml, _, _ = _mod_block(['core_large'], {'omnirag': 'T8_large_omnirag', 'haiku': 'L_large_fullread_haiku',
    'luna': 'L_large_fullread_luna', 'ragflow': 'L_large_ragflow', 'bm25rag': 'L_large_bm25rag'})
out['modality'] = {'core': mc, 'large': ml}

# ---- unseen formats (results page 4.3): per format, accuracy or why a system could not answer -------------------
AF_FMT = ['eml', 'pptx', 'ipynb', 'epub', 'parquet', 'slack', 'gpx', 'health']
AF_SYS = {'omnirag': 'AF_allformat_omnirag', 'haiku': 'allformat_fullread_haiku', 'ragflow': 'AF_allformat_ragflow'}
# hand-checked: the M1 index data/index_af8/allformat_slack@5a1da1b3 holds 0 sources (no generated parser was
# accepted), so OmniRAG had nothing ingested for Slack, the same situation as RAGFlow's 'no parsed file'
AF_NO_IMPORT = {('omnirag', 'slack')}
af = {}
if all(os.path.exists(f'analysis/{l}/raw.json') for l in AF_SYS.values()):
    for k, l in AF_SYS.items():
        recs = [r for r in json.load(open(f'analysis/{l}/raw.json'))['records'] if r['rep'] == 1]
        for f in AF_FMT:
            rs = [r for r in recs if r['corpus'] == f'allformat_{f}']
            errs = [str(r.get('error') or '') for r in rs]
            status = None
            if rs and all(errs):
                status = 'overflow' if all('context_overflow' in e for e in errs) else 'no_import'
            elif k == 'haiku':
                nfiles = len([x for x in os.listdir(f'data/corpora/allformat_{f}/files') if not x.startswith('.')])
                res = json.load(open(f'runs/{l}/fullread/1/{rs[0]["qid"]}.json'))
                sk = json.dumps(res).count('"note": "skipped:')
                if sk >= nfiles:
                    status = 'unreadable'
            if (k, f) in AF_NO_IMPORT:
                status = 'no_import'
            sc = [r for r in rs if r.get('correct') is not None and not r.get('error')]
            af.setdefault(f, {'n': len(rs)})[k] = ({'status': status} if status else
                                                  {'acc': round(sum(bool(r['correct']) for r in sc) / len(sc), 3) if sc else None})
    out['allformat_cmp'] = af
json.dump(out, open(P, 'w'), indent=1, ensure_ascii=False)
print('officeqa:', {m: v.get('acc', v) for m, v in out['matrix']['officeqa'].items()})
