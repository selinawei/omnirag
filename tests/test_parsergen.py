import email.message
import io
import json
import signal
import subprocess
import zipfile
from pathlib import Path

import pytest

from omnirag.config import ConfigError, load_config
from omnirag.ingest import contract
from omnirag.ingest.pipeline import ingest
from omnirag.ingest.router import detect
from omnirag.llm import FakeTransport, LLMClient, fake_error, fake_text
from omnirag.parsergen import ParserGenerator, make_unknown_handler
from omnirag.parsergen.checks import (
    JoinedText,
    TokenSets,
    canon,
    check_empty_columns,
    check_skipped,
    end_marker,
    expected_tokens,
    label_pattern,
    not_in_full,
    output_tokens,
    raw_dump,
    run_checks,
)
from omnirag.parsergen.probe import probe_file
from omnirag.parsergen.registry import ParserStore
from omnirag.parsergen.sandbox import (
    GENERAL_LIBRARIES,
    SANDBOX_LIBRARIES,
    DockerSandbox,
    LocalSubprocessSandbox,
    SandboxUnavailable,
    _Completed,
    _result,
    prompt_libraries,
)
from omnirag.parsergen.writer import (
    LENIENT_RULE,
    RETRY_CONTEXT,
    REUSE_CONTEXT,
    Feedback,
    build_messages,
    extract_code,
)
from omnirag.store.store import Store
from omnirag.trace import Tracer
from tests.conftest import FIXTURE_CONFIG

NOW = "2026-11-28T00:00:00Z"

WXL = """#WXLOG v2
station: Oslo Blindern
operator: Kari Nordmann
2024-03-05 06:00 | temp=-3.5 | wind=12 | Cloudy
2024-03-05 12:00 | temp=1.2 | wind=8 | Sunny
2024-03-05 18:00 | temp=-0.4 | wind=15 | Snow showers
2024-03-06 06:00 | temp=-6.1 | wind=4 | Clear
2024-03-06 12:00 | temp=2.9 | wind=6 | Partly Cloudy
2024-03-06 18:00 | temp=0.3 | wind=11 | Fog
END
"""
WXL2 = """#WXLOG v2
station: Bergen Florida
operator: Ola Hansen
2025-01-10 09:00 | temp=4.4 | wind=21 | Rain
2025-01-10 15:00 | temp=5.0 | wind=19 | Drizzle
END
"""

# A correct parser for the WXLOG format, lenient (the parser contract): a record that does not parse and a missing END
# marker are noted in the result's `warnings`, never a reason to raise.
GOOD = """
def _read(path):
    with open(path, encoding="utf-8", errors="replace") as f:
        lines = [ln.rstrip("\\n") for ln in f if ln.strip()]
    if not lines or not lines[0].startswith("#WXLOG"):
        raise ValueError("not a WXLOG file")
    return lines


def _table(lines, warnings):
    header, rows = [], []
    for ln in lines[1:]:
        if ln.strip() == "END":
            continue
        if "|" in ln:
            try:
                when, temp, wind, sky = [p.strip() for p in ln.split("|")]
                rows.append([when, float(temp.split("=")[1]), int(wind.split("=")[1]), sky])
            except (ValueError, IndexError):
                warnings.append(f"unreadable record skipped: {ln[:40]}")
        else:
            header.append(ln)
    return header, rows


def _result(lines, header, rows, warnings=(), meta=None):
    cols = [{"name": "time", "type": "TEXT"}, {"name": "temp", "type": "REAL", "unit": "C"},
            {"name": "wind", "type": "INTEGER"}, {"name": "sky", "type": "TEXT"}]
    texts = [{"text": "\\n".join([lines[0]] + header), "section": "header"},
             {"text": "Weather observations", "kind": "table_text", "table_index": 0}]
    return {"format": "wxlog", "title": header[0].split(":", 1)[1].strip(),
            "tables": [{"sub": "observations", "origin": "records", "columns": cols, "rows": rows}],
            "texts": texts, "images": [], "meta": meta or {"version": lines[0].split()[1]},
            "warnings": list(warnings)}


def parse(path):
    lines = _read(path)
    warnings = []
    if lines[-1].strip() != "END":
        warnings.append("missing END marker: the file may be cut short")
    header, rows = _table(lines, warnings)
    return _result(lines, header, rows, warnings)
"""
RET = "return _result(lines, header, rows, warnings)"
NO_END = '        warnings.append("missing END marker: the file may be cut short")'
SKIP = """            except (ValueError, IndexError):
                warnings.append(f"unreadable record skipped: {ln[:40]}")
"""
assert RET in GOOD and NO_END in GOOD and SKIP in GOOD
# The pre-contract version: raises on a missing END marker and on a record that does not parse.
STRICT = GOOD.replace(NO_END, '        raise ValueError("missing END marker: truncated file")').replace(
    SKIP, "            except ImportError:\n                pass\n"
)

# One bad parser per check class; each must fail exactly that check on the WXLOG sample.
BAD = {
    "module": "def parse(path)\n    return {}\n",
    "runs": "def parse(path):\n    raise RuntimeError('boom: cannot read header')\n",
    "contract": GOOD.replace(  # on the full file only (the cut copy has warnings)
        RET,
        "out = _result(lines, header, rows)\n    if not warnings:\n"
        "        out['tables'][0]['columns'][2]['type'] = 'NUMBER'\n        out['colour'] = 'red'\n    return out",
    ),
    "coverage": GOOD.replace(RET, "return _result(lines, header[:1], rows[:1])"),
    "roundtrip": GOOD.replace(
        RET,
        "out = _result(lines, header, rows)\n"
        "    out['tables'][0]['rows'] = [[w + ' UTC', t * 10, n * 1000, s + ' skies'] for w, t, n, s in rows]\n"
        "    out['tables'].append({'origin': 'x', 'columns': out['tables'][0]['columns'], 'rows': rows})\n"
        "    return out",
    ),
    "idempotence": GOOD.replace(RET, "import os\n    return _result(lines, header, rows, meta={'pid': os.getpid()})"),
    "malformed": GOOD.replace(
        NO_END, "        lines = lines + ['2099-01-01 00:00 | temp=99.9 | wind=0 | Invented weather']"
    ),
}
TITLE = {
    "module": "module", "runs": "runs", "contract": "contract", "structure": "record structure",
    "coverage": "content coverage",
    "roundtrip": "round trip", "idempotence": "idempotence", "malformed": "malformed input",
    "empty_columns": "empty columns",
}  # fmt: skip
LOOP = "def parse(path):\n    while True:\n        pass\n"


@pytest.fixture(autouse=True)
def keys(monkeypatch):
    monkeypatch.setenv("OMNIRAG_LOCAL_KEY", "local-key-value")


def reply(code: str) -> dict:
    return fake_text(f"Here is the parser.\n```python\n{code}\n```\n")


def make(tmp_path, script=(), overrides=(), sandbox=None):
    cfg = load_config(FIXTURE_CONFIG, list(overrides))
    tracer = Tracer.null()
    transport = FakeTransport(list(script) if not callable(script) else script)
    llm = LLMClient(cfg, tracer, transport=transport, sleep=lambda s: None)
    gen = ParserGenerator(cfg, llm, tracer, tmp_path / "index", sandbox=sandbox, now=lambda: NOW)
    return gen, transport, tracer


def write(tmp_path, name, text):
    p = tmp_path / "corpus" / name
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text)
    return p


def user_prompt(transport, i):
    return transport.calls[i]["messages"][1]["content"]


# ------------------------------------------------------------------------------------------------ config, schema
def test_parsergen_settings_defaults_and_override(load):
    s = load().parsergen
    assert (s.role, s.sandbox, s.min_coverage, s.max_attempts, s.timeout_s) == ("answer", "local", 0.9, 3, 20)
    assert load(overrides=["parsergen.max_attempts=5"]).parsergen.max_attempts == 5
    assert (s.max_generations_per_format, s.max_regenerations_per_format, s.regression_row_tol) == (3, 2, 0)
    assert (s.salvage, s.salvage_min_coverage) == (True, 0.6)
    for bad in ("parsergen.min_coverage=1.5", "parsergen.sandbox=podman", "parsergen.colour=red"):
        with pytest.raises(ConfigError):
            load(overrides=[bad])
    prod = load_config().parsergen  # production default.yaml carries the section
    assert (prod.sandbox, prod.docker_image, prod.min_coverage, prod.max_attempts) == (
        "docker", "omnirag-sandbox:1", 0.9, 3,
    )  # fmt: skip
    assert (prod.max_generations_per_format, prod.max_regenerations_per_format, prod.regression_row_tol,
            prod.salvage, prod.salvage_min_coverage) == (3, 2, 0, True, 0.6)  # fmt: skip
    for bad in ("parsergen.max_generations_per_format=0", "parsergen.salvage_min_coverage=2"):
        with pytest.raises(ConfigError):
            load(overrides=[bad])
    assert (s.empty_column_min_rows, s.empty_column_label_share) == (5, 0.5)
    assert (prod.empty_column_min_rows, prod.empty_column_label_share) == (5, 0.5)
    for bad in ("parsergen.empty_column_min_rows=0", "parsergen.empty_column_label_share=-1"):
        with pytest.raises(ConfigError):
            load(overrides=[bad])


def test_contract_schema_mirrors_the_contract():
    schema = contract.json_schema()
    table = schema["properties"]["tables"]["items"]
    text = schema["properties"]["texts"]["items"]
    assert set(schema["properties"]) == contract._TOP and set(schema["required"]) == {"format"}
    assert set(table["properties"]) == contract._TABLE and set(table["required"]) == {"origin", "columns", "rows"}
    assert set(table["properties"]["columns"]["items"]["properties"]) == contract._COLUMN
    assert set(text["properties"]) == contract._TEXT and text["properties"]["kind"]["enum"] == list(contract.TEXT_KINDS)
    assert set(schema["properties"]["images"]["items"]["properties"]) == contract._IMAGE
    assert table["properties"]["columns"]["items"]["properties"]["type"]["enum"] == ["INTEGER", "REAL", "TEXT"]


def test_handler_factory_and_role_check(tmp_path):
    cfg = load_config(FIXTURE_CONFIG, ["components.parsergen=false"])
    llm = LLMClient(cfg, Tracer.null(), transport=FakeTransport([]))
    assert make_unknown_handler(cfg, llm, Tracer.null(), tmp_path) is None
    cfg = load_config(FIXTURE_CONFIG, ["parsergen.role=nonexistent"])
    with pytest.raises(ConfigError, match="parsergen.role"):
        ParserGenerator(cfg, llm, Tracer.null(), tmp_path)


# ------------------------------------------------------------------------------------------------ probe
def make_pptx(path, texts):
    from pptx import Presentation

    prs = Presentation()
    for t in texts:
        slide = prs.slides.add_slide(prs.slide_layouts[1])
        slide.shapes.title.text = t
        slide.placeholders[1].text = f"{t} body with 42 items"
    prs.save(path)
    return path


def test_probe_signatures(tmp_path):
    a, b = write(tmp_path, "a.wxl", WXL), write(tmp_path, "b.wxl", WXL2)
    pa, pb = probe_file(a), probe_file(b)
    assert pa.kind == "text" and pa.signature["magic"] == "" and pa.signature_hash == pb.signature_hash
    assert probe_file(write(tmp_path, "c.wxm", WXL)).signature_hash != pa.signature_hash
    assert pa.sample.startswith("#WXLOG v2") and pa.to_json()["file_name"] == "a.wxl" and "path" not in pa.to_json()
    assert len(probe_file(a, sample_bytes=20).sample) == 20

    gpx = write(tmp_path, "t.gpx", '<?xml version="1.0"?>\n<gpx version="1.1" xmlns="http://www.topografix.com/GPX/1/1">'
                '<trk><trkseg><trkpt lat="47.6" lon="-122.3"><ele>12</ele></trkpt></trkseg></trk></gpx>')  # fmt: skip
    p = probe_file(gpx)
    assert p.kind == "xml" and p.signature["structure"] == {"root": "gpx", "xmlns": "http://www.topografix.com/GPX/1/1"}
    assert p.structure["tags_in_first_64k"]["trkpt"] == 1

    obj = write(tmp_path, "n.ipynb", json.dumps({"cells": [], "metadata": {}, "nbformat": 4, "nbformat_minor": 5}))
    assert probe_file(obj).signature["structure"] == {"type": "object", "keys": ["cells", "metadata", "nbformat",
                                                                                 "nbformat_minor"]}  # fmt: skip
    msgs = [{"ts": f"17000000{i:02d}.000100", "text": f"m{i}", "user": "U1", "type": "message"} for i in range(5)]
    arr = write(tmp_path, "c1.json", json.dumps([*msgs, {**msgs[0], "subtype": "join"}]))
    arr2 = write(tmp_path, "c2.json", json.dumps([*msgs[:3], {**msgs[1], "files": []}]))
    sig = probe_file(arr).signature
    assert sig == probe_file(arr2).signature  # keys only a few items have do not change the signature
    assert sig["structure"] == {"type": "array", "items": "object", "keys": ["text", "ts", "type", "user"]}
    shape = write(tmp_path, "c3.json", json.dumps([{"lat": 1.5, "lon": 2.5}] * 3))
    assert probe_file(shape).signature_hash != probe_file(arr).signature_hash  # another record shape, same .json
    lines = write(tmp_path, "e.jsonl", '{"a": 1}\n{"a": 2, "b": 3}\n{"a": 4}\n')
    assert probe_file(lines).signature["structure"] == {"type": "jsonl", "keys": ["a"]}

    msg = email.message.EmailMessage()
    msg["From"], msg["To"], msg["Subject"] = "Alice <a@x.org>", "Bob <b@x.org>", "Budget"
    msg.set_content("Hello Bob")
    eml = tmp_path / "m.eml"
    eml.write_bytes(bytes(msg))
    p = probe_file(eml)
    assert p.kind == "email" and p.signature["mime"] == "message/rfc822" and "Subject" in p.structure["headers"]

    deck = probe_file(make_pptx(tmp_path / "d.pptx", ["Roadmap"]))
    assert deck.kind == "zip" and deck.signature["magic"] == "504b0304"
    assert deck.signature["structure"]["top"] == ["[Content_Types].xml", "_rels/", "docProps/", "ppt/"]
    assert any(name.startswith("ppt/slides/slide1.xml") for name, _ in deck.structure["members"])

    import pyarrow as pa_
    import pyarrow.parquet as pq

    pq.write_table(pa_.table({"city": ["Oslo", "Bergen"], "temp": [3.5, 4.25]}), tmp_path / "w.parquet")
    p = probe_file(tmp_path / "w.parquet")
    assert p.kind == "parquet" and p.structure["num_rows"] == 2 and p.structure["columns"][0] == ["city", "string"]
    assert p.sample.startswith("00000000  50 41 52 31")


# ------------------------------------------------------------------------------------------------ raw text, tokens
def test_raw_dump_per_format(tmp_path):
    gpx = write(tmp_path, "t.gpx", '<?xml version="1.0"?><gpx creator="Garmin Connect" xmlns="http://x.org/GPX">'
                "<!-- Hidden Comment --><trkpt lat=\"47.644548\" lon=\"-122.326897\"><time>2024-03-05T12:30:00Z"
                "</time><name>Lake &amp; Union</name></trkpt></gpx>")  # fmt: skip
    d = raw_dump(gpx, 10**6)
    assert {"Garmin Connect", "47.644548", "-122.326897", "Lake & Union"} <= set(d.expect.splitlines())
    assert "x.org" not in d.expect and "Hidden" not in d.expect and "trkpt" in d.universe and not d.capped

    deck = raw_dump(make_pptx(tmp_path / "d.pptx", ["Roadmap Review"]), 10**6)
    assert "Roadmap Review" in deck.expect and "Roadmap Review body with 42 items" in deck.expect
    assert "Click to edit Master" not in deck.expect and "Click to edit Master" in deck.universe  # layout boilerplate

    nb = {"cells": [{"cell_type": "markdown", "source": ["# Results\n", "Accuracy 0.93"]},
                    {"cell_type": "code", "source": "x = 1", "outputs": [{"data": {"image/png": "iVBORw0KGgo" * 40}}]}],
          "metadata": {"kernelspec": {"name": "python3"}}, "nbformat": 4, "nbformat_minor": 5}  # fmt: skip
    d = raw_dump(write(tmp_path, "n.ipynb", json.dumps(nb)), 10**6)
    assert "Accuracy 0.93" in d.expect and "iVBORw0" not in d.expect and "kernelspec" not in d.expect
    assert "kernelspec" in d.universe and "python3" not in d.expect and "python3" in d.universe
    assert "markdown" not in d.expect and d.expect.splitlines() == ["# Results", "Accuracy 0.93", "x = 1"]

    msg = email.message.EmailMessage()
    msg["From"], msg["Subject"], msg["X-Mailer"] = "Alice Smith <a@x.org>", "Café budget", "Zork Mail 9"
    msg.set_content("Total is 1,234.50 EUR — approved", cte="quoted-printable")
    msg.add_alternative("<html><style>Arial</style><p>Total is <b>1,234.50</b> EUR</p></html>", subtype="html")
    eml = tmp_path / "m.eml"
    eml.write_bytes(bytes(msg))
    d = raw_dump(eml, 10**6)
    assert "Total is 1,234.50 EUR — approved" in d.expect and "Café budget" in d.expect
    assert "Zork" not in d.expect and "Zork Mail 9" in d.universe and "Arial" not in d.expect

    import pyarrow as pa_
    import pyarrow.parquet as pq

    pq.write_table(pa_.table({"city": ["Oslo"], "temp": [3.25]}), tmp_path / "w.parquet")
    d = raw_dump(tmp_path / "w.parquet", 10**6)
    assert d.expect.splitlines() == ["Oslo", "3.25"] and "city" in d.universe
    assert raw_dump(gpx, 50).capped


def test_tokens_normalise_numbers_and_dates():
    assert [canon(x) for x in ("1,234.50", "007", "-3.50", "0.0", "1e3")] == ["1234.5", "7", "3.5", "0", "1000"]
    toks = expected_tokens("On 5 Mar 2024 and Mar 6, 2024 and 2024-03-07T10:00:00Z, Oslo paid 1,234.50 (v2, x-9).")
    assert ("d", "2024-03-05", ()) in toks and ("d", "2024-03-06", ()) in toks and ("d", "2024-03-07", ()) in toks
    assert ("n", "1234.5", ("1", "234.5")) in toks and ("w", "oslo", ()) in toks
    assert not any(k[0] == "n" and k[1] in ("2", "9", "10") for k in toks)  # inside words and dates
    src = contract.ParsedSource("x", texts=[contract.ParsedText("Oslo on 2024-03-05 and 2024/03/06")],
                                tables=[contract.ParsedTable(None, "t", [contract.ColumnSpec("v", "REAL")],
                                                             [[1234.5]])])  # fmt: skip
    have = output_tokens(src)
    assert all(have.has(k) for k in toks if k[1] not in ("2024-03-07",))


# ------------------------------------------------------------------------------------------------ writer
def test_writer_prompt_and_code_extraction(tmp_path):
    cfg = load_config(FIXTURE_CONFIG).parsergen
    probe = probe_file(write(tmp_path, "a.wxl", WXL))
    system, user = (m["content"] for m in build_messages(probe, cfg, ["pandas", "lxml"]))
    assert '"table_index"' in system and '"INTEGER"' in system  # the contract schema
    assert "pandas, lxml" in system and "Lenient parsing" in system and "Deterministic" in system
    assert '"warnings"' in system and "must never raise because one record is malformed" in system
    user = build_messages(probe, cfg, [], None, [("old.wxl", "#WXLOG v1\nstation: X")])[1]["content"]
    assert "Other files of this format that the previous version already parses" in user
    assert "old.wxl:\n```\n#WXLOG v1\nstation: X\n```" in user
    assert "90%" in system and "within 20 s" in system and '"file_name": "a.wxl"' in user and "#WXLOG v2" in user
    fb = Feedback("def parse(path):\n    return {}", "- [FAIL] contract: 1 problems", REUSE_CONTEXT)
    user = build_messages(probe, cfg, [], fb)[1]["content"]
    assert REUSE_CONTEXT in user and "```python\ndef parse(path):\n    return {}\n```" in user and "[FAIL]" in user

    assert extract_code("<think>```python\nx = 1\n```</think>```py\ndef parse(p):\n    return {}\n```")[0] == (
        "def parse(p):\n    return {}\n"
    )
    assert extract_code("def parse(path):\n    return {}")[0].startswith("def parse")
    assert extract_code("```python\ndef parse(path):\n    return {")[0].startswith("def parse")  # cut off
    assert extract_code("Sorry, I cannot.") == (None, extract_code(None)[1]) and extract_code(None)[1]


FORMAT_TOKENS = (
    "ics", "vcf", "srt", "bib", "gpx", "eml", "epub", "parquet", "pptx", "ipynb", "slack", "health", "trk", "channel:",
    "vcard", "vevent", "bibtex", "notebook", "slide", "e-book", "ebook", "subtitle", "calendar", "contact",
    "nbformat", "ebooklib",
)  # fmt: skip


def test_rendered_writer_prompts_name_no_concrete_format(tmp_path):
    """General mechanisms only: every prompt the writer can get (system prompt with the full installed package list,
    first try, retry with the lenient rule, regeneration with earlier files) names no concrete format or package for
    one. The probe and file heads are the file's own data, so the sample here is a neutral one."""
    cfg = load_config(FIXTURE_CONFIG).parsergen
    probe = probe_file(write(tmp_path, "a.wxl", WXL))
    libs = list(SANDBOX_LIBRARIES)  # what the Docker sandbox reports
    retry = Feedback("def parse(path):\n    return {}", "report\n\n" + LENIENT_RULE,
                     RETRY_CONTEXT.format(attempt=2, max_attempts=3))  # fmt: skip
    reuse = Feedback("def parse(path):\n    return {}", "report", REUSE_CONTEXT)
    rendered = []
    for fb, others in ((None, None), (retry, None), (reuse, [("old.wxl", "#WXLOG v1")])):
        rendered += [m["content"] for m in build_messages(probe, cfg, libs, fb, others)]
    text = "\n".join(rendered).lower()
    for token in FORMAT_TOKENS:
        assert token not in text, (token, text[max(0, text.find(token) - 60) : text.find(token) + 60])
    system = rendered[0]
    assert "these preinstalled packages: numpy, pandas, pyarrow, lxml, beautifulsoup4, openpyxl." in system
    assert "guard optional imports and fall back to the standard library" in system
    assert "section:1" in system  # the contract's origin example, neutral


def test_prompt_lists_only_general_packages():
    assert prompt_libraries(list(SANDBOX_LIBRARIES)) == ["numpy", "pandas", "pyarrow", "lxml", "beautifulsoup4",
                                                         "openpyxl"]  # fmt: skip
    assert {"python-pptx", "gpxpy", "nbformat", "ebooklib"} <= set(SANDBOX_LIBRARIES) - GENERAL_LIBRARIES
    assert prompt_libraries(["gpxpy", "lxml", "pyyaml"]) == ["lxml", "pyyaml"]


# ------------------------------------------------------------------------------------------------ sandbox
def test_local_sandbox_outcomes(tmp_path, load):
    settings = load(overrides=["parsergen.timeout_s=1", "parsergen.max_output_mb=1"]).parsergen
    box = LocalSubprocessSandbox(settings)
    sample = write(tmp_path, "a.wxl", WXL)
    r = box.run("import sys\ndef parse(path):\n    print('noise'); print('more', file=sys.stderr)\n"
                "    return {'format': 'x', 'n': open(path).read().count('|')}\n", sample)  # fmt: skip
    assert (r.status, r.output) == ("ok", {"format": "x", "n": 18}) and "noise" in r.stderr_tail
    r = box.run("def parse(path):\n    raise ValueError('bad header')\n", sample)
    assert (r.status, r.error_type, r.error) == ("error", "ValueError", "bad header")
    assert 'File "parser.py", line 2, in parse' in r.traceback and "_omnirag_runner" not in r.traceback
    assert box.run("import os\ndef parse(path):\n    os._exit(3)\n", sample).status == "crash"
    assert box.run("def parse(path):\n    return {'x': 'y' * 2_000_000}\n", sample).status == "too_large"
    assert box.run("def parse(path):\n    return float('nan')\n", sample).status == "error"
    r = box.run(LOOP, sample)
    assert r.status == "timeout" and r.seconds < 5
    assert "pandas" in box.libraries() and "bs4" not in box.libraries()
    escaped = "import os, time\ndef parse(path):\n    if os.fork() == 0:\n        os.setsid()\n        time.sleep(6)\n"
    escaped += "        os._exit(0)\n    return {'format': 'x'}\n"
    r = box.run(escaped, sample)  # a child that left the session holds the pipes: run() still returns promptly
    assert r.status == "ok" and r.seconds < 4


def test_run_result_mapping():
    def done(code, out=b""):
        return _Completed(code, out, "", False, False, 0.1)

    r = _result(done(0, b'{"ok": true, "result": {"x": NaN}}'), 5, 100)
    assert (r.status, r.error) == ("error", "the result contains NaN (not JSON)")
    assert _result(done(128 + signal.SIGXCPU), 5, 100).status == "timeout"  # RLIMIT_CPU through `timeout`
    assert _result(done(-signal.SIGXCPU), 5, 100).status == "timeout"
    assert _result(done(124), 5, 100, timeout_codes=(124,)).status == "timeout"
    assert _result(done(137), 5, 100).error == "exit code 137 (killed; out of memory?), no result"


def test_docker_command_flags(tmp_path, load):
    box = DockerSandbox(load().parsergen)
    cmd = box.command("omnirag-pg-x", tmp_path / "parser", tmp_path / "a.wxl", "/data/a.wxl")
    joined = " ".join(cmd)
    for flag in ("--rm", "--pull never", "--network none", "--memory 1024m", "--cpus 1", "--read-only",
                 "--tmpfs /tmp:rw,size=256m,noexec,nosuid",
                 "--cap-drop ALL", "--user 65534:65534", "target=/parser,readonly", "target=/data/a.wxl,readonly",
                 "omnirag-sandbox:1 timeout -k 5 20 python -I -B"):  # fmt: skip
        assert flag in joined
    missing = DockerSandbox(load(overrides=["parsergen.docker_bin=/nonexistent/docker"]).parsergen)
    with pytest.raises(SandboxUnavailable, match="docker build -t omnirag-sandbox:1 ops/sandbox"):
        missing.ensure_available()


def _docker_image_ready() -> bool:
    try:
        cmd = ["docker", "image", "inspect", "omnirag-sandbox:1"]
        return subprocess.run(cmd, capture_output=True, timeout=20, check=False).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


@pytest.mark.skipif(not _docker_image_ready(), reason="Docker or the omnirag-sandbox:1 image is not available")
def test_docker_sandbox_smoke(tmp_path, load):
    box = DockerSandbox(load(overrides=["parsergen.timeout_s=60"]).parsergen)
    sample = write(tmp_path, "a.wxl", WXL)
    r = box.run(GOOD, sample)
    assert r.status == "ok" and r.output["tables"][0]["rows"][0][0] == "2024-03-05 06:00"
    net = box.run("import socket\ndef parse(path):\n    socket.create_connection(('1.1.1.1', 53), 3)\n", sample)
    assert net.status == "error"  # no network
    report = run_checks(box, GOOD, [sample], box.settings, Tracer.null())
    assert report.passed, report.to_text()


# ------------------------------------------------------------------------------------------------ checks
def test_good_parser_passes_every_check(tmp_path, load):
    settings = load().parsergen
    sample = write(tmp_path, "a.wxl", WXL)
    report = run_checks(LocalSubprocessSandbox(settings), GOOD, [sample], settings, Tracer.null())
    assert report.passed, report.to_text()
    assert [c.name for c in report.checks] == [
        "module", "runs", "contract", "skipped", "structure", "coverage", "roundtrip", "empty_columns", "idempotence",
        "malformed",
    ]  # fmt: skip
    assert report.summary() == "all checks passed" and report.outputs[str(sample)]["format"] == "wxlog"
    assert "warnings" not in report.outputs[str(sample)] and report.warnings == {str(sample): []}
    malformed = report.checks[-1]
    assert malformed.detail.startswith("returned whole records (the last possibly cut short)")
    assert malformed.detail.endswith("(its end marker 'END' is missing)")


@pytest.mark.parametrize("check", list(BAD))
def test_each_bad_parser_fails_its_check(tmp_path, load, check):
    settings = load().parsergen
    sample = write(tmp_path, "a.wxl", WXL)
    report = run_checks(LocalSubprocessSandbox(settings), BAD[check], [sample], settings, Tracer.null())
    assert [c.name for c in report.failed()] == [check], report.to_text()
    assert f"[FAIL] {TITLE[check]}" in report.to_text()


def test_check_report_details(tmp_path, load):
    settings = load().parsergen
    box, sample = LocalSubprocessSandbox(settings), write(tmp_path, "a.wxl", WXL)
    text = run_checks(box, BAD["coverage"], [sample], settings, Tracer.null()).to_text()
    assert "need 90%" in text and 'missing: "2024-03-06 06:00"' in text and '"Kari"' in text
    text = run_checks(box, BAD["roundtrip"], [sample], settings, Tracer.null()).to_text()
    assert "not in the file:" in text and ("skies" in text or "utc" in text)
    text = run_checks(box, BAD["idempotence"], [sample], settings, Tracer.null()).to_text()
    assert "first difference: result.meta.pid" in text
    text = run_checks(box, BAD["malformed"], [sample], settings, Tracer.null()).to_text()
    assert "that the full file's result does not have: whole records only" in text
    assert "(the cut copy lacks the file's end marker 'END')" in text
    assert '"Invented weather"]: not a row of the full file' in text
    report = run_checks(box, BAD["runs"], [sample], settings, Tracer.null())
    assert "raised RuntimeError: boom" in report.to_text() and "Not run because an earlier check failed" in (
        report.to_text()
    )


WJS = json.dumps({"station": "Tromso Langnes", "obs": [{"t": "2024-03-05", "temp": -7.5, "sky": "Aurora"},
                                                        {"t": "2024-03-06", "temp": -9.25, "sky": "Snow"}]})  # fmt: skip
WJS_STRICT = """
import json


def parse(path):
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    rows = [[o["t"], o["temp"], o["sky"]] for o in data["obs"]]
    cols = [{"name": "t", "type": "TEXT"}, {"name": "temp", "type": "REAL"}, {"name": "sky", "type": "TEXT"}]
    return {"format": "wjs", "title": data["station"], "texts": [{"text": data["station"]}],
            "tables": [{"origin": "obs", "columns": cols, "rows": rows}]}
"""
# Too permissive: on invalid JSON it scrapes words into a text the full file's result does not have.
WJS_LENIENT = WJS_STRICT.replace(
    "        data = json.load(f)",
    "        raw = f.read()\n    try:\n        data = json.loads(raw)\n    except ValueError:\n        import re\n"
    "        words = ' '.join(re.findall(r'[A-Z][a-z]+', raw))\n"
    "        return {'format': 'wjs', 'texts': [{'text': 'Partial file, words found: ' + words}]}",
)

# TLOG: the same records with no end marker, so a shortened file is a valid file of the format.
TLOG = "# sensor TLOG\n" + "".join(
    f"2024-03-{5 + i // 3:02d} {6 * (i % 3) + 6:02d}:00 | temp={t} | wind={w} | {sky}\n"
    for i, (t, w, sky) in enumerate([("-3.5", 12, "Cloudy"), ("1.2", 8, "Sunny"), ("-0.4", 15, "Snow showers"),
                                     ("-6.1", 4, "Clear"), ("2.9", 6, "Partly Cloudy"), ("0.3", 11, "Fog")])
)  # fmt: skip
TLOG_PARSER = """
def parse(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for ln in f:
            if ln.startswith("#") or not ln.strip():
                continue
            parts = [p.strip() for p in ln.split("|")]
            if len(parts) != 4:
                continue  # a cut record is left out
            rows.append([parts[0], float(parts[1].split("=")[1]), int(parts[2].split("=")[1]), parts[3]])
    cols = [{"name": "time", "type": "TEXT"}, {"name": "temp", "type": "REAL"}, {"name": "wind", "type": "INTEGER"},
            {"name": "sky", "type": "TEXT"}]
    return {"format": "tlog", "tables": [{"origin": "records", "columns": cols, "rows": rows}],
            "texts": [{"text": "sensor TLOG records", "kind": "table_text", "table_index": 0}]}
"""
# A last line without a line break may have been cut inside its last field: this version raises for it.
# Keeps a cut record with the fields it did not reach as null: a cut record, not changed values.
TLOG_KEEPS_CUT = TLOG_PARSER.replace(
    "                continue  # a cut record is left out",
    "                rows.append([parts[0], None, None, None])\n                continue",
)
# Fills a cut record with made-up defaults: changed values.
TLOG_DEFAULTS = TLOG_PARSER.replace(
    "                continue  # a cut record is left out",
    "                rows.append([parts[0], 0.0, 0, 'Unknown'])\n                continue",
)
# Rows newest first: a cut record then comes first, where only whole records are allowed.
TLOG_REVERSED = TLOG_PARSER.replace("    cols = [", "    rows.reverse()\n    cols = [")

EML_PARSER = """
import email
import email.policy


def parse(path):
    with open(path, "rb") as f:
        msg = email.message_from_binary_file(f, policy=email.policy.default)
    rows = [[k, str(msg[k])] for k in ("From", "To", "Subject", "Date") if msg[k] is not None]
    body = msg.get_body(("plain",))
    texts = [{"text": body.get_content(), "section": str(msg["Subject"])}] if body is not None else []
    texts.append({"text": "message headers", "kind": "table_text", "table_index": 0})
    return {"format": "eml", "title": str(msg["Subject"]), "texts": texts,
            "tables": [{"origin": "headers", "columns": [{"name": "header", "type": "TEXT"},
                                                          {"name": "value", "type": "TEXT"}], "rows": rows}]}
"""


def cut_copy(data: bytes, settings) -> bytes:
    return data[: max(1, int(len(data) * settings.truncate_fraction))]


def test_malformed_input_rules(tmp_path, load):
    settings = load().parsergen
    box = LocalSubprocessSandbox(settings)
    wjs = write(tmp_path, "obs.wjs", WJS)
    report = run_checks(box, WJS_STRICT, [wjs], settings, Tracer.null())  # a cut JSON document cannot be read
    assert report.passed and report.checks[-1].detail.startswith("raised JSONDecodeError on a copy cut")
    report = run_checks(box, WJS_LENIENT, [wjs], settings, Tracer.null())
    assert [c.name for c in report.failed()] == ["malformed"]
    assert "that the full file's result does not have" in report.failed()[0].detail
    wxl = write(tmp_path, "a.wxl", WXL)
    report = run_checks(box, GOOD, [wxl], settings, Tracer.null())  # END missing: the records before the cut
    assert report.passed, report.to_text()
    assert report.checks[-1].detail.endswith("(its end marker 'END' is missing)")
    # the pre-contract strict parser raises on the cut text copy: a failure that carries the lenient-parsing rule
    report = run_checks(box, STRICT, [wxl], settings, Tracer.null())
    (bad,) = report.failed()
    assert bad.name == "malformed" and bad.raised and report.raised
    assert "raised ValueError on a copy cut" in bad.detail and "must not make parse raise" in bad.detail
    assert "`warnings`" in bad.detail and any("Traceback" in e or "ValueError" in e for e in bad.examples)

    tlog = write(tmp_path, "a.tlog", TLOG)
    at42 = load(overrides=["parsergen.truncate_fraction=0.42"]).parsergen
    assert cut_copy(TLOG.encode(), at42).endswith(b"2024-03-05 18:00 | t")  # inside the third record
    for code in (TLOG_PARSER, TLOG_KEEPS_CUT):  # the cut record left out, or kept with its unreached fields null
        report = run_checks(box, code, [tlog], at42, Tracer.null())
        assert report.passed, report.to_text()
        assert report.checks[-1].detail.startswith("returned whole records (the last possibly cut short)")
    report = run_checks(box, TLOG_DEFAULTS, [tlog], at42, Tracer.null())
    assert [c.name for c in report.failed()] == ["malformed"], report.to_text()
    assert "not its beginning either (a cut last record may only lack the end of its values)" in report.to_text()
    # cut inside the last field: the last row ends "Snow" of "Snow showers", a prefix of the real record
    assert cut_copy(TLOG.encode(), settings).endswith(b"wind=15 | Snow")
    report = run_checks(box, TLOG_PARSER, [tlog], settings, Tracer.null())
    assert report.passed, report.to_text()
    report = run_checks(box, TLOG_REVERSED, [tlog], settings, Tracer.null())  # the cut record is not the last row
    assert [c.name for c in report.failed()] == ["malformed"] and '"Snow"]: not a row of the full' in report.to_text()
    # a file without a trailing newline parses normally, its last record included
    bare = write(tmp_path, "bare.tlog", TLOG.rstrip("\n"))
    report = run_checks(box, TLOG_PARSER, [bare], settings, Tracer.null())
    assert report.passed, report.to_text()
    assert report.outputs[str(bare)]["tables"][0]["rows"][-1] == ["2024-03-06 18:00", 0.3, 11, "Fog"]

    msg = email.message.EmailMessage()
    msg["From"], msg["To"], msg["Subject"] = "Alice Smith <alice@example.org>", "Bob Jones <bob@example.org>", "Atlas"
    msg["Date"] = "Tue, 05 Mar 2024 12:30:00 +0000"
    msg.set_content("\n\n".join(f"Paragraph {i}: the Atlas review covered region {i} and budget line {i}." for i in
                                range(1, 25)))  # fmt: skip
    eml = tmp_path / "m.eml"
    eml.write_bytes(bytes(msg))
    assert b"Paragraph" in cut_copy(bytes(msg), settings)  # the cut lands in the body
    report = run_checks(box, EML_PARSER, [eml], settings, Tracer.null())
    assert report.passed, report.to_text()  # a body cut mid-sentence is the start of the full body
    assert report.checks[-1].detail.startswith("returned whole records (the last possibly cut short)")


LENIENT_ECHO = """
def parse(path):
    with open(path, encoding="utf-8", errors="replace") as f:
        return {"format": "raw", "texts": [{"text": ln.rstrip("\\n")} for ln in f if ln.strip()]}
"""


def test_malformed_cut_moves_to_a_character_boundary(tmp_path, load):
    text = "".join(f"Line {i}: café crème brûlée in Zürich costs €{i}.\n" for i in range(12))
    data = text.encode()
    p = data.index("€".encode(), len(data) // 2) + 1  # a byte inside the euro sign (3 bytes)
    fraction = (p + 0.5) / len(data)
    settings = load(overrides=[f"parsergen.truncate_fraction={fraction}"]).parsergen
    assert int(len(data) * fraction) == p and data[p] & 0xC0 == 0x80  # the raw cut splits the character
    sample = write(tmp_path, "notes.txt", text)
    report = run_checks(LocalSubprocessSandbox(settings), LENIENT_ECHO, [sample], settings, Tracer.null())
    malformed = next(c for c in report.checks if c.name == "malformed")
    assert malformed.passed, report.to_text()
    assert f"cut to its first {p - 1} of {len(data)} bytes" in malformed.detail  # moved back to the euro sign
    # a lenient decode of a split character (trailing U+FFFD) is still the beginning of the real value
    full = {"texts": [{"text": "costs €5."}], "tables": [{"rows": [["Zürich", "café"]]}]}
    for row in (["Zürich", "caf\ufffd"], ["Z\ufffd", None]):
        cut = {"texts": [{"text": "costs \ufffd"}], "tables": [{"rows": [row]}]}
        assert not_in_full(cut, full, cut_last_record=True) == [], row
    assert not_in_full({"texts": [{"text": "costs X\ufffd"}]}, full, cut_last_record=True)  # changed: still caught


def vcards(n: int) -> str:
    names = ["Alice Johnson", "Bob Martinez", "Carol Nguyen", "David Okafor", "Erin Walsh", "Frank Osei", "Grace Liu",
             "Hiro Tanaka", "Ines Duarte", "Jamal Reed", "Kofi Mensah", "Lena Fischer"]  # fmt: skip
    return "".join(
        f"BEGIN:VCARD\nVERSION:3.0\nFN:{fn}\nORG:{fn.split()[1]} Holdings\nTEL;TYPE=WORK:+1-555-01{i:02d}\n"
        f"BDAY:19{70 + i}-0{1 + i % 9}-1{i % 9}\nNOTE:Met at Summit {2010 + i} in {['Oslo', 'Lima', 'Pune'][i % 3]}\n"
        "END:VCARD\n"
        for i, fn in enumerate(names[:n])
    )


VCF_STRICT = """
def parse(path):
    with open(path, encoding="utf-8") as f:
        lines = [ln.rstrip("\\n") for ln in f]
    rows, cur = [], None
    for ln in lines:
        if ln == "BEGIN:VCARD":
            cur = {}
        elif ln == "END:VCARD":
            rows.append(cur)
            cur = None
        elif cur is not None and ":" in ln:
            key, value = ln.split(":", 1)
            cur[key.split(";")[0].lower()] = value
    if cur is not None:
        raise ValueError("missing END:VCARD")
    cols = ["version", "fn", "org", "tel", "bday", "note"]
    return {"format": "vcard", "texts": [{"text": "Contacts", "kind": "table_text", "table_index": 0}],
            "tables": [{"origin": "vcards", "columns": [{"name": c, "type": "TEXT"} for c in cols],
                        "rows": [[r.get(c) for c in cols] for r in rows]}]}
"""
VCF_PERMISSIVE = VCF_STRICT.replace('raise ValueError("missing END:VCARD")', "rows.append(cur)")  # partly read
VCF_SKIP = VCF_STRICT.replace('raise ValueError("missing END:VCARD")', "pass  # the unterminated card is skipped")
LINE_ECHO = """
def parse(path):
    with open(path, encoding="utf-8") as f:
        return {"format": "raw", "texts": [{"text": ln.rstrip("\\n")} for ln in f if ln.strip()]}
"""


def test_vcard_structure_and_end_marker(tmp_path, load):
    settings = load().parsergen
    box = LocalSubprocessSandbox(settings)
    vcf = write(tmp_path, "many.vcf", vcards(12))
    d = raw_dump(vcf, 10**6)
    assert "Alice Johnson" in d.expect.splitlines() and "+1-555-0100" in d.expect.splitlines()
    assert "VCARD" not in d.expect and "TYPE" not in d.expect and "WORK" not in d.expect  # keys and markers
    assert {"BEGIN:VCARD", "TEL;TYPE=WORK:"} <= set(d.universe.splitlines()) and d.keys["FN"] == 12
    report = run_checks(box, VCF_SKIP, [vcf], settings, Tracer.null())
    assert report.passed, report.to_text()
    assert next(c for c in report.checks if c.name == "coverage").value == 1.0
    at45 = load(overrides=["parsergen.truncate_fraction=0.45"]).parsergen
    assert cut_copy(vcards(12).encode(), at45).endswith(b"ORG:Osei Ho")  # cut inside the sixth card
    report = run_checks(box, VCF_STRICT, [vcf], at45, Tracer.null())  # raises on the unterminated card
    assert [c.name for c in report.failed()] == ["malformed"] and report.raised
    assert "raised ValueError on a copy cut to its first" in report.failed()[0].detail
    for code in (VCF_SKIP, VCF_PERMISSIVE):  # the half card skipped, or partly read (its values the real beginnings)
        report = run_checks(box, code, [vcf], at45, Tracer.null())
        assert report.passed, report.to_text()
        assert report.checks[-1].detail.endswith("(its end marker 'END:VCARD' is missing)")
    changed = VCF_STRICT.replace(
        'raise ValueError("missing END:VCARD")', "rows.append({**cur, 'org': cur['org'] + 'ings'})"
    )
    report = run_checks(box, changed, [vcf], at45, Tracer.null())  # a completed (changed) value is not accepted
    assert [c.name for c in report.failed()] == ["malformed"] and "rows[5]" in report.to_text()
    assert "(the cut copy lacks the file's end marker 'END:VCARD')" in report.failed()[0].detail
    report = run_checks(box, LINE_ECHO, [vcf], at45, Tracer.null())
    assert [c.name for c in report.failed()] == ["structure"]  # no table (the cut line is a beginning of a line)
    assert "no table with 2 or more rows" in report.failed()[0].detail
    # four cards cut three bytes into the third: the strict parser drops the started card, which is accepted
    at51 = load(overrides=["parsergen.truncate_fraction=0.51"]).parsergen
    four = write(tmp_path, "four.vcf", vcards(4))
    assert cut_copy(vcards(4).encode(), at51).endswith(b"END:VCARD\nBEG")
    report = run_checks(box, VCF_STRICT, [four], at51, Tracer.null())
    assert report.passed, report.to_text()
    assert report.checks[-1].detail.startswith("returned whole records") and "'END:VCARD'" in (report.checks[-1].detail)


HTML_PAGE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="UTF-8"><title>Quarterly Review Q3 2024</title>
<link rel="stylesheet" href="/static/css/Main-2024.css?v=17"><style>.Hero{margin:12px}</style></head>
<body><nav class="Top-Nav"><a href="/team?id=42" title="Team Directory">Team</a></nav>
<img src="/img/Chart_Q3_v2.png" alt="Revenue Chart Q3" width="640" height="480">
<h1>Quarterly Review</h1><p>Revenue grew 14% to $2,350,000 in Q3 2024, led by Nordic sales under Maria Lopez.</p>
<table class="Grid" data-rows="3"><tr><th>Region</th><th>Revenue</th></tr>
<tr><td>Nordics</td><td>1,200,000</td></tr><tr><td>Iberia</td><td>650,000</td></tr></table>
<footer data-build="20240930.1185">Contact Finance Ops</footer></body></html>
"""
HTML_PARSER = """
from html.parser import HTMLParser


class _P(HTMLParser):
    def __init__(self):
        super().__init__()
        self.out, self.skip, self.title, self.in_title, self.rows, self.row, self.cell = [], 0, None, False, [], None, None
        self.alts = []

    def handle_starttag(self, tag, attrs):
        self.skip += tag in ("script", "style")
        self.in_title = self.in_title or tag == "title"
        if tag == "img" and dict(attrs).get("alt"):
            self.alts.append(dict(attrs)["alt"])
        if tag == "tr":
            self.row = []
        if tag in ("td", "th"):
            self.cell = ""

    def handle_endtag(self, tag):
        self.skip -= tag in ("script", "style")
        self.in_title = self.in_title and tag != "title"
        if tag in ("td", "th") and self.row is not None:
            self.row.append(self.cell.strip())
            self.cell = None
        if tag == "tr" and self.row is not None:
            self.rows.append(self.row)
            self.row = None

    def handle_data(self, d):
        if self.skip:
            return
        if self.in_title:
            self.title = d.strip()
        elif self.cell is not None:
            self.cell += d
        elif d.strip():
            self.out.append(d.strip())


def parse(path):
    with open(path, encoding="utf-8") as f:
        src = f.read()
    if "</html>" not in src.lower():
        raise ValueError("truncated html")
    p = _P()
    p.feed(src)
    p.close()
    texts = [{"text": t} for t in p.out] + [{"text": a, "kind": "image_caption"} for a in p.alts]
    texts.append({"text": "Revenue by region", "kind": "table_text", "table_index": 0})
    cols = [{"name": h.lower(), "type": "TEXT"} for h in p.rows[0]]
    return {"format": "html", "title": p.title, "texts": texts,
            "tables": [{"origin": "table:1", "columns": cols, "rows": p.rows[1:]}]}
"""


def test_html_attributes_are_not_expected_content(tmp_path, load):
    settings = load().parsergen
    page = write(tmp_path, "review.htm", HTML_PAGE)
    d = raw_dump(page, 10**6)
    assert "Revenue Chart Q3" in d.expect.splitlines() and "Team Directory" not in d.expect  # alt yes, title no
    for attr in ("640", "Main-2024", "Top-Nav", "20240930.1185", "UTF-8"):
        assert attr not in d.expect and attr in d.universe
    report = run_checks(LocalSubprocessSandbox(settings), HTML_PARSER, [page], settings, Tracer.null())
    assert report.passed, report.to_text()


BOOL_PARSER = """
import json


def parse(path):
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    cols = [{"name": c, "type": "TEXT"} for c in ("user", "text", "is_bot", "edited", "thread")]
    text = lambda v: "null" if v is None else ("true" if v else "false")
    rows = [[m["user"], m["text"], text(m["is_bot"]), text(m["edited"]), text(m["thread"])] for m in data]
    return {"format": "slk", "tables": [{"origin": "messages", "columns": cols, "rows": rows}],
            "texts": [{"text": "Messages", "kind": "table_text", "table_index": 0}]}
"""


def test_booleans_and_nulls_are_traceable(tmp_path, load):
    settings = load(overrides=["parsergen.roundtrip_samples=40"]).parsergen
    msgs = [{"user": "U0A1", "text": "Deploy finished for Atlas", "is_bot": True, "edited": False, "thread": None},
            {"user": "U0B2", "text": "Thanks Priya, looks good", "is_bot": False, "edited": True, "thread": None}]  # fmt: skip
    chan = write(tmp_path, "chan.slk", json.dumps(msgs))
    assert {"true", "false", "null", "1", "0"} <= set(raw_dump(chan, 10**6).universe.splitlines())
    report = run_checks(LocalSubprocessSandbox(settings), BOOL_PARSER, [chan], settings, Tracer.null())
    assert report.passed, report.to_text()
    import pyarrow as pa_
    import pyarrow.parquet as pq

    pq.write_table(pa_.table({"ok": [True, None]}), tmp_path / "b.parquet")
    assert {"true", "null", "1"} <= set(raw_dump(tmp_path / "b.parquet", 10**6).universe.splitlines())


def test_binary_and_zip_members(tmp_path):
    import random

    rnd = random.Random(1)
    clip = tmp_path / "clip.heic"
    clip.write_bytes(b"\x00\x00\x00\x18ftypheic" + bytes(rnd.getrandbits(8) for _ in range(200_000)))
    assert expected_tokens(raw_dump(clip, 10**6).expect) == {}  # random bytes expect nothing
    blob = tmp_path / "rec.bin"
    blob.write_bytes(b"\x00\x01" * 50 + b"Quarterly revenue report for Iberia\x00\x02ab\x07" * 3)
    assert raw_dump(blob, 10**6).expect.splitlines() == ["Quarterly revenue report for Iberia"] * 3

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("media/big.png", bytes(rnd.getrandbits(8) for _ in range(50_000)))
        z.writestr("data/blob", b"\x00\x01" * 50_000)
        z.writestr("data/a.txt", "Alpha Beta")
        for i in range(3):
            z.writestr(f"data/part{i}.txt", f"Part{i} " * 150)
    path = tmp_path / "x.bundle"
    path.write_bytes(buf.getvalue())
    d = raw_dump(path, 10**6)
    assert d.expect.splitlines()[0] == "Alpha Beta" and "media/big.png" in d.universe and not d.capped
    small = raw_dump(path, 1500)  # one decompressed-bytes budget across members
    assert small.capped and len(small.expect) <= 1500 and "Part2" not in small.expect


def test_timeout_is_a_runs_failure(tmp_path, load):
    settings = load(overrides=["parsergen.timeout_s=1"]).parsergen
    report = run_checks(LocalSubprocessSandbox(settings), LOOP, [write(tmp_path, "a.wxl", WXL)], settings,
                        Tracer.null())  # fmt: skip
    assert [c.name for c in report.checks] == ["module", "runs"] and not report.passed
    assert "timed out (no result within 1 s)" in report.to_text()


# ------------------------------------------------------------------------------------------------ generator
def test_good_parser_accepted_and_registered(tmp_path):
    gen, transport, tracer = make(tmp_path, [reply(GOOD)])
    sample = write(tmp_path, "obs.wxl", WXL)
    detection = detect(sample)
    parsed = gen(sample, detection)
    assert parsed.format == "wxlog" and parsed.title == "Oslo Blindern" and len(parsed.tables[0].rows) == 6
    h = probe_file(sample).signature_hash
    assert parsed.meta == {"version": "v2", "parser": f"generated:{h}",
                           "parsergen": {"signature_hash": h, "outcome": "generated"}}  # fmt: skip
    assert detection.meta == {} and len(transport.calls) == 1
    call = transport.calls[0]
    assert call["temperature"] == 0 and call["max_tokens"] == 4096 and "#WXLOG v2" in user_prompt(transport, 0)
    entry = ParserStore(tmp_path / "index").lookup(h)
    assert entry.path == tmp_path / "index" / "parsers" / h and entry.code.strip() == GOOD.strip()
    meta = entry.meta
    assert (meta["created_at"], meta["model"], meta["attempts"], meta["sandbox"]) == (NOW, "omni-answer", 1, "local")
    assert meta["signature"]["extension"] == ".wxl" and meta["checks"]["passed"] and meta["replaces"] is None
    assert [c["name"] for c in meta["checks"]["checks"]][-1] == "malformed"
    spans = [(r["component"], r["kind"], r["name"]) for r in tracer.records()]
    assert ("parsergen", "llm", "local_answer") in spans and ("parsergen", "step", "obs.wxl") in spans
    assert {n for c, k, n in spans if k == "tool"} == {"sandbox:parse", "sandbox:idempotence", "sandbox:malformed"}


@pytest.mark.parametrize("check", [*BAD, "no code"])
def test_bad_parser_is_retried_with_the_report(tmp_path, check):
    first = fake_text("I would rather not.") if check == "no code" else reply(BAD[check])
    gen, transport, _ = make(tmp_path, [first, reply(GOOD)])
    sample = write(tmp_path, "obs.wxl", WXL)
    parsed = gen(sample, detect(sample))
    assert parsed is not None and parsed.format == "wxlog" and len(transport.calls) == 2
    retry = user_prompt(transport, 1)
    assert "Attempt 2 of 3. Your previous module failed the checks below" in retry
    if check == "no code":
        assert "Problem: the reply has no ```python code block" in retry and "I would rather not." in retry
    else:
        assert f"[FAIL] {TITLE[check]}" in retry and BAD[check].strip().splitlines()[0] in retry
    assert (LENIENT_RULE in retry) == (check == "runs")  # a module that raised gets the lenient-parsing rule again
    meta = ParserStore(tmp_path / "index").lookup(probe_file(sample).signature_hash).meta
    assert meta["attempts"] == 2 and [a["passed"] for a in meta["attempt_history"]] == [False, True]


def test_timeout_then_retry(tmp_path):
    gen, transport, _ = make(tmp_path, [reply(LOOP), reply(GOOD)], ["parsergen.timeout_s=1"])
    sample = write(tmp_path, "obs.wxl", WXL)
    assert gen(sample, detect(sample)).format == "wxlog"
    assert "[FAIL] runs on obs.wxl: parse timed out" in user_prompt(transport, 1)


def test_registry_reuse_without_model_calls(tmp_path):
    gen, transport, tracer = make(tmp_path, [reply(GOOD)])
    first = write(tmp_path, "oslo.wxl", WXL)
    gen(first, detect(first))
    second = write(tmp_path, "bergen.wxl", WXL2)
    parsed = gen(second, detect(second))
    assert parsed.title == "Bergen Florida" and parsed.tables[0].rows[0] == ["2025-01-10 09:00", 4.4, 21, "Rain"]
    assert parsed.meta["parsergen"]["outcome"] == "reused" and len(transport.calls) == 1
    assert [r["name"] for r in tracer.records() if r["kind"] == "tool"][-1] == "sandbox:reuse"
    # a later run (new generator, same index) reuses it too
    gen2, transport2, _ = make(tmp_path, [])
    assert gen2(second, detect(second)).title == "Bergen Florida" and transport2.calls == []


def test_broken_registered_parser_is_regenerated_once(tmp_path):
    sample = write(tmp_path, "obs.wxl", WXL)
    h = probe_file(sample).signature_hash
    broken = BAD["runs"]
    ParserStore(tmp_path / "index").save(h, broken, {"code_sha256": "old-sha", "created_at": NOW})
    gen, transport, _ = make(tmp_path, [reply(GOOD)])
    parsed = gen(sample, detect(sample))
    assert parsed.meta["parsergen"]["outcome"] == "regenerated" and len(transport.calls) == 1
    retry = user_prompt(transport, 0)
    assert REUSE_CONTEXT in retry and "boom: cannot read header" in retry and broken.strip() in retry
    assert LENIENT_RULE in retry and "Other files of this format" not in retry  # nothing parsed before in this run
    assert parsed.meta["warnings"][0].startswith(f"registered parser {h} failed on this file (runs: parse raised")
    entry = ParserStore(tmp_path / "index").lookup(h)
    assert entry.code.strip() == GOOD.strip() and entry.meta["replaces"] == "old-sha"


WXL_ODD = WXL2.replace("#WXLOG v2", "# WXLOG v3")  # a header GOOD rejects (it raises); same signature
# Handles both headers.
FIXED = GOOD.replace('not lines[0].startswith("#WXLOG")', 'not lines[0].replace("# ", "#", 1).startswith("#WXLOG")')
# Handles the new header only: breaks the files GOOD parsed.
BREAKS_OLD = GOOD.replace('not lines[0].startswith("#WXLOG")', 'not lines[0].startswith("# WXLOG")')
# Handles both headers but repeats the last record of old-header files: one row more than GOOD gave them.
DUP_OLD = FIXED.replace(RET, "rows = rows + rows[-1:] if lines[0].startswith('#WXLOG') else rows\n    " + RET)


def test_regeneration_is_capped_per_signature_per_run(tmp_path):
    sample = write(tmp_path, "obs.wxl", WXL)
    h = probe_file(sample).signature_hash
    odd = write(tmp_path, "odd.wxl", WXL_ODD)
    assert probe_file(odd).signature_hash == h
    store = ParserStore(tmp_path / "index")
    store.save(h, BAD["runs"], {"code_sha256": "old-sha", "created_at": NOW})
    gen, transport, _ = make(tmp_path, [reply(GOOD)], ["parsergen.max_regenerations_per_format=1"])
    assert gen(sample, detect(sample)).meta["parsergen"]["outcome"] == "regenerated"
    detection = detect(odd)
    assert gen(odd, detection) is None and len(transport.calls) == 1  # no second regeneration in this run
    assert "was already regenerated 1 time(s) in this run (parsergen.max_regenerations_per_format = 1); not " \
           "regenerated again" in detection.meta["warnings"][0]  # fmt: skip
    assert detection.meta["parsergen_outcome"] == "checks_failed"
    assert gen(sample, detect(sample)).meta["parsergen"]["outcome"] == "reused"  # the regenerated parser stays

    # the default allows two regenerations per run: the second one fails, the third is capped
    store.save(h, BAD["runs"], {"code_sha256": "old-sha", "created_at": NOW})
    gen, transport, _ = make(tmp_path, [reply(GOOD)] + [reply(BAD["runs"])] * 3)
    assert gen.settings.max_regenerations_per_format == 2
    assert gen(sample, detect(sample)).meta["parsergen"]["outcome"] == "regenerated"
    detection = detect(odd)
    assert gen(odd, detection) is None and len(transport.calls) == 4
    assert detection.meta["warnings"][0].endswith("; regenerating it")
    assert "the registered parser" in detection.meta["warnings"][-1]
    assert store.lookup(h).code.strip() == GOOD.strip()  # the failed regeneration keeps the registered parser
    detection = detect(odd)
    assert gen(odd, detection) is None and len(transport.calls) == 4
    assert "was already regenerated 2 time(s)" in detection.meta["warnings"][0]


def test_regeneration_shows_earlier_files_and_keeps_the_old_parser_on_regression(tmp_path):
    oslo, bergen = write(tmp_path, "oslo.wxl", WXL), write(tmp_path, "bergen.wxl", WXL2)
    odd = write(tmp_path, "odd.wxl", WXL_ODD)
    h = probe_file(oslo).signature_hash
    store = ParserStore(tmp_path / "index")
    store.save(h, GOOD, {"code_sha256": "good-sha", "created_at": NOW})
    gen, transport, _ = make(tmp_path, [reply(BREAKS_OLD)] * 3)
    assert gen(oslo, detect(oslo)).meta["parsergen"]["outcome"] == "reused"
    assert gen(bergen, detect(bergen)).meta["parsergen"]["outcome"] == "reused"
    detection = detect(odd)
    assert gen(odd, detection) is None and len(transport.calls) == 3
    first = user_prompt(transport, 0)
    assert "Other files of this format that the previous version already parses" in first
    assert "oslo.wxl:" in first and "bergen.wxl:" in first and "Bergen Florida" in first and "# WXLOG v3" in first
    retry = user_prompt(transport, 1)
    assert "Regression check (FAIL)" in retry and "- oslo.wxl: runs: parse raised ValueError: not a WXLOG file" in retry
    notes = detection.meta["warnings"]
    assert "(last: regression: oslo.wxl: runs: parse raised ValueError" in notes[-2]
    assert notes[-1] == f"the registered parser {h} is kept for the files it parses"
    assert detection.meta["parsergen_outcome"] == "checks_failed" and store.lookup(h).code == GOOD

    # a candidate that parses every file but changes an earlier file's row count: rejected at tolerance 0
    gen, transport, _ = make(tmp_path, [reply(DUP_OLD)] * 3)
    gen(oslo, detect(oslo))
    detection = detect(odd)
    assert gen(odd, detection) is None
    assert "- oslo.wxl: 7 rows, the previous version gave 6" in user_prompt(transport, 1)
    gen, transport, _ = make(tmp_path, [reply(DUP_OLD)], ["parsergen.regression_row_tol=1"])
    gen(oslo, detect(oslo))
    assert gen(odd, detect(odd)).meta["parsergen"]["outcome"] == "regenerated"
    store.save(h, GOOD, {"code_sha256": "good-sha", "created_at": NOW})

    # a candidate that handles the new file and still parses the earlier ones replaces the registered parser
    gen, transport, _ = make(tmp_path, [reply(FIXED)])
    gen(oslo, detect(oslo))
    gen(bergen, detect(bergen))
    parsed = gen(odd, detect(odd))
    assert parsed.meta["parsergen"]["outcome"] == "regenerated" and parsed.title == "Bergen Florida"
    entry = store.lookup(h)
    assert entry.code.strip() == FIXED.strip() and entry.meta["regression_files"] == ["oslo.wxl", "bergen.wxl"]
    assert entry.meta["replaces"] == "good-sha"
    assert [p.path.name for p in gen._parsed[h]] == ["oslo.wxl", "bergen.wxl", "odd.wxl"]


SKIES = ["Cloudy", "Sunny", "Fog", "Clear", "Rain"]
WXL_LONG = (
    "#WXLOG v2\nstation: Oslo Blindern\noperator: Kari Nordmann\n"
    + "".join(
        f"2024-04-{1 + i // 4:02d} {6 * (i % 4):02d}:00 | temp={(i % 7) - 3}.{i % 10} | wind={i + 2} | {SKIES[i % 5]}\n"
        for i in range(30)
    )
    + "END\n"
)
# 30 records, one bad, no END marker: 2 warnings against 29 rows, within max_skip_share
MESSY = WXL_LONG.replace("| temp=-2.1 | wind=3 |", "| temp=? | wind=3 |").replace("END\n", "")
assert MESSY != WXL_LONG.replace("END\n", "")


def test_raising_parser_is_retried_with_the_lenient_rule(tmp_path):
    gen, transport, _ = make(tmp_path, [reply(STRICT), reply(GOOD)])
    messy = write(tmp_path, "messy.wxl", MESSY)
    parsed = gen(messy, detect(messy))
    assert parsed.meta["parsergen"]["outcome"] == "generated" and len(parsed.tables[0].rows) == 29
    retry = user_prompt(transport, 1)
    assert "[FAIL] runs on messy.wxl: parse raised ValueError" in retry and LENIENT_RULE in retry
    assert "Traceback" in retry or "line " in retry
    (note,) = parsed.meta["warnings"]
    assert note == ("the parser skipped or partly read 2 record(s): missing END marker: the file may be cut short; "
                    "unreadable record skipped: 2024-04-01 06:00 | temp=? | wind=3 | Sun")  # fmt: skip
    # a module failing for another reason gets no lenient-parsing note
    gen, transport, _ = make(tmp_path / "b", [reply(BAD["coverage"]), reply(GOOD)])
    gen(messy, detect(messy))
    assert LENIENT_RULE not in user_prompt(transport, 1)


def test_failure_on_one_file_does_not_stop_the_next_of_its_format(tmp_path):
    gen, transport, _ = make(tmp_path, [reply(BAD["runs"])] * 3 + [reply(GOOD)])
    a, b = write(tmp_path, "a.wxl", WXL), write(tmp_path, "b.wxl", WXL2)
    detection = detect(a)
    assert gen(a, detection) is None and len(transport.calls) == 3
    (note,) = detection.meta["warnings"]
    assert note.startswith("no generated parser passed the checks in 3 attempts (last: runs: parse raised")
    assert ParserStore(tmp_path / "index").entries() == [] and gen.retry_candidates() == []
    detection = detect(b)  # same signature: its own generation
    parsed = gen(b, detection)
    assert parsed.meta["parsergen"]["outcome"] == "generated" and len(transport.calls) == 4
    assert "failed on 1 earlier file(s) in this run; generating again from this file" in parsed.meta["warnings"][0]
    assert gen.retry_candidates() == [a] and gen.retry_candidates() == []  # once
    parsed = gen.retry(a, detect(a))
    assert parsed.title == "Oslo Blindern" and parsed.meta["parsergen"]["outcome"] == "reused"
    assert parsed.meta["warnings"][0].startswith("parsed at the end of the ingest by the parser registered later")


def test_generations_per_format_are_capped(tmp_path):
    gen, transport, _ = make(tmp_path, [reply(BAD["runs"])] * 4, ["parsergen.max_generations_per_format=2",
                                                                  "parsergen.max_attempts=2"])  # fmt: skip
    files = [write(tmp_path, f"{c}.wxl", WXL) for c in "abc"]
    outcomes = []
    for f in files:
        d = detect(f)
        assert gen(f, d) is None
        outcomes.append((d.meta["parsergen_outcome"], d.meta["warnings"][-1]))
    assert len(transport.calls) == 4 and [o for o, _ in outcomes] == ["checks_failed"] * 3
    assert outcomes[2][1].startswith("parser generation for this format (signature ")
    assert outcomes[2][1].endswith("already failed on 2 file(s) in this run (parsergen.max_generations_per_format "
                                   "= 2); not tried for this file")  # fmt: skip


def test_ingest_retries_failed_files_with_a_parser_registered_later(tmp_path):
    gen, transport, tracer = make(tmp_path, [reply(BAD["runs"])] * 3 + [reply(GOOD)])
    write(tmp_path, "a.wxl", WXL)
    write(tmp_path, "b.wxl", WXL2)
    store = Store.create(tmp_path / "index")
    report = ingest(tmp_path / "corpus", store, load_config(FIXTURE_CONFIG), gen.llm, tracer, unknown_handler=gen)
    a, b = report.files
    h = probe_file(tmp_path / "corpus" / "a.wxl").signature_hash
    assert (a.relpath, a.status, a.parser, a.rows, a.degraded) == ("a.wxl", "ingested", f"generated:{h}", 6, {})
    assert a.warnings[-1].startswith("parsed at the end of the ingest by the parser registered later in this run")
    assert "no parser for format 'text'; ingested as plain text" in a.warnings  # what happened first stays visible
    assert (b.status, b.parser, b.rows) == ("ingested", f"generated:{h}", 2) and len(transport.calls) == 4
    sources = store.list_sources()
    assert sorted(s.relpath for s in sources) == ["a.wxl", "b.wxl"]  # the plain-text version is gone
    src = store.get_source(a.source_id)
    assert src.parser == f"generated:{h}" and "degraded" not in src.meta and report.summary()["degraded"] == 0
    assert [t.n_rows for t in store.list_tables(a.source_id)] == [6]
    # nothing left to retry, and the next ingest leaves both files alone
    report = ingest(tmp_path / "corpus", store, load_config(FIXTURE_CONFIG), gen.llm, tracer, unknown_handler=gen)
    assert [f.status for f in report.files] == ["unchanged", "unchanged"]


PARTIAL_COV = GOOD.replace(RET, "rows = [r[:3] + [None] for r in rows]\n    " + RET)  # the sky column left out


def test_salvage_stores_tables_and_full_text_as_partial(tmp_path):
    from omnirag.ingest.cards import profile_source

    oslo = write(tmp_path, "oslo.wxl", WXL)
    settings = load_config(FIXTURE_CONFIG).parsergen
    report = run_checks(LocalSubprocessSandbox(settings), PARTIAL_COV, [oslo], settings, Tracer.null())
    cov = report.only_failed("coverage")
    assert cov is not None and settings.salvage_min_coverage <= cov.value < settings.min_coverage
    gen, transport, tracer = make(tmp_path, [reply(PARTIAL_COV)] * 3)
    store = Store.create(tmp_path / "index")
    (rep,) = ingest(tmp_path / "corpus", store, load_config(FIXTURE_CONFIG), gen.llm, tracer,
                    unknown_handler=gen).files  # fmt: skip
    h = probe_file(oslo).signature_hash
    assert (rep.status, rep.parser, rep.degraded) == ("ingested", f"generated-partial:{h}", {"parsergen": "partial"})
    assert (rep.tables, rep.rows) == (1, 6) and len(transport.calls) == 3
    assert any(w.startswith(f"partially parsed: the best parser covered {cov.value:.0%}") for w in rep.warnings)
    assert ParserStore(tmp_path / "index").entries() == []  # a partial parser is not registered
    src = store.get_source(rep.source_id)
    note = "partially parsed: 6 records; full text also available"
    assert src.meta["parsergen"] == {"signature_hash": h, "outcome": "partial", "coverage": round(cov.value, 3)}
    assert src.meta["table_notes"] == {"records": note}
    (table,) = profile_source(store, rep.source_id)["tables"].values()
    assert table["notes"] == note and table["rows"] == 6  # the card shows the note
    chunks = list(store.iter_chunks(rep.source_id))
    assert {c.kind for c in chunks} == {"text", "table_text"}
    assert "Snow showers" in " ".join(c.text for c in chunks if c.kind == "text")  # the full text, linked to the source
    assert all(c.source_id == rep.source_id for c in chunks)

    # salvage off, or a coverage below salvage_min_coverage: the plain-text fallback
    for override in ("parsergen.salvage=false", "parsergen.salvage_min_coverage=0.99"):
        gen, _, tracer = make(tmp_path / override, [reply(PARTIAL_COV)] * 3, [override])
        detection = detect(oslo)
        assert gen(oslo, detection) is None and detection.meta["parsergen_outcome"] == "checks_failed"


def test_salvaged_file_is_retried_when_a_full_parser_is_registered_later(tmp_path):
    gen, _, tracer = make(tmp_path, [reply(PARTIAL_COV)] * 3 + [reply(GOOD)])
    write(tmp_path, "a.wxl", WXL)
    write(tmp_path, "b.wxl", WXL2)
    store = Store.create(tmp_path / "index")
    a, _ = ingest(tmp_path / "corpus", store, load_config(FIXTURE_CONFIG), gen.llm, tracer, unknown_handler=gen).files
    assert a.parser.startswith("generated:") and a.degraded == {} and a.rows == 6
    assert "table_notes" not in store.get_source(a.source_id).meta
    assert {c.kind for c in store.iter_chunks(a.source_id)} == {"text", "table_text"}


BLOB = b"BLOB\x00\x01" + b"".join(
    f"{i:03d}|Sensor{'ABCDEFGH'[i]} Northfield|{20 + i}.5|Checked by {name} Inspector\x00".encode()
    for i, name in enumerate(["Alder", "Birch", "Cedar", "Dogwood", "Elm", "Fir", "Ginkgo", "Hazel"])
)
# A parser of the binary BLOB format: a table without the Gate column, plus one prose text per record.
BLOB_PARSER = """
def parse(path):
    data = open(path, "rb").read()
    recs = [r.decode() for r in data[6:].split(b"\\x00") if r]
    rows = [[int(r.split("|")[0]), r.split("|")[1], float(r.split("|")[2])] for r in recs]
    cols = [{"name": "id", "type": "INTEGER"}, {"name": "sensor", "type": "TEXT"}, {"name": "value", "type": "REAL"}]
    texts = [{"text": r.split("|")[3]} for r in recs]
    texts.append({"text": "sensor readings", "kind": "table_text", "table_index": 0})
    return {"format": "blob", "tables": [{"origin": "records", "columns": cols, "rows": rows}], "texts": TEXTS}
"""


def test_salvage_of_a_binary_file_keeps_the_parsers_texts(tmp_path):
    blob = tmp_path / "corpus" / "r.blob"
    blob.parent.mkdir(parents=True)
    blob.write_bytes(BLOB)
    settings = load_config(FIXTURE_CONFIG).parsergen
    code = BLOB_PARSER.replace("TEXTS", "texts[:3] + texts[-1:]")  # the prose of three records only
    report = run_checks(LocalSubprocessSandbox(settings), code, [blob], settings, Tracer.null())
    cov = report.only_failed("coverage")
    assert cov is not None and 0.6 <= cov.value < 0.9, report.to_text()
    gen, _, _ = make(tmp_path, [reply(code)] * 3)
    detection = detect(blob)
    parsed = gen(blob, detection)
    assert detection.meta["parsergen_outcome"] == "partial"
    texts = [
        "Checked by Alder Inspector",
        "Checked by Birch Inspector",
        "Checked by Cedar Inspector",
        "sensor readings",
    ]
    assert [t.text for t in parsed.texts] == texts
    assert parsed.tables[0].caption == "partially parsed: 8 records"  # no full text to offer


def test_end_of_ingest_retry_keeps_the_version_chain(tmp_path):
    import shutil

    from omnirag.versions import get_diff

    cfg = load_config(FIXTURE_CONFIG)
    assert cfg.enabled("versions")
    write(tmp_path, "a.wxl", WXL)
    store = Store.create(tmp_path / "index")
    gen, _, tracer = make(tmp_path, [reply(GOOD)])
    (v1,) = ingest(tmp_path / "corpus", store, cfg, gen.llm, tracer, unknown_handler=gen).files
    shutil.rmtree(tmp_path / "index" / "parsers")  # the next run has no registered parser
    write(tmp_path, "a.wxl", WXL.replace("temp=2.9", "temp=3.1"))  # a changed file: a new version
    write(tmp_path, "b.wxl", WXL2)
    gen, _, tracer = make(tmp_path, [reply(BAD["runs"])] * 3 + [reply(GOOD)])
    a, _ = ingest(tmp_path / "corpus", store, cfg, gen.llm, tracer, unknown_handler=gen).files
    assert (a.status, a.previous, a.version, a.degraded) == ("updated", v1.source_id, 2, {})
    assert a.parser.startswith("generated:") and a.warnings[-1].startswith("parsed at the end of the ingest")
    versions = sorted(
        (s.version, s.current, s.successor, s.parser) for s in store.list_sources() if s.relpath == "a.wxl"
    )
    assert versions == [(1, False, a.source_id, v1.parser), (2, True, None, a.parser)]  # no plain-text version left
    assert store.previous_version(a.source_id).source_id == v1.source_id
    diff = get_diff(store, v1.source_id, a.source_id, cfg)
    assert "3.1" in json.dumps(diff) and "2.9" in json.dumps(diff)  # the stored diff compares the parsed versions


# Four of the six records carry a fifth field: a parser that only knows four fields skips them.
WXL_WIDE = WXL
for _sky in ("| Sunny", "| Snow showers", "| Clear", "| Partly Cloudy"):
    WXL_WIDE = WXL_WIDE.replace(_sky + "\n", _sky + " | gusty\n")
# Skips what it cannot read (with a warning) but keeps the raw line in its header text: coverage still passes.
SKIPPER = GOOD.replace(SKIP, SKIP + "                if ln.count('|') > 3:\n                    header.append(ln)\n")


def test_a_parser_that_skips_most_records_fails(tmp_path, load):
    settings = load().parsergen
    box = LocalSubprocessSandbox(settings)
    wide = write(tmp_path, "wide.wxl", WXL_WIDE)
    report = run_checks(box, SKIPPER, [wide], settings, Tracer.null())
    failed = {c.name: c for c in report.failed()}
    assert "skipped" in failed and "coverage" not in failed, report.to_text()
    skipped = failed["skipped"]
    assert skipped.detail.startswith(
        "4 record(s) skipped or partly read against 2 table row(s) and 1 text block(s): 57% (at most 10% "
    )
    assert skipped.examples[0] == "warning: unreadable record skipped: 2024-03-05 12:00 | temp=1.2 | wind=8 | S"
    assert "skipped records: 4 record(s)" in report.summary() and "[warning: unreadable record skipped" in (
        report.summary()
    )
    assert run_checks(box, SKIPPER, [write(tmp_path, "ok.wxl", WXL)], settings, Tracer.null()).passed
    loose = load(overrides=["parsergen.max_skip_share=0.7"]).parsergen  # the threshold is the setting
    assert "skipped" not in [c.name for c in run_checks(box, SKIPPER, [wide], loose, Tracer.null()).failed()]

    # generation: the retry names the skipped records; never accepted
    gen, transport, _ = make(tmp_path / "g", [reply(SKIPPER)] * 3)
    detection = detect(wide)
    assert gen(wide, detection) is None and detection.meta["parsergen_outcome"] == "checks_failed"
    assert "[FAIL] skipped records on wide.wxl" in user_prompt(transport, 1)
    assert "warning: unreadable record skipped: 2024-03-05 12:00" in user_prompt(transport, 1)
    assert "skipped records: 4 record(s) skipped" in detection.meta["warnings"][-1]

    # reuse on a new file: the registered parser fails the same check (here: regeneration capped -> degraded)
    h = probe_file(wide).signature_hash
    ParserStore(tmp_path / "r" / "index").save(h, SKIPPER, {"code_sha256": "s", "created_at": NOW})
    gen, transport, _ = make(tmp_path / "r", [], ["parsergen.max_regenerations_per_format=0"])
    detection = detect(wide)
    assert gen(wide, detection) is None and transport.calls == []
    assert f"registered parser {h} failed on this file (skipped records: 4 record(s)" in detection.meta["warnings"][0]


PROSE = "".join(f"Paragraph {i}: the Atlas review for Region{i} closed on day {i}.\n\n" for i in range(1, 21))
# One text block per paragraph; a paragraph it cannot read (here: the 7th) is noted in warnings. NOTES warnings.
PROSE_PARSER = """
def parse(path):
    paras = [p.strip() for p in open(path, encoding="utf-8").read().split("\\n\\n") if p.strip()]
    warnings = [f"paragraph {i + 1}: unreadable, skipped" for i in range(NOTES)]
    texts = [{"text": p} for i, p in enumerate(paras) if i >= NOTES]
    return {"format": "prose", "texts": texts, "warnings": warnings}
"""


def test_skip_share_counts_text_blocks_as_records(tmp_path, load):
    settings = load().parsergen
    box = LocalSubprocessSandbox(settings)
    prose = write(tmp_path, "notes.prs", PROSE)

    def skipped(notes: int, path=prose):
        report = run_checks(box, PROSE_PARSER.replace("NOTES", str(notes)), [path], settings, Tracer.null())
        return next(c for c in report.checks if c.name == "skipped")

    one = skipped(1)  # one noted problem among 19 text blocks: 5%
    assert one.passed and one.detail.startswith("1 record(s) skipped or partly read against 0 table row(s) and 19 text")
    assert not skipped(5).passed  # 5 of 20: 25%
    # no rows and no texts but a warning: 100% (such a result also fails the contract, which wants some content)
    nothing = check_skipped(contract.ParsedSource("prose"), ["paragraph 1: unreadable"], settings, "x")
    assert not nothing.passed and "against 0 table row(s) and 0 text block(s): 100%" in nothing.detail
    report = run_checks(box, PROSE_PARSER.replace("NOTES", "1"), [write(tmp_path, "one.prs", "Paragraph 1.\n")],
                        settings, Tracer.null())  # fmt: skip
    assert not report.passed


def test_end_of_ingest_retry_runs_the_skip_check(tmp_path):
    gen, _, tracer = make(tmp_path, [reply(BAD["runs"])] * 3 + [reply(SKIPPER)])
    write(tmp_path, "a.wxl", WXL_WIDE)
    write(tmp_path, "b.wxl", WXL)
    store = Store.create(tmp_path / "index")
    a, b = ingest(tmp_path / "corpus", store, load_config(FIXTURE_CONFIG), gen.llm, tracer, unknown_handler=gen).files
    assert b.parser.startswith("generated:") and b.rows == 6
    assert (a.status, a.parser, a.degraded) == ("ingested", "plaintext", {"parsergen": "checks_failed"})
    assert a.warnings[-1].startswith("end-of-ingest retry: the parser registered later in this run")
    assert "(skipped records: 4 record(s)" in a.warnings[-1]
    assert store.list_tables(a.source_id) == []


def test_registered_parser_failing_only_on_coverage_is_salvaged_when_regeneration_is_capped(tmp_path):
    oslo = write(tmp_path, "oslo.wxl", WXL)
    h = probe_file(oslo).signature_hash
    ParserStore(tmp_path / "index").save(h, PARTIAL_COV, {"code_sha256": "p-sha", "created_at": NOW})
    gen, transport, _ = make(tmp_path, [], ["parsergen.max_regenerations_per_format=0"])
    detection = detect(oslo)
    parsed = gen(oslo, detection)
    assert transport.calls == [] and detection.meta["parsergen_outcome"] == "partial"
    assert parsed.meta["parsergen"]["outcome"] == "partial" and parsed.tables[0].caption.startswith("partially parsed")
    assert parsed.texts[-1].text == WXL and parsed.meta["parser"] == f"generated-partial:{h}"


def test_new_settings_join_the_ingest_fingerprint(load):
    from omnirag.ingest.fingerprint import ingest_fingerprint

    base = ingest_fingerprint(load())
    for override in ("parsergen.max_generations_per_format=4", "parsergen.max_regenerations_per_format=1",
                     "parsergen.regression_row_tol=2", "parsergen.salvage=false", "parsergen.max_skip_share=0.2",
                     "parsergen.salvage_min_coverage=0.7"):  # fmt: skip
        assert ingest_fingerprint(load(overrides=[override])) != base, override


def test_unavailable_sandbox_falls_back_without_model_calls(tmp_path, load):
    box = DockerSandbox(load(overrides=["parsergen.docker_bin=/nonexistent/docker"]).parsergen)
    gen, transport, _ = make(tmp_path, [], sandbox=box)
    sample = write(tmp_path, "obs.wxl", WXL)
    detection = detect(sample)
    assert gen(sample, detection) is None and transport.calls == []
    assert (
        "parser generation skipped: docker image 'omnirag-sandbox:1' is not available"
        in (detection.meta["warnings"][0])
    )


def test_untrusted_result_fields_are_sanitised(tmp_path):
    code = GOOD.replace(
        RET,
        "out = _result(lines, header, rows)\n    out['format'] = 'Weird Format!'\n"
        "    out['meta'] = {'temp_dirs': ['/tmp'], 'parser': 'builtin', 'version': 'v2'}\n    return out",
    )
    gen, _, _ = make(tmp_path, [reply(code)])
    sample = write(tmp_path, "obs.wxl", WXL)
    parsed = gen(sample, detect(sample))
    assert parsed.format == "wxl" and parsed.images == []
    assert "temp_dirs" not in parsed.meta and parsed.meta["parser"].startswith("generated:")


# ------------------------------------------------------------------------------------------------ pipeline
def test_ingest_uses_generated_parsers(tmp_path):
    gen, transport, tracer = make(tmp_path, [reply(GOOD)])
    write(tmp_path, "oslo.wxl", WXL)
    write(tmp_path, "sub/bergen.wxl", WXL2)
    write(tmp_path, "notes.txt", "plain notes")
    cfg = load_config(FIXTURE_CONFIG)
    store = Store.create(tmp_path / "index")
    files = {f.relpath: f for f in ingest(tmp_path / "corpus", store, cfg, gen.llm, tracer, unknown_handler=gen).files}
    h = probe_file(tmp_path / "corpus" / "oslo.wxl").signature_hash
    oslo, bergen = files["oslo.wxl"], files["sub/bergen.wxl"]
    assert (oslo.status, oslo.format, oslo.parser, oslo.tables, oslo.rows) == ("ingested", "wxlog", f"generated:{h}",
                                                                              1, 6)  # fmt: skip
    assert (bergen.parser, bergen.rows, bergen.warnings) == (f"generated:{h}", 2, [])
    assert files["notes.txt"].parser == "plaintext" and len(transport.calls) == 1
    meta = store.get_source(oslo.source_id).meta
    assert meta["parsergen"] == {"signature_hash": h, "outcome": "generated"} and "parser" not in meta
    assert (tmp_path / "index" / "parsers" / h / "parser.py").is_file()


def test_ingest_falls_back_to_plain_text_with_a_warning(tmp_path):
    gen, _, tracer = make(tmp_path, [reply(BAD["contract"])] * 3)
    write(tmp_path, "oslo.wxl", WXL)
    store = Store.create(tmp_path / "index")
    (rep,) = ingest(tmp_path / "corpus", store, load_config(FIXTURE_CONFIG), gen.llm, tracer, unknown_handler=gen).files
    assert (rep.status, rep.parser) == ("ingested", "plaintext")
    assert rep.warnings[0].startswith("no generated parser passed the checks in 3 attempts (last: contract:")
    assert "unexpected key 'colour'" in rep.warnings[0]  # the concrete problem, not only a count
    assert rep.warnings[1] == "no parser for format 'text'; ingested as plain text"
    assert "warnings" not in store.get_source(rep.source_id).meta


def test_orchestrator_ingest_generates_parsers_by_default(tmp_path):
    from omnirag.pipeline import OmniRAG

    def respond(endpoint, payload):
        if payload["messages"][0]["content"].startswith("You write file parsers"):
            return reply(GOOD)
        return fake_text(json.dumps({"short": "weather observations", "caveats": [], "example_queries": []}))

    write(tmp_path, "oslo.wxl", WXL)
    rag = OmniRAG(load_config(FIXTURE_CONFIG), tmp_path / "index", run_dir=tmp_path / "run",
                  transport=FakeTransport(respond))  # fmt: skip
    (rep,) = rag.ingest(tmp_path / "corpus").files
    assert rep.parser.startswith("generated:") and rep.rows == 6
    off = OmniRAG(load_config(FIXTURE_CONFIG, ["components.parsergen=false"]), tmp_path / "index2",
                  run_dir=tmp_path / "run2", transport=FakeTransport(respond))  # fmt: skip
    (rep,) = off.ingest(tmp_path / "corpus").files
    assert rep.parser == "plaintext"


def test_zip_member_reading_is_bounded(tmp_path):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("data/big.txt", "Alpha " * 200_000)
        z.writestr("data/b.json", json.dumps({"k": "Beta"}))
    path = tmp_path / "x.bundle"
    path.write_bytes(buf.getvalue())
    d = raw_dump(path, 1000)
    assert d.capped and len(d.expect) <= 1100 and probe_file(path).kind == "zip"


def test_writer_model_failure_falls_back_and_is_not_retried_per_file(tmp_path):
    gen, transport, _ = make(tmp_path, [fake_error(400, "model not loaded")])
    sample = write(tmp_path, "obs.wxl", WXL)
    detection = detect(sample)
    assert gen(sample, detection) is None
    assert detection.meta["warnings"][0].startswith("parser generation stopped: the writer model call failed")
    other = write(tmp_path, "b.wxl", WXL2)
    assert gen(other, detect(other)) is None and len(transport.calls) == 1


GPX = """<?xml version="1.0" encoding="UTF-8"?>
<gpx version="1.1" creator="Garmin Connect" xmlns="http://www.topografix.com/GPX/1/1">
  <metadata><name>Morning Ride</name><time>2024-06-01T07:02:11Z</time></metadata>
  <trk><name>Lake Loop</name><type>cycling</type><trkseg>
    <trkpt lat="47.644548" lon="-122.326897"><ele>4.46</ele><time>2024-06-01T07:02:11Z</time></trkpt>
    <trkpt lat="47.644554" lon="-122.326911"><ele>4.94</ele><time>2024-06-01T07:02:15Z</time></trkpt>
    <trkpt lat="47.644601" lon="-122.327003"><ele>6.87</ele><time>2024-06-01T07:02:19Z</time></trkpt>
  </trkseg></trk>
</gpx>
"""
GPX_PARSER = """
import xml.etree.ElementTree as ET

NS = {"g": "http://www.topografix.com/GPX/1/1"}


def parse(path):
    root = ET.parse(path).getroot()  # strict: raises on truncated XML
    meta = root.find("g:metadata", NS)
    title = meta.findtext("g:name", default=None, namespaces=NS) if meta is not None else None
    tables, texts = [], [{"text": f"creator: {root.get('creator')}; version: {root.get('version')}"}]
    for i, trk in enumerate(root.findall("g:trk", NS), 1):
        name = trk.findtext("g:name", default="", namespaces=NS)
        texts.append({"text": f"{name} ({trk.findtext('g:type', default='', namespaces=NS)})", "section": name})
        rows = [[float(p.get("lat")), float(p.get("lon")), float(p.findtext("g:ele", namespaces=NS)),
                 p.findtext("g:time", namespaces=NS)] for p in trk.iter("{%s}trkpt" % NS["g"])]
        cols = [{"name": "lat", "type": "REAL"}, {"name": "lon", "type": "REAL"},
                {"name": "ele", "type": "REAL", "unit": "m"}, {"name": "time", "type": "TEXT"}]
        tables.append({"sub": f"trk_{i}", "origin": f"trk:{i}", "columns": cols, "rows": rows})
        texts.append({"text": f"track points of {name}", "kind": "table_text", "table_index": len(tables) - 1})
    if meta is not None and meta.findtext("g:time", namespaces=NS):
        texts.append({"text": "time: " + meta.findtext("g:time", namespaces=NS), "section": "metadata"})
    return {"format": "gpx", "title": title, "tables": tables, "texts": texts, "images": []}
"""


def test_real_format_gpx_is_accepted(tmp_path):
    gen, _, _ = make(tmp_path, [reply(GPX_PARSER)])
    sample = write(tmp_path, "ride.gpx", GPX)
    parsed = gen(sample, detect(sample))
    assert parsed is not None, gen.last_notes
    assert (parsed.format, parsed.title, parsed.tables[0].rows[0]) == (
        "gpx",
        "Morning Ride",
        [47.644548, -122.326897, 4.46, "2024-06-01T07:02:11Z"],
    )
    meta = ParserStore(tmp_path / "index").lookup(probe_file(sample).signature_hash).meta
    checks = {c["name"]: c for c in meta["checks"]["checks"]}
    assert checks["coverage"]["value"] == 1.0 and checks["malformed"]["detail"].startswith("raised ParseError")


# ------------------------------------------------------------------------------------------------ fix round 3
SRT_PARSER = """
def parse(path):
    with open(path, encoding="utf-8") as f:
        blocks = [b for b in f.read().split("\\n\\n") if b.strip()]
    rows = []
    for b in blocks:
        lines = b.split("\\n")
        idx = int(lines[0]) if lines[0].strip().isdigit() else None
        start, _, end = lines[1].partition(" --> ") if len(lines) > 1 else (None, None, None)
        rows.append([idx, start or None, end or None, "\\n".join(lines[2:]) or None])
    cols = [{"name": "cue", "type": "INTEGER"}, {"name": "start", "type": "TEXT"}, {"name": "end", "type": "TEXT"},
            {"name": "text", "type": "TEXT"}]
    return {"format": "srt", "tables": [{"origin": "cues", "columns": cols, "rows": rows}],
            "texts": [{"text": "subtitle cues", "kind": "table_text", "table_index": 0}]}
"""
TSV_PARSER = """
def parse(path):
    with open(path, encoding="utf-8") as f:
        rows = [ln.rstrip("\\n").split("\\t") for ln in f if ln.strip()]
    rows = [r + [None] * (3 - len(r)) for r in rows]
    cols = [{"name": c, "type": "TEXT"} for c in ("color", "size", "shape")]
    return {"format": "cat", "tables": [{"origin": "records", "columns": cols, "rows": rows}],
            "texts": [{"text": "shape records", "kind": "table_text", "table_index": 0}]}
"""
WHOLE_ECHO = """
def parse(path):
    with open(path, encoding="utf-8") as f:
        return {"format": "raw", "texts": [{"text": f.read()}]}
"""
JSON_ECHO = """
import json


def parse(path):
    with open(path, encoding="utf-8") as f:
        raw = f.read()
    json.loads(raw)
    return {"format": "slk", "texts": [{"text": raw}]}
"""
JSON_TABLE = """
import json


def parse(path):
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    cols = [{"name": c, "type": "TEXT"} for c in ("user", "text", "ts")]
    return {"format": "slk", "tables": [{"origin": "messages", "columns": cols,
                                          "rows": [[m["user"], m["text"], m["ts"]] for m in data]}],
            "texts": [{"text": "channel messages", "kind": "table_text", "table_index": 0}]}
"""


def test_repeated_content_lines_are_not_end_markers(tmp_path, load):
    settings = load().parsergen
    box = LocalSubprocessSandbox(settings)
    msg = email.message.EmailMessage()  # an email thread: the sign-off "Bob" closes both messages
    msg["From"], msg["To"], msg["Subject"] = "Bob Jones <bob@example.org>", "Alice Smith <alice@example.org>", "Atlas"
    msg["Date"] = "Tue, 05 Mar 2024 12:30:00 +0000"
    msg.set_content(
        "Hi Alice,\n\nThe Atlas budget for Iberia looks right to me; Nordics still need the revised forecast.\n\n"
        "Thanks,\nBob\n\nFrom: Bob Jones\nSent: Monday, 4 March 2024\n\nHi Alice,\n\nI will send the Atlas forecast "
        "for the Nordic region and the Iberia budget lines by Tuesday after the review with Maria Lopez.\n\n"
        "Thanks,\nBob\n"
    )
    eml = tmp_path / "thread.eml"
    eml.write_bytes(bytes(msg))
    cues = ["Welcome to the Atlas briefing.", "Thank you.", "Maria Lopez will present the Nordic numbers.",
            "Revenue grew in Iberia and Oslo.", "Any questions?", "Thank you."]  # fmt: skip
    srt = write(
        tmp_path, "talk.srt",
        "".join(f"{i + 1}\n00:00:{2 * i:02d},000 --> 00:00:{2 * i + 1:02d},500\n{t}\n\n" for i, t in enumerate(cues)),
    )  # fmt: skip
    shapes = [("red", "small", "round"), ("blue", "large", "square"), ("green", "medium", "oval"),
              ("red", "small", "round"), ("yellow", "large", "triangle"), ("purple", "small", "hexagon"),
              ("orange", "medium", "square"), ("red", "small", "round")]  # fmt: skip
    tsv = write(tmp_path, "shapes.cat", "".join("\t".join(r) + "\n" for r in shapes))
    for path, code in ((eml, EML_PARSER), (srt, SRT_PARSER), (tsv, TSV_PARSER)):
        report = run_checks(box, code, [path], settings, Tracer.null())
        assert report.passed, report.to_text()
        assert report.checks[-1].detail.startswith("returned whole records (the last possibly cut short)")
    # a punctuation-only line closing every record is a marker; so are the explicit ones
    recs = write(tmp_path, "notes.rec", "".join(f"title: note {i}\nbody: text {i}\n%%\n" for i in range(4)))
    cut = tmp_path / "cut" / "notes.rec"
    cut.parent.mkdir()
    cut.write_bytes(recs.read_bytes()[:33])  # "...%%\ntit": the second record is cut
    assert end_marker(recs, cut, 10**6) == "%%"
    two = write(tmp_path, "two.rec", "a: 1\n%%\nb: 2\n%%\n")  # only twice: not enough to call it a marker
    assert end_marker(two, cut, 10**6) is None


def test_echo_of_the_file_fails_the_structure_check(tmp_path, load):
    settings = load().parsergen
    box = LocalSubprocessSandbox(settings)
    tlog = write(tmp_path, "a.tlog", TLOG)
    for code in (LINE_ECHO, WHOLE_ECHO):
        report = run_checks(box, code, [tlog], settings, Tracer.null())
        assert [c.name for c in report.failed()] == ["structure"], report.to_text()
        detail = report.failed()[0].detail
        assert "fields delimited by '|'" in detail and "copy 100% of it verbatim" in detail
        assert "emit one row per record" in detail
    assert run_checks(box, TLOG_PARSER, [tlog], settings, Tracer.null()).passed
    msgs = [{"user": f"U0A{i}", "text": f"Deploy {i} finished for Atlas in Oslo", "ts": f"17000000{i:02d}.0001"}
            for i in range(8)]  # fmt: skip
    chan = write(tmp_path, "chan.slk", json.dumps(msgs, indent=1))
    report = run_checks(box, JSON_ECHO, [chan], settings, Tracer.null())
    assert [c.name for c in report.failed()] == ["structure"]
    assert "holds 8 JSON records (objects) but the result has no table rows" in report.failed()[0].detail
    report = run_checks(box, JSON_TABLE, [chan], settings, Tracer.null())
    assert report.passed, report.to_text()
    lines = write(tmp_path, "chan.jsonl", "".join(json.dumps(m) + "\n" for m in msgs))
    assert raw_dump(lines, 10**6).json_records == 8
    report = run_checks(box, JSON_ECHO.replace("    json.loads(raw)\n", ""), [lines], settings, Tracer.null())
    assert "structure" in [c.name for c in report.failed()]


def test_cut_last_row_needs_values_before_nulls(tmp_path, load):
    at42 = load(overrides=["parsergen.truncate_fraction=0.42"]).parsergen
    box = LocalSubprocessSandbox(at42)
    tlog = write(tmp_path, "a.tlog", TLOG)
    cut_row = "                continue  # a cut record is left out"
    code = TLOG_PARSER.replace(
        cut_row, "                rows.append([parts[0], None, 15, 'Snow'])\n                continue"
    )
    report = run_checks(box, code, [tlog], at42, Tracer.null())
    assert [c.name for c in report.failed()] == ["malformed"], report.to_text()
    assert ": not a row of the full file's result" in report.to_text()
    assert run_checks(box, TLOG_KEEPS_CUT, [tlog], at42, Tracer.null()).passed  # values first, then nulls
    # a row with every cell null is dropped by the normalisation before the check (Task 34): no cut record to judge
    code = TLOG_PARSER.replace(
        cut_row, "                rows.append([None, None, None, None])\n                continue"
    )
    report = run_checks(box, code, [tlog], at42, Tracer.null())
    assert report.passed, report.to_text()


TEXT_LINES = """
def parse(path):
    with open(path, encoding="utf-8") as f:
        return {"format": "x", "texts": [{"text": ln.strip()} for ln in f if ln.strip()]}
"""
TEXT_PARAGRAPHS = """
def parse(path):
    with open(path, encoding="utf-8") as f:
        return {"format": "x", "texts": [{"text": b.strip()} for b in f.read().split("\\n\\n") if b.strip()]}
"""
PROSE_FILES = {
    "commas.txt": "".join(
        f"{s}\n"
        for s in (
            "The river rose, slowly, over Monday.",
            "Farmers moved cattle, grain, and tools.",
            "Officials in Lyon met, argued, and left.",
            "Rain fell, then stopped, then returned.",
            "By Friday, the water, finally, receded.",
        )
    ),
    "semicolons.txt": "".join(f"Line {i} of the poem; it goes on and on about Paris.\n" for i in range(6)),
    "memo.txt": "".join(f"\tParagraph line number {i} of the indented memo about Oslo.\n" for i in range(6)),
    "cues.srt": "".join(
        f"{i}\n00:00:{i:02d},000 --> 00:00:{i + 1:02d},000\nHello there, my friend, number {i}.\n\n"
        for i in range(1, 7)
    ),
}


@pytest.mark.parametrize("name", list(PROSE_FILES))
def test_prose_is_not_delimited_records(tmp_path, load, name):
    settings = load().parsergen
    path = write(tmp_path, name, PROSE_FILES[name])
    assert raw_dump(path, 10**6).delimiter is None
    for code in (TEXT_LINES, TEXT_PARAGRAPHS):  # correct texts-only parsers of prose
        report = run_checks(LocalSubprocessSandbox(settings), code, [path], settings, Tracer.null())
        assert report.passed, report.to_text()


def test_tabular_lines_are_delimited_records(tmp_path):
    assert raw_dump(write(tmp_path, "a.tlog", TLOG), 10**6).delimiter == "|"
    tsv = "".join(f"{c}\t{s}\t{sh}\n" for c, s, sh in [("red", "small", "round"), ("blue", "large", "square")] * 2)
    assert raw_dump(write(tmp_path, "s.cat", tsv), 10**6).delimiter == "\t"
    csv = "".join(f"{i},Oslo,{i * 2.5},ok\n" for i in range(5))
    assert raw_dump(write(tmp_path, "r.dat", csv), 10**6).delimiter == ","


DESCRIPTIONS = [
    "Ergonomic office chair with lumbar support and adjustable armrests",
    "Stainless steel water bottle, vacuum insulated, 750ml",
    "Wireless noise cancelling headphones with 30 hour battery",
]
TABLE_FILES = {  # name -> (text, delimiter, columns)
    "comments.tsv": (
        "".join(f"{i}\tAlice{i}\tThis is a free text comment that ends here.\n" for i in range(8)),
        "\t",
        3,
    ),
    "reviews.tsv": ("".join(f"{i}\tAlice{i}\tGood product.\n" for i in range(8)), "\t", 3),
    "deploy.log": (
        "".join(f"2024-03-0{i % 9 + 1}|INFO|worker-{i}|Deployment of the Atlas service completed.\n" for i in range(8)),
        "|",
        4,
    ),
    "people.csv": (
        "id,name,address,email\n"
        + "".join(
            f"{i},Margaret Elizabeth Thornton-{i},{1200 + i} Maple Avenue Apartment 4B Springfield Illinois,"
            f"margaret.elizabeth.thornton{i}@longexampledomain.org\n"
            for i in range(8)
        ),
        ",",
        4,
    ),
    "products.csv": (
        "id,name,description,price\n" + "".join(f'{i},Item{i},"{DESCRIPTIONS[i % 3]}",{i * 3}.5\n' for i in range(8)),
        ",",
        4,
    ),
}
TABLE_PARSER = """
import csv


def parse(path):
    with open(path, encoding="utf-8", newline="") as f:
        rows = [r for r in csv.reader(f, delimiter=DELIM) if r]
    rows = [r for r in rows if len(r) == len(rows[0])]  # a record cut short is skipped
    cols = [{"name": f"c{i}", "type": "TEXT"} for i in range(len(rows[0]))]
    return {"format": "table", "tables": [{"origin": "rows", "columns": cols, "rows": rows}],
            "texts": [{"text": "records of the file", "kind": "table_text", "table_index": 0}]}
"""


@pytest.mark.parametrize("name", list(TABLE_FILES))
def test_strong_and_wide_delimited_tables_are_not_echoed(tmp_path, load, name):
    settings = load().parsergen
    box = LocalSubprocessSandbox(settings)
    text, delim, columns = TABLE_FILES[name]
    path = write(tmp_path, name, text)
    assert raw_dump(path, 10**6).delimiter == delim
    for code in (TEXT_LINES, WHOLE_ECHO):  # an echo of the table fails structure
        report = run_checks(box, code, [path], settings, Tracer.null())
        failed = report.failed()
        assert failed and failed[0].name == "structure" and "emit one row per record" in failed[0].detail
    report = run_checks(box, TABLE_PARSER.replace("DELIM", repr(delim)), [path], settings, Tracer.null())
    assert report.passed, report.to_text()
    assert len(report.outputs[str(path)]["tables"][0]["columns"]) == columns


# ------------------------------------------------------------------------------------------------ Task 17b
ICS = """BEGIN:VCALENDAR
VERSION:2.0
PRODID:-//Kestrel Groupware//Calendar 8.1//EN
X-WR-CALNAME:Platform Team
BEGIN:VEVENT
UID:c41d8e2f-a0b3-4c7d-9e4f-a7b8c9d0e1f2@kestrel.example
DTSTAMP:20260301T080000Z
DTSTART:20260302T093000Z
DTEND:20260302T103000Z
SUMMARY:Architecture sync
LOCATION:Room 4B
END:VEVENT
BEGIN:VEVENT
UID:d2e4f6a8-b1c3-4d9e-8f2a-b4c6d8e0f2a4@kestrel.example
DTSTAMP:20260301T080000Z
DTSTART:20260304T140000Z
DTEND:20260304T142000Z
SUMMARY:Incident review
LOCATION:Room 2A
END:VEVENT
BEGIN:VEVENT
UID:e9f8a7b6-c4d2-4e9f-a8b7-c6d4e2f9a8b7@kestrel.example
DTSTAMP:20260301T080000Z
DTSTART;VALUE=DATE:20260306
DTEND;VALUE=DATE:20260307
SUMMARY:Offsite planning day
LOCATION:Lisbon
END:VEVENT
END:VCALENDAR
"""
# An iCalendar parser that renders DTSTAMP / DTSTART / DTEND with STYLE (d = YYYY-MM-DD, t = HH:MM:SS, v = as written).
ICS_PARSER = """
def _when(v):
    d = f"{v[:4]}-{v[4:6]}-{v[6:8]}"
    if "T" not in v:
        return [d]
    t = f"{v[9:11]}:{v[11:13]}:{v[13:15]}"
    return STYLE


def parse(path):
    with open(path, encoding="utf-8") as f:
        lines = [ln.rstrip("\\n") for ln in f if ln.strip()]
    props, events, cur = [], [], None
    for ln in lines:
        key, _, value = ln.partition(":")
        key = key.split(";")[0]
        if ln == "BEGIN:VEVENT":
            cur = {}
        elif ln == "END:VEVENT":
            row = [cur["UID"], cur["SUMMARY"], cur["LOCATION"]]
            for k in ("DTSTAMP", "DTSTART", "DTEND"):
                row += _when(cur[k])
            events.append(row + EXTRA)
            cur = None
        elif cur is not None:
            cur[key] = value
        elif key not in ("BEGIN", "END"):
            props.append([key, value])
    width = max(len(r) for r in events)
    events = [r + [None] * (width - len(r)) for r in events]
    cols = [{"name": f"c{i}", "type": "TEXT"} for i in range(width)]
    return {"format": "ics", "title": dict(props).get("X-WR-CALNAME"),
            "tables": [{"origin": "VEVENT", "columns": cols, "rows": events},
                       {"origin": "VCALENDAR", "columns": [{"name": "property", "type": "TEXT"},
                                                           {"name": "value", "type": "TEXT"}], "rows": props}],
            "texts": [{"text": "calendar events", "kind": "table_text", "table_index": 0}]}
"""
ICS_STYLES = {
    "iso": 'f"{d}T{t}" + ("Z" if v.endswith("Z") else "")',  # 2026-03-02T09:30:00Z
    "space": 'f"{d} {t}"',  # 2026-03-02 09:30:00
    "split": "[d, t]",  # separate date and time cells
    "split_hm": "[d, t[:5]]",  # 2026-03-02 | 09:30
    "as_written": "[v]",  # 20260302T093000Z
}


def ics_parser(style: str, extra: str = "[]") -> str:
    s = ICS_STYLES.get(style, style)
    return ICS_PARSER.replace("STYLE", s if s.startswith("[") else f"[{s}]").replace("EXTRA", extra)


def test_compact_and_offset_datetimes_tokenise_as_dates():
    toks = expected_tokens("20260302T093000Z\n20260306\nRoom 12, order 12345678, code 20261399")
    assert ("d", "2026-03-02", ("20260302",)) in toks and ("d", "2026-03-06", ("20260306",)) in toks
    assert {k[1] for k in toks if k[0] == "n"} == {"12", "12345678", "20261399"}  # not dates: still numbers
    # an ISO, space-separated or split rendering covers a compact date-time, and so does the value as written
    for rendering in ("2026-03-02T09:30:00Z", "2026-03-02 09:30:00", "2026-03-02", "20260302T093000Z", "20260302"):
        src = contract.ParsedSource("x", texts=[contract.ParsedText(rendering)])
        assert output_tokens(src).has(("d", "2026-03-02", ("20260302",))), rendering
    # a time converted to UTC from a stated offset may fall on another day: the UTC day covers it too
    for written in ("2026-03-02 00:30:00 +0100", "2026-03-02T00:30:00+01:00", "Mon, 2 Mar 2026 00:30:00 +0100"):
        (tok,) = expected_tokens(written)
        assert tok == ("d", "2026-03-02", ("2026-03-01",)), written
    assert ("d", "2024-03-07", ()) in expected_tokens("2024-03-07T23:30:00Z and 2024-03-07 10:00 +0000")

    # round trip: the universe holds the parts of a compact date-time, and the UTC time of a stated offset
    u = TokenSets().scan("DTSTART:20260302T093000Z", utc=True)
    assert {"2026", "3", "2", "9", "30", "0"} <= u.nums and "2026-03-02" in u.dates
    u = TokenSets().scan("start 2026-03-02T09:30:00+01:00", utc=True)
    assert {"8", "30"} <= u.nums and "7" not in u.nums and "10" not in u.nums  # shifted by the offset, nothing else
    u = TokenSets().scan("2026-03-02 00:30:00 +0100", utc=True)
    assert u.dates == {"2026-03-02", "2026-03-01"} and {"23", "1"} <= u.nums
    assert TokenSets().scan("2026-03-02 00:30:00 +0100").dates == {"2026-03-02"}  # result side: as written only
    assert "23" not in TokenSets().scan("DTSTART:20260302T093000Z", utc=True).nums  # Z: no shift


def test_id_like_tokens_are_not_expected_numbers():
    text = ("UID:9ec954de-75bd-4f57-8483-5d6bec9da83b@kestrel.example\n"
            "device=<<HKDevice: 0xca8f7b702>, hardware:Watch6,14>\n"
            "commit 3f2a9c7e81 and blob 4b825dc642cb6eb9a060e54bf8d69288fbee4904\n"
            "short 7c3e9a, digits 12345678, words deadbeef, 9F86D081884C7D65 and Facade2024")  # fmt: skip
    toks = expected_tokens(text)
    nums = {k[1] for k in toks if k[0] == "n"}
    assert nums == {"7", "12345678", "14"}  # the leading runs 9, 0, 3, 4, 9 of the ids are not expected
    assert ("w", "facade", ()) in toks  # a mixed-case word with digits is not an id
    u = TokenSets().scan(text)  # the ids stay in the round-trip universe
    assert {"9", "954", "75", "0", "3", "2", "4", "825"} <= u.nums


def test_compact_datetimes_pass_coverage_and_roundtrip(tmp_path, load):
    settings = load(overrides=["parsergen.roundtrip_samples=200"]).parsergen
    box = LocalSubprocessSandbox(settings)
    ics = write(tmp_path, "team.ics", ICS)
    for style in ICS_STYLES:
        report = run_checks(box, ics_parser(style), [ics], settings, Tracer.null())
        assert report.passed, (style, report.to_text())
    # an invented time is not traced to the file, nor is a derived value (the first event's duration, 60 minutes)
    for code in (ics_parser('f"{d}T13:37:00Z"'), ics_parser("iso", '["60" if cur["SUMMARY"][0] == "A" else None]')):
        report = run_checks(box, code, [ics], settings, Tracer.null())
        assert [c.name for c in report.failed()] == ["roundtrip"], report.to_text()
        assert "not in the file: 13, 37" in report.to_text() or "not in the file: 60" in report.to_text()


HEALTH = """<?xml version="1.0" encoding="UTF-8"?>
<HealthData locale="en_US">
 <ExportDate value="2026-06-01 08:12:30 -0700"/>
 <Record type="HKQuantityTypeIdentifierStepCount" sourceName="Jordan's Apple Watch" unit="count" creationDate="2026-03-02 22:58:47 -0800" startDate="2026-03-02 22:41:09 -0800" endDate="2026-03-02 22:49:26 -0800" value="1288"/>
 <Record type="HKQuantityTypeIdentifierHeartRate" sourceName="Jordan's Apple Watch" unit="count/min" creationDate="2026-03-04 19:24:38 -0800" startDate="2026-03-04 19:17:44 -0800" endDate="2026-03-04 19:17:44 -0800" value="94"/>
 <Record type="HKQuantityTypeIdentifierDistanceWalkingRunning" sourceName="Jordan's iPhone" unit="km" creationDate="2026-03-09 06:42:51 -0700" startDate="2026-03-09 06:20:33 -0700" endDate="2026-03-09 06:38:46 -0700" value="1.87"/>
</HealthData>
"""
# Apple Health records with their dates rendered by SHIFT: UTC (correct), or shifted the wrong way.
HEALTH_PARSER = """
import re
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone

ATTRS = ("type", "sourceName", "unit", "creationDate", "startDate", "endDate", "value")


def _utc(v):
    t = datetime.strptime(v, "%Y-%m-%d %H:%M:%S %z")
    return SHIFT


def parse(path):
    root = ET.parse(path).getroot()
    rows = [[_utc(r.get(a)) if a.endswith("Date") else r.get(a) for a in ATTRS] for r in root.iter("Record")]
    cols = [{"name": re.sub(r"(?<!^)([A-Z])", r"_\\1", a).lower(), "type": "TEXT"} for a in ATTRS]
    export = root.find("ExportDate").get("value")
    return {"format": "apple_health", "title": "Apple Health export",
            "tables": [{"origin": "Record", "columns": cols, "rows": rows}],
            "texts": [{"text": f"ExportDate: {_utc(export)}", "section": "export"},
                      {"text": "health records", "kind": "table_text", "table_index": 0}]}
"""
HEALTH_SHIFTS = {
    "utc": 't.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")',  # 2026-03-03T06:41:09Z
    "wrong_way": '(t.replace(tzinfo=None) + t.utcoffset()).strftime("%Y-%m-%dT%H:%M:%SZ")',  # 14:41:09Z
}


def test_utc_conversion_of_stated_offsets(tmp_path, load):
    settings = load(overrides=["parsergen.roundtrip_samples=200"]).parsergen
    box = LocalSubprocessSandbox(settings)
    xml = write(tmp_path, "export.xml", HEALTH)
    utc = HEALTH_PARSER.replace("SHIFT", HEALTH_SHIFTS["utc"])
    report = run_checks(box, utc, [xml], settings, Tracer.null())
    assert report.passed, report.to_text()
    assert report.outputs[str(xml)]["tables"][0]["rows"][0][4] == "2026-03-03T06:41:09Z"  # another day in UTC
    report = run_checks(box, HEALTH_PARSER.replace("SHIFT", HEALTH_SHIFTS["wrong_way"]), [xml], settings,
                        Tracer.null())  # fmt: skip
    assert [c.name for c in report.failed()] == ["roundtrip"], report.to_text()
    assert "not in the file: 14" in report.to_text()


def test_overlong_csv_field_keeps_the_delimiter(tmp_path):
    path = write(tmp_path, "wide.dat", ("a;" + "x" * 200000 + ";c;d\n") * 6)
    d = raw_dump(path, 10**7)
    assert d.kind == "text" and d.delimiter == ";"


# The reference parsers of the all-format set (eval/allformat) and the dev formats, run as generated parsers are: the
# module's source text plus a `parse(path)` entry point, in the sandbox, through every check. The reference parsers
# raise MalformedFileError on a cut file; the entry point follows the lenient-parsing contract instead and returns an
# empty result with a warning (accepted for a cut copy; on a real file it would fail coverage).
REPO = Path(__file__).resolve().parents[1]
REFERENCE_SOURCE = REPO / "eval" / "allformat" / "reference_parsers.py"
CORPORA = REPO / "data" / "corpora"
REFERENCE_ENTRY = {
    "eml": "parse_eml", "gpx": "parse_gpx", "slack": "parse_slack_export", "health": "parse_apple_health",
    "parquet": "parse_parquet", "pptx": "parse_pptx", "epub": "parse_epub", "ipynb": "parse_ipynb",
    "ics": "parse_ics", "vcf": "parse_vcf", "srt": "parse_srt", "bib": "parse_bib",
}  # fmt: skip
REFERENCE_VARIANTS = {
    # the reference email parser reads a cut MIME message into changed values (a cut attachment's size, a cut header
    # name as text); this entry point treats MIME defects (a missing close boundary) as unreadable: an empty result
    "eml": """
def _entry(path):
    msg = email.message_from_bytes(Path(path).read_bytes(), policy=email.policy.default)
    if any(part.defects for part in msg.walk()):
        raise MalformedFileError("broken or truncated MIME structure")
    return parse_eml(Path(path)).to_json()
""",
    # iCalendar date-times as ISO 8601 (local time stays local, a trailing Z stays UTC)
    "ics:iso": """
def _iso_ics(v):
    if not v:
        return v
    if "T" not in v:
        return f"{v[:4]}-{v[4:6]}-{v[6:8]}"
    return f"{v[:4]}-{v[4:6]}-{v[6:8]}T{v[9:11]}:{v[11:13]}:{v[13:15]}" + ("Z" if v.endswith("Z") else "")


def _entry(path):
    src = parse_ics(Path(path))
    events = next(t for t in src.tables if t.sub == "events")
    for row in events.rows:
        row[3], row[4], row[6] = _iso_ics(row[3]), _iso_ics(row[4]), _iso_ics(row[6])
    return src.to_json()
""",
    # Apple Health dates ("2026-03-01 07:29:55 +0100") converted to UTC ISO 8601 ("2026-03-01T06:29:55Z")
    "health:utc": """
_HK_DATE = re.compile(r"\\d{4}-\\d{2}-\\d{2} \\d{2}:\\d{2}:\\d{2} [+-]\\d{4}")


def _hk_utc(v):
    if not isinstance(v, str) or not _HK_DATE.fullmatch(v):
        return v
    return datetime.strptime(v, "%Y-%m-%d %H:%M:%S %z").astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _entry(path):
    src = parse_apple_health(Path(path))
    for t in src.tables:
        t.rows = [[_hk_utc(v) for v in row] for row in t.rows]
    return src.to_json()
""",
}  # fmt: skip


LENIENT_ENTRY = """

def parse(path):
    try:
        return _entry(path)
    except MalformedFileError as e:
        return {"format": "reference", "texts": [], "tables": [], "warnings": [f"unreadable: {e}"]}
"""


def reference_code(variant: str) -> str:
    fmt = variant.split(":")[0]
    default = f"\ndef _entry(path):\n    return {REFERENCE_ENTRY[fmt]}(Path(path)).to_json()\n"
    entry = REFERENCE_VARIANTS.get(variant) or default
    return REFERENCE_SOURCE.read_text(encoding="utf-8") + "\n\n" + entry + LENIENT_ENTRY


def corpus_files(fmt: str) -> list[Path]:
    """The well-formed files of a built corpus (the dev corpora hold one malformed file each, listed in MANIFEST)."""
    root = CORPORA / (f"devformat_{fmt}" if fmt in ("ics", "vcf", "srt", "bib") else f"allformat_{fmt}")
    if not (root / "MANIFEST.json").is_file():
        pytest.skip(f"corpus {root.name} is not built (uv run python -m eval.allformat build)")
    malformed = set(json.loads((root / "MANIFEST.json").read_text())["malformed"])
    return [p for p in sorted((root / "files").iterdir()) if p.is_file() and p.name not in malformed]


@pytest.mark.parametrize("variant", [*REFERENCE_ENTRY, "ics:iso", "health:utc"])
def test_reference_parsers_pass_every_check(load, variant):
    settings = load(overrides=["parsergen.dump_max_chars=20000000", "parsergen.timeout_s=120",
                               "parsergen.max_output_mb=256", "parsergen.roundtrip_samples=20",
                               "parsergen.coverage_max_tokens=2000"]).parsergen  # fmt: skip
    files = corpus_files(variant.split(":")[0])
    report = run_checks(LocalSubprocessSandbox(settings), reference_code(variant), files, settings, Tracer.null())
    assert report.passed, report.to_text()
    assert not any(c.detail.startswith("skipped") for c in report.checks if c.name == "roundtrip")


# ------------------------------------------------------------------------------------------------ degraded (S4)
def _ingest(tmp_path, gen, tracer, store, **kw):
    return ingest(tmp_path / "corpus", store, load_config(FIXTURE_CONFIG), gen.llm, tracer, unknown_handler=gen, **kw)


def test_handler_reports_why_it_produced_no_parser(tmp_path, load):
    from omnirag.ingest.degraded import OUTCOME_KEY

    gen, _, _ = make(tmp_path / "a", [fake_error(400, "model not loaded")])
    a, b = write(tmp_path, "a.wxl", WXL), write(tmp_path, "b.wxl", WXL2)
    da, db = detect(a), detect(b)
    assert gen(a, da) is None and gen(b, db) is None
    assert da.meta[OUTCOME_KEY] == db.meta[OUTCOME_KEY] == "llm_error"  # the second file: gave up, same reason
    gen, _, _ = make(tmp_path / "b", [reply(BAD["runs"])] * 3, ["parsergen.max_generations_per_format=1"])
    da, db = detect(a), detect(b)
    assert gen(a, da) is None and gen(b, db) is None
    assert da.meta[OUTCOME_KEY] == db.meta[OUTCOME_KEY] == "checks_failed"  # the second file: capped
    box = DockerSandbox(load(overrides=["parsergen.docker_bin=/nonexistent/docker"]).parsergen)
    gen, _, _ = make(tmp_path / "c", [], sandbox=box)
    da = detect(a)
    assert gen(a, da) is None and da.meta[OUTCOME_KEY] == "sandbox_unavailable"


def test_llm_error_source_is_reprocessed_on_the_next_ingest_though_unchanged(tmp_path):
    write(tmp_path, "oslo.wxl", WXL)
    store = Store.create(tmp_path / "index")
    gen, _, tracer = make(tmp_path, [fake_error(400, "model not loaded")])
    (rep,) = _ingest(tmp_path, gen, tracer, store).files
    assert (rep.status, rep.parser, rep.degraded) == ("ingested", "plaintext", {"parsergen": "llm_error"})
    assert store.get_source(rep.source_id).meta["degraded"] == {"parsergen": "llm_error"}
    gen, transport, tracer = make(tmp_path, [reply(GOOD)])
    (rep,) = _ingest(tmp_path, gen, tracer, store).files
    assert rep.status == "updated" and rep.parser.startswith("generated:") and len(transport.calls) == 1
    assert "degraded" not in store.get_source(rep.source_id).meta
    (rep,) = _ingest(tmp_path, gen, tracer, store).files
    assert rep.status == "unchanged"


def test_checks_failed_is_permanent_unless_retry_degraded(tmp_path):
    write(tmp_path, "oslo.wxl", WXL)
    store = Store.create(tmp_path / "index")
    gen, _, tracer = make(tmp_path, [reply(BAD["contract"])] * 3)
    (rep,) = _ingest(tmp_path, gen, tracer, store).files
    assert rep.degraded == {"parsergen": "checks_failed"}
    gen, transport, tracer = make(tmp_path, [reply(GOOD)])
    (rep,) = _ingest(tmp_path, gen, tracer, store).files
    assert rep.status == "unchanged" and rep.degraded == {"parsergen": "checks_failed"} and transport.calls == []
    (rep,) = _ingest(tmp_path, gen, tracer, store, retry_degraded=True).files
    assert rep.status == "updated" and rep.parser.startswith("generated:") and rep.degraded == {}


def test_sandbox_preflight_warns_marks_degraded_and_recovers(tmp_path, load, caplog):
    write(tmp_path, "oslo.wxl", WXL)
    store = Store.create(tmp_path / "index")
    down = DockerSandbox(load(overrides=["parsergen.docker_bin=/nonexistent/docker"]).parsergen)
    gen, transport, tracer = make(tmp_path, [], sandbox=down)
    with caplog.at_level("WARNING"):
        report = _ingest(tmp_path, gen, tracer, store)
    (warning,) = report.warnings
    assert "parser generation is OFF for this ingest" in warning and warning in caplog.text
    (rep,) = report.files
    assert (rep.parser, rep.degraded) == ("plaintext", {"parsergen": "sandbox_unavailable"}) and transport.calls == []
    assert report.summary()["degraded"] == 1
    gen, _, tracer = make(tmp_path, [], sandbox=down)  # still down: kept as it is, no churn
    (rep,) = _ingest(tmp_path, gen, tracer, store).files
    assert rep.status == "unchanged" and rep.degraded == {"parsergen": "sandbox_unavailable"}
    gen, transport, tracer = make(tmp_path, [reply(GOOD)])  # the sandbox is back (local)
    report = _ingest(tmp_path, gen, tracer, store)
    (rep,) = report.files
    assert report.warnings == [] and rep.status == "updated" and rep.parser.startswith("generated:")


# ------------------------------------------------------------------------------------------------ Task 33
OWNERS = ["Mira Okafor", "Tomas Lind", "Anya Petrova", "Kofi Mensah", "Lena Vogel", "Ravi Iyer", "Ines Duarte",
          "Omar Haddad"]  # fmt: skip


def records(n: int, batch: bool | None = True) -> str:
    """A made-up `key: value` record format: blank-line separated records, a long value wrapped onto the next line
    (line break + one space) mid-phrase. `batch`: True a value per record, None no batch line, False an empty one."""
    out = []
    for i in range(n):
        y = 2019 + i
        rec = [f"id: R-{101 + i}", f"title: Review {chr(65 + i)}lpha {i + 1}", f"owner: {OWNERS[i % len(OWNERS)]}",
               f"note: Filed {y}; see the team wiki under\n Platform/{y}/0{i + 1} for the agenda"]  # fmt: skip
        if batch is not None:
            rec.append(f"batch: {y}" if batch else "batch:")
        out.append("\n".join(rec))
    return "\n\n".join(out) + "\n"


# A lenient parser of that format: a line starting with a space continues the previous value (joined without the
# space, as such formats unfold). EMPTY: columns left null; EXTRA: further declared columns; JOIN: the unfold glue.
REC_PARSER = """
NAMES = ["id", "title", "owner", "note", "batch"] + EXTRA
EMPTY = EMPTY_SET


def parse(path):
    with open(path, encoding="utf-8", errors="replace") as f:
        lines = f.read().splitlines()
    records, cur, last = [], None, None
    for ln in lines:
        if not ln.strip():
            if cur:
                records.append(cur)
            cur, last = None, None
            continue
        if ln[0] in " \\t":
            if cur is not None and last:
                cur[last] += JOIN + ln[1:]
            continue
        key, sep, value = ln.partition(":")
        if not sep:
            continue
        cur = cur if cur is not None else {}
        last = key.strip()
        cur[last] = value.strip()
    if cur:
        records.append(cur)
    rows = [[None if k in EMPTY else r.get(k) for k in NAMES] for r in records]
    cols = [{"name": k, "type": "TEXT"} for k in NAMES]
    return {"format": "records", "title": None,
            "tables": [{"sub": "records", "origin": "records", "columns": cols, "rows": rows}],
            "texts": [{"text": "one row per record", "kind": "table_text", "table_index": 0}],
            "images": [], "meta": {}}
"""


def rec_parser(empty: tuple = (), extra: tuple = (), join: str = "") -> str:
    return (REC_PARSER.replace("EMPTY_SET", repr(set(empty)) if empty else "set()")
            .replace("EXTRA", repr(list(extra))).replace("JOIN", repr(join)))  # fmt: skip


def test_joined_text_finds_tokens_split_by_whitespace_only():
    j = JoinedText("see the team wiki under\n Platform/2026/04 for it\nrun 12\n 34 done often")
    assert j.has("underplatform") and j.has("1234")
    for token in ("derplatform", "platformx", "zanzibar", "234", "ten", "oft", ""):  # pieces of words, or absent
        assert not j.has(token), token


def test_folded_value_passes_the_round_trip(tmp_path, load):
    settings = load(overrides=["parsergen.roundtrip_samples=200"]).parsergen
    box = LocalSubprocessSandbox(settings)
    path = write(tmp_path, "team.krec", records(8))
    report = run_checks(box, rec_parser(), [path], settings, Tracer.null())
    assert report.passed, report.to_text()
    note = report.outputs[str(path)]["tables"][0]["rows"][0][3]
    assert note.startswith("Filed 2019; see the team wiki underPlatform")
    (rt,) = [c for c in report.checks if c.name == "roundtrip"]
    assert "found only joined across whitespace or line breaks" in rt.detail
    # a value that is not in the file, even with its whitespace removed, still fails
    report = run_checks(box, rec_parser(join="Q"), [path], settings, Tracer.null())
    assert [c.name for c in report.failed()] == ["roundtrip"], report.to_text()
    assert "not in the file: underqplatform" in report.to_text()


def test_values_glued_across_separate_fields_still_fail_the_round_trip(tmp_path, load):
    settings = load(overrides=["parsergen.roundtrip_samples=200"]).parsergen
    box = LocalSubprocessSandbox(settings)
    text = "\n\n".join(f"id: {101 + i}\nbatch: {2019 + i}" for i in range(6)) + "\n"
    path = write(tmp_path, "pairs.krec", text)
    dump = raw_dump(path, settings.dump_max_chars)
    assert JoinedText(dump.universe).has("1012019")  # the dump's values sit next to each other there ...
    assert not JoinedText(dump.raw).has("1012019")  # ... but in the file a key separates them
    # a parser that glues the batch value onto the id (the next field taken as a continuation) is not accepted
    code = rec_parser().replace(
        "        cur[last] = value.strip()\n",
        "        if last == 'batch' and 'id' in cur:\n            cur['id'] += value.strip()\n"
        "        cur[last] = value.strip()\n",
    )
    report = run_checks(box, code, [path], settings, Tracer.null())
    assert "roundtrip" in [c.name for c in report.failed()], report.to_text()
    assert "not in the file: 1012019" in report.to_text() or "not in the file: 1022020" in report.to_text()


def test_all_empty_column_whose_name_recurs_fails(tmp_path, load):
    settings = load().parsergen
    box = LocalSubprocessSandbox(settings)
    path = write(tmp_path, "team.krec", records(8))
    report = run_checks(box, rec_parser(empty=("batch",)), [path], settings, Tracer.null())
    assert [c.name for c in report.failed()] == ["empty_columns"], report.to_text()
    (bad,) = report.failed()
    assert bad.detail.startswith("column 'batch' of tables[0] is empty in all 8 rows although its name occurs 8 times")
    assert "extract the column's values from the file, or drop the column" in bad.detail
    assert "[FAIL] empty columns on team.krec" in report.to_text()
    assert report.only_failed("coverage") is None  # not salvageable
    # the thresholds are the settings
    loose = load(overrides=["parsergen.empty_column_label_share=1.5"]).parsergen  # needs 12 occurrences
    assert run_checks(box, rec_parser(empty=("batch",)), [path], loose, Tracer.null()).passed


def test_all_empty_column_passes_when_its_name_does_not_recur(tmp_path, load):
    settings = load().parsergen
    box = LocalSubprocessSandbox(settings)
    path = write(tmp_path, "team.krec", records(8))
    report = run_checks(box, rec_parser(extra=("budget",)), [path], settings, Tracer.null())
    assert report.passed, report.to_text()
    (ec,) = [c for c in report.checks if c.name == "empty_columns"]
    assert ec.detail.startswith("column(s) empty in every row: 1 whose names do not recur in the file")
    # a field the file names in every record but never gives a value is legitimately empty
    blank = write(tmp_path, "blank.krec", records(8, batch=False))
    report = run_checks(box, rec_parser(), [blank], settings, Tracer.null())
    assert report.passed, report.to_text()
    assert all(r[4] == "" for r in report.outputs[str(blank)]["tables"][0]["rows"])


def test_empty_column_filled_in_another_table_passes(tmp_path, load):
    from omnirag.store.schema import ColumnSpec

    settings = load().parsergen
    path = write(tmp_path, "team.krec", records(8))
    dump = raw_dump(path, settings.dump_max_chars)
    ids = [[f"R-{101 + i}", None] for i in range(8)]
    main = contract.ParsedTable("records", "records", [ColumnSpec("id", "TEXT"), ColumnSpec("batch", "TEXT")], ids)
    src = contract.ParsedSource("records", tables=[main])
    assert not check_empty_columns(dump, src, settings, "team.krec").passed
    cols = [ColumnSpec("Batch", "INTEGER")]
    batches = contract.ParsedTable("batches", "records", cols, [[2019 + i] for i in range(8)])
    src = contract.ParsedSource("records", tables=[main, batches])  # the field is filled under the same name there
    result = check_empty_columns(dump, src, settings, "team.krec")
    assert result.passed and result.detail.endswith("1 filled in another table under the same name")


def test_tables_under_the_row_minimum_are_exempt(tmp_path, load):
    settings = load().parsergen
    box = LocalSubprocessSandbox(settings)
    path = write(tmp_path, "small.krec", records(4))
    assert run_checks(box, rec_parser(empty=("batch",)), [path], settings, Tracer.null()).passed
    low = load(overrides=["parsergen.empty_column_min_rows=3"]).parsergen
    report = run_checks(box, rec_parser(empty=("batch",)), [path], low, Tracer.null())
    assert [c.name for c in report.failed()] == ["empty_columns"], report.to_text()


def test_empty_column_failure_is_fed_back_to_the_writer(tmp_path):
    gen, transport, _ = make(tmp_path, [reply(rec_parser(empty=("batch",))), reply(rec_parser())])
    path = write(tmp_path, "team.krec", records(8))
    parsed = gen(path, detect(path))
    assert parsed is not None and parsed.meta["parsergen"]["outcome"] == "generated" and len(transport.calls) == 2
    retry = user_prompt(transport, 1)
    assert "[FAIL] empty columns on team.krec: column 'batch' of tables[0] is empty in all 8 rows" in retry
    assert parsed.tables[0].rows[0][4] == "2019"


def test_empty_column_check_runs_on_registered_parser_reuse(tmp_path):
    path = write(tmp_path, "team.krec", records(8))
    h = probe_file(path).signature_hash
    ParserStore(tmp_path / "index").save(h, rec_parser(empty=("batch",)), {"code_sha256": "e-sha", "created_at": NOW})
    gen, transport, _ = make(tmp_path, [reply(rec_parser())])
    parsed = gen(path, detect(path))
    assert parsed.meta["parsergen"]["outcome"] == "regenerated" and len(transport.calls) == 1
    retry = user_prompt(transport, 0)
    assert REUSE_CONTEXT in retry and "[FAIL] empty columns on team.krec: column 'batch'" in retry
    assert parsed.meta["warnings"][0].startswith(f"registered parser {h} failed on this file (empty columns: ")
    # with regeneration capped it is not salvaged (salvage needs coverage to be the only failure)
    other = tmp_path / "other"
    path2 = write(other, "team.krec", records(8))
    ParserStore(other / "index").save(h, rec_parser(empty=("batch",)), {"code_sha256": "e-sha", "created_at": NOW})
    gen, transport, _ = make(other, [], ["parsergen.max_regenerations_per_format=0"])
    assert gen(path2, detect(path2)) is None and transport.calls == []


def test_empty_column_settings_join_the_ingest_fingerprint(load):
    from omnirag.ingest.fingerprint import ingest_fingerprint

    base = ingest_fingerprint(load())
    for override in ("parsergen.empty_column_min_rows=6", "parsergen.empty_column_label_share=0.4"):
        assert ingest_fingerprint(load(overrides=[override])) != base, override


def test_label_pattern_whole_words_and_separators():
    p = label_pattern("start_date")
    for text, hit in (("start_date: 2020", True), ("Start Date = 1", True), ("<start-date>2020", True),
                      ("restart_date: 1", False), ("start_dates: 1", False), ("start_date:", False),
                      ('"start_date": null,', False), ('"start_date": ""}', False),
                      ("start_date:\r\nnext: 1", False), ("start_date: \r\nnext: 1", False),
                      ("start_date: 7\r\n", True)):  # fmt: skip
        assert bool(p.search(text.casefold())) == hit, text
    assert label_pattern("__") is None


# ------------------------------------------------------------------------------------------------ normalisation (T34)
def test_normalise_output_structured_cells_and_empty_rows():
    from omnirag.parsergen.normalise import normalise_output

    cols = [{"name": "key", "type": "TEXT"}, {"name": "attrs", "type": "TEXT"}, {"name": "n", "type": "INTEGER"}]
    raw = {"format": "x", "tables": [{"sub": "items", "origin": "o", "columns": cols, "rows": [
        ["a", ["Zeta", {"lang": "é", "k": 1}], 3],
        [None, "", "  "],  # every cell empty: dropped
        ["b", {"k": [1, 2]}, None],  # partially empty: kept
        [" ", None, 0],  # 0 is a value: kept
        ["c", "plain", 7.5],
    ], "rids": [10, 11, 12, 13, 14]}], "texts": [{"text": "t"}]}  # fmt: skip
    before = json.dumps(raw)
    out, notes, cells = normalise_output(raw)
    assert json.dumps(raw) == before  # the input is not modified
    t = out["tables"][0]
    assert t["rows"] == [["a", '["Zeta",{"lang":"é","k":1}]', 3], ["b", '{"k":[1,2]}', None], [" ", None, 0],
                         ["c", "plain", 7.5]]  # fmt: skip
    assert t["rids"] == [10, 12, 13, 14] and out["texts"] == raw["texts"]
    assert notes == ["table 0 ('items'): 1 empty row(s) dropped (every cell empty)",
                     "column 'attrs': 2 structured values stored as JSON text"]  # fmt: skip
    assert cells == {(0, 0, 1): "Zeta\né\n1", (0, 1, 1): "1\n2"}  # positions after the drop; leaves, not keys
    # nothing to change, or an unexpected shape: returned as it is
    clean = {"format": "x", "tables": [{"origin": "o", "columns": cols, "rows": [["a", "b", 1]]}]}
    assert normalise_output(clean) == (clean, [], {}) and normalise_output(clean)[0] is clean
    for odd in (None, [], {"format": "x"}, {"tables": "x"}, {"tables": [{"rows": [["a"], "row"]}]}):
        assert normalise_output(odd) == (odd, [], {})
    # rids that do not match the rows: the rows stay (the contract check reports the mismatch)
    bad_rids = {"tables": [{"origin": "o", "columns": cols, "rows": [["a", "b", 1], [None, None, None]], "rids": [1]}]}
    assert normalise_output(bad_rids) == (bad_rids, [], {})
    # more than one table: the column note names its table
    two = {"tables": [{"origin": "o", "columns": cols, "rows": [["a", "b", 1]]},
                      {"origin": "p", "columns": cols, "rows": [["a", ["x"], 1], ["", None, None]]}]}  # fmt: skip
    assert normalise_output(two)[1] == ["table 1: 1 empty row(s) dropped (every cell empty)",
                                        "table 1 column 'attrs': 1 structured values stored as JSON text"]  # fmt: skip


# TLOG parsed with structured cells (the time as a [date, clock] list, the wind as an object) and an all-empty row
# after the first record; every word and number of the structured values is in the file.
TLOG_STRUCTURED = TLOG_PARSER.replace(
    'rows.append([parts[0], float(parts[1].split("=")[1]), int(parts[2].split("=")[1]), parts[3]])',
    'rows.append([parts[0].split(), float(parts[1].split("=")[1]), {"wind": int(parts[2].split("=")[1])},'
    " parts[3]])\n            if len(rows) == 1:\n                rows.append([None, '', '  ', None])",
).replace('{"name": "wind", "type": "INTEGER"}', '{"name": "wind", "type": "TEXT"}')
assert TLOG_STRUCTURED.count("parts[0].split()") == 1 and "[None, '', '  ', None]" in TLOG_STRUCTURED


def test_structured_cells_and_empty_rows_pass_the_checks(tmp_path, load):
    settings = load().parsergen
    tlog = write(tmp_path, "a.tlog", TLOG)
    report = run_checks(LocalSubprocessSandbox(settings), TLOG_STRUCTURED, [tlog], settings, Tracer.null())
    assert report.passed, report.to_text()
    rows = report.outputs[str(tlog)]["tables"][0]["rows"]
    assert len(rows) == 6 and rows[0] == ['["2024-03-05","06:00"]', -3.5, '{"wind":12}', "Cloudy"]
    assert report.normalised[str(tlog)] == [
        "table 0: 1 empty row(s) dropped (every cell empty)",
        "column 'time': 6 structured values stored as JSON text",
        "column 'wind': 6 structured values stored as JSON text",
    ]
    skipped = next(c for c in report.checks if c.name == "skipped")
    assert report.warnings[str(tlog)] == [] and skipped.value == 0.0  # no skipped records: notes are not warnings
    # without the normalisation the same output fails the contract (what E8 saw)
    problems = contract.validate(contract.ParsedSource.from_json({
        "format": "x", "tables": [{"origin": "o", "columns": [{"name": "c", "type": "TEXT"}], "rows": [[["a"]]]}],
    }))  # fmt: skip
    assert "is not JSON-serialisable text or number" in problems[0]


def test_generated_parser_structured_cells_are_stored_as_json_text(tmp_path):
    gen, transport, tracer = make(tmp_path, [reply(TLOG_STRUCTURED)])
    write(tmp_path, "a.tlog", TLOG)
    write(tmp_path, "b.csv", "name,qty\nalpha,3\n,\nbeta,5\n")
    cfg = load_config(FIXTURE_CONFIG)
    store = Store.create(tmp_path / "index")
    files = {f.relpath: f for f in ingest(tmp_path / "corpus", store, cfg, gen.llm, tracer, unknown_handler=gen).files}
    rep = files["a.tlog"]
    assert rep.parser.startswith("generated:") and rep.rows == 6 and len(transport.calls) == 1
    assert "column 'time': 6 structured values stored as JSON text" in rep.warnings
    assert "table 0: 1 empty row(s) dropped (every cell empty)" in rep.warnings
    (table,) = store.list_tables(rep.source_id)
    stored = store.get_rows(table.table_name, range(1, 7))
    assert [r["_rid"] for r in stored] == [1, 2, 3, 4, 5, 6]  # consecutive after the dropped row
    assert stored[0]["time"] == '["2024-03-05","06:00"]' and stored[0]["wind"] == '{"wind":12}'
    assert (stored[0]["temp"], stored[0]["sky"]) == (-3.5, "Cloudy")  # scalar values unchanged
    # reuse of the registered parser on another file: normalised the same way, no model call
    other = write(tmp_path, "c.tlog", TLOG.replace("Cloudy", "Overcast"))
    parsed = gen(other, detect(other))
    assert parsed.meta["parsergen"]["outcome"] == "reused" and len(transport.calls) == 1
    assert parsed.tables[0].rows[0][0] == '["2024-03-05","06:00"]' and len(parsed.tables[0].rows) == 6
    assert "column 'wind': 6 structured values stored as JSON text" in parsed.meta["warnings"]


def test_builtin_parser_output_is_not_normalised(tmp_path, monkeypatch):
    from omnirag.ingest.parsers.tabular import parse_csv
    from omnirag.parsergen import checks

    seen = []
    real = checks.normalise_output
    monkeypatch.setattr(checks, "normalise_output", lambda out: seen.append(out) or real(out))
    gen, _, tracer = make(tmp_path, [reply(TLOG_STRUCTURED)])
    write(tmp_path, "a.tlog", TLOG)
    csv_path = write(tmp_path, "b.csv", 'name,qty,tags\nalpha,3,"[1, 2]"\nbeta,5,\n')
    cfg = load_config(FIXTURE_CONFIG)
    store = Store.create(tmp_path / "index")
    files = {f.relpath: f for f in ingest(tmp_path / "corpus", store, cfg, gen.llm, tracer, unknown_handler=gen).files}
    rep = files["b.csv"]
    assert rep.parser and not rep.parser.startswith("generated") and rep.warnings == []
    assert seen and all(o.get("format") == "tlog" for o in seen)  # only the generated parser's runs
    builtin = parse_csv(csv_path).tables[0]
    (table,) = store.list_tables(rep.source_id)
    stored = store.get_rows(table.table_name, range(1, len(builtin.rows) + 1))
    assert [[r[c.name] for c in builtin.columns] for r in stored] == builtin.rows


def test_parsergen_output_version_joins_the_ingest_fingerprint(load, monkeypatch):
    from omnirag.ingest import fingerprint

    on, off = load(), load(overrides=["components.parsergen=false"])
    assert fingerprint.ingest_settings(on)["parsergen_output"] == fingerprint.PARSERGEN_OUTPUT_VERSION == 1
    assert "parsergen_output" not in fingerprint.ingest_settings(off)  # other configurations keep their fingerprints
    base_on, base_off = fingerprint.ingest_fingerprint(on), fingerprint.ingest_fingerprint(off)
    monkeypatch.setattr(fingerprint, "PARSERGEN_OUTPUT_VERSION", 2)
    assert fingerprint.ingest_fingerprint(on) != base_on and fingerprint.ingest_fingerprint(off) == base_off


# Records whose free-text field spans two lines, and a tab inside a field; a parser may return such a field inside a
# list or an object. The JSON text stored for it escapes the line break and the tab (`\n`, `\t`).
NOTES_FILE = "".join(
    f"ID {i}\nPLACE {p}\nUNIT mm\tday\n{a}\n{b}\n\n"
    for i, (p, a, b) in enumerate([("Harbour", "Strong winds", "reached coast"), ("Valley", "Morning frost",
                                   "cleared quickly"), ("Ridge", "Snowfall heavy", "roads closed"),
                                   ("Plains", "Sunny skies", "warm afternoon")], 1)
)  # fmt: skip
NOTES_PARSER = """
def parse(path):
    rows = []
    for block in open(path, encoding="utf-8").read().split("\\n\\n"):
        lines = block.strip().split("\\n")
        if len(lines) < 5:
            continue
        body = "\\n".join(lines[3:])
        unit = lines[2].split(None, 1)[1]
        rows.append([int(lines[0].split()[1]), lines[1].split(None, 1)[1], BODY, UNIT])
    cols = [{"name": "id", "type": "INTEGER"}, {"name": "place", "type": "TEXT"}, {"name": "body", "type": "TEXT"},
            {"name": "unit", "type": "TEXT"}]
    return {"format": "notes", "tables": [{"origin": "o", "columns": cols, "rows": rows}]}
"""


def test_structured_cells_are_tokenised_by_their_leaf_values(tmp_path, load):
    from omnirag.parsergen.checks import leaf_view

    settings = load().parsergen
    box = LocalSubprocessSandbox(settings)
    path = write(tmp_path, "a.notes", NOTES_FILE)
    plain = NOTES_PARSER.replace("BODY", "body").replace("UNIT", "unit")
    structured = NOTES_PARSER.replace("BODY", "[body]").replace("UNIT", '{"per": unit}')
    reports = {
        k: run_checks(box, code, [path], settings, Tracer.null())
        for k, code in (("plain", plain), ("structured", structured))
    }
    for name, report in reports.items():
        assert report.passed, (name, report.to_text())
    by_name = {k: {c.name: c for c in r.checks} for k, r in reports.items()}
    for check in ("coverage", "roundtrip"):  # exactly as the plain-string version
        assert by_name["structured"][check].value == by_name["plain"][check].value, check
        assert by_name["structured"][check].detail == by_name["plain"][check].detail, check
    stored = reports["structured"].outputs[str(path)]["tables"][0]["rows"][0]
    assert stored[2:] == ['["Strong winds\\nreached coast"]', '{"per":"mm\\tday"}']  # stored content unchanged
    # file text that only looks like JSON is read as it is: leaf_view replaces the serialised cells only
    src = contract.ParsedSource.from_json(
        {
            "format": "x",
            "tables": [
                {
                    "origin": "o",
                    "columns": [{"name": "a", "type": "TEXT"}, {"name": "b", "type": "TEXT"}],
                    "rows": [['["x\\ny"]', '["p","q"]']],
                }
            ],
        }
    )
    view = leaf_view(src, {(0, 0, 1): "p\nq"})
    assert view.tables[0].rows == [['["x\\ny"]', "p\nq"]] and src.tables[0].rows[0][1] == '["p","q"]'
    assert leaf_view(src, {}) is src


def test_cut_structured_cell_is_compared_by_its_leaf_values():
    full = {"tables": [{"rows": [[1, '["Strong winds\\nreached coast"]'], [2, '["Morning frost\\ncleared quickly"]']]}]}
    cut = {"tables": [{"rows": [[1, '["Strong winds\\nreached coast"]'], [2, '["Morning frost\\ncleared quickl"]']]}]}
    full_cells = {(0, 0, 1): "Strong winds\nreached coast", (0, 1, 1): "Morning frost\ncleared quickly"}
    cut_cells = {(0, 0, 1): "Strong winds\nreached coast", (0, 1, 1): "Morning frost\ncleared quickl"}
    assert not_in_full(cut, full, cut_last_record=True)  # the JSON text of a cut value is no prefix
    assert not_in_full(cut, full, cut_last_record=True, cut_cells=cut_cells, full_cells=full_cells) == []
    changed = {**cut_cells, (0, 1, 1): "Morning fog"}
    assert not_in_full(cut, full, cut_last_record=True, cut_cells=changed, full_cells=full_cells)
