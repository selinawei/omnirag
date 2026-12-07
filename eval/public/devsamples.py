"""Public dev samples for validating freeze-8 changes (small-input direct-read route, annual-report table headers):
`tatqa_dev` (20 questions) and `chartqa_dev` (15 questions), one corpus per question.

Built with the existing builders' rules (`eval/public/tatqa.py`, `eval/public/chartqa.py`: same candidate filters,
same conversion to XLSX + DOCX / byte-copied PNG, same deterministic gold and tolerances), from the datasets' dev
splits (TAT-QA `tatqa_dataset_dev.json`, ChartQA `val` human questions), with new seeds (`tatqa:dev_sample`,
`chartqa:dev_sample`), and excluding every excerpt and chart used by `core_public` or `dev_public`. Selection is by
rule and seed only; one question per excerpt / chart, as in the builders.

Corpus per question: `public_tatqa_<uid8>` holding `tatqa_<uid8>.xlsx` and `tatqa_<uid8>.docx`, and
`public_chartqa_<chart stem>` holding the chart PNG. The question text is the builders' (it names its excerpt or chart
file, as in `core_public`, where the corpus is pooled); with one excerpt per corpus the name is redundant but keeps
the wording identical to `core_public`.

python -m eval.public.devsamples build [--out data/corpora] [--cache data/cache/public]
python -m eval.public.devsamples check [--out data/corpora]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from eval.bench.common import BenchItem, check_set, write_manifest, write_set
from eval.public import chartqa, tatqa
from eval.public.build import CORE_SET, DEV_SET, GOLD_DIR, committed
from eval.public.common import CACHE_DIR, CORPORA_DIR, PublicItem, download, reset_dir

TATQA_SET, CHARTQA_SET = "tatqa_dev", "chartqa_dev"
SETS = {TATQA_SET: "tatqa", CHARTQA_SET: "chartqa"}
N_TATQA, N_CHARTQA = 20, 15
SEED_KEY = "dev_sample"


def used(gold_dir: Path = GOLD_DIR) -> dict[str, set[str]]:
    """{dataset: excerpt uids / chart names} of every TAT-QA and ChartQA item in core_public and dev_public."""
    out: dict[str, set[str]] = {"tatqa": set(), "chartqa": set()}
    for set_name in (CORE_SET, DEV_SET):
        for g in committed(set_name, gold_dir=gold_dir)[1]:
            p = g["params"]
            if g["template"] == "tatqa":
                out["tatqa"].add(p["context_uid"])
            elif g["template"] == "chartqa":
                out["chartqa"].add(p["imgname"])
    return out


def to_bench(item: PublicItem, corpus: str) -> BenchItem:
    return BenchItem(corpus=corpus, question=item.question, answer=item.answer, note=item.note, params=item.params,
                     template=item.dataset, difficulty=item.difficulty, evidence=item.evidence)  # fmt: skip


def tatqa_corpus(context: dict[str, Any]) -> str:
    return f"public_{tatqa.stem(context)}"


def chartqa_corpus(imgname: str) -> str:
    return f"public_chartqa_{Path(imgname).stem}"


def select_tatqa(contexts: list[dict], excluded: set[str]) -> list[tuple[dict, dict]]:
    pool = [c for c in contexts if c["table"]["uid"] not in excluded]
    return tatqa.select(pool, N_TATQA, SEED_KEY)


def select_chartqa(records: list[dict], excluded: set[str]) -> list[dict]:
    return chartqa.select([r for r in records if r["imgname"] not in excluded], N_CHARTQA, SEED_KEY)


def build(corpora_dir: Path = CORPORA_DIR, cache_dir: Path = CACHE_DIR) -> dict[str, list[BenchItem]]:
    excluded = used()
    out: dict[str, list[BenchItem]] = {TATQA_SET: [], CHARTQA_SET: []}

    cache = Path(cache_dir) / "tatqa"
    raw = download(tatqa.RAW_URL.format(commit=tatqa.COMMIT, name=tatqa.DEV_FILE), cache / tatqa.DEV_FILE)
    for context, question in select_tatqa(json.loads(raw.read_text("utf-8")), excluded["tatqa"]):
        corpus = tatqa_corpus(context)
        files = reset_dir(Path(corpora_dir) / corpus / "files")
        tatqa.write_context(context, files)
        out[TATQA_SET].append(to_bench(tatqa.to_item(context, question, "dev", "dev"), corpus))
        write_manifest(Path(corpora_dir) / corpus, corpus, "tatqa",
                       {**_sources("tatqa"), "context_uid": context["table"]["uid"], "set": TATQA_SET})  # fmt: skip

    cache = Path(cache_dir) / "chartqa"
    val = download(chartqa.PARQUET_URL.format(rev=chartqa.HF_REVISION, split="val"), cache / "val.parquet")
    chosen = select_chartqa(chartqa._records(val), excluded["chartqa"])
    wanted = {r["imgname"] for r in chosen}
    images = {r["imgname"]: r["image"] for r in chartqa._records(val, with_images=True) if r["imgname"] in wanted}
    for record in chosen:
        corpus = chartqa_corpus(record["imgname"])
        files = reset_dir(Path(corpora_dir) / corpus / "files")
        chartqa.write_png(chartqa._image_bytes(images[record["imgname"]]), files / record["imgname"])
        out[CHARTQA_SET].append(to_bench(chartqa.to_item(record, "dev", "val"), corpus))
        write_manifest(Path(corpora_dir) / corpus, corpus, "chartqa",
                       {**_sources("chartqa"), "imgname": record["imgname"], "set": CHARTQA_SET})  # fmt: skip
    return out


def _sources(dataset: str) -> dict[str, Any]:
    from eval.public.build import SOURCES

    return {**SOURCES[dataset], "selection_seed": f"{dataset}:{SEED_KEY}", "builder": "eval/public/devsamples.py"}


def check(corpora_dir: Path | None = CORPORA_DIR) -> list[str]:
    problems: list[str] = []
    for set_name, dataset in SETS.items():
        problems += [f"{set_name}: {p}" for p in check_set(set_name, dataset, corpora_dir=corpora_dir)]
        if corpora_dir is None:
            continue
        mod = tatqa if dataset == "tatqa" else chartqa
        gold = [json.loads(x) for x in (GOLD_DIR / f"{set_name}.jsonl").read_text().splitlines() if x.strip()]
        questions = [json.loads(x) for x in (GOLD_DIR.parent / "data" / "questions" / f"{set_name}.jsonl")
                     .read_text().splitlines() if x.strip()]  # fmt: skip
        for q, g in zip(questions, gold, strict=True):
            _, found = mod.rederive(g, Path(corpora_dir) / q["corpus"] / "files")
            problems += [f"{g['id']}: {p}" for p in found]
    return problems


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m eval.public.devsamples")
    p.add_argument("command", choices=("build", "check"))
    p.add_argument("--out", type=Path, default=CORPORA_DIR)
    p.add_argument("--cache", type=Path, default=CACHE_DIR)
    args = p.parse_args(argv)
    if args.command == "build":
        for set_name, items in build(args.out, args.cache).items():
            write_set(set_name, items)
            print(f"{set_name}: {len(items)} questions, {len({i.corpus for i in items})} corpora")
    problems = check(args.out)
    print("\n".join(problems) if problems else "ok")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
