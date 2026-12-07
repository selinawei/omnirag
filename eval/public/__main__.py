"""Command line of the public-dataset sets: `python -m eval.public <command>`.

- `build [--datasets ...] [--out data/corpora] [--cache data/cache/public]`: download (cold cache only), select,
  convert into `<out>/public_<dataset>/files/`, and write the question and gold JSONL (only when `--out` is the
  default corpora directory; a subset of datasets keeps the committed records of the others).
- `check [--out data/corpora]`: validate the committed JSONL and the built corpora, and re-derive every gold value
  from the built files (FinanceBench formula inputs on the recorded PDF page, TAT-QA derivation on the built cells,
  BIRD SQL on the built database, perturbed periods/columns absent; ChartQA is reported `eyeball-verified`); exit
  status 1 on any problem.
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

from eval.public.build import CORE_SET, DATASETS, DEV_SET, build, check, committed
from eval.public.common import CACHE_DIR, CORPORA_DIR


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m eval.public", description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    build_cmd = commands.add_parser("build", help="download, select, convert, write question and gold files")
    build_cmd.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    build_cmd.add_argument("--cache", type=Path, default=CACHE_DIR, help=f"download cache (default {CACHE_DIR})")
    check_cmd = commands.add_parser("check", help="validate the question/gold files and the built corpora")
    for sub in (build_cmd, check_cmd):
        sub.add_argument("--out", type=Path, default=CORPORA_DIR, help=f"corpora directory (default {CORPORA_DIR})")
    args = parser.parse_args(argv)

    if args.command == "build":
        write_jsonl = args.out.resolve() == CORPORA_DIR.resolve()
        built = build(args.datasets, args.out, args.cache, write_jsonl=write_jsonl)
        for dataset, items in built.items():
            core = sum(i.role == "core" for i in items)
            print(f"{dataset}: {core} core + {len(items) - core} dev questions -> {args.out}/public_{dataset}/files")
        if not write_jsonl:
            print("questions and gold not written: non-default --out")
        return 0
    problems, status = check(args.out)
    for set_name in (CORE_SET, DEV_SET):
        questions, gold = committed(set_name)
        print(f"{set_name}: {len(questions)} questions")
        for dataset in DATASETS:
            states = Counter(status.get(g["id"], "not checked (corpus not built)") for g in gold
                             if g["template"] == dataset)  # fmt: skip
            print(f"  {dataset}: " + ", ".join(f"{n} {s}" for s, n in sorted(states.items())))
    for problem in problems:
        print(f"  {problem}")
    print("check: OK" if not problems else f"check: {len(problems)} problems")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
