"""Command line of the all-format set: `python -m eval.allformat <command>`.

- `build [--set allformat|dev_formats] [--out data/corpora]`: corpora, manifests, and the question and gold JSONL
  files (written to `eval/` only when `--out` is the default corpora directory); default: both sets.
- `verify [--set ...] [--out ...]`: recompute every gold answer from the reference parsers' output of the built
  corpora (a missing or stale corpus is rebuilt first); exit status 1 on any mismatch or parse problem.
- `determinism [--set ...]`: build twice into temporary directories and compare bytes; exit status 1 on a difference.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from eval.allformat.build import CORPORA_DIR, SETS, build_format, build_set, corpus_staleness, determinism, verify_set


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m eval.allformat", description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    subs = {name: commands.add_parser(name) for name in ("build", "verify", "determinism")}
    for name, sub in subs.items():
        sub.add_argument("--set", action="append", choices=list(SETS), help="repeatable; default: every set")
        if name != "determinism":
            sub.add_argument("--out", type=Path, default=CORPORA_DIR, help=f"corpora directory (default {CORPORA_DIR})")
    args = parser.parse_args(argv)
    names = args.set or list(SETS)
    failed = False
    for name in names:
        if args.command == "build":
            wrote = build_set(name, args.out)
            print(f"{name}: built {len(SETS[name])} corpora under {args.out}"
                  + ("" if wrote else " (questions and gold not written: non-default --out)"))  # fmt: skip
        elif args.command == "verify":
            for fmt in SETS[name]:
                if stale := corpus_staleness(fmt, args.out):
                    print(f"{name}/{fmt}: the corpus {stale}; rebuilding it")
                    build_format(fmt, args.out)
            report = verify_set(name, args.out)
            print(f"{name}: {report.checked} questions recomputed by the reference parsers, "
                  f"{len(report.mismatches)} mismatches, {len(report.parse_problems)} parse problems")  # fmt: skip
            for line in report.mismatches + report.parse_problems:
                print(f"  {line}")
            failed = failed or bool(report.mismatches or report.parse_problems)
        else:
            diffs = determinism(name)
            if diffs:
                print(f"{name}: {len(diffs)} paths differ between two builds:")
                for d in diffs:
                    print(f"  {d}")
                failed = True
            else:
                print(f"{name}: two builds are byte-identical (corpora, question and gold records)")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
