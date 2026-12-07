"""Command line of the corpus generator: `python -m eval.corpus_gen <command>`.

- `build --set <name> [--out data/corpora]`: corpus and manifest of one set, plus its questions and gold (written to
  `eval/` only when `--out` is the default corpora directory).
- `build-all [--out ...]`: the same for every set.
- `verify [--set <name> ...] [--out ...]`: recompute every gold answer from the rendered files (a missing or stale
  corpus is rebuilt first); exit status 1 on any mismatch.
- `determinism --set <name>`: build twice into temporary directories and compare file hashes; exit status 1 on a
  difference.
- `stats --set <name> [--out ...]`: corpus size per format (chars/4, from the manifest) and the records each
  answerable question reads (from the gold notes of a multi-source set), as a histogram.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from eval.corpus_gen.build import CORPORA_DIR, build_corpus, build_set, corpus_staleness, determinism, set_stats
from eval.corpus_gen.questions import SETS
from eval.corpus_gen.recompute import verify_set


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m eval.corpus_gen", description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("build", help="build one set")
    build.add_argument("--set", required=True, choices=list(SETS))
    build_all = commands.add_parser("build-all", help="build every set")
    verify = commands.add_parser("verify", help="recompute gold answers from the rendered files")
    verify.add_argument("--set", action="append", choices=list(SETS), help="repeatable; default: every set")
    for sub in (build, build_all, verify):
        sub.add_argument("--out", type=Path, default=CORPORA_DIR, help=f"corpora directory (default {CORPORA_DIR})")
    check = commands.add_parser("determinism", help="build twice and compare file hashes")
    check.add_argument("--set", required=True, choices=list(SETS))
    stats = commands.add_parser("stats", help="corpus size and records read per question")
    stats.add_argument("--set", required=True, choices=list(SETS))
    stats.add_argument("--out", type=Path, default=CORPORA_DIR, help=f"corpora directory (default {CORPORA_DIR})")
    args = parser.parse_args(argv)

    if args.command == "stats":
        print(set_stats(args.set, args.out))
        return 0

    if args.command in ("build", "build-all"):
        for name in [args.set] if args.command == "build" else list(SETS):
            root, wrote_jsonl = build_set(name, args.out)
            print(
                f"{name}: built {root}"
                + ("" if wrote_jsonl else " (questions and gold not written: non-default --out)")
            )
        return 0
    if args.command == "verify":
        failed = False
        for name in args.set or list(SETS):
            stale = corpus_staleness(name, args.out / name)
            if stale:
                print(f"{name}: the corpus under {args.out} {stale}; rebuilding it")
                build_corpus(name, args.out)
            mismatches = verify_set(name, args.out)
            print(f"{name}: {SETS[name].size} questions, {len(mismatches)} mismatches")
            for mismatch in mismatches:
                print(f"  {mismatch}")
            failed = failed or bool(mismatches)
        return 1 if failed else 0
    differences = determinism(args.set)
    if differences:
        print(f"{args.set}: {len(differences)} files differ between two builds:")
        for path in differences:
            print(f"  {path}")
        return 1
    print(f"{args.set}: two builds are byte-identical")
    return 0


if __name__ == "__main__":
    sys.exit(main())
