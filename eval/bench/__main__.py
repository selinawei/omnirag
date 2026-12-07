"""Build or check the added benchmark sets.

python -m eval.bench build [--bench oolong databench ...] [--out data/corpora] [--cache data/cache/bench]
python -m eval.bench check [--bench ...] [--out data/corpora]

A module with one set has `SET_NAME` and `build() -> (items, sources)`; a module with several sets (a dev half and a
test half) has `SETS` and `build() -> ({set: items}, sources)`. The 2026-12-03 sets (`oolong_clean`,
`databench_clean`, `finlongdocqa`, `officeqa`) are built only when named with `--bench`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from eval.bench import databench, databench_clean, finlongdocqa, officeqa, oolong, oolong_clean
from eval.bench.common import CACHE_DIR, CORPORA_DIR, check_set, write_manifest, write_set

MODULES = {"oolong": oolong, "databench": databench, "oolong_clean": oolong_clean,
           "databench_clean": databench_clean, "finlongdocqa": finlongdocqa, "officeqa": officeqa}  # fmt: skip
DEFAULT = ("oolong", "databench")
# the clean slices share the download cache of the benchmark they are cut from
CACHE_NAME = {"oolong_clean": "oolong", "databench_clean": "databench"}
SUMMARY_KEYS = ("records", "rows", "csv_bytes", "corpus_bytes", "tokens_est_chars_div4", "tokens_o200k", "pages", "set")


def set_names(mod) -> tuple[str, ...]:
    return tuple(getattr(mod, "SETS", ())) or (mod.SET_NAME,)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m eval.bench")
    p.add_argument("command", choices=("build", "check"))
    p.add_argument("--bench", nargs="+", choices=tuple(MODULES), default=list(DEFAULT))
    p.add_argument("--out", type=Path, default=CORPORA_DIR)
    p.add_argument("--cache", type=Path, default=CACHE_DIR)
    args = p.parse_args(argv)
    problems: list[str] = []
    for name in args.bench:
        mod = MODULES[name]
        if args.command == "build":
            built, sources = mod.build(args.cache / CACHE_NAME.get(name, name), args.out)
            for corpus, src in sources.items():
                write_manifest(args.out / corpus, corpus, mod.BENCH, src)
            by_set = built if isinstance(built, dict) else {mod.SET_NAME: built}
            for set_name, items in by_set.items():
                write_set(set_name, items)
            print(json.dumps({"sets": {s: len(i) for s, i in by_set.items()}, "corpora": {
                c: {k: s[k] for k in s if k in SUMMARY_KEYS} for c, s in sources.items()}}, indent=1))  # fmt: skip
        for set_name in set_names(mod):
            found = check_set(set_name, mod.BENCH, corpora_dir=args.out)
            problems += [f"{set_name}: {x}" for x in found]
    print("\n".join(problems) if problems else "ok")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
