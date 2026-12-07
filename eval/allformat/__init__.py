"""All-format evaluation set (8 held-out formats) and dev formats for hypothesis H4.

SYSTEM_DESIGN §5: the all-format set has 40 questions, 5 for each of .eml, .gpx, Slack export JSON, Apple Health
export XML, .parquet, .pptx, .epub and .ipynb, none of which OmniRAG has a built-in parser for. ALGORITHM §5 (H4):
parser generation is first tried on dev formats (.ics, .vcf, .srt, .bib) that are not in the held-out set.

- `generate.py`: seeded synthetic corpora (one per format, `data/corpora/allformat_<fmt>/files/`, dev formats under
  `data/corpora/devformat_<fmt>/files/`) and the generator's facts;
- `reference_parsers.py`: hand-written parsers emitting the ingestion contract (`ParsedSource`), the independent
  path that recomputes every gold answer and the reference that generated parsers are scored against;
- `accuracy.py`: `extraction_accuracy(reference, candidate)`;
- `questions.py`: questions, gold answers from the facts, and their recomputation from reference-parser output;
- `build.py` / `__main__.py`: `python -m eval.allformat build | verify | determinism`.
"""

from eval.allformat.accuracy import extraction_accuracy
from eval.allformat.generate import DEV_FORMATS, FORMATS, corpus_name

__all__ = ["DEV_FORMATS", "FORMATS", "corpus_name", "extraction_accuracy"]
