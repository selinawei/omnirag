"""Full-read baseline: the whole corpus in one prompt (role `fullread`), the question after it.

Text files go in as text (in the system message, after the instructions, so the prefix is cached across questions);
image files go in as images (OpenAI-style `image_url` parts, each labelled with its path, at the start of the user
message), the way a multimodal chat assistant reads an uploaded folder.

A reply cut at the output cap with no text (Claude 5.5 models can spend the whole cap reasoning, e.g. counting records
one by one) is asked once more at a lower `reasoning_effort` (`fullread.retry_effort`), with the same cap.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import base64

from eval.corpus_gen.util import IMAGE_SUFFIXES, corpus_files
from eval.sets import Question
from eval.systems.base import ContextOverflow, SingleCallSystem, SystemOutput, render_prompt
from eval.systems.text import corpus_texts
from omnirag.ingest.vision import _encode
from omnirag.trace import Tracer

IMAGE_NOTE = "(image file: attached as an image after the files, labelled with this path)"
IMAGE_TOKENS_ESTIMATE = 1600  # per attached image, for the context check only (a 1536 px image is ~1.5k tokens)
IMAGE_MAX_SIDE = 1536  # same downscaling as OmniRAG's vision step (ingest.vision_max_side)


def render_corpus(corpus_dir: Path) -> tuple[str, list[dict], list[str]]:
    """(every readable corpus file as `=== FILE <relpath> ===` plus its text in sorted path order, notes of the files
    left out, files read as raw text)."""
    files, notes, raw = corpus_texts(Path(corpus_dir))
    parts = [f"=== FILE {rel} ===\n{text.strip() or IMAGE_NOTE}" for rel, text in files]
    return "\n\n".join(parts), notes, raw


def image_parts(corpus_dir: Path) -> list[dict]:
    """The corpus images as chat content parts in sorted path order: a text label `=== IMAGE <relpath> ===`, then the
    image as a data URL (downscaled like OmniRAG's vision input)."""
    root = Path(corpus_dir)
    parts: list[dict] = []
    for path in (p for p in corpus_files(root) if p.suffix.lower() in IMAGE_SUFFIXES):
        try:
            mime, data = _encode(path.read_bytes(), IMAGE_MAX_SIDE)
        except Exception:  # noqa: BLE001 - an unreadable image stays out, with its "image: no text content" note
            continue
        parts.append({"type": "text", "text": f"=== IMAGE {path.relative_to(root).as_posix()} ==="})
        parts.append({"type": "image_url",
                      "image_url": {"url": f"data:{mime};base64,{base64.b64encode(data).decode('ascii')}"}})
    return parts


class FullReadSystem(SingleCallSystem):
    name = "fullread"
    role = "fullread"

    def __init__(self, config: Any, run_dir: str | Path, **kw: Any) -> None:
        super().__init__(config, run_dir, **kw)
        self._corpora: dict[str, tuple[str, list[dict], list[str]]] = {}
        self._images: dict[str, list[dict]] = {}
        self._effort: dict[str, str] = {}  # question id -> reasoning_effort of its second call (only during that call)

    def prepare(self, corpus_dir: Path) -> None:
        name = Path(corpus_dir).parent.name
        self._corpora[name] = render_corpus(Path(corpus_dir))
        self._images[name] = image_parts(Path(corpus_dir))

    def max_tokens(self) -> int:
        return self.config.fullread.max_output_tokens

    def build_messages(self, q: Question, tracer: Tracer) -> tuple[list[dict], dict[str, Any]]:
        corpus, notes, raw = self._corpora[q.corpus]
        images = self._images.get(q.corpus, [])
        system = render_prompt(self.config.baselines.fullread_prompt)
        # instructions and corpus text first, then the images, then the question: everything before the question is
        # identical for every question of the corpus
        question = f"Question: {q.question}"
        n_images = len(images) // 2
        if images:  # attached images are read, so their "no text content" notes do not apply
            attached = {p["text"].removeprefix("=== IMAGE ").removesuffix(" ===") for p in images if p["type"] == "text"}
            notes = [n for n in notes if not (str(n.get("note", "")).startswith("image:") and n.get("file") in attached)]
        details = {"corpus_chars": len(corpus), "skipped_files": notes, "raw_text_files": raw, "images": n_images}
        files = f"<files>\n{corpus}\n</files>"
        # The corpus text goes in the system message: the course API's Anthropic proxy caches a system block marked
        # `cache_control` across questions, while a user-message prefix is not reused (measured 2026-11-30). Images
        # cannot go in a system message, so they open the user message, before the question.
        if self.config.endpoint_for(self.role)[1].family == "anthropic":
            system_msg: Any = [{"type": "text", "text": f"{system}\n\n{files}", "cache_control": {"type": "ephemeral"}}]
        else:
            system_msg = f"{system}\n\n{files}"
        user: Any = [*images, {"type": "text", "text": question}] if images else question
        text_len = len(system) + len(files) + len(question) + sum(
            len(p["text"]) for p in images if p["type"] == "text")
        estimate = text_len // 4 + n_images * IMAGE_TOKENS_ESTIMATE
        limit = self.config.fullread.max_input_tokens
        if estimate > limit:
            raise ContextOverflow({**details, "estimated_input_tokens": estimate, "estimate_method": "chars/4",
                                   "max_input_tokens": limit})  # fmt: skip
        return [{"role": "system", "content": system_msg}, {"role": "user", "content": user}], details

    def extra_body(self, q: Question) -> dict | None:
        body = super().extra_body(q)
        effort = self._effort.get(q.id)
        return {**(body or {}), "reasoning_effort": effort} if effort else body

    def answer(self, q: Question) -> SystemOutput:
        """One call; a reply cut at the cap with no text at all (the cap went to reasoning) is asked once more at
        `fullread.retry_effort`, same prompt and cap. Both calls count in usage, cost and latency."""
        out = super().answer(q)
        effort = self.config.fullread.retry_effort
        if effort and not out.error and not out.answer.strip() and out.details.get("finish_reason") == "length":
            first = out
            self._effort[q.id] = effort
            try:
                out = super().answer(q)
            finally:
                self._effort.pop(q.id, None)
            for k in ("prompt_tokens", "completion_tokens", "cost_usd"):
                out.usage[k] = round((out.usage.get(k) or 0) + (first.usage.get(k) or 0), 6)
            out.latency_s = round(out.latency_s + first.latency_s, 3)
            out.details["retry_effort"] = effort
            out.details["first_try"] = {"finish_reason": "length", "completion_tokens": first.usage["completion_tokens"],
                                        "cost_usd": first.usage["cost_usd"]}  # fmt: skip
        out.details["truncated"] = out.details.get("finish_reason") == "length"  # kept as is, flagged
        return out
