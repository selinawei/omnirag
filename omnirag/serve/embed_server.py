"""OpenAI-compatible /v1/embeddings server (CPU/MPS). No instruction prefixes are added here; clients do that."""

from __future__ import annotations

import hmac
import os
import threading
from typing import Protocol

import numpy as np
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool
from starlette.exceptions import HTTPException as StarletteHTTPException

DEFAULT_MODEL = "Qwen/Qwen3-Embedding-0.6B"
MAX_INPUTS = 256
MAX_CHARS = 8_000
MAX_SEQ_LENGTH = 8192


class Embedder(Protocol):
    def encode(self, texts: list[str]) -> np.ndarray: ...


class SentenceTransformerEmbedder:
    """sentence-transformers backend (lazy import). device "auto" -> mps on Apple silicon, else cpu."""

    def __init__(self, model_id: str = DEFAULT_MODEL, device: str = "auto", batch_size: int = 16,
                 max_seq_length: int = MAX_SEQ_LENGTH) -> None:
        import torch
        from sentence_transformers import SentenceTransformer

        if device == "auto":
            device = "mps" if torch.backends.mps.is_available() else "cpu"
        self.device = device
        self.batch_size = batch_size
        self.model = SentenceTransformer(model_id, device=device)
        self.model.max_seq_length = max_seq_length

    def encode(self, texts: list[str]) -> np.ndarray:
        return np.asarray(self.model.encode(texts, batch_size=self.batch_size, convert_to_numpy=True), dtype=np.float32)


class ApiError(Exception):
    def __init__(self, status: int, message: str, type_: str = "invalid_request_error") -> None:
        self.status, self.message, self.type = status, message, type_


def _err(status: int, message: str, type_: str) -> JSONResponse:
    return JSONResponse({"error": {"message": message, "type": type_}}, status_code=status)


def _normalise(a: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(a, axis=1, keepdims=True)
    return a / np.maximum(n, 1e-12)


def create_app(embedder: Embedder, model_name: str = DEFAULT_MODEL, api_key: str | None = None,
               max_inputs: int = MAX_INPUTS, max_chars: int = MAX_CHARS, batch_size: int = 32) -> FastAPI:
    app = FastAPI(title="omnirag-embed")
    encode_lock = threading.Lock()  # one encode at a time on mps/cpu
    key = api_key if api_key is not None else os.environ.get("OMNIRAG_EMBED_KEY") or None

    @app.exception_handler(ApiError)
    async def _api_error(_: Request, e: ApiError):
        return _err(e.status, e.message, e.type)

    @app.exception_handler(RequestValidationError)
    async def _validation(_: Request, e: RequestValidationError):
        return _err(400, "invalid request body", "invalid_request_error")

    @app.exception_handler(Exception)
    async def _unhandled(_: Request, e: Exception):
        return _err(500, "internal server error", "server_error")

    @app.exception_handler(StarletteHTTPException)
    async def _http(_: Request, e: StarletteHTTPException):
        return _err(e.status_code, str(e.detail), "invalid_request_error")

    def check_auth(request: Request) -> None:
        if key is None:
            return
        got = request.headers.get("authorization", "")
        if not got.startswith("Bearer ") or not hmac.compare_digest(got[7:].encode(), key.encode()):
            raise ApiError(401, "invalid api key", "authentication_error")

    @app.get("/health")
    def health():
        return {"status": "ok", "model": model_name}

    @app.get("/v1/models")
    def models(request: Request):
        check_auth(request)
        return {"object": "list", "data": [{"id": model_name, "object": "model", "owned_by": "omnirag"}]}

    @app.post("/v1/embeddings")
    async def embeddings(request: Request):
        check_auth(request)
        try:
            body = await request.json()
        except ValueError:  # JSONDecodeError / UnicodeDecodeError
            raise ApiError(400, "body must be valid JSON") from None
        if not isinstance(body, dict):
            raise ApiError(400, "body must be a JSON object")
        inp = body.get("input")
        texts = [inp] if isinstance(inp, str) else inp
        if not isinstance(texts, list) or not texts or not all(isinstance(t, str) for t in texts):
            raise ApiError(400, "input must be a string or a non-empty list of strings")
        if len(texts) > max_inputs:
            raise ApiError(413, f"too many inputs (max {max_inputs})")
        if any(len(t) > max_chars for t in texts):
            raise ApiError(413, f"input too long (max {max_chars} characters)")
        if body.get("encoding_format", "float") != "float":
            raise ApiError(400, "only encoding_format 'float' is supported")
        dims = body.get("dimensions")
        if dims is not None and (isinstance(dims, bool) or not isinstance(dims, int) or dims < 1):
            raise ApiError(400, "dimensions must be a positive integer")
        def run() -> list[np.ndarray]:
            with encode_lock:
                return [embedder.encode(texts[i:i + batch_size]) for i in range(0, len(texts), batch_size)]

        parts = await run_in_threadpool(run)
        emb = np.concatenate(parts, axis=0).astype(np.float64)
        if dims is not None:
            if dims > emb.shape[1]:
                raise ApiError(400, f"dimensions exceeds model size {emb.shape[1]}")
            emb = emb[:, :dims]
        emb = _normalise(emb)
        tokens = sum(max(1, len(t.split())) for t in texts)
        return {
            "object": "list",
            "model": body.get("model") or model_name,
            "data": [{"object": "embedding", "index": i, "embedding": v.tolist()} for i, v in enumerate(emb)],
            "usage": {"prompt_tokens": tokens, "total_tokens": tokens},
        }

    return app


def build_app() -> FastAPI:
    """uvicorn factory: `uvicorn omnirag.serve.embed_server:build_app --factory`."""
    model = os.environ.get("OMNIRAG_EMBED_MODEL", DEFAULT_MODEL)
    batch = int(os.environ.get("OMNIRAG_EMBED_BATCH", "16"))
    emb = SentenceTransformerEmbedder(model, os.environ.get("OMNIRAG_EMBED_DEVICE", "auto"), batch,
                                  int(os.environ.get("OMNIRAG_EMBED_MAX_SEQ", str(MAX_SEQ_LENGTH))))
    return create_app(emb, model, batch_size=batch)
