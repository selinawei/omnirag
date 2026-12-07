"""HTTP transport for OpenAI-compatible endpoints."""

from __future__ import annotations

from typing import Protocol

import httpx

from omnirag.config import Endpoint


class TransportError(Exception):
    """A request failed. status is None for connection errors and timeouts."""

    def __init__(self, status: int | None, message: str, retry_after: float | None = None) -> None:
        super().__init__(f"[{status}] {message}")
        self.status = status
        self.message = message
        self.retry_after = retry_after


class Transport(Protocol):
    def chat(self, endpoint: Endpoint, api_key: str, payload: dict) -> dict: ...

    def embed(self, endpoint: Endpoint, api_key: str, payload: dict) -> dict: ...


class OpenAITransport:
    """httpx implementation of Transport. The api key is only placed in the Authorization header."""

    def __init__(self) -> None:
        self._client = httpx.Client()  # shared connection pool; httpx.Client is thread-safe

    def close(self) -> None:
        self._client.close()

    def _post(self, endpoint: Endpoint, api_key: str, path: str, payload: dict) -> dict:
        url = endpoint.base_url.rstrip("/") + path
        try:
            resp = self._client.post(
                url, json=payload, headers={"Authorization": f"Bearer {api_key}"}, timeout=endpoint.timeout_s
            )
        except httpx.HTTPError as exc:
            raise TransportError(None, f"{type(exc).__name__} calling {url}") from None
        if resp.status_code >= 400:
            retry_after = None
            try:
                retry_after = float(resp.headers["retry-after"])
            except (KeyError, ValueError):
                pass
            raise TransportError(resp.status_code, resp.text[:2000], retry_after)
        try:
            return resp.json()
        except ValueError:
            raise TransportError(None, f"non-JSON response from {url}") from None

    def chat(self, endpoint: Endpoint, api_key: str, payload: dict) -> dict:
        return self._post(endpoint, api_key, "/chat/completions", payload)

    def embed(self, endpoint: Endpoint, api_key: str, payload: dict) -> dict:
        return self._post(endpoint, api_key, "/embeddings", payload)
