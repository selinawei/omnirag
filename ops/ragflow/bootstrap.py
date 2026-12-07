"""RAGFlow v1.0.0 bootstrap on the M1 Pro (stdlib only; ops/m1_ragflow.sh copies it to ~/fp/ragflow and runs it).

Idempotent. Creates or reuses:
  - a local account (credentials in ~/fp/ragflow/account.json, 0600, random password),
  - an API key for the HTTP API (~/fp/ragflow/api_key, 0600),
  - two OpenAI-API-Compatible provider instances, set as the tenant defaults:
      omni-chat:  model omni-answer at http://host.docker.internal:30000/v1, key ~/fp/.local_key
      omni-embed: model Qwen/Qwen3-Embedding-0.6B at http://host.docker.internal:30010/v1, key ~/fp/.embed_key
    (the same local Qwen and embedding endpoint OmniRAG uses; an existing instance gets its key and URL refreshed).
Prints only ids and statuses, never a key or password.
"""

from __future__ import annotations

import json
import os
import secrets
import sys
import urllib.error
import urllib.request
from pathlib import Path

API = os.environ.get("RAGFLOW_URL", "http://127.0.0.1:9380")
HOME = Path.home()
STATE = HOME / "fp" / "ragflow"
PROVIDER = "OpenAI-API-Compatible"
MODELS = [
    # instance, key file, base URL (seen from the container), model, types, context tokens
    ("omni-chat", HOME / "fp" / ".local_key", "http://host.docker.internal:30000/v1", "omni-answer", ["chat"], 65536),
    ("omni-embed", HOME / "fp" / ".embed_key", "http://host.docker.internal:30010/v1", "Qwen/Qwen3-Embedding-0.6B",
     ["embedding"], 8192),
]  # fmt: skip


def call(method: str, path: str, body: dict | None = None, token: str | None = None) -> tuple[dict, dict]:
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(API + path, data=data, method=method)
    req.add_header("Content-Type", "application/json")
    if token:
        req.add_header("Authorization", token)
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            return json.loads(resp.read() or b"{}"), dict(resp.headers)
    except urllib.error.HTTPError as exc:
        try:
            return json.loads(exc.read() or b"{}"), dict(exc.headers)
        except ValueError:
            return {"code": exc.code, "message": str(exc)}, {}


def write_secret(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as fh:
        fh.write(text)
    os.chmod(path, 0o600)


def login() -> str:
    acct_path = STATE / "account.json"
    if acct_path.exists():
        acct = json.loads(acct_path.read_text())
    else:
        acct = {"email": "omnirag-eval@example.com", "password": "Pw-" + secrets.token_hex(16)}
        res, _ = call("POST", "/api/v1/users", {**acct, "nickname": "omnirag-eval"})
        if res.get("code") != 0:
            sys.exit(f"register failed: code {res.get('code')}: {res.get('message')}")
        write_secret(acct_path, json.dumps(acct))
        print("account: registered")
    res, headers = call("POST", "/api/v1/auth/login", acct)
    token = headers.get("Authorization") or headers.get("authorization")
    if res.get("code") != 0 or not token:
        sys.exit(f"login failed: code {res.get('code')}: {res.get('message')}")
    print("account: logged in")
    return token


def ensure_api_key(token: str) -> None:
    key_path = STATE / "api_key"
    if key_path.exists() and key_path.read_text().strip():
        res, _ = call("GET", "/api/v1/datasets?page=1&page_size=1", token="Bearer " + key_path.read_text().strip())
        if res.get("code") == 0:
            print("api key: present and valid")
            return
    res, _ = call("POST", "/api/v1/system/tokens", {}, token)
    data = res.get("data") or {}
    key = data.get("token") if isinstance(data, dict) else None
    if res.get("code") != 0 or not key:
        sys.exit(f"api key creation failed: code {res.get('code')}: {res.get('message')}")
    write_secret(key_path, key)
    print("api key: created (~/fp/ragflow/api_key)")


def ensure_models(token: str) -> None:
    res, _ = call("PUT", "/api/v1/providers", {"provider_name": PROVIDER}, token)
    print(f"provider {PROVIDER}: code {res.get('code')} {res.get('message')}")
    res, _ = call("GET", f"/api/v1/providers/{PROVIDER}/instances", token=token)
    existing = {i.get("instance_name") or i.get("name") for i in (res.get("data") or []) if isinstance(i, dict)}
    for instance, key_file, base_url, model, types, ctx in MODELS:
        if not key_file.exists():
            sys.exit(f"{key_file} missing")
        key = key_file.read_text().strip()
        info = [{"model_name": model, "model_type": types, "max_tokens": ctx, "extra": {}}]
        if instance in existing:
            body = {"api_key": key, "base_url": base_url, "model_info": info}
            res, _ = call("PUT", f"/api/v1/providers/{PROVIDER}/instances/{instance}", body, token)
            action = "updated"
        else:
            body = {"instance_name": instance, "api_key": key, "base_url": base_url, "model_info": info}
            res, _ = call("POST", f"/api/v1/providers/{PROVIDER}/instances", body, token)
            action = "created"
        if res.get("code") != 0:
            sys.exit(f"instance {instance}: code {res.get('code')}: {res.get('message')}")
        res, _ = call("PATCH", "/api/v1/models/default", {"model_provider": PROVIDER, "model_instance": instance,
                                                          "model_name": model, "model_type": types[0]}, token)  # fmt: skip
        if res.get("code") != 0:
            sys.exit(f"default {types[0]} model: code {res.get('code')}: {res.get('message')}")
        print(f"model {model}@{instance}@{PROVIDER}: instance {action}, default {types[0]} model")


def main() -> None:
    STATE.mkdir(parents=True, exist_ok=True)
    os.chmod(STATE, 0o700)
    res, _ = call("GET", "/api/v1/system/healthz")
    if res.get("status") != "ok":
        sys.exit(f"RAGFlow not healthy: {res}")
    token = login()
    ensure_api_key(token)
    ensure_models(token)
    res, _ = call("GET", "/api/v1/models/default", token=token)
    for m in (res.get("data") or {}).get("models", []):
        print("default:", {k: m.get(k) for k in ("model_type", "model_name", "model_instance", "model_provider")})


if __name__ == "__main__":
    main()
