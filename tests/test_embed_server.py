import numpy as np
from fastapi.testclient import TestClient

from omnirag.serve.embed_server import create_app


class Fake:
    def __init__(self):
        self.calls = []

    def encode(self, texts):
        self.calls.append(list(texts))
        return np.array([[len(t), 1.0, 2.0, 2.0] for t in texts], dtype=np.float32)


def client(key=None, **kw):
    f = Fake()
    return TestClient(create_app(f, "m", api_key=key, **kw)), f


def test_shape_and_normalised():
    c, _ = client()
    r = c.post("/v1/embeddings", json={"model": "m", "input": "hello"})
    assert r.status_code == 200
    j = r.json()
    assert j["object"] == "list" and j["data"][0]["index"] == 0
    v = np.array(j["data"][0]["embedding"])
    assert abs(np.linalg.norm(v) - 1) < 1e-6
    assert j["usage"]["prompt_tokens"] >= 1


def test_batching_order():
    c, f = client(batch_size=2)
    texts = ["a", "bb", "ccc", "dddd", "eeeee"]
    j = c.post("/v1/embeddings", json={"input": texts}).json()
    assert [len(x) for x in f.calls] == [2, 2, 1]
    ratios = [d["embedding"][0] / d["embedding"][1] for d in j["data"]]
    assert [round(r) for r in ratios] == [1, 2, 3, 4, 5]
    assert [d["index"] for d in j["data"]] == list(range(5))


def test_dimensions_truncate_renormalise():
    c, _ = client()
    j = c.post("/v1/embeddings", json={"input": ["ab"], "dimensions": 2}).json()
    v = np.array(j["data"][0]["embedding"])
    assert v.shape == (2,) and abs(np.linalg.norm(v) - 1) < 1e-6
    assert c.post("/v1/embeddings", json={"input": "a", "dimensions": 99}).status_code == 400


def test_auth():
    c, _ = client(key="k")
    assert c.get("/health").status_code == 200
    r = c.post("/v1/embeddings", json={"input": "a"})
    assert r.status_code == 401 and r.json()["error"]["type"] == "authentication_error"
    assert c.post("/v1/embeddings", json={"input": "a"}, headers={"Authorization": "Bearer bad"}).status_code == 401
    assert c.post("/v1/embeddings", json={"input": "a"}, headers={"Authorization": "Bearer k"}).status_code == 200
    assert c.get("/v1/models", headers={"Authorization": "Bearer k"}).json()["data"][0]["id"] == "m"


def test_limits_and_errors():
    c, _ = client(max_inputs=2, max_chars=5)
    assert c.post("/v1/embeddings", json={"input": ["a"] * 3}).status_code == 413
    assert c.post("/v1/embeddings", json={"input": "toolong"}).status_code == 413
    for bad in ({"input": []}, {"input": 5}, {"input": "a", "encoding_format": "base64"}):
        r = c.post("/v1/embeddings", json=bad)
        assert r.status_code == 400 and "message" in r.json()["error"]
    assert c.post("/v1/embeddings", content=b"nope").status_code == 400


def test_health_during_slow_encode():
    import threading
    import time

    started, release = threading.Event(), threading.Event()

    class Slow(Fake):
        def encode(self, texts):
            started.set()
            release.wait(5)
            return super().encode(texts)

    c = TestClient(create_app(Slow(), "m"))
    out = {}
    t = threading.Thread(target=lambda: out.update(r=c.post("/v1/embeddings", json={"input": "a"})))
    t.start()
    assert started.wait(5)
    t0 = time.time()
    assert c.get("/health").status_code == 200
    assert time.time() - t0 < 2
    release.set()
    t.join(5)
    assert out["r"].status_code == 200


def test_unhandled_error_is_openai_json():
    class Boom:
        def encode(self, texts):
            raise RuntimeError("x")

    c = TestClient(create_app(Boom(), "m"), raise_server_exceptions=False)
    r = c.post("/v1/embeddings", json={"input": "a"})
    assert r.status_code == 500 and r.json()["error"]["type"] == "server_error"
