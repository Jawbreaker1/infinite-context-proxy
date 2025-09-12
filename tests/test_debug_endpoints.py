from fastapi.testclient import TestClient


def test_debug_retrieval_and_chunk(monkeypatch):
    # Enable debug endpoints before importing the module so routes register
    monkeypatch.setenv("ICP_DEBUG", "1")
    import importlib
    import proxy.rag_proxy as rag_proxy
    rag_proxy = importlib.reload(rag_proxy)

    class StubCollection:
        def __init__(self):
            self.docs = {
                "x.py:1-2": {
                    "documents": ["print('x')\n"],
                    "metadatas": [{"file_path": "x.py", "start_line": 1, "end_line": 2}],
                    "ids": ["x.py:1-2"],
                }
            }

        def get(self, ids=None, include=None):  # noqa: D401
            doc = self.docs.get(ids[0])
            if not doc:
                return {"documents": [], "metadatas": [], "ids": []}
            return doc

    class StubClient:
        def list_collections(self):
            class C:  # simple object with name attr
                name = "code_chunks"

            return [C()]

    class StubRetriever:
        def __init__(self):
            self.client = StubClient()
            self.collection = StubCollection()

        def query(self, q: str, top_k: int = 5, min_score=None, per_file_limit=None):
            return [
                {
                    "id": "x.py:1-2",
                    "score": 0.9,
                    "file_path": "x.py",
                    "start_line": 1,
                    "end_line": 2,
                    "text": "print('x')\n",
                }
            ]

    monkeypatch.setattr(rag_proxy, "RETRIEVER", StubRetriever(), raising=False)

    client = TestClient(rag_proxy.app)

    r = client.get("/debug/collections")
    assert r.status_code == 200
    assert "code_chunks" in r.json().get("collections", [])

    r = client.get("/debug/retrieval", params={"q": "x"})
    assert r.status_code == 200
    results = r.json().get("results") or []
    assert results and results[0]["id"] == "x.py:1-2"

    r = client.get("/debug/chunk", params={"id": "x.py:1-2"})
    assert r.status_code == 200
    data = r.json()
    assert data["id"] == "x.py:1-2"
    assert "print('x')" in data["text"]
