from fastapi.testclient import TestClient

from ragkit.api import create_app
from ragkit.pipeline import RAGPipeline


def _client(retrievers):
    pipe = RAGPipeline(retrievers["hybrid"], retrievers["tfidf"], min_evidence=0.1)
    return TestClient(create_app(pipe))


def test_health(retrievers):
    r = _client(retrievers).get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_ask(retrievers):
    r = _client(retrievers).post("/ask", json={"question": "What is the rule of 72 used for?"})
    body = r.json()
    assert r.status_code == 200 and not body["refused"] and "compound_interest" in body["citations"]


def test_ask_validation(retrievers):
    c = _client(retrievers)
    assert c.post("/ask", json={"question": ""}).status_code == 422
    assert c.post("/ask", json={}).status_code == 422
