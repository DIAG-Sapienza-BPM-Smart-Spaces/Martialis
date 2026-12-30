from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from martialis.project import create_project
from martialis.server import create_app

HEADERS = {"X-Martialis": "1"}


@pytest.fixture
def client(tmp_path: Path) -> TestClient:
    return TestClient(create_app(create_project(tmp_path / "p", "contracts")), headers=HEADERS)


@pytest.fixture
def empty(tmp_path: Path) -> TestClient:
    return TestClient(create_app(create_project(tmp_path / "empty")), headers=HEADERS)


def events(response) -> list[dict]:
    return [json.loads(line) for line in response.text.splitlines()]


def test_page_and_status(client: TestClient) -> None:
    assert "Martialis" in client.get("/").text
    for file in (
        "styles.css",
        "logo.svg",
        "js/app.js",
        "vendor/force-graph.min.js",
        "fonts/newsreader.woff2",
    ):
        assert client.get(f"/{file}").status_code == 200
    # Browsers refuse a module with another type.
    assert client.get("/js/app.js").headers["content-type"].startswith("text/javascript")
    status = client.get("/api/status").json()
    assert status["documents"] == status["pending"] == 5 and status["ontology"] == 24
    assert "default-src 'self'" in client.get("/").headers["content-security-policy"]


def test_other_sites_are_refused(client: TestClient) -> None:
    plain = TestClient(client.app)
    assert plain.post("/api/build", json={}).status_code == 403
    assert plain.delete("/api/documents/supply_valmarina.txt").status_code == 403
    assert client.get("/api/status", headers={"host": "evil.example"}).status_code == 400


def test_ask_streams_the_steps(client: TestClient) -> None:
    received = events(client.post("/api/ask", json={"request": "When does CTR-2024-001 expire?"}))
    assert received[0] == {"type": "step", "step": "Looking for new documents"}
    assert "Checking every statement" in [e.get("step") for e in received]
    result = received[-1]["result"]
    assert "11 February 2026" in result["text"] and result["verified"]
    assert result["claims"][0]["source"] == "supply_valmarina.txt"


def test_documents(client: TestClient, tmp_path: Path) -> None:
    files = [
        ("files", ("../../note.txt", b"Contract: X-1")),
        ("files", ("virus.exe", b"x")),
        ("files", (".env", b"x")),
    ]
    reply = client.post("/api/documents", files=files).json()
    assert reply["saved"] == ["note.txt"] and len(reply["refused"]) == 2
    assert (tmp_path / "p/documents/note.txt").is_file()
    assert client.get("/api/documents/note.txt").json()["text"] == "Contract: X-1"
    build = events(client.post("/api/build", json={}))
    assert build[-1]["entities"] == 43 and build[-2]["done"] == 6
    assert client.delete("/api/documents/note.txt").json() == {"deleted": "note.txt"}
    assert events(client.post("/api/build", json={}))[-1]["removed"] == ["note.txt"]


@pytest.mark.parametrize(
    "name", ["../martialis.yaml", "..%2Fmartialis.yaml", "%2Fetc%2Fpasswd", "nope.txt"]
)
def test_only_documents_can_be_read(client: TestClient, name: str) -> None:
    assert client.get(f"/api/documents/{name}").status_code == 404


def test_graph_and_exports(client: TestClient) -> None:
    client.post("/api/build", json={})
    graph = client.get("/api/graph").json()
    assert len(graph["nodes"]) == 42 and set(graph["colours"]) == {
        n["label"] for n in graph["nodes"]
    }
    for fmt, text in (
        ("ttl", "hasPenalty"),
        ("cypher", "MERGE"),
        ("json", "entities"),
        ("dot", "digraph"),
    ):
        assert text in client.get(f"/api/export/{fmt}").text


def test_ontology(empty: TestClient, tmp_path: Path) -> None:
    assert empty.get("/api/ontology").json()["classes"] == []
    assert empty.post("/api/ontology/draft").status_code == 400
    bad = empty.post("/api/ontology", files={"file": ("o.ttl", b"nonsense")})
    assert bad.status_code == 400 and "o.ttl" in bad.json()["detail"]
    assert empty.get("/api/ontology").json()["files"] == []
    good = b"@prefix owl: <http://www.w3.org/2002/07/owl#> . <http://x.org/#A> a owl:Class ."
    assert (
        empty.post("/api/ontology", files={"file": ("o.ttl", good)}).json()["classes"][0]["name"]
        == "A"
    )
    assert empty.get("/api/ontology/files/o.ttl").status_code == 200
    assert empty.delete("/api/ontology/files/o.ttl").json()["files"] == []


def test_validate(client: TestClient) -> None:
    report = client.post("/api/validate", json={"text": "Contract: CTR-1\nSupplier: Acme"}).json()
    assert 0 < report["score"] < 0.5 and not report["shacl_conforms"]


def test_settings(empty: TestClient, tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    assert empty.get("/api/status").json()["key_missing"]
    body = {
        "model": {
            "provider": "openai",
            "model": "gpt-x",
            "api_key": "sk-test",
            "embedding_provider": "hashing",
        }
    }
    reply = empty.put("/api/settings", json=body)
    assert reply.json()["model"]["key_set"] and "sk-test" not in reply.text
    env = tmp_path / "empty/.env"
    assert "sk-test" in env.read_text()
    if os.name == "posix":
        assert env.stat().st_mode & 0o077 == 0
    assert "sk-test" not in (tmp_path / "empty/martialis.yaml").read_text()
    no_address = {"model": {"provider": "openai_compatible", "embedding_provider": "hashing"}}
    assert empty.put("/api/settings", json=no_address).status_code == 400
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)


def test_errors_reach_the_page(empty: TestClient, tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    (tmp_path / "empty/documents/a.txt").write_text("x")
    last = events(empty.post("/api/ask", json={"request": "What?"}))[-1]
    assert last["type"] == "error" and "API key" in last["message"]
