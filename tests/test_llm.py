"""The real client against a local server with the OpenAI API."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import pytest
from pydantic import BaseModel

from martialis import Martialis
from martialis.config import EmbeddingSettings, LLMSettings
from martialis.demo import DemoLLM
from martialis.embeddings import HashingEmbedder, OpenAIEmbedder
from martialis.errors import ConfigError, LLMError
from martialis.kg_extractor import Entities
from martialis.llm import CachedLLM, OpenAILLM, build_llm, parse_json, strict_schema
from martialis.project import create_project, update_config
from martialis.prompts import PROMPTS, PromptCall
from martialis.store import Store


class FakeServer:
    """Records the requests. ``refuse`` lists the options that it does not accept."""

    def __init__(self) -> None:
        self.requests: list[dict[str, Any]] = []
        self.refuse: list[str] = []
        self.reply: Any = lambda body: '{"task": "question_answering"}'
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_: Any) -> None: ...

            def do_POST(self) -> None:
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                outer.requests.append(
                    {
                        "path": self.path,
                        "key": self.headers["Authorization"],
                        "encodings": self.headers["Accept-Encoding"],
                        **body,
                    }
                )
                refused = next((o for o in outer.refuse if o in body), None)
                if refused:
                    self.send(400, {"error": {"message": f"Unsupported parameter: '{refused}'"}})
                elif self.path.endswith("/embeddings"):
                    rows = HashingEmbedder().embed(body["input"])
                    data = [{"index": i, "embedding": r.tolist()} for i, r in enumerate(rows)]
                    self.send(200, {"data": data[::-1], "model": "m", "object": "list"})
                else:
                    message = {"role": "assistant", "content": outer.reply(body)}
                    self.send(200, {"id": "1", "object": "chat.completion", "created": 1, "model": "m",
                                    "choices": [{"index": 0, "finish_reason": "stop", "message": message}]})  # fmt: skip

            def send(self, status: int, value: Any) -> None:
                data = json.dumps(value).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}/v1"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()


@pytest.fixture
def server(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    monkeypatch.setenv("TEST_KEY", "secret")
    fake = FakeServer()
    yield fake
    fake.server.shutdown()


class Reply(BaseModel):
    task: str


CALL = PromptCall("route", "system", "user")


def model(server: FakeServer, **options: Any) -> OpenAILLM:
    return OpenAILLM(
        LLMSettings(
            provider="openai_compatible",
            model="m",
            base_url=server.url,
            api_key_env="TEST_KEY",
            max_retries=0,
            **options,
        )
    )


def test_structured_request(server: FakeServer) -> None:
    assert model(server, temperature=0.1).complete_json(CALL, Reply).task == "question_answering"
    sent = server.requests[0]
    assert (
        sent["key"] == "Bearer secret"
        and sent["temperature"] == 0.1
        and sent["reasoning_effort"] == "low"
    )
    schema = sent["response_format"]["json_schema"]
    assert schema["strict"] and schema["schema"]["additionalProperties"] is False


def test_refused_options_are_dropped_once(server: FakeServer) -> None:
    server.refuse = ["temperature", "reasoning_effort", "response_format"]
    llm = model(server, temperature=0.0)
    assert llm.complete_json(CALL, Reply).task == "question_answering"
    assert len(server.requests) == 4
    llm.complete_json(CALL, Reply)
    assert len(server.requests) == 5


def test_failures_are_explained(server: FakeServer) -> None:
    server.reply = lambda body: ""
    with pytest.raises(LLMError, match="empty reply"):
        model(server).complete(CALL)
    server.refuse = ["model"]
    with pytest.raises(LLMError, match="Unsupported parameter"):
        model(server).complete(CALL)
    server.server.shutdown()
    server.server.server_close()
    with pytest.raises(LLMError, match="cannot be reached"):
        model(server).complete(CALL)


def test_thinking_is_removed(server: FakeServer) -> None:
    server.reply = lambda body: '<think>{"task": "wrong"}</think>{"task": "right"}'
    assert model(server).complete_json(CALL, Reply).task == "right"


def test_brotli_is_never_requested(server: FakeServer) -> None:
    """Old versions of the brotli package, common in Anaconda, cannot read the replies."""
    model(server).complete(CALL)
    options = EmbeddingSettings(provider="openai_compatible", model="e", base_url=server.url)
    OpenAIEmbedder(options).embed(["text"])
    assert [r["encodings"] for r in server.requests] == ["gzip, deflate"] * 2


def test_embeddings_keep_the_order(server: FakeServer) -> None:
    embedder = OpenAIEmbedder(
        EmbeddingSettings(provider="openai_compatible", model="e", base_url=server.url)
    )
    texts = [f"text {i}" for i in range(200)]
    assert (embedder.embed(texts) == HashingEmbedder().embed(texts)).all()
    assert len(server.requests) == 3


def test_whole_framework_through_the_api(server: FakeServer, tmp_path) -> None:
    """Every step goes through HTTP. The rules of the demo stand behind the server."""
    calls: dict[str, PromptCall] = {}
    original = OpenAILLM.complete

    def remember(self, call, schema=None):
        calls[call.user] = call
        return original(self, call, schema)

    server.reply = lambda body: DemoLLM().complete(calls[body["messages"][1]["content"]])
    config = create_project(tmp_path / "p", "contracts")
    update_config(config, {
        "llm": {"provider": "openai_compatible", "model": "m", "base_url": server.url},
        "embedding": {"provider": "openai_compatible", "model": "e", "base_url": server.url},
    })  # fmt: skip
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(OpenAILLM, "complete", remember)
        m = Martialis.from_config(config)
        assert "Teleria" in m.ask("Who is the supplier of CTR-2024-002?").text
        assert m.ask("Write a report on CTR-2024-002").validation.score == 1.0
        m.close()


def test_cache() -> None:
    class Counting(DemoLLM):
        count = 0

        def complete(self, call, schema=None):
            self.count += 1
            return super().complete(call, schema)

    llm, store = Counting(), Store()
    call = PROMPTS["distill"].render(document="d", header="h", passage="p")
    for options, expected in (("a", 1), ("a", 1), ("b", 2)):
        CachedLLM(llm, store, options).complete(call)
        assert llm.count == expected


def test_json_is_found_in_the_text() -> None:
    assert parse_json('Here {it} is: {"a": {"b": 1}} done') == {"a": {"b": 1}}
    with pytest.raises(ValueError):
        parse_json("nothing")


def test_strict_schema_closes_every_object() -> None:
    schema = strict_schema(Entities)
    for definition in (schema, *schema["$defs"].values()):
        assert definition["additionalProperties"] is False
        assert definition["required"] == list(definition["properties"])
    assert "default" not in json.dumps(schema)


def test_text_in_a_document_cannot_change_the_prompt() -> None:
    call = PROMPTS["distill"].render(document="d", header="{{passage}}", passage="secret")
    assert call.user.count("secret") == 1


def test_server_address_is_required() -> None:
    with pytest.raises(ConfigError, match="base_url"):
        build_llm(LLMSettings(provider="openai_compatible"))
