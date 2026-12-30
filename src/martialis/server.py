"""Web interface: a local HTTP API and the page that uses it.

The server is meant for one person on their own computer and has no login. It listens on localhost,
refuses other host names, and accepts changes only from its own page.
"""

from __future__ import annotations

import json
import logging
import mimetypes
import os
import queue
import threading
from collections import Counter
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse, PlainTextResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

from martialis.config import Settings
from martialis.documents import SUPPORTED_SUFFIXES, fingerprint, list_documents, read_document
from martialis.errors import ConfigError, MartialisError
from martialis.export import label_colours, to_cypher, to_dot
from martialis.naming import canonical, label_case, relation_case
from martialis.ontology import FORMATS, Ontology, draft_ontology
from martialis.pipeline import Martialis
from martialis.project import store_secret, update_config
from martialis.prompts import PROMPTS
from martialis.schemas import Task

logger = logging.getLogger(__name__)
WEB = Path(__file__).parent / "web"
# On Windows the types come from the registry, where other programs may have changed them.
for _suffix, _type in (
    (".js", "text/javascript"),
    (".css", "text/css"),
    (".svg", "image/svg+xml"),
    (".woff2", "font/woff2"),
):
    mimetypes.add_type(_type, _suffix)
MAX_UPLOAD = 50 * 1024 * 1024


class AskBody(BaseModel):
    request: str = Field(min_length=1, max_length=20_000)
    task: Task | None = None


class BuildBody(BaseModel):
    rebuild: bool = False


class ValidateBody(BaseModel):
    text: str = Field(min_length=1, max_length=200_000)


class DomainBody(BaseModel):
    description: str = Field(min_length=1)
    language: str = Field(min_length=1)
    instructions: str = ""


class ModelBody(BaseModel):
    provider: Literal["openai", "openai_compatible", "demo"]
    model: str = ""
    base_url: str | None = None
    api_key: str | None = None
    embedding_provider: Literal["openai", "openai_compatible", "hashing"]
    embedding_model: str = ""


class ValidationBody(BaseModel):
    min_score: float = Field(ge=0, le=1)
    max_revisions: int = Field(ge=0, le=10)
    scope: Literal["ontology", "task"]


class SettingsBody(BaseModel):
    domain: DomainBody | None = None
    model: ModelBody | None = None
    validation: ValidationBody | None = None


class Workspace:
    """The open project. One operation at a time uses the models and the stores."""

    def __init__(self, config: Path, framework: Martialis | None = None) -> None:
        self.config = config.resolve()
        self.lock = threading.RLock()
        self.framework = framework or Martialis.from_config(self.config)

    def reload(self) -> None:
        with self.lock:
            self.framework.close()
            self.framework = Martialis.from_config(self.config)

    @property
    def settings(self) -> Settings:
        return self.framework.settings

    def documents(self) -> list[dict[str, Any]]:
        folder = self.settings.documents_dir
        folder.mkdir(parents=True, exist_ok=True)
        known = self.framework.store.documents()
        rows = []
        for name, path in list_documents(folder).items():
            entry = known.get(name)
            state = "new"
            if entry:
                state = "ready" if entry["sha256"] == fingerprint(path) else "changed"
            rows.append(
                {
                    "id": name,
                    "size": path.stat().st_size,
                    "state": state,
                    "entities": entry["entities"] if entry else 0,
                    "relations": entry["relations"] if entry else 0,
                }
            )
        return rows


def _stream(work: Callable[[Callable[[dict[str, Any]], None]], None]) -> StreamingResponse:
    """Run ``work`` in a thread and send what it emits, one JSON object per line."""
    events: queue.Queue[dict[str, Any] | None] = queue.Queue()

    def run() -> None:
        try:
            work(events.put)
        except (MartialisError, ValueError) as error:
            events.put({"type": "error", "message": str(error)})
        except Exception:  # the page must always receive an end
            logger.exception("Unexpected error")
            events.put(
                {"type": "error", "message": "Unexpected error. The details are in the terminal."}
            )
        finally:
            events.put(None)

    def lines() -> Iterator[str]:
        threading.Thread(target=run, daemon=True).start()
        while (event := events.get()) is not None:
            yield json.dumps(event, ensure_ascii=False, default=str) + "\n"

    return StreamingResponse(lines(), media_type="application/x-ndjson")


def _ontology_view(ontology: Ontology | None) -> dict[str, Any]:
    if ontology is None:
        return {"classes": [], "relations": [], "attributes": [], "shapes": False}
    items = ontology.properties.values()
    return {
        "classes": [
            {
                "name": label_case(c.name),
                "comment": c.comment,
                "parents": [label_case(p) for p in sorted(c.parents)],
            }
            for c in ontology.classes.values()
        ],
        "relations": [
            {
                "name": relation_case(p.name),
                "comment": p.comment,
                "from": [label_case(d) for d in p.domains],
                "to": [label_case(r) for r in p.ranges],
                "required": p.required,
            }
            for p in items
            if p.kind == "relation"
        ],
        "attributes": [
            {
                "name": canonical(p.name),
                "comment": p.comment,
                "of": [label_case(d) for d in p.domains],
                "required": p.required,
            }
            for p in items
            if p.kind == "attribute"
        ],
        "shapes": ontology.has_shapes,
    }


def create_app(
    config: Path, *, local_only: bool = True, framework: Martialis | None = None
) -> FastAPI:
    space = Workspace(config, framework)
    app = FastAPI(title="MARTIALIS", docs_url=None, redoc_url=None, openapi_url=None)
    if local_only:
        # Refusing other host names stops pages that rebind their domain to this computer.
        app.add_middleware(
            TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1", "testserver"]
        )

    @app.middleware("http")
    async def protect(request: Request, call_next: Callable[..., Any]) -> Any:
        # Other sites cannot add this header without a permission that is never given.
        if request.method not in ("GET", "HEAD") and "x-martialis" not in request.headers:
            return JSONResponse({"detail": "Request refused"}, status_code=403)
        response = await call_next(request)
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; "
            "frame-ancestors 'none'"
        )
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Cache-Control"] = "no-cache"
        return response

    @app.exception_handler(MartialisError)
    async def expected(_request: Request, error: MartialisError) -> JSONResponse:
        return JSONResponse({"detail": str(error)}, status_code=400)

    # Project

    @app.get("/api/status")
    def status() -> dict[str, Any]:
        s = space.settings
        problems = []
        graph = space.framework.graph
        ontology, outdated = None, False
        try:
            ontology = space.framework.ontology
            outdated = space.framework.outdated
        except MartialisError as error:
            problems.append(str(error))
        rows = space.documents()
        needs_key = s.llm.provider == "openai" or s.embedding.provider == "openai"
        return {
            "project": space.config.parent.name,
            "folder": str(space.config.parent),
            "domain": s.domain.description,
            "provider": s.llm.provider,
            "model": s.llm.model if s.llm.provider != "demo" else "demo",
            "key_missing": needs_key and not os.getenv(s.llm.api_key_env),
            "documents": len(rows),
            "pending": sum(r["state"] != "ready" for r in rows),
            "entities": len(graph.entities),
            "relations": len(graph.relations),
            "outdated": outdated,
            "ontology": len(ontology.classes) + len(ontology.properties) if ontology else 0,
            "problems": problems,
        }

    @app.get("/api/settings")
    def get_settings() -> dict[str, Any]:
        s = space.settings
        return {
            "domain": s.domain.model_dump(),
            "model": {
                "provider": s.llm.provider,
                "model": s.llm.model,
                "base_url": s.llm.base_url,
                "embedding_provider": s.embedding.provider,
                "embedding_model": s.embedding.model,
                "key_name": s.llm.api_key_env,
                "key_set": bool(os.getenv(s.llm.api_key_env)),
            },
            "validation": s.validation.model_dump(include={"min_score", "max_revisions", "scope"}),
        }

    @app.put("/api/settings")
    def put_settings(body: SettingsBody) -> dict[str, Any]:
        changes: dict[str, dict[str, Any]] = {}
        if body.domain:
            changes["domain"] = body.domain.model_dump()
        if body.validation:
            changes["validation"] = body.validation.model_dump()
        if model := body.model:
            compatible = model.provider == "openai_compatible"
            if compatible and not model.base_url:
                raise ConfigError("Write the address of the server")
            url = model.base_url or None
            changes["llm"] = {"provider": model.provider, "base_url": url if compatible else None}
            if model.model:
                changes["llm"]["model"] = model.model
            changes["embedding"] = {
                "provider": model.embedding_provider,
                "base_url": url if model.embedding_provider == "openai_compatible" else None,
            }
            if model.embedding_model:
                changes["embedding"]["model"] = model.embedding_model
        with space.lock:
            update_config(space.config, changes)
            if body.model and body.model.api_key:
                store_secret(
                    space.config, space.settings.llm.api_key_env, body.model.api_key.strip()
                )
            space.reload()
        return get_settings()

    @app.post("/api/check")
    def check() -> dict[str, Any]:
        """Send a short request to the model and to the embeddings."""
        with space.lock:
            results = []
            for name, step in (
                ("Language model", lambda m: m.llm.complete(
                    PROMPTS["route"].render(request="Who signed the document?"))),
                ("Embeddings", lambda m: m.embedder.embed(["test"])),
            ):  # fmt: skip
                try:
                    step(space.framework)
                    results.append({"name": name, "ok": True, "message": "It answers"})
                except Exception as error:  # any problem is what the person wants to read
                    results.append({"name": name, "ok": False, "message": str(error)})
            return {"results": results}

    # Documents

    @app.get("/api/documents")
    def documents() -> dict[str, Any]:
        return {"documents": space.documents(), "formats": sorted(SUPPORTED_SUFFIXES)}

    @app.post("/api/documents")
    def upload(files: list[UploadFile]) -> dict[str, Any]:
        saved, refused = [], []
        for file in files:
            name = Path((file.filename or "").replace("\\", "/")).name
            if Path(name).suffix.lower() not in SUPPORTED_SUFFIXES or name.startswith("."):
                refused.append({"name": name, "reason": "This format is not supported"})
                continue
            data = file.file.read(MAX_UPLOAD + 1)
            if len(data) > MAX_UPLOAD:
                refused.append({"name": name, "reason": "The file is larger than 50 MB"})
                continue
            (space.settings.documents_dir / name).write_bytes(data)
            saved.append(name)
        return {"saved": saved, "refused": refused}

    def _document(document_id: str) -> Path:
        # Only names found in the folder are accepted, so a path cannot leave it.
        path = list_documents(space.settings.documents_dir).get(document_id)
        if path is None:
            raise HTTPException(404, "Document not found")
        return path

    @app.get("/api/documents/{document_id:path}")
    def document(document_id: str) -> dict[str, Any]:
        return {"id": document_id, "text": read_document(_document(document_id), document_id).text}

    @app.delete("/api/documents/{document_id:path}")
    def delete_document(document_id: str) -> dict[str, Any]:
        _document(document_id).unlink()
        return {"deleted": document_id}

    @app.post("/api/build")
    def build(body: BuildBody) -> StreamingResponse:
        def work(emit: Callable[[dict[str, Any]], None]) -> None:
            with space.lock:
                report = space.framework.build(
                    body.rebuild,
                    lambda name, done, total: emit(
                        {"type": "progress", "document": name, "done": done, "total": total}
                    ),
                )
            emit({"type": "result", **report.model_dump()})

        return _stream(work)

    # Requests

    @app.post("/api/ask")
    def ask(body: AskBody) -> StreamingResponse:
        def work(emit: Callable[[dict[str, Any]], None]) -> None:
            with space.lock:
                result = space.framework.ask(
                    body.request, body.task, on_step=lambda s: emit({"type": "step", "step": s})
                )
            emit({"type": "result", "result": result.model_dump(mode="json")})

        return _stream(work)

    @app.post("/api/validate")
    def validate(body: ValidateBody) -> dict[str, Any]:
        with space.lock:
            return space.framework.validate(body.text).model_dump(mode="json")

    # Knowledge Graph and ontology

    @app.get("/api/graph")
    def graph() -> dict[str, Any]:
        g = space.framework.graph
        degree = Counter(x for r in g.relations for x in (r.source, r.target))
        return {
            "nodes": [
                {**e.model_dump(mode="json"), "degree": degree[e.id]} for e in g.entities.values()
            ],
            "links": [r.model_dump(mode="json") for r in g.relations],
            "colours": label_colours(g),
        }

    @app.get("/api/export/{fmt}")
    def export(fmt: Literal["json", "dot", "cypher", "ttl"]) -> PlainTextResponse:
        g = space.framework.graph
        if fmt == "ttl":
            onto = space.framework.ontology or Ontology.from_graph(g)
            text = onto.to_rdf(g).serialize(format="turtle")
        else:
            text = {"json": lambda: g.model_dump_json(indent=2), "dot": lambda: to_dot(g),
                    "cypher": lambda: to_cypher(g)}[fmt]()  # fmt: skip
        headers = {"Content-Disposition": f'attachment; filename="knowledge-graph.{fmt}"'}
        return PlainTextResponse(text, headers=headers)

    @app.get("/api/ontology")
    def ontology() -> dict[str, Any]:
        path = space.settings.ontology_path
        names: list[str] = []
        if path and path.is_dir():
            names = sorted(p.name for p in path.iterdir() if p.suffix.lower() in FORMATS)
        elif path and path.is_file():
            names = [path.name]
        view = _ontology_view(space.framework.ontology if names else None)
        return {**view, "files": names, "formats": sorted(FORMATS)}

    def _ontology_folder() -> Path:
        path = space.settings.ontology_path
        if path is None or path.is_file():
            update_config(space.config, {"paths": {"ontology": "ontology"}})
            path = space.config.parent / "ontology"
        path.mkdir(parents=True, exist_ok=True)
        return path

    def _save_ontology(name: str, data: bytes) -> dict[str, Any]:
        """Keep the file only if the ontology can still be read with it."""
        with space.lock:
            target = _ontology_folder() / name
            previous = target.read_bytes() if target.exists() else None
            target.write_bytes(data)
            try:
                Ontology.load(target.parent)
            except MartialisError:
                target.unlink()
                if previous is not None:
                    target.write_bytes(previous)
                raise
            space.reload()
        return ontology()

    @app.post("/api/ontology")
    def upload_ontology(file: UploadFile) -> dict[str, Any]:
        name = Path((file.filename or "").replace("\\", "/")).name
        if Path(name).suffix.lower() not in FORMATS or name.startswith("."):
            raise ConfigError(f"Use one of these formats: {', '.join(sorted(FORMATS))}")
        return _save_ontology(name, file.file.read(MAX_UPLOAD))

    @app.post("/api/ontology/draft")
    def draft() -> dict[str, Any]:
        g = space.framework.graph
        if not g.entities:
            raise ConfigError("Process some documents first: the draft comes from their graph")
        return _save_ontology("draft.ttl", draft_ontology(g).encode())

    @app.get("/api/ontology/files/{name}")
    def ontology_file(name: str) -> PlainTextResponse:
        folder = space.settings.ontology_path
        if folder is None or name not in ontology()["files"]:
            raise HTTPException(404, "File not found")
        path = folder / name if folder.is_dir() else folder
        headers = {
            "Content-Disposition": f'attachment; filename="{canonical(path.stem)}{path.suffix}"'
        }
        return PlainTextResponse(path.read_text(encoding="utf-8"), headers=headers)

    @app.delete("/api/ontology/files/{name}")
    def delete_ontology(name: str) -> dict[str, Any]:
        folder = space.settings.ontology_path
        if folder is None or not folder.is_dir() or name not in ontology()["files"]:
            raise HTTPException(404, "File not found")
        with space.lock:
            (folder / name).unlink()
            space.reload()
        return ontology()

    app.mount("/", StaticFiles(directory=WEB, html=True), name="web")
    return app
