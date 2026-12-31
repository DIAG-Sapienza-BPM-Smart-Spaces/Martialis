"""The framework: preliminary step, routing and execution of the requests."""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import cached_property
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import BaseModel, Field

from martialis import prompts
from martialis.advanced_rag import AdvancedRAG
from martialis.config import Settings
from martialis.documents import fingerprint, list_documents, read_document, split_document
from martialis.embeddings import Embedder, build_embedder
from martialis.errors import ConfigError, MartialisError, OntologyError
from martialis.kg_extractor import KGExtractor
from martialis.llm import LLM, CachedLLM, build_llm
from martialis.ontology import FORMATS, Ontology
from martialis.ontology_validator import OntologyValidator
from martialis.retrieval import Retriever
from martialis.router import Router
from martialis.schemas import (
    Answer,
    Chunk,
    Document,
    GeneratedText,
    KnowledgeGraph,
    OnStep,
    Task,
    ValidationReport,
    silent,
)
from martialis.store import Store

logger = logging.getLogger(__name__)
Progress = Callable[[str, int, int], None]
_Extracted = tuple[Document, list[Chunk], np.ndarray, KnowledgeGraph]


class BuildReport(BaseModel):
    """What the preliminary step did."""

    added: list[str] = Field(default_factory=list)
    updated: list[str] = Field(default_factory=list)
    removed: list[str] = Field(default_factory=list)
    unchanged: list[str] = Field(default_factory=list)
    failed: dict[str, str] = Field(default_factory=dict)
    outdated: bool = False
    entities: int = 0
    relations: int = 0


class Martialis:
    """Entry point of the framework.

    Every module can be replaced by passing an object with the same interface::

        Martialis(settings, llm=my_llm, embedder=my_embedder, router=my_router)
    """

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        llm: LLM | None = None,
        embedder: Embedder | None = None,
        extractor: KGExtractor | None = None,
        router: Router | None = None,
        store: Store | None = None,
    ) -> None:
        self.settings = settings or Settings()
        self._llm, self._embedder, self._store = llm, embedder, store
        self._own_extractor, self._router = extractor, router

    @classmethod
    def from_config(cls, path: str | Path, **modules: Any) -> Martialis:
        return cls(Settings.load(path), **modules)

    # Modules, created on first use

    @cached_property
    def llm(self) -> LLM:
        return self._llm or build_llm(self.settings.llm)

    @cached_property
    def embedder(self) -> Embedder:
        return self._embedder or build_embedder(self.settings.embedding)

    @cached_property
    def store(self) -> Store:
        return self._store or Store(self.settings.state_dir / "martialis.db")

    @cached_property
    def ontology(self) -> Ontology | None:
        path = self.settings.ontology_path
        if path is None:
            return None
        if path.is_dir() and not any(p.suffix.lower() in FORMATS for p in path.rglob("*")):
            return None  # the folder of a new project is still empty
        return Ontology.load(path)

    @cached_property
    def preamble(self) -> str:
        domain = self.settings.domain
        return prompts.preamble(domain.description, domain.language, domain.instructions)

    @cached_property
    def extractor(self) -> KGExtractor:
        guide = self.ontology if self.settings.extraction.guide_with_ontology else None
        return self._own_extractor or self._extractor(guide)

    def _extractor(self, ontology: Ontology | None) -> KGExtractor:
        options = self.settings.llm.model_dump_json(include={"temperature", "reasoning_effort"})
        llm = CachedLLM(self.llm, self.store, options)
        return KGExtractor(llm, self.embedder, self.settings.extraction, ontology, self.preamble)

    @cached_property
    def retriever(self) -> Retriever:
        options = self.settings.retrieval
        return Retriever(
            self.store, self.embedder, self.extractor.identity, options.hops, options.max_facts
        )

    @cached_property
    def router(self) -> Router:
        return self._router or Router(self.llm, self.preamble)

    @cached_property
    def rag(self) -> AdvancedRAG:
        return AdvancedRAG(
            self.llm,
            self.retriever,
            self.store,
            self.settings.retrieval,
            self.preamble,
            self.ontology,
        )

    @cached_property
    def validator(self) -> OntologyValidator:
        if self.ontology is None:
            raise OntologyError(
                "Writing and checking texts need an ontology, which says what a text must contain. "
                "Add one, or draft it from the documents"
            )
        return OntologyValidator(
            self.llm,
            self.ontology,
            self._extractor(self.ontology),
            self.retriever,
            self.settings.validation,
            self.preamble,
        )

    @property
    def graph(self) -> KnowledgeGraph:
        """The Domain Knowledge Graph."""
        return self.store.graph()

    # Preliminary step (Section 3.2 of the paper)

    def _signatures(self) -> dict[str, str]:
        """What the stored passages and graph depend on, besides the documents."""
        s = self.settings
        guide = self.ontology if s.extraction.guide_with_ontology else None
        parts: dict[str, Any] = {
            "passages": [
                s.embedding.model_dump(include={"provider", "model"}),
                s.extraction.model_dump(include={"chunk_size", "chunk_overlap"}),
            ],
            "graph": [
                s.llm.model_dump(include={"provider", "model"}),
                s.extraction.model_dump(exclude={"workers"}),
                guide.describe() if guide else "",
                self.preamble,
            ],
        }
        return {
            name: hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()
            for name, value in parts.items()
        }

    @property
    def outdated(self) -> bool:
        """Whether the options changed since the documents were processed."""
        return bool(self.store.documents()) and any(
            self.store.get_meta(name) != value for name, value in self._signatures().items()
        )

    def build(self, rebuild: bool = False, progress: Progress | None = None) -> BuildReport:
        """Process new and changed documents and forget the deleted ones.

        Each document is saved as soon as it is ready, so an interrupted build resumes where it
        stopped. The replies of the model are cached: a rebuild only pays for what changed.
        """
        files = list_documents(self.settings.documents_dir)
        signatures = self._signatures()
        if rebuild:
            self.store.clear()
        known = self.store.documents()
        report = BuildReport()
        if not known:
            for name, value in signatures.items():
                self.store.set_meta(name, value)
        elif self.store.get_meta("passages") != signatures["passages"]:
            raise ConfigError(
                "The embeddings or the size of the passages changed. Process every document again "
                "(martialis build --rebuild)"
            )
        elif self.store.get_meta("graph") != signatures["graph"]:
            report.outdated = True
            logger.warning(
                "The model, the ontology or the domain changed since the documents were processed. "
                "To update the Knowledge Graph run: martialis build --rebuild"
            )

        for document_id in [d for d in known if d not in files]:
            self.store.delete_document(document_id)
            report.removed.append(document_id)
        hashes = {name: fingerprint(path) for name, path in files.items()}
        report.unchanged = [d for d in files if d in known and known[d]["sha256"] == hashes[d]]
        pending = [d for d in files if d not in report.unchanged]

        if pending:
            _ = self.extractor, self.embedder  # created here, not in the threads
            workers = min(self.settings.extraction.workers, len(pending))
            with ThreadPoolExecutor(max_workers=workers) as pool:
                jobs = {pool.submit(self._process, d, files[d]): d for d in pending}
                for done, job in enumerate(as_completed(jobs), start=1):
                    document_id = jobs[job]
                    try:
                        document, chunks, vectors, local = job.result()
                        # One at a time: each document is matched against the previous ones.
                        graph = self.extractor.integrate(local, document_id, self.store.graph())
                        self.store.put_document(
                            document, hashes[document_id], chunks, vectors, graph
                        )
                        (report.updated if document_id in known else report.added).append(
                            document_id
                        )
                    except MartialisError as error:
                        report.failed[document_id] = str(error)
                    except Exception as error:  # one document must not stop the others
                        logger.exception("Unexpected error on %s", document_id)
                        report.failed[document_id] = f"{type(error).__name__}: {error}"
                    if progress:
                        progress(document_id, done, len(pending))
            self.store.refresh()
        report.added.sort()
        report.updated.sort()
        graph = self.graph
        report.entities, report.relations = len(graph.entities), len(graph.relations)
        return report

    def _process(self, document_id: str, path: Path) -> _Extracted:
        options = self.settings.extraction
        document = read_document(path, document_id)
        chunks = split_document(document, options.chunk_size, options.chunk_overlap)
        vectors = self.embedder.embed([c.text for c in chunks])
        return document, chunks, vectors, self.extractor.extract(document)

    # Requests (Section 3.3 of the paper)

    def ask(
        self,
        request: str,
        task: Task | str | None = None,
        build: bool = True,
        on_step: OnStep = silent,
    ) -> Answer | GeneratedText:
        """Answer a question or write a text. The task is recognised when it is not given.

        New, changed and deleted documents are processed first, unless ``build`` is false.
        """
        if not request.strip():
            raise ValueError("The request is empty")
        if build:
            on_step("Looking for new documents")
            report = self.build(
                progress=lambda _, done, total: on_step(f"Processing documents: {done} of {total}")
            )
            for name, reason in report.failed.items():
                logger.warning("%s was not processed: %s", name, reason)
        if not task:
            on_step("Understanding the request")
        chosen = Task(task) if task else self.router.route(request)
        if chosen is Task.TEXT_GENERATION:
            return self.validator.generate(request, on_step)
        return self.rag.answer(request, on_step)

    def validate(self, text: str) -> ValidationReport:
        """Score an existing text against the ontology."""
        return self.validator.validate(text)

    def close(self) -> None:
        if "rag" in self.__dict__:
            self.rag.close()
        if "store" in self.__dict__:
            self.store.close()
