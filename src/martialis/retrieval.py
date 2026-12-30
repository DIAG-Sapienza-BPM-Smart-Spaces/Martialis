"""Evidence retrieval from the passages and from the Domain Knowledge Graph."""

from __future__ import annotations

from collections import defaultdict

from martialis.embeddings import Embedder
from martialis.naming import normalise
from martialis.schemas import Entity, Evidence, KnowledgeGraph, Relation, ScoredChunk
from martialis.store import Store

NONE = "none"


def render_passages(passages: list[ScoredChunk]) -> str:
    return "\n\n".join(f"[{p.document_id}]\n{p.text}" for p in passages) or NONE


def render_facts(facts: list[str]) -> str:
    return "\n".join(facts) or NONE


class Retriever:
    def __init__(
        self,
        store: Store,
        embedder: Embedder,
        identity: set[str],
        hops: int = 2,
        max_facts: int = 80,
    ) -> None:
        self.store = store
        self.embedder = embedder
        self.identity = identity
        self.hops = hops
        self.max_facts = max_facts

    def link(self, request: str) -> list[Entity]:
        """Entities named in the request."""
        text = f" {normalise(request)} "
        return [
            e
            for e in self.store.graph().entities.values()
            if len(name := normalise(e.name)) > 2 and f" {name} " in text
        ]

    def retrieve(self, request: str, top_k: int, whole_documents: bool = False) -> Evidence:
        """Passages and facts about a request.

        When the request names an identity entity (for example a contract), only its documents are
        searched, so that the evidence never mixes different subjects. ``whole_documents`` returns
        their passages in reading order, which suits text generation.
        """
        linked = self.link(request)
        subjects = [e for e in linked if e.label in self.identity]
        documents = sorted({s for e in subjects for s in e.sources})

        passages: list[ScoredChunk] | None = None
        if whole_documents and documents:
            chunks = self.store.chunks(documents)
            if len(chunks) <= top_k:
                passages = [ScoredChunk(**c.model_dump(), score=1.0) for c in chunks]
        if passages is None:
            vector = self.embedder.embed([request])[0]
            passages = self.store.search(request, vector, top_k, documents or None)

        graph = self.store.graph()
        relations = self.neighbourhood(graph, subjects or linked)
        mentioned = {r.source for r in relations} | {r.target for r in relations}
        alone = [e for e in (subjects or linked) if e.id not in mentioned or e.properties]
        facts = [
            f"({e.label}: {e.name}) has {k} = {v}  [{', '.join(e.sources)}]"
            for e in alone
            for k, v in e.properties.items()
        ]
        return Evidence(
            passages=passages,
            facts=(facts + graph.facts(relations, sources=True))[: self.max_facts],
            entities=[f"({e.label}: {e.name})" for e in linked],
            documents=documents,
        )

    def neighbourhood(self, graph: KnowledgeGraph, start: list[Entity]) -> list[Relation]:
        """Relations around some entities: incoming ones for one step, outgoing ones for ``hops``."""
        outgoing: dict[str, list[Relation]] = defaultdict(list)
        incoming: dict[str, list[Relation]] = defaultdict(list)
        for r in graph.relations:
            outgoing[r.source].append(r)
            incoming[r.target].append(r)

        found: dict[tuple[str, str, str], Relation] = {}
        frontier = {e.id for e in start}
        for r in (r for i in sorted(frontier) for r in incoming[i]):
            found[r.key] = r
        visited: set[str] = set()
        for _ in range(self.hops):
            visited |= frontier
            step = [r for i in sorted(frontier) for r in outgoing[i]]
            found.update({r.key: r for r in step})
            frontier = {r.target for r in step} - visited
        return list(found.values())
