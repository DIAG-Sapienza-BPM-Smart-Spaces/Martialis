"""Automatic KG-Extractor (Section 3.2 of the paper).

The pipeline has the four stages of iText2KG (Lairgi et al., 2024): the document is distilled into
self-contained statements, entities are extracted, relations are extracted between those entities,
and the result is integrated into the graph built so far. The prompts were written for MARTIALIS.
"""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np
from pydantic import BaseModel, Field

from martialis import prompts
from martialis.config import ExtractionSettings
from martialis.documents import split_document
from martialis.embeddings import Embedder, cosine
from martialis.llm import LLM
from martialis.naming import digits, label_case, normalise
from martialis.ontology import Ontology
from martialis.schemas import Document, Entity, KnowledgeGraph, Relation, describe

logger = logging.getLogger(__name__)

NO_SCHEMA = "No schema: choose labels, relation types and attributes that suit the text."


# Attributes are a list of pairs because structured outputs need every field to be known.


class _Attribute(BaseModel):
    name: str
    value: str


class _Entity(BaseModel):
    name: str
    label: str = "Entity"
    attributes: list[_Attribute] = Field(default_factory=list)


class Entities(BaseModel):
    entities: list[_Entity]


class _Relation(BaseModel):
    source: str
    type: str
    target: str
    attributes: list[_Attribute] = Field(default_factory=list)


class Relations(BaseModel):
    relations: list[_Relation]


def _properties(attributes: list[_Attribute]) -> dict[str, Any]:
    """Attributes with the same name are kept together as a list."""
    found: dict[str, list[str]] = {}
    for item in attributes:
        values = found.setdefault(item.name, [])
        if item.value.strip() and item.value not in values:
            values.append(item.value.strip())
    return {name: v[0] if len(v) == 1 else v for name, v in found.items() if v}


class KGExtractor:
    """Turns documents into an instance-level Knowledge Graph."""

    def __init__(
        self,
        llm: LLM,
        embedder: Embedder,
        settings: ExtractionSettings | None = None,
        ontology: Ontology | None = None,
        preamble: str = "",
    ) -> None:
        self.llm = llm
        self.embedder = embedder
        self.settings = settings or ExtractionSettings()
        self.ontology = ontology
        self.preamble = preamble
        self.identity = {label_case(x) for x in self.settings.identity_labels}
        if ontology:
            self.identity |= {label_case(c) for c in ontology.roots()}
        self._vectors: dict[str, np.ndarray] = {}

    # Extraction from one document

    def extract(self, document: Document, distill: bool | None = None) -> KnowledgeGraph:
        """Graph of a single document. Entity ids are local to the document."""
        s = self.settings
        texts = [c.text for c in split_document(document, s.chunk_size, s.chunk_overlap)]
        if s.distill if distill is None else distill:
            # The passages are independent here. Later each one builds on the previous ones.
            with ThreadPoolExecutor(max_workers=s.workers) as pool:
                texts = list(pool.map(lambda t: self._distill(document, t), texts))
        graph = KnowledgeGraph()
        for text in texts:
            self._extract_entities(text, document.id, graph)
            if graph.entities:
                self._extract_relations(text, document.id, graph)
        return graph

    def _distill(self, document: Document, passage: str) -> str:
        return self.llm.complete(
            prompts.PROMPTS["distill"].render(
                self.preamble, document=document.id, header=document.text[:600], passage=passage
            )
        )

    @property
    def _schema(self) -> str:
        return self.ontology.describe() if self.ontology else NO_SCHEMA

    def _extract_entities(self, text: str, document_id: str, graph: KnowledgeGraph) -> None:
        known = "\n".join(describe(e, brief=True) for e in graph.entities.values()) or "none"
        reply = self.llm.complete_json(
            prompts.PROMPTS["extract_entities"].render(
                self.preamble, schema=self._schema, known=known, text=text
            ),
            Entities,
        )
        for item in reply.entities:
            if normalise(item.name):
                graph.add_entity(
                    Entity(
                        name=" ".join(item.name.split()),
                        label=self._label(item.label),
                        properties=_properties(item.attributes),
                        sources=[document_id],
                    )
                )

    def _label(self, label: str) -> str:
        known = self.ontology.find_class(label) if self.ontology else None
        return label_case(known or label)

    def _extract_relations(self, text: str, document_id: str, graph: KnowledgeGraph) -> None:
        listing = "\n".join(describe(e) for e in graph.entities.values())
        reply = self.llm.complete_json(
            prompts.PROMPTS["extract_relations"].render(
                self.preamble, schema=self._schema, entities=listing, text=text
            ),
            Relations,
        )
        for item in reply.relations:
            source = self._endpoint(item.source, item.type, "domains", graph)
            target = self._endpoint(item.target, item.type, "ranges", graph)
            if source is None or target is None or source.id == target.id:
                logger.debug("Relation dropped, unknown endpoint: %s", item)
                continue
            graph.add_relation(
                Relation(
                    source=source.id,
                    type=item.type,
                    target=target.id,
                    properties=_properties(item.attributes),
                    sources=[document_id],
                )
            )

    def _endpoint(self, name: str, kind: str, side: str, graph: KnowledgeGraph) -> Entity | None:
        """Find the entity a relation refers to. The ontology settles names used twice."""
        same_name = [e for e in graph.entities.values() if normalise(e.name) == normalise(name)]
        if len(same_name) > 1 and self.ontology and (known := self.ontology.find_property(kind)):
            allowed = {label_case(c) for c in getattr(self.ontology.properties[known], side)}
            same_name = [e for e in same_name if e.label in allowed] or same_name
        if same_name:
            return same_name[0]
        return self._closest(name, list(graph.entities.values()))

    # Matching

    def _embed(self, names: list[str]) -> None:
        new = sorted({n for n in names if n not in self._vectors})
        if new:
            vectors = self.embedder.embed(new)
            self._vectors.update(zip(new, vectors, strict=True))

    def _closest(self, name: str, candidates: list[Entity]) -> Entity | None:
        """The same entity under a slightly different name, if any.

        Names with different numbers are never matched, nor are identity labels such as people:
        merging two people is worse than keeping a duplicate.
        """
        candidates = [
            e for e in candidates if digits(e.name) == digits(name) and e.label not in self.identity
        ]
        if not candidates or self.settings.match_threshold >= 1.0:
            return None
        self._embed([name, *(e.name for e in candidates)])
        scores = cosine(np.stack([self._vectors[e.name] for e in candidates]), self._vectors[name])
        best = int(np.argmax(scores))
        return candidates[best] if scores[best] >= self.settings.match_threshold else None

    # Integration

    def integrate(
        self, local: KnowledgeGraph, document_id: str, store: KnowledgeGraph
    ) -> KnowledgeGraph:
        """Give global ids to the graph of a document, reusing the entities already stored.

        - Entities with an identity label (people, organisations and the main subjects of the ontology,
          such as contracts) are the same when the name is the same.
        - Entities that carry attributes or start relations describe something specific to the
          document, such as a penalty with its amount: they stay separate for each document.
        - The others are shared concepts, such as a governing law, and connect the documents.
        """
        identity = self.identity
        starts = {r.source for r in local.relations}
        shared: dict[str, list[Entity]] = {}
        for entity in store.entities.values():
            if entity.id.count("|") == 1:  # ids of specific entities end with the document
                shared.setdefault(entity.label, []).append(entity)

        ids: dict[str, str] = {}
        result = KnowledgeGraph()
        for entity in local.entities.values():
            copy = entity.model_copy(deep=True)
            if entity.label not in identity:
                if entity.properties or entity.id in starts:
                    copy.id = f"{entity.id}|{document_id}"
                elif entity.id not in store.entities and (
                    match := self._closest(entity.name, shared.get(entity.label, []))
                ):
                    copy.id, copy.name = match.id, match.name
            ids[entity.id] = copy.id
            result.add_entity(copy)
        for relation in local.relations:
            source, target = ids[relation.source], ids[relation.target]
            if source != target:
                result.add_relation(
                    relation.model_copy(update={"source": source, "target": target})
                )
        return result
