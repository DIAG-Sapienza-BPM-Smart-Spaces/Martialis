"""Data structures shared by the modules."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, PrivateAttr

from martialis.naming import canonical, label_case, normalise, relation_case

OnStep = Callable[[str], None]
"""Called with a short description when a request enters a new step."""


def silent(_step: str) -> None:
    """Default :data:`OnStep`."""


class Task(StrEnum):
    """The two tasks of the framework (Section 3.3 of the paper)."""

    QUESTION_ANSWERING = "question_answering"
    TEXT_GENERATION = "text_generation"


class Document(BaseModel):
    """A source document. ``id`` is its path relative to the documents folder."""

    id: str
    text: str


class Chunk(BaseModel):
    id: str
    document_id: str
    text: str


class ScoredChunk(Chunk):
    score: float = 0.0


class Entity(BaseModel):
    """A node of the Knowledge Graph."""

    model_config = ConfigDict(validate_assignment=True)

    id: str = ""
    name: str
    label: str
    properties: dict[str, Any] = Field(default_factory=dict)
    sources: list[str] = Field(default_factory=list)

    def model_post_init(self, _context: Any) -> None:
        object.__setattr__(self, "label", label_case(self.label) or "Entity")
        object.__setattr__(
            self,
            "properties",
            {
                canonical(str(k)): v
                for k, v in self.properties.items()
                if canonical(str(k)) and v not in (None, "", [], {})
            },
        )
        if not self.id:
            object.__setattr__(self, "id", f"{self.label}|{normalise(self.name)}")


class Relation(BaseModel):
    """A directed edge of the Knowledge Graph. ``source`` and ``target`` are entity ids."""

    source: str
    type: str
    target: str
    properties: dict[str, Any] = Field(default_factory=dict)
    sources: list[str] = Field(default_factory=list)

    def model_post_init(self, _context: Any) -> None:
        self.type = relation_case(self.type) or "RELATED_TO"

    @property
    def key(self) -> tuple[str, str, str]:
        return self.source, self.type, self.target


def _merge_value(old: Any, new: Any) -> Any:
    """Keep both values when they differ, so that no extracted information is lost."""
    values = list(old) if isinstance(old, list) else [old]
    for value in new if isinstance(new, list) else [new]:
        if value not in values:
            values.append(value)
    return values[0] if len(values) == 1 else values


def _merge_into(target: Entity | Relation, other: Entity | Relation) -> None:
    for key, value in other.properties.items():
        old = target.properties.get(key)
        target.properties[key] = value if old is None else _merge_value(old, value)
    target.sources = sorted(set(target.sources) | set(other.sources))


class KnowledgeGraph(BaseModel):
    """An instance-level Knowledge Graph with the provenance of every node and edge."""

    entities: dict[str, Entity] = Field(default_factory=dict)
    relations: list[Relation] = Field(default_factory=list)

    _index: dict[tuple[str, str, str], Relation] = PrivateAttr(default_factory=dict)

    def model_post_init(self, _context: Any) -> None:
        self._index = {r.key: r for r in self.relations}

    def add_entity(self, entity: Entity) -> Entity:
        existing = self.entities.get(entity.id)
        if existing is None:
            self.entities[entity.id] = entity.model_copy(deep=True)
            return self.entities[entity.id]
        _merge_into(existing, entity)
        return existing

    def add_relation(self, relation: Relation) -> None:
        if relation.source not in self.entities or relation.target not in self.entities:
            raise ValueError(f"relation {relation.key} refers to an unknown entity")
        existing = self._index.get(relation.key)
        if existing is not None:
            _merge_into(existing, relation)
            return
        copy = relation.model_copy(deep=True)
        self.relations.append(copy)
        self._index[copy.key] = copy

    def merge(self, other: KnowledgeGraph) -> None:
        for entity in other.entities.values():
            self.add_entity(entity)
        for relation in other.relations:
            self.add_relation(relation)

    def without_document(self, document_id: str) -> KnowledgeGraph:
        """Copy of the graph without what was extracted only from ``document_id``."""
        kept = KnowledgeGraph()
        for entity in self.entities.values():
            sources = [s for s in entity.sources if s != document_id]
            if sources or not entity.sources:
                kept.entities[entity.id] = entity.model_copy(update={"sources": sources}, deep=True)
        for relation in self.relations:
            sources = [s for s in relation.sources if s != document_id]
            endpoints = relation.source in kept.entities and relation.target in kept.entities
            if endpoints and (sources or not relation.sources):
                kept.add_relation(relation.model_copy(update={"sources": sources}, deep=True))
        return kept

    def facts(
        self, relations: Iterable[Relation] | None = None, sources: bool = False
    ) -> list[str]:
        """Readable triples, the form in which the graph is shown to the language model."""
        lines = []
        for r in self.relations if relations is None else relations:
            source, target = self.entities[r.source], self.entities[r.target]
            edge = r.type + (f" {format_properties(r.properties)}" if r.properties else "")
            origin = f"  [{', '.join(r.sources)}]" if sources and r.sources else ""
            lines.append(f"{describe(source, brief=True)} -[{edge}]-> {describe(target)}{origin}")
        return lines

    def __len__(self) -> int:
        return len(self.entities)


def format_properties(properties: dict[str, Any]) -> str:
    def show(value: Any) -> str:
        return "; ".join(map(str, value)) if isinstance(value, list) else str(value)

    return "{" + ", ".join(f"{k}: {show(v)}" for k, v in properties.items()) + "}"


def describe(entity: Entity, brief: bool = False) -> str:
    text = f"({entity.label}: {entity.name})"
    if entity.properties and not brief:
        text = f"{text[:-1]} {format_properties(entity.properties)})"
    return text


class Claim(BaseModel):
    """A statement of a draft answer, checked against the evidence."""

    claim: str
    supported: bool
    evidence: str = ""
    source: str = ""


class Evidence(BaseModel):
    """Everything retrieved for a request."""

    passages: list[ScoredChunk] = Field(default_factory=list)
    facts: list[str] = Field(default_factory=list)
    entities: list[str] = Field(default_factory=list)
    documents: list[str] = Field(default_factory=list)


class CypherTrace(BaseModel):
    """One text2cypher attempt."""

    query: str
    rows: list[dict[str, Any]] = Field(default_factory=list)
    error: str = ""


class Answer(BaseModel):
    """Result of the question answering pipeline."""

    task: Task = Task.QUESTION_ANSWERING
    text: str
    reasoning: str = ""
    verified: bool = False
    claims: list[Claim] = Field(default_factory=list)
    iterations: int = 1
    cypher: list[CypherTrace] = Field(default_factory=list)
    evidence: Evidence = Field(default_factory=Evidence)


class ValidationReport(BaseModel):
    """Compliance of a text with the ontology (Equation 1 of the paper)."""

    score: float
    entity_score: float
    relation_score: float
    present_classes: list[str] = Field(default_factory=list)
    missing_classes: list[str] = Field(default_factory=list)
    present_properties: list[str] = Field(default_factory=list)
    missing_properties: list[str] = Field(default_factory=list)
    shacl_conforms: bool | None = None
    shacl_violations: list[str] = Field(default_factory=list)
    graph: KnowledgeGraph = Field(default_factory=KnowledgeGraph, repr=False)

    @property
    def missing(self) -> list[str]:
        return self.missing_classes + self.missing_properties


class GeneratedText(BaseModel):
    """Result of the text generation pipeline."""

    task: Task = Task.TEXT_GENERATION
    text: str
    validation: ValidationReport
    selected_classes: list[str] = Field(default_factory=list)
    selected_properties: list[str] = Field(default_factory=list)
    scores: list[float] = Field(default_factory=list)
    evidence: Evidence = Field(default_factory=Evidence)
