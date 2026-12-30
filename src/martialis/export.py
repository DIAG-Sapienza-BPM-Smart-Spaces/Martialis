"""Exports of a Knowledge Graph."""

from __future__ import annotations

import json

from martialis.schemas import Entity, KnowledgeGraph, Relation, format_properties

PALETTE = (
    "#b86a92", "#4f8fc9", "#e0a03a", "#3fa07c", "#8a7fd1", "#d9705c",
    "#5fb3b3", "#93a84a", "#c98bbd", "#7d8aa5", "#c08a5a", "#6a9be0",
)  # fmt: skip


def label_colours(graph: KnowledgeGraph) -> dict[str, str]:
    """One colour for each class, starting from the least frequent, usually the main subjects."""
    counts: dict[str, int] = {}
    for entity in graph.entities.values():
        counts[entity.label] = counts.get(entity.label, 0) + 1
    ordered = sorted(counts, key=lambda label: (counts[label], label))
    return {label: PALETTE[i % len(PALETTE)] for i, label in enumerate(ordered)}


def _quote(value: object) -> str:
    return json.dumps(value, ensure_ascii=False)


def to_dot(graph: KnowledgeGraph) -> str:
    """Graphviz source."""
    colours = label_colours(graph)
    lines = [
        "digraph martialis {",
        '  graph [layout=neato, overlap=false, splines=true, bgcolor="transparent"];',
        '  node [style=filled, color="#ffffff", fontname="Helvetica", fontsize=11];',
        '  edge [color="#8a94a3", fontcolor="#5b6574", fontname="Helvetica", fontsize=8];',
    ]
    for e in graph.entities.values():
        details = f"{e.label} {format_properties(e.properties) if e.properties else ''}".strip()
        lines.append(
            f"  {_quote(e.id)} [label={_quote(e.name)}, fillcolor={_quote(colours[e.label])}, "
            f"tooltip={_quote(details)}];"
        )
    for r in graph.relations:
        lines.append(f"  {_quote(r.source)} -> {_quote(r.target)} [label={_quote(r.type)}];")
    return "\n".join([*lines, "}"]) + "\n"


def to_cypher(graph: KnowledgeGraph) -> str:
    """Script that recreates the graph in Neo4j. Running it again changes nothing."""

    def values(item: Entity | Relation, **extra: object) -> str:
        pairs = {**item.properties, **extra, "sources": item.sources}
        return "{" + ", ".join(f"`{k}`: {_quote(v)}" for k, v in pairs.items()) + "}"

    lines = [
        "CREATE CONSTRAINT martialis_key IF NOT EXISTS "
        "FOR (n:Martialis) REQUIRE n.martialis_key IS UNIQUE;"
    ]
    for e in graph.entities.values():
        lines.append(
            f"MERGE (n:Martialis {{martialis_key: {_quote(e.id)}}}) "
            f"SET n:`{e.label}`, n += {values(e, name=e.name)};"
        )
    for r in graph.relations:
        lines.append(
            f"MATCH (a:Martialis {{martialis_key: {_quote(r.source)}}}), "
            f"(b:Martialis {{martialis_key: {_quote(r.target)}}}) "
            f"MERGE (a)-[r:`{r.type}`]->(b) SET r += {values(r)};"
        )
    return "\n".join(lines) + "\n"
