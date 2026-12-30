"""Cypher queries on a Knowledge Graph.

The graph is loaded into Ladybug, an embedded graph database, so that generated queries can use the
whole read part of Cypher without a server.
"""

from __future__ import annotations

import re
import threading
from collections import defaultdict
from typing import Any

from martialis.errors import CypherError, GraphDatabaseError
from martialis.schemas import KnowledgeGraph, Relation

MAX_ROWS = 100
_STRING = re.compile(r"\"(?:[^\"\\]|\\.)*\"|'(?:[^'\\]|\\.)*'")
_COMMENT = re.compile(r"/\*.*?\*/|//[^\n]*", re.DOTALL)
_FORBIDDEN = re.compile(
    r"(?<![.:`\w])(CREATE|MERGE|DELETE|DETACH|SET|REMOVE|DROP|ALTER|COPY|LOAD|CALL|EXPORT|IMPORT|"
    r"INSTALL|ATTACH|USE|BEGIN|COMMIT|CHECKPOINT|EXPLAIN|PROFILE)\b",
    re.IGNORECASE,
)


def check_read_only(query: str) -> str:
    """Return the query without its final semicolon, or refuse it if it is not a plain read."""
    bare = _COMMENT.sub(" ", _STRING.sub('""', query)).strip().rstrip(";")
    if ";" in bare:
        raise CypherError("only one statement is allowed")
    if found := _FORBIDDEN.search(bare):
        raise CypherError(f"only read queries are allowed, {found.group(1).upper()} was found")
    if not re.match(r"(OPTIONAL\s+)?MATCH\b", bare, re.I) or not re.search(
        r"\bRETURN\b", bare, re.I
    ):
        raise CypherError("the query must have the form MATCH ... RETURN ...")
    return query.strip().rstrip(";").strip()


def _tables(graph: KnowledgeGraph) -> tuple[dict[str, str], dict[str, str]]:
    """Names of labels and relationship types in the database.

    There, names ignore case and are shared by nodes and relationships, so ``Supplier`` and
    ``SUPPLIER`` would clash: labels that differ by case become one, and types get a suffix.
    """
    first: dict[str, str] = {}
    for entity in graph.entities.values():
        first.setdefault(entity.label.lower(), re.sub(r"\W", "_", entity.label))
    labels = {e.label: first[e.label.lower()] for e in graph.entities.values()}
    types = {}
    for relation in graph.relations:
        name = re.sub(r"\W", "_", relation.type)
        types[relation.type] = f"{name}_REL" if name.lower() in first else name
    return labels, types


def describe_schema(graph: KnowledgeGraph) -> str:
    """Schema actually present in the graph, as shown to the model that writes Cypher."""
    labels, types = _tables(graph)
    properties: dict[str, set[str]] = defaultdict(set)
    examples: dict[str, list[str]] = defaultdict(list)
    for entity in graph.entities.values():
        label = labels[entity.label]
        properties[label].update(entity.properties)
        if len(examples[label]) < 3 and entity.name not in examples[label]:
            examples[label].append(entity.name)
    patterns = sorted(
        {
            (
                labels[graph.entities[r.source].label],
                types[r.type],
                labels[graph.entities[r.target].label],
            )
            for r in graph.relations
        }
    )
    lines = ["Nodes:"]
    for label in sorted(properties):
        names = ", ".join(["name", *sorted(properties[label] - {"name"})])
        lines.append(f"  (:`{label}`) properties: {names}. Examples: {'; '.join(examples[label])}")
    lines.append("Relationships:")
    lines += [f"  (:`{s}`)-[:`{t}`]->(:`{o}`)" for s, t, o in patterns]
    return "\n".join(lines)


def _name(text: str) -> str:
    return "`" + re.sub(r"\W", "_", text) + "`"


def _value(value: Any) -> str | None:
    """Every property is text: documents write amounts and dates in too many ways."""
    if value is None:
        return None
    return "; ".join(map(str, value)) if isinstance(value, list) else str(value)


class CypherGraph:
    """An in-memory copy of a Knowledge Graph that answers read-only Cypher queries."""

    def __init__(self, graph: KnowledgeGraph, timeout: float = 15.0) -> None:
        self._lock = threading.Lock()
        try:
            import ladybug

            self._database = ladybug.Database(":memory:", buffer_pool_size=256 * 1024 * 1024)
        except (ImportError, OSError, RuntimeError) as error:
            raise GraphDatabaseError(f"The graph database cannot start: {error}") from error
        self._connection = ladybug.Connection(self._database)
        self._load(graph)
        self._connection.set_query_timeout(int(timeout * 1000))

    def close(self) -> None:
        self._connection.close()
        self._database.close()

    def _load(self, graph: KnowledgeGraph) -> None:
        run = self._connection.execute
        labels, types = _tables(graph)
        nodes = defaultdict(list)
        for entity in graph.entities.values():
            nodes[labels[entity.label]].append(entity)
        for label, entities in nodes.items():
            # Names are case insensitive in the database.
            keys = sorted({k for e in entities for k in e.properties} - {"name"})
            columns = ["_key", "name", *keys]
            fields = ", ".join(f"{_name(c)} STRING" for c in columns)
            run(f"CREATE NODE TABLE {_name(label)} ({fields}, PRIMARY KEY (`_key`))")
            rows = [
                {"_key": e.id, "name": e.name, **{k: _value(e.properties.get(k)) for k in keys}}
                for e in entities
            ]
            values = ", ".join(f"{_name(c)}: r.{_name(c)}" for c in columns)
            run(f"UNWIND $rows AS r CREATE (:{_name(label)} {{{values}}})", {"rows": rows})

        kinds: dict[str, dict[tuple[str, str], list[Relation]]] = defaultdict(
            lambda: defaultdict(list)
        )
        for r in graph.relations:
            pair = labels[graph.entities[r.source].label], labels[graph.entities[r.target].label]
            kinds[types[r.type]][pair].append(r)
        for kind, pairs in kinds.items():
            keys = sorted({k for rs in pairs.values() for r in rs for k in r.properties})
            ends = [f"FROM {_name(a)} TO {_name(b)}" for a, b in sorted(pairs)]
            run(
                f"CREATE REL TABLE {_name(kind)} "
                f"({', '.join([*ends, *(f'{_name(k)} STRING' for k in keys)])})"
            )
            for (a, b), relations in pairs.items():
                rows = [
                    {
                        "_a": r.source,
                        "_b": r.target,
                        **{k: _value(r.properties.get(k)) for k in keys},
                    }
                    for r in relations
                ]
                values = ", ".join(f"{_name(k)}: r.{_name(k)}" for k in keys)
                run(
                    f"UNWIND $rows AS r MATCH (a:{_name(a)} {{`_key`: r.`_a`}}), "
                    f"(b:{_name(b)} {{`_key`: r.`_b`}}) "
                    f"CREATE (a)-[:{_name(kind)}{f' {{{values}}}' if keys else ''}]->(b)",
                    {"rows": rows},
                )

    def query(self, cypher: str) -> list[dict[str, Any]]:
        """Run a read-only query and return at most ``MAX_ROWS`` rows."""
        query = check_read_only(cypher)
        with self._lock:
            try:
                result = self._connection.execute(query)
                if isinstance(result, list):
                    raise CypherError("only one statement is allowed")
                names = result.get_column_names()
                rows: list[dict[str, Any]] = []
                while result.has_next() and len(rows) < MAX_ROWS:
                    values = result.get_next()
                    rows.append({n: _plain(v) for n, v in zip(names, values, strict=True)})
                return rows
            except RuntimeError as error:
                raise CypherError(" ".join(str(error).split())[:400]) from error


def _plain(value: Any) -> Any:
    """Remove internal fields and empty properties from nodes and relationships."""
    if isinstance(value, dict):
        kept = {k: _plain(v) for k, v in value.items() if not k.startswith("_") and v is not None}
        return {"label": value["_LABEL"], **kept} if "_LABEL" in value else kept
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    return value if isinstance(value, (str, int, float, bool, type(None))) else str(value)
