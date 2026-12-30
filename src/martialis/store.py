"""Storage of a project in one SQLite file.

The file holds the documents, their passages with the vectors, the Knowledge Graph and the cache of
the model replies. Everything that comes from a document is written and removed in one transaction,
so the state is always consistent, even if the process is interrupted.

The graph is stored separately for each document and merged when it is read. Removing a document
therefore restores exactly the graph that would exist without it.
"""

from __future__ import annotations

import json
import re
import sqlite3
import threading
from collections.abc import Iterable
from pathlib import Path

import numpy as np

from martialis.schemas import Chunk, Document, Entity, KnowledgeGraph, Relation, ScoredChunk

SCHEMA_VERSION = "1"
_TABLES = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS documents (
    id TEXT PRIMARY KEY, sha256 TEXT NOT NULL, entities INTEGER NOT NULL, relations INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS chunks (
    id INTEGER PRIMARY KEY, document_id TEXT NOT NULL, position INTEGER NOT NULL,
    text TEXT NOT NULL, vector BLOB NOT NULL
);
CREATE INDEX IF NOT EXISTS chunks_document ON chunks (document_id);
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_text USING fts5 (
    text, content='chunks', content_rowid='id', tokenize='unicode61 remove_diacritics 2'
);
CREATE TRIGGER IF NOT EXISTS chunks_insert AFTER INSERT ON chunks BEGIN
    INSERT INTO chunks_text (rowid, text) VALUES (new.id, new.text);
END;
CREATE TRIGGER IF NOT EXISTS chunks_delete AFTER DELETE ON chunks BEGIN
    INSERT INTO chunks_text (chunks_text, rowid, text) VALUES ('delete', old.id, old.text);
END;
CREATE TABLE IF NOT EXISTS entities (
    document_id TEXT NOT NULL, id TEXT NOT NULL, name TEXT NOT NULL, label TEXT NOT NULL,
    properties TEXT NOT NULL, PRIMARY KEY (document_id, id)
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS relations (
    document_id TEXT NOT NULL, source TEXT NOT NULL, type TEXT NOT NULL, target TEXT NOT NULL,
    properties TEXT NOT NULL, PRIMARY KEY (document_id, source, type, target)
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS replies (key TEXT PRIMARY KEY, reply TEXT NOT NULL) WITHOUT ROWID;
"""
_RRF = 60  # usual constant of reciprocal rank fusion


def _dump(properties: dict[str, object]) -> str:
    return json.dumps(properties, ensure_ascii=False)


class Store:
    """All the state of a project. Safe to use from several threads."""

    def __init__(self, path: Path | None = None) -> None:
        """``path`` is the file, or ``None`` to keep everything in memory."""
        if path:
            path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._db = sqlite3.connect(path or ":memory:", check_same_thread=False)
        self._db.execute("PRAGMA journal_mode = WAL")
        self._db.execute("PRAGMA synchronous = NORMAL")
        self._db.executescript(_TABLES)
        self.version = 0  # grows at every change of the graph
        self._graph: KnowledgeGraph | None = None
        self._matrix: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None

    def close(self) -> None:
        with self._lock:
            self._db.close()

    # Documents

    def documents(self) -> dict[str, dict[str, str | int]]:
        with self._lock:
            rows = self._db.execute("SELECT id, sha256, entities, relations FROM documents")
            return {r[0]: {"sha256": r[1], "entities": r[2], "relations": r[3]} for r in rows}

    def put_document(
        self,
        document: Document,
        sha256: str,
        chunks: list[Chunk],
        vectors: np.ndarray,
        graph: KnowledgeGraph,
    ) -> None:
        """Insert or replace a document with everything extracted from it."""
        with self._lock:
            replaced = document.id in self.documents()
            self._put(document, sha256, chunks, vectors, graph)
            if replaced or self._graph is None:
                self._changed()
            else:  # reading the whole graph again for each document would be quadratic
                self._graph.merge(graph)
                self._matrix = None
                self.version += 1

    def _put(
        self,
        document: Document,
        sha256: str,
        chunks: list[Chunk],
        vectors: np.ndarray,
        graph: KnowledgeGraph,
    ) -> None:
        with self._db:
            self._delete(document.id)
            self._db.execute(
                "INSERT INTO documents VALUES (?, ?, ?, ?)",
                (document.id, sha256, len(graph.entities), len(graph.relations)),
            )
            self._db.executemany(
                "INSERT INTO chunks (document_id, position, text, vector) VALUES (?, ?, ?, ?)",
                [
                    (document.id, i, chunk.text, vector.astype(np.float32).tobytes())
                    for i, (chunk, vector) in enumerate(zip(chunks, vectors, strict=True))
                ],
            )
            self._db.executemany(
                "INSERT INTO entities VALUES (?, ?, ?, ?, ?)",
                [
                    (document.id, e.id, e.name, e.label, _dump(e.properties))
                    for e in graph.entities.values()
                ],
            )
            self._db.executemany(
                "INSERT INTO relations VALUES (?, ?, ?, ?, ?)",
                [
                    (document.id, r.source, r.type, r.target, _dump(r.properties))
                    for r in graph.relations
                ],
            )

    def delete_document(self, document_id: str) -> None:
        with self._lock, self._db:
            self._delete(document_id)
        self._changed()

    def _delete(self, document_id: str) -> None:
        self._db.execute("DELETE FROM documents WHERE id = ?", (document_id,))
        for table in ("chunks", "entities", "relations"):
            self._db.execute(f"DELETE FROM {table} WHERE document_id = ?", (document_id,))

    def clear(self) -> None:
        """Forget every document. The cache of the model replies is kept."""
        with self._lock, self._db:
            for table in ("documents", "chunks", "entities", "relations", "meta"):
                self._db.execute(f"DELETE FROM {table}")
        self._changed()

    def _changed(self) -> None:
        with self._lock:
            self._graph = self._matrix = None
            self.version += 1

    # Options and cache

    def get_meta(self, key: str) -> str | None:
        with self._lock:
            row = self._db.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
        return row[0] if row else None

    def set_meta(self, key: str, value: str) -> None:
        with self._lock, self._db:
            self._db.execute("INSERT OR REPLACE INTO meta VALUES (?, ?)", (key, value))

    def get_reply(self, key: str) -> str | None:
        with self._lock:
            row = self._db.execute("SELECT reply FROM replies WHERE key = ?", (key,)).fetchone()
        return row[0] if row else None

    def put_reply(self, key: str, reply: str) -> None:
        with self._lock, self._db:
            self._db.execute("INSERT OR REPLACE INTO replies VALUES (?, ?)", (key, reply))

    # Knowledge Graph

    def refresh(self) -> None:
        """Read the graph again at the next use, so that its order does not depend on the history."""
        self._changed()

    def graph(self) -> KnowledgeGraph:
        """The Domain Knowledge Graph, merged over the documents. It must not be modified."""
        with self._lock:
            if self._graph is None:
                graph = KnowledgeGraph()
                for document, key, name, label, properties in self._db.execute(
                    "SELECT * FROM entities ORDER BY document_id, id"
                ):
                    graph.add_entity(
                        Entity(
                            id=key, name=name, label=label,
                            properties=json.loads(properties), sources=[document],
                        )
                    )  # fmt: skip
                for document, source, kind, target, properties in self._db.execute(
                    "SELECT * FROM relations ORDER BY document_id, source, type, target"
                ):
                    graph.add_relation(
                        Relation(
                            source=source, type=kind, target=target,
                            properties=json.loads(properties), sources=[document],
                        )
                    )  # fmt: skip
                self._graph = graph
            return self._graph

    # Passages

    def chunks(self, documents: Iterable[str]) -> list[Chunk]:
        """Every passage of some documents, in reading order."""
        names = list(documents)
        marks = ",".join("?" * len(names))
        with self._lock:
            rows = self._db.execute(
                f"SELECT id, document_id, text FROM chunks WHERE document_id IN ({marks}) "
                "ORDER BY document_id, position",
                names,
            ).fetchall()
        return [Chunk(id=str(r[0]), document_id=r[1], text=r[2]) for r in rows]

    def search(
        self, query: str, vector: np.ndarray, top_k: int, documents: list[str] | None = None
    ) -> list[ScoredChunk]:
        """Hybrid search: vector similarity and BM25, combined by reciprocal rank fusion."""
        depth = max(50, 4 * top_k)
        with self._lock:
            scores: dict[int, float] = {}
            for ranking in (
                self._nearest(vector, depth, documents),
                self._matching(query, depth, documents),
            ):
                for rank, key in enumerate(ranking, start=1):
                    scores[key] = scores.get(key, 0.0) + 1.0 / (_RRF + rank)
            best = sorted(scores, key=lambda key: (-scores[key], key))[:top_k]
            if not best:
                return []
            marks = ",".join("?" * len(best))
            rows = {
                r[0]: r
                for r in self._db.execute(
                    f"SELECT id, document_id, text FROM chunks WHERE id IN ({marks})", best
                )
            }
        return [
            ScoredChunk(id=str(k), document_id=rows[k][1], text=rows[k][2], score=scores[k])
            for k in best
        ]

    def _vectors(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Passage ids, their documents and the matrix of the normalised vectors."""
        if self._matrix is None:
            rows = self._db.execute(
                "SELECT id, document_id, vector FROM chunks ORDER BY id"
            ).fetchall()
            vectors = [np.frombuffer(r[2], dtype=np.float32) for r in rows]
            matrix = np.vstack(vectors) if vectors else np.zeros((0, 0), dtype=np.float32)
            norms = np.linalg.norm(matrix, axis=1, keepdims=True) if rows else 1.0
            self._matrix = (
                np.array([r[0] for r in rows], dtype=np.int64),
                np.array([r[1] for r in rows], dtype=object),
                matrix / np.maximum(norms, 1e-12),
            )
        return self._matrix

    def _nearest(self, vector: np.ndarray, depth: int, documents: list[str] | None) -> list[int]:
        ids, owners, matrix = self._vectors()
        if not len(ids):
            return []
        similarity = matrix @ (vector / max(float(np.linalg.norm(vector)), 1e-12))
        if documents:
            similarity = np.where(np.isin(owners, documents), similarity, -np.inf)
        count = min(depth, len(ids))
        top = np.argpartition(-similarity, count - 1)[:count]
        top = top[np.lexsort((ids[top], -similarity[top]))]
        return [int(ids[i]) for i in top if np.isfinite(similarity[i])]

    def _matching(self, query: str, depth: int, documents: list[str] | None) -> list[int]:
        # Words are quoted, so that nothing in the request is read as FTS5 syntax.
        words = list(dict.fromkeys(re.findall(r"\w+", query.lower())))
        if not words:
            return []
        sql = (
            "SELECT chunks.id FROM chunks_text JOIN chunks ON chunks.id = chunks_text.rowid "
            "WHERE chunks_text MATCH ?"
        )
        parameters: list[object] = [" OR ".join(f'"{w}"' for w in words)]
        if documents:
            sql += f" AND document_id IN ({','.join('?' * len(documents))})"
            parameters += documents
        rows = self._db.execute(
            f"{sql} ORDER BY bm25(chunks_text), chunks.id LIMIT ?", [*parameters, depth]
        )
        return [r[0] for r in rows]
