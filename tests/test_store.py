from pathlib import Path

import numpy as np

from martialis.embeddings import HashingEmbedder
from martialis.schemas import Chunk, Document, Entity, KnowledgeGraph, Relation
from martialis.store import Store

EMBED = HashingEmbedder().embed


def graph(document: str, value: str) -> KnowledgeGraph:
    g = KnowledgeGraph()
    a = g.add_entity(
        Entity(name="A", label="Thing", properties={"value": value}, sources=[document])
    )
    b = g.add_entity(Entity(name=f"only {document}", label="Thing", sources=[document]))
    g.add_relation(Relation(source=a.id, type="linked to", target=b.id, sources=[document]))
    return g


def put(store: Store, name: str, texts: list[str], value: str = "1") -> None:
    chunks = [Chunk(id=str(i), document_id=name, text=t) for i, t in enumerate(texts)]
    document = Document(id=name, text="\n".join(texts))
    store.put_document(document, "hash", chunks, EMBED(texts), graph(name, value))


def test_removing_a_document_restores_the_previous_graph(tmp_path: Path) -> None:
    store = Store(tmp_path / "s.db")
    put(store, "one", ["first"], "1")
    before = store.graph().model_copy(deep=True)
    put(store, "two", ["second"], "2")
    assert store.graph().entities["Thing|a"].properties["value"] == ["1", "2"]
    assert store.graph().entities["Thing|a"].sources == ["one", "two"]
    store.delete_document("two")
    assert store.graph() == before
    assert store.search("second", EMBED(["second"])[0], 5) != []  # only "one" is left
    assert {c.document_id for c in store.search("second", EMBED(["second"])[0], 5)} == {"one"}


def test_replacing_a_document_leaves_no_trace() -> None:
    store = Store()
    put(store, "one", ["old words here"])
    put(store, "one", ["completely different"])
    assert [c.text for c in store.chunks(["one"])] == ["completely different"]
    assert store._matching("old", 5, None) == []


def test_state_survives_reopening(tmp_path: Path) -> None:
    store = Store(tmp_path / "s.db")
    put(store, "one", ["alpha", "beta"])
    store.put_reply("k", "v")
    store.close()
    again = Store(tmp_path / "s.db")
    assert len(again.graph()) == 2 and again.get_reply("k") == "v"
    assert [c.text for c in again.chunks(["one"])] == ["alpha", "beta"]


def test_hybrid_search_finds_words_and_filters() -> None:
    store = Store()
    put(store, "a", ["the pump leaks oil", "the belt is loose"])
    put(store, "b", ["the pump is new"])
    vector = EMBED(["pump oil"])[0]
    assert store.search("pump oil", vector, 1)[0].text == "the pump leaks oil"
    assert {c.document_id for c in store.search("pump", vector, 5, ["b"])} == {"b"}


def test_search_text_is_not_syntax() -> None:
    store = Store()
    put(store, "a", ["plain"])
    for query in ('") OR (', "NEAR(a b) *", "l'olio", "", "a AND NOT b", "col:x"):
        store.search(query, np.zeros(512, dtype=np.float32), 3)


def test_clear_keeps_the_cache() -> None:
    store = Store()
    put(store, "a", ["x"])
    store.put_reply("k", "v")
    store.clear()
    assert not store.documents() and not store.graph().entities and store.get_reply("k") == "v"
