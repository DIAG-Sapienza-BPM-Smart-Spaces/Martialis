"""The modules of the paper, with a scripted model."""

from __future__ import annotations

import pytest

from conftest import ScriptedLLM
from martialis.advanced_rag import AdvancedRAG
from martialis.config import ExtractionSettings, RetrievalSettings, ValidationSettings
from martialis.embeddings import HashingEmbedder
from martialis.errors import LLMError
from martialis.kg_extractor import KGExtractor
from martialis.ontology_validator import OntologyValidator
from martialis.retrieval import Retriever
from martialis.router import Router
from martialis.schemas import Chunk, Document, Task
from martialis.store import Store
from test_ontology import OWL, SHAPES, parse


def entity(name: str, label: str, **attributes: str) -> dict:
    pairs = [{"name": k, "value": v} for k, v in attributes.items()]
    return {"name": name, "label": label, "attributes": pairs}


def relation(source: str, kind: str, target: str) -> dict:
    return {"source": source, "type": kind, "target": target}


def extract(store: Store, document: str, entities: list, relations: list, **options) -> None:
    llm = ScriptedLLM(
        extract_entities={"entities": entities}, extract_relations={"relations": relations}
    )
    embedder = HashingEmbedder()
    extractor = KGExtractor(llm, embedder, ExtractionSettings(distill=False, **options))
    local = extractor.extract(Document(id=document, text=f"text of {document}"))
    graph = extractor.integrate(local, document, store.graph())
    chunk = Chunk(id="0", document_id=document, text=f"text of {document}")
    store.put_document(
        Document(id=document, text="x"), "h", [chunk], embedder.embed([chunk.text]), graph
    )


# KG-Extractor


def test_people_are_merged_only_by_exact_name() -> None:
    store = Store()
    extract(store, "a", [entity("Mario Rossi", "Person")], [], match_threshold=0.1)
    extract(
        store,
        "b",
        [entity("Maria Rossi", "Person"), entity("MARIO ROSSI", "Person")],
        [],
        match_threshold=0.1,
    )
    assert sorted(e.name for e in store.graph().entities.values()) == ["Maria Rossi", "Mario Rossi"]


def test_names_with_different_numbers_are_never_merged() -> None:
    store = Store()
    extract(store, "a", [entity("Norm 9001", "Norm")], [], match_threshold=0.1)
    extract(store, "b", [entity("Norm 14001", "Norm")], [], match_threshold=0.1)
    assert len(store.graph()) == 2


def test_concepts_are_shared_and_specific_facts_are_not() -> None:
    store = Store()
    for document, amount in (("a", "10"), ("b", "20")):
        extract(
            store, document,
            [entity(f"Person {document}", "Person"), entity("Penalty", "Penalty", amount=amount), entity("Italian law", "Law")],
            [relation(f"Person {document}", "pays", "Penalty"), relation(f"Person {document}", "follows", "Italian law")],
        )  # fmt: skip
    graph = store.graph()
    laws = [e for e in graph.entities.values() if e.label == "Law"]
    penalties = [e for e in graph.entities.values() if e.label == "Penalty"]
    assert len(laws) == 1 and laws[0].sources == ["a", "b"]
    assert sorted(e.properties["amount"] for e in penalties) == ["10", "20"]


def test_similar_names_are_matched_within_the_threshold() -> None:
    store = Store()
    extract(store, "a", [entity("Hydraulic pump", "Part")], [])
    extract(store, "b", [entity("Hydraulic pumps", "Part")], [], match_threshold=0.6)
    assert len(store.graph()) == 1


def test_relations_with_unknown_ends_are_dropped() -> None:
    store = Store()
    extract(
        store,
        "a",
        [entity("A", "X"), entity("B", "X")],
        [relation("A", "to", "Zebra"), relation("A", "to", "A"), relation("A", "to", "B")],
    )
    assert len(store.graph().relations) == 1


# Router


def test_router() -> None:
    assert Router(ScriptedLLM(route={"task": "text_generation"})).route("x") is Task.TEXT_GENERATION


def test_invalid_replies_are_sent_back_and_then_reported() -> None:
    llm = ScriptedLLM(
        route=["not json", {"task": "wrong"}, 'Sure: ```json\n{"task": "question_answering"}\n```']
    )
    assert Router(llm).route("x") is Task.QUESTION_ANSWERING
    assert "not valid" in llm.calls[1].user
    with pytest.raises(LLMError, match="route"):
        Router(ScriptedLLM(route="never json")).route("x")


# Advanced RAG


@pytest.fixture
def store() -> Store:
    s = Store()
    for name, company in (("one", "Acme"), ("two", "Bolt")):
        extract(
            s,
            name,
            [entity(f"Contract {name}", "Person"), entity(company, "Supplier")],
            [relation(f"Contract {name}", "has supplier", company)],
        )
    return s


def rag(store: Store, llm: ScriptedLLM, **options: int) -> AdvancedRAG:
    return AdvancedRAG(
        llm, Retriever(store, HashingEmbedder(), {"Person"}), store, RetrievalSettings(**options)
    )


CYPHER = {
    "cypher": 'MATCH (a:Person)-[:HAS_SUPPLIER]->(b) WHERE a.name = "Contract one" RETURN b.name'
}
GOOD = {"claims": [{"claim": "Acme", "supported": True}]}
BAD = {"claims": [{"claim": "Bolt", "supported": False}]}


def test_unsupported_statements_are_corrected(store: Store) -> None:
    llm = ScriptedLLM(
        text2cypher=CYPHER, answer=[{"answer": "Bolt"}, {"answer": "Acme"}], verify=[BAD, GOOD]
    )
    answer = rag(store, llm).answer("Who is the supplier of Contract one?")
    assert (answer.text, answer.verified, answer.iterations) == ("Acme", True, 2)
    assert "- Bolt" in [c for c in llm.calls if c.name == "answer"][1].user
    assert answer.cypher[0].rows == [{"b.name": "Acme"}]


def test_what_cannot_be_verified_is_declared(store: Store) -> None:
    llm = ScriptedLLM(text2cypher=CYPHER, answer={"answer": "Bolt"}, verify=BAD)
    answer = rag(store, llm, max_iterations=2).answer("Who?")
    assert not answer.verified and answer.iterations == 2 and llm.count("answer") == 2


def test_no_claims_means_not_verified(store: Store) -> None:
    llm = ScriptedLLM(text2cypher=CYPHER, answer={"answer": "?"}, verify={"claims": []})
    assert not rag(store, llm).answer("Who?").verified


def test_wrong_queries_are_sent_back(store: Store) -> None:
    wrong = {"cypher": "MATCH (a:Nope) RETURN a.name"}
    llm = ScriptedLLM(
        text2cypher=[wrong, {"cypher": "MATCH (a) DELETE a"}, CYPHER],
        answer={"answer": "Acme"},
        verify=GOOD,
    )
    answer = rag(store, llm).answer("Who?")
    assert [bool(t.error) for t in answer.cypher] == [True, True, False]
    assert "Nope does not exist" in [c for c in llm.calls if c.name == "text2cypher"][1].user


def test_answers_without_the_graph_database(store: Store, monkeypatch) -> None:
    import ladybug

    def broken(*_args, **_options):
        raise RuntimeError("DLL load failed")

    monkeypatch.setattr(ladybug, "Database", broken)
    llm = ScriptedLLM(answer={"answer": "Acme"}, verify=GOOD)
    answer = rag(store, llm).answer("Who is the supplier of Contract one?")
    assert answer.verified and "DLL load failed" in answer.cypher[0].error
    assert "Acme" in next(c for c in llm.calls if c.name == "answer").inputs["facts"]


def test_evidence_never_mixes_two_subjects(store: Store) -> None:
    evidence = Retriever(store, HashingEmbedder(), {"Person"}).retrieve(
        "Supplier of contract ONE?", 5
    )
    assert evidence.documents == ["one"]
    assert {p.document_id for p in evidence.passages} == {"one"}
    assert "Bolt" not in " ".join(evidence.facts)


# Ontology-Based Validator


def validator(replies: dict, **options) -> tuple[OntologyValidator, ScriptedLLM]:
    def entities(call):
        text = call.inputs["text"]
        found = [entity("C1", "Contract")] + (
            [entity("Acme", "Supplier")] if "Acme" in text else []
        )
        return {"entities": found}

    def relations(call):
        found = [relation("C1", "hasSupplier", "Acme")] if "Acme" in call.inputs["text"] else []
        return {"relations": found}

    llm = ScriptedLLM(
        select_ontology={"classes": ["Contract", "Ghost"], "properties": []},
        extract_entities=entities,
        extract_relations=relations,
        **replies,
    )
    ontology = parse(OWL + SHAPES)
    embedder = HashingEmbedder()
    extractor = KGExtractor(llm, embedder, ExtractionSettings(), ontology)
    retriever = Retriever(Store(), embedder, set())
    return OntologyValidator(
        llm, ontology, extractor, retriever, ValidationSettings(**options)
    ), llm


def test_low_score_triggers_a_revision() -> None:
    v, llm = validator({"generate": "Contract C1.", "revise": "Contract C1 with Acme."})
    result = v.generate("Write")
    assert result.text == "Contract C1 with Acme." and result.scores == [0.2, 0.8]
    assert result.selected_classes == ["Contract"]
    missing = next(c for c in llm.calls if c.name == "revise").inputs["missing"]
    assert "HAS_SUPPLIER" in missing and "No supplier" in missing


def test_a_revision_that_does_not_help_is_discarded() -> None:
    v, llm = validator(
        {"generate": "Contract C1.", "revise": "Contract C1, rewritten."}, max_revisions=5
    )
    result = v.generate("Write")
    assert result.text == "Contract C1." and llm.count("revise") == 1


def test_a_good_text_is_not_revised() -> None:
    v, llm = validator({"generate": "C1 and Acme"})
    assert v.generate("Write").scores == [0.8] and llm.count("revise") == 0
