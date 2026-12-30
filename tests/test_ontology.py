import pytest
import rdflib

from martialis.errors import OntologyError
from martialis.ontology import Ontology, draft_ontology
from martialis.schemas import Entity, KnowledgeGraph, Relation

PREFIXES = """
@prefix : <http://x.org/o#> . @prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> . @prefix sh: <http://www.w3.org/ns/shacl#> .
@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .
"""
OWL = """
:Contract a owl:Class . :Party a owl:Class . :Supplier a owl:Class ; rdfs:subClassOf :Party .
:hasSupplier a owl:ObjectProperty ; rdfs:domain :Contract ; rdfs:range :Supplier .
:signedOn a owl:DatatypeProperty ; rdfs:domain [ a owl:Class ; owl:unionOf (:Contract :Party) ] ; rdfs:range xsd:date .
"""
SHAPES = """
:Shape a sh:NodeShape ; sh:targetClass :Contract ;
  sh:property [ sh:path :hasSupplier ; sh:class :Supplier ; sh:minCount 1 ; sh:message "No supplier" ] ;
  sh:property [ sh:path :signedOn ; sh:datatype xsd:date ] .
"""


def parse(text: str) -> Ontology:
    return Ontology(rdflib.Graph().parse(data=PREFIXES + text, format="turtle"))


def contract(**properties: str) -> KnowledgeGraph:
    g = KnowledgeGraph()
    g.add_entity(Entity(name="C1", label="contract", properties=properties))
    return g


def with_supplier(g: KnowledgeGraph) -> KnowledgeGraph:
    supplier = g.add_entity(Entity(name="S", label="SUPPLIER"))
    g.add_relation(Relation(source=next(iter(g.entities)), type="has supplier", target=supplier.id))
    return g


def test_owl_is_read() -> None:
    o = parse(OWL)
    assert set(o.classes) == {"Contract", "Party", "Supplier"}
    assert o.properties["signedOn"].domains == ["Contract", "Party"]
    assert o.properties["hasSupplier"].kind == "relation" and o.roots() == ["Contract"]


def test_shacl_alone_is_enough() -> None:
    o = parse(SHAPES)
    assert set(o.classes) == {"Contract", "Supplier"}
    assert o.properties["hasSupplier"].required and o.properties["signedOn"].kind == "attribute"


def test_score_is_equation_1() -> None:
    o = parse(OWL)  # m = 3 classes, n = 2 properties
    low = o.score(contract())
    assert low.score == pytest.approx(1 / 5) and low.entity_score == pytest.approx(1 / 3)
    full = o.score(with_supplier(contract(signed_on="2024-01-01")))
    assert full.score == 1.0 and not full.missing  # a Supplier is also a Party
    assert o.score(KnowledgeGraph()).score == 0.0


def test_score_on_a_part_of_the_ontology() -> None:
    report = parse(OWL).score(contract(), classes=["Contract"], properties=["hasSupplier"])
    assert report.score == 0.5 and report.missing == ["hasSupplier"]


def test_shapes_are_checked() -> None:
    o = parse(OWL + SHAPES)
    assert o.check_shapes(contract()) == (False, ["C1.hasSupplier: No supplier"])
    assert o.check_shapes(with_supplier(contract(signed_on="2024-01-01"))) == (True, [])
    conforms, violations = o.check_shapes(with_supplier(contract(signed_on="one day")))
    assert not conforms and "signedOn" in violations[0]
    assert parse(OWL).check_shapes(contract()) is None


def test_draft_covers_the_graph_it_comes_from() -> None:
    g = with_supplier(contract(signed_on="x"))
    o = Ontology(rdflib.Graph().parse(data=draft_ontology(g), format="turtle"))
    assert o.score(g).score == 1.0 and o.properties["hasSupplier"].ranges == ["Supplier"]


def test_opaque_names_use_the_label() -> None:
    assert "HeavyMachine" in parse(':C_0001 a owl:Class ; rdfs:label "heavy machine" .').classes


def test_problems_are_explained(tmp_path) -> None:
    with pytest.raises(OntologyError, match="no classes"):
        parse(":x rdfs:label 'x' .")
    (tmp_path / "bad.ttl").write_text("this is not turtle")
    with pytest.raises(OntologyError, match=r"bad\.ttl"):
        Ontology.load(tmp_path)
