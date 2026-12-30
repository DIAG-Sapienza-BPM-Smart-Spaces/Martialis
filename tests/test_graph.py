import pytest

from martialis.errors import CypherError
from martialis.export import to_cypher, to_dot
from martialis.graph import CypherGraph, check_read_only, describe_schema
from martialis.schemas import Entity, KnowledgeGraph, Relation


@pytest.fixture
def graph() -> KnowledgeGraph:
    g = KnowledgeGraph()
    order = g.add_entity(
        Entity(name='O\'Neil "1"', label="Order", properties={"total": ["1", "2"], "id": "x9"})
    )
    # Same word for a class and a relation, and a class that is a reserved word of Cypher.
    supplier = g.add_entity(Entity(name="Acme", label="Supplier"))
    group = g.add_entity(Entity(name="G", label="Group"))
    g.add_relation(
        Relation(source=order.id, type="supplier", target=supplier.id, properties={"since": "2020"})
    )
    g.add_relation(Relation(source=group.id, type="supplier", target=supplier.id))
    return g


def test_queries(graph: KnowledgeGraph) -> None:
    db = CypherGraph(graph)
    rows = db.query("MATCH (a:`Order`)-[r]->(b) RETURN a.name, a.total, a.id, r.since, b.name;")
    assert rows == [
        {
            "a.name": 'O\'Neil "1"',
            "a.total": "1; 2",
            "a.id": "x9",
            "r.since": "2020",
            "b.name": "Acme",
        }
    ]
    assert db.query("MATCH (a)-[]->(b:Supplier) RETURN count(a) AS n") == [{"n": 2}]
    node = db.query("MATCH (a:`Order`) RETURN a")[0]["a"]
    assert node == {"label": "Order", "name": 'O\'Neil "1"', "total": "1; 2", "id": "x9"}


def test_mistakes_are_explained(graph: KnowledgeGraph) -> None:
    with pytest.raises(CypherError, match="Nope"):
        CypherGraph(graph).query("MATCH (a:Nope) RETURN a.name")


@pytest.mark.parametrize(
    "query",
    [
        "MATCH (a) DELETE a",
        "MATCH (a) SET a.name = 'x' RETURN a",
        "CREATE (:A {name: 'x'})",
        "COPY (MATCH (a) RETURN a.name) TO '/tmp/x.csv'",
        "LOAD FROM '/etc/passwd' RETURN *",
        "MATCH (a) RETURN a.name; MATCH (a) DELETE a",
        "MATCH (a) /* x */ DETACH DELETE a RETURN 1",
        "CALL show_tables() RETURN *",
        "RETURN 1",
    ],
)  # fmt: skip
def test_only_reads_are_allowed(graph: KnowledgeGraph, query: str) -> None:
    with pytest.raises(CypherError):
        CypherGraph(graph).query(query)


def test_words_inside_strings_are_not_commands() -> None:
    query = "MATCH (a) WHERE a.name = 'please delete; set' RETURN a.name"
    assert check_read_only(query) == query


def test_empty_graph() -> None:
    assert (
        CypherGraph(KnowledgeGraph())
        and describe_schema(KnowledgeGraph()) == "Nodes:\nRelationships:"
    )


def test_exports_quote_names(graph: KnowledgeGraph) -> None:
    assert '\\"1\\"' in to_dot(graph) and to_dot(graph).count(" -> ") == 2
    assert to_cypher(graph).count("MERGE") == 5
