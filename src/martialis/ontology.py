"""Ontology loading (OWL, RDFS and SHACL) and compliance score."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal
from urllib.parse import quote

import rdflib
from rdflib import OWL, RDF, RDFS, SH, XSD, BNode, URIRef
from rdflib.collection import Collection

from martialis.errors import OntologyError
from martialis.naming import canonical, label_case, relation_case
from martialis.schemas import KnowledgeGraph, ValidationReport

FORMATS = {
    ".ttl": ["turtle"],
    ".owl": ["xml", "turtle"],
    ".rdf": ["xml", "turtle"],
    ".xml": ["xml"],
    ".nt": ["nt"],
    ".n3": ["n3"],
    ".jsonld": ["json-ld"],
}


@dataclass
class OntologyClass:
    uri: str
    name: str
    comment: str = ""
    parents: set[str] = field(default_factory=set)


@dataclass
class OntologyProperty:
    uri: str
    name: str
    kind: Literal["relation", "attribute"]
    comment: str = ""
    domains: list[str] = field(default_factory=list)
    ranges: list[str] = field(default_factory=list)
    parents: set[str] = field(default_factory=set)
    required: bool = False
    datatype: str | None = None


def _local_name(uri: str) -> str:
    return re.split(r"[#/]", uri.rstrip("#/"))[-1]


class Ontology:
    """Classes and properties of an ontology, addressed by local name."""

    def __init__(self, graph: rdflib.Graph) -> None:
        self.graph = graph
        self.classes: dict[str, OntologyClass] = {}
        self.properties: dict[str, OntologyProperty] = {}
        self._read_classes()
        self._read_properties()
        self._read_shapes()
        self._read_restrictions()
        if not self.classes:
            raise OntologyError("The ontology defines no classes")
        self.has_shapes = (None, SH.property, None) in graph
        self._by_canonical_class = self._canonical_index(self.classes)
        self._by_canonical_property = self._canonical_index(self.properties)

    # Loading

    @classmethod
    def load(cls, path: Path) -> Ontology:
        """Load a file, or every ontology file of a folder as a single ontology."""
        if path.is_dir():
            files = sorted(p for p in path.rglob("*") if p.suffix.lower() in FORMATS)
        else:
            files = [path] if path.is_file() else []
        if not files:
            raise OntologyError(f"No ontology found at {path}")
        graph = rdflib.Graph()
        for file in files:
            graph += cls._parse(file)
        return cls(graph)

    @classmethod
    def from_graph(cls, graph: KnowledgeGraph) -> Ontology:
        """The ontology drafted from a Knowledge Graph (see :func:`draft_ontology`)."""
        return cls(rdflib.Graph().parse(data=draft_ontology(graph), format="turtle"))

    @staticmethod
    def _parse(file: Path) -> rdflib.Graph:
        problems = []
        for fmt in FORMATS.get(file.suffix.lower(), ["turtle", "xml"]):
            try:
                return rdflib.Graph().parse(file, format=fmt)
            except Exception as error:  # each parser has its own exception types
                problems.append(f"as {fmt}: {error}")
        raise OntologyError(f"{file.name} cannot be parsed\n  " + "\n  ".join(problems))

    def _text(self, node: Any) -> str:
        for predicate in (RDFS.comment, SH.description, RDFS.label, SH.name):
            value = self.graph.value(node, predicate)
            if value:
                return " ".join(str(value).split())
        return ""

    def _name(self, uri: URIRef) -> str:
        """Local name, or the label when the local name is an opaque code (OBO style)."""
        name = _local_name(str(uri))
        if re.fullmatch(r"[A-Za-z]*_?\d+", name):
            label = self.graph.value(uri, RDFS.label)
            return label_case(str(label)) if label else name
        return name

    def _add_class(self, uri: Any) -> str | None:
        if not isinstance(uri, URIRef) or uri in (OWL.Thing, OWL.Nothing, RDFS.Resource):
            return None
        name = self._name(uri)
        if name not in self.classes:
            self.classes[name] = OntologyClass(str(uri), name, self._text(uri))
        return name

    def _read_classes(self) -> None:
        for kind in (OWL.Class, RDFS.Class):
            for uri in sorted(self.graph.subjects(RDF.type, kind), key=str):
                self._add_class(uri)
        for child, parent in self.graph.subject_objects(RDFS.subClassOf):
            if isinstance(child, URIRef) and isinstance(parent, URIRef):
                name, parent_name = self._add_class(child), self._add_class(parent)
                if name and parent_name:
                    self.classes[name].parents.add(parent_name)

    def _class_names(self, node: Any) -> list[str]:
        """Names behind a domain or a range, including ``owl:unionOf``."""
        union = self.graph.value(node, OWL.unionOf) if isinstance(node, BNode) else None
        members = list(Collection(self.graph, union)) if union else [node]
        return [name for m in members if (name := self._add_class(m))]

    def _read_properties(self) -> None:
        kinds: tuple[tuple[URIRef, Literal["relation", "attribute"] | None], ...] = (
            (OWL.ObjectProperty, "relation"),
            (OWL.DatatypeProperty, "attribute"),
            (RDF.Property, None),
        )
        for rdf_type, kind in kinds:
            for uri in sorted(
                u for u in self.graph.subjects(RDF.type, rdf_type) if isinstance(u, URIRef)
            ):
                name = self._name(uri)
                if name in self.properties:
                    continue
                ranges = list(self.graph.objects(uri, RDFS.range))
                literal = [r for r in ranges if str(r).startswith(str(XSD)) or r == RDFS.Literal]
                self.properties[name] = OntologyProperty(
                    uri=str(uri),
                    name=name,
                    kind=kind or ("attribute" if literal else "relation"),
                    comment=self._text(uri),
                    domains=[
                        n
                        for d in self.graph.objects(uri, RDFS.domain)
                        for n in self._class_names(d)
                    ],
                    ranges=[] if literal else [n for r in ranges for n in self._class_names(r)],
                    datatype=str(literal[0]) if literal else None,
                    parents={
                        self._name(p)
                        for p in self.graph.objects(uri, RDFS.subPropertyOf)
                        if isinstance(p, URIRef)
                    },
                )

    def _read_shapes(self) -> None:
        shapes = set(self.graph.subjects(RDF.type, SH.NodeShape)) | set(
            self.graph.subjects(SH.targetClass, None)
        )
        for shape in sorted(shapes, key=str):
            targets = [
                n for c in self.graph.objects(shape, SH.targetClass) if (n := self._add_class(c))
            ]
            if (
                not targets
                and isinstance(shape, URIRef)
                and _local_name(str(shape)) in self.classes
            ):
                targets = [_local_name(str(shape))]
            for constraint in self.graph.objects(shape, SH.property):
                path = self.graph.value(constraint, SH.path)
                if not isinstance(path, URIRef) or path == RDF.type:
                    continue
                value_class = self.graph.value(constraint, SH["class"])
                datatype = self.graph.value(constraint, SH.datatype)
                ranges = self._class_names(value_class) if value_class else []
                known = self.properties.setdefault(
                    self._name(path),
                    OntologyProperty(
                        uri=str(path),
                        name=self._name(path),
                        kind="relation" if ranges else "attribute",
                        comment=self._text(constraint),
                    ),
                )
                known.domains += [t for t in targets if t not in known.domains]
                known.ranges += [r for r in ranges if r not in known.ranges]
                if datatype and not known.datatype:
                    known.datatype = str(datatype)
                if int(str(self.graph.value(constraint, SH.minCount) or 0)) > 0:
                    known.required = True

    def _read_restrictions(self) -> None:
        for restriction in self.graph.subjects(RDF.type, OWL.Restriction):
            prop = self.graph.value(restriction, OWL.onProperty)
            minimum = (
                self.graph.value(restriction, OWL.minCardinality)
                or self.graph.value(restriction, OWL.minQualifiedCardinality)
                or self.graph.value(restriction, OWL.cardinality)
            )
            needed = self.graph.value(restriction, OWL.someValuesFrom) or int(str(minimum or 0)) > 0
            if needed and isinstance(prop, URIRef) and self._name(prop) in self.properties:
                self.properties[self._name(prop)].required = True

    # Lookup

    @staticmethod
    def _canonical_index(items: dict[str, Any]) -> dict[str, str]:
        return {canonical(name): name for name in items}

    def find_class(self, name: str) -> str | None:
        return self._by_canonical_class.get(canonical(name))

    def find_property(self, name: str) -> str | None:
        return self._by_canonical_property.get(canonical(name))

    def roots(self) -> list[str]:
        """Classes that start relations and never end one: what the documents are about."""
        starts = {d for p in self.properties.values() if p.kind == "relation" for d in p.domains}
        ends = {r for p in self.properties.values() if p.kind == "relation" for r in p.ranges}
        return [name for name in self.classes if name in starts - ends]

    @staticmethod
    def _with_ancestors(name: str, items: dict[str, Any]) -> set[str]:
        found, pending = set(), [name]
        while pending:
            current = pending.pop()
            if current in items and current not in found:
                found.add(current)
                pending.extend(items[current].parents)
        return found

    def describe(
        self, classes: list[str] | None = None, properties: list[str] | None = None
    ) -> str:
        """Compact description used in the prompts, in the naming style of the graph."""
        lines = ["Classes (node labels):"]
        for name in self.classes if classes is None else classes:
            c = self.classes[name]
            parent = f" (is a {', '.join(map(label_case, sorted(c.parents)))})" if c.parents else ""
            comment = f": {c.comment}" if c.comment and c.comment != name else ""
            lines.append(f"- {label_case(name)}{parent}{comment}")
        for kind, title in (
            ("relation", "Relations (relationship types):"),
            ("attribute", "Attributes (node properties):"),
        ):
            lines.append(title)
            for name in self.properties if properties is None else properties:
                p = self.properties[name]
                if p.kind != kind:
                    continue
                style = relation_case if kind == "relation" else canonical
                domain = " or ".join(map(label_case, p.domains)) or "any class"
                target = f" -> {' or '.join(map(label_case, p.ranges)) or 'any class'}"
                signature = f"{domain}{target}" if kind == "relation" else f"of {domain}"
                needed = ", required" if p.required else ""
                comment = f": {p.comment}" if p.comment and p.comment != name else ""
                lines.append(f"- {style(name)} ({signature}{needed}){comment}")
        return "\n".join(lines)

    # Validation

    def score(
        self,
        graph: KnowledgeGraph,
        classes: list[str] | None = None,
        properties: list[str] | None = None,
    ) -> ValidationReport:
        """Equation 1: share of the classes and properties of the ontology found in the graph.

        ``classes`` and ``properties`` restrict the computation to the part needed by a task.
        A class is also present when one of its subclasses is, and likewise for properties.
        """
        wanted_classes = list(self.classes) if classes is None else classes
        wanted_properties = list(self.properties) if properties is None else properties

        found_classes: set[str] = set()
        found_properties: set[str] = set()
        for entity in graph.entities.values():
            if name := self.find_class(entity.label):
                found_classes |= self._with_ancestors(name, self.classes)
            for key in entity.properties:
                if name := self.find_property(key):
                    found_properties |= self._with_ancestors(name, self.properties)
        for relation in graph.relations:
            for key in (relation.type, *relation.properties):
                if name := self.find_property(key):
                    found_properties |= self._with_ancestors(name, self.properties)

        n, m = len(wanted_properties), len(wanted_classes)
        present_c = [c for c in wanted_classes if c in found_classes]
        present_p = [p for p in wanted_properties if p in found_properties]
        return ValidationReport(
            score=(len(present_p) + len(present_c)) / (n + m) if n + m else 0.0,
            entity_score=len(present_c) / m if m else 0.0,
            relation_score=len(present_p) / n if n else 0.0,
            present_classes=present_c,
            missing_classes=[c for c in wanted_classes if c not in found_classes],
            present_properties=present_p,
            missing_properties=[p for p in wanted_properties if p not in found_properties],
            graph=graph,
        )

    def to_rdf(self, graph: KnowledgeGraph) -> rdflib.Graph:
        """The Knowledge Graph in RDF, with the URIs of the ontology where they exist."""
        base = "https://diag-sapienza-bpm-smart-spaces.github.io/Martialis/instance/"
        extra = "https://diag-sapienza-bpm-smart-spaces.github.io/Martialis/term/"
        rdf = rdflib.Graph()
        rdf.bind("inst", base)
        rdf.bind("term", extra)

        def node(entity_id: str) -> URIRef:
            return URIRef(base + quote(entity_id, safe=""))

        def predicate(name: str) -> URIRef:
            known = self.find_property(name)
            return URIRef(self.properties[known].uri if known else extra + quote(canonical(name)))

        for entity in graph.entities.values():
            subject = node(entity.id)
            known = self.find_class(entity.label)
            rdf_class = self.classes[known].uri if known else extra + quote(entity.label)
            rdf.add((subject, RDF.type, URIRef(rdf_class)))
            rdf.add((subject, RDFS.label, rdflib.Literal(entity.name)))
            for key, value in entity.properties.items():
                for item in value if isinstance(value, list) else [value]:
                    rdf.add((subject, predicate(key), self._literal(key, item)))
        for r in graph.relations:
            rdf.add((node(r.source), predicate(r.type), node(r.target)))
        return rdf

    def _literal(self, key: str, value: Any) -> rdflib.Literal:
        known = self.find_property(key)
        datatype = self.properties[known].datatype if known else None
        if datatype and datatype != str(XSD.string):
            typed = rdflib.Literal(str(value), datatype=URIRef(datatype))
            if not typed.ill_typed:
                return typed
        return rdflib.Literal(str(value))

    def check_shapes(self, graph: KnowledgeGraph) -> tuple[bool, list[str]] | None:
        """Validate the graph with the SHACL shapes. ``None`` when the ontology has none."""
        if not self.has_shapes:
            return None
        from pyshacl import validate

        conforms, report, _ = validate(
            self.to_rdf(graph), shacl_graph=self.graph, ont_graph=self.graph, inference="rdfs"
        )
        violations = []
        for result in report.subjects(RDF.type, SH.ValidationResult):
            focus = str(report.value(result, SH.focusNode) or "")
            name = _entity_name(focus, graph)
            path = report.value(result, SH.resultPath)
            message = report.value(result, SH.resultMessage)
            where = f"{name}.{_local_name(str(path))}" if path else name
            violations.append(f"{where}: {message}")
        return bool(conforms), sorted(violations)


def _entity_name(uri: str, graph: KnowledgeGraph) -> str:
    for entity in graph.entities.values():
        if uri.endswith("/" + quote(entity.id, safe="")):
            return entity.name
    return _local_name(uri)


def draft_ontology(graph: KnowledgeGraph, namespace: str = "https://example.org/ontology#") -> str:
    """Draft an OWL ontology (Turtle) from the schema of a Domain Knowledge Graph.

    This is the automatic option of Section 3.1 of the paper. The result is a starting point: it
    lists what the documents contain, not what a document of that kind should contain.
    """
    ns = rdflib.Namespace(namespace)
    rdf = rdflib.Graph()
    rdf.bind("", ns)
    rdf.add((URIRef(namespace.rstrip("#/")), RDF.type, OWL.Ontology))

    def camel(name: str) -> str:
        label = label_case(name.lower())
        return label[:1].lower() + label[1:]

    signatures: dict[URIRef, tuple[URIRef, set[URIRef], set[URIRef]]] = {}
    for entity in graph.entities.values():
        rdf.add((ns[entity.label], RDF.type, OWL.Class))
        for key in entity.properties:
            uri = ns[camel(key)]
            signatures.setdefault(uri, (OWL.DatatypeProperty, set(), set()))[1].add(
                ns[entity.label]
            )
    for r in graph.relations:
        uri = ns[camel(r.type)]
        if signatures.get(uri, (OWL.ObjectProperty,))[0] != OWL.ObjectProperty:
            uri = ns[camel(r.type) + "Relation"]
        _, domains, ranges = signatures.setdefault(uri, (OWL.ObjectProperty, set(), set()))
        domains.add(ns[graph.entities[r.source].label])
        ranges.add(ns[graph.entities[r.target].label])

    for uri, (kind, domains, ranges) in signatures.items():
        rdf.add((uri, RDF.type, kind))
        for predicate, members in ((RDFS.domain, domains), (RDFS.range, ranges)):
            if len(members) == 1:
                rdf.add((uri, predicate, next(iter(members))))
            elif members:
                union, items = BNode(), BNode()
                Collection(rdf, items, [*sorted(members)])
                rdf.add((union, RDF.type, OWL.Class))
                rdf.add((union, OWL.unionOf, items))
                rdf.add((uri, predicate, union))
        if kind == OWL.DatatypeProperty:
            rdf.add((uri, RDFS.range, XSD.string))
    return rdf.serialize(format="turtle")
