"""Rule-based stand-in for a language model, used by the offline examples and by the tests.

It is not a language model. It recognises the steps of the framework by the name of the prompt and
solves them with fixed rules, reading the vocabulary from the ontology. It only understands
documents written as ``Name: value`` lines and lists under a heading, like those of the examples.
Every step of the pipeline really runs, on any domain, but nothing can be concluded about the
quality of the approach from its results.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel

from martialis.llm import LLM
from martialis.naming import canonical, normalise
from martialis.prompts import PromptCall

NOT_REPORTED = "The documents do not report this information."
_WRITING = re.compile(
    r"^\s*(please\s+)?(write|draft|generate|prepare|create|compose|produce)\b"
    r"|\b(letter|report|detailed summary) (for|of|about|on)\b",
    re.IGNORECASE,
)
_STOP = {
    "a",
    "about",
    "all",
    "an",
    "and",
    "any",
    "are",
    "as",
    "at",
    "be",
    "by",
    "do",
    "does",
    "for",
    "from",
    "give",
    "has",
    "have",
    "how",
    "i",
    "in",
    "is",
    "it",
    "its",
    "list",
    "me",
    "of",
    "on",
    "or",
    "that",
    "the",
    "their",
    "there",
    "this",
    "to",
    "was",
    "were",
    "what",
    "when",
    "which",
    "who",
    "whom",
    "will",
    "with",
}


def _stem(word: str) -> str:
    word = re.sub(r"ies$", "y", word.lower())
    return re.sub(r"(ing|ed|es|s|e)$", "", word) if len(word) > 4 else word


def _stems(text: str) -> set[str]:
    return {_stem(w) for w in canonical(text).split("_") if w and w not in _STOP}


# Vocabulary


@dataclass
class _Link:
    type: str
    domains: list[str]
    ranges: list[str]
    comment: str


@dataclass
class _Vocabulary:
    """The ontology as described in the prompts (see ``Ontology.describe``)."""

    parents: dict[str, list[str]] = field(default_factory=dict)
    links: list[_Link] = field(default_factory=list)
    attributes: dict[str, tuple[list[str], str]] = field(default_factory=dict)

    @classmethod
    def read(cls, text: str) -> _Vocabulary:
        found = cls()
        for line in text.splitlines():
            if m := re.match(r"- (\w+) \((.+?) -> (.+?)(?:, required)?\)(?:: (.*))?$", line):
                found.links.append(_Link(m[1], m[2].split(" or "), m[3].split(" or "), m[4] or ""))
            elif m := re.match(r"- (\w+) \(of (.+?)(?:, required)?\)(?:: (.*))?$", line):
                found.attributes[m[1]] = (m[2].split(" or "), m[3] or "")
            elif m := re.match(r"- (\w+)(?: \(is a (.+?)\))?(?::.*)?$", line):
                found.parents[m[1]] = (m[2] or "").split(", ") if m[2] else []
        return found

    @property
    def root(self) -> str:
        """The class that the documents are about."""
        ends = {r for link in self.links for r in link.ranges}
        starts = [d for link in self.links for d in link.domains if d not in ends]
        return max(starts, key=starts.count) if starts else ""

    def link_for(self, heading: str) -> _Link | None:
        """``Penalties`` stands for HAS_PENALTY and ``Supplier`` for HAS_SUPPLIER."""
        wanted = _stems(heading)
        for link in self.links:
            if wanted and wanted in (_stems(link.type), *(_stems(r) for r in link.ranges)):
                return link
        return None

    def attributes_of(self, label: str) -> list[str]:
        lineage = [label, *self.parents.get(label, [])]
        return [a for a, (owners, _) in self.attributes.items() if set(owners) & set(lineage)]


# Documents


@dataclass
class _Record:
    subject: str = ""
    attributes: dict[str, str] = field(default_factory=dict)
    links: list[tuple[_Link, str, dict[str, str]]] = field(default_factory=list)
    prose: list[str] = field(default_factory=list)


def _read_record(text: str, words: _Vocabulary) -> _Record:
    record = _Record()
    section: _Link | None = None
    for line in (raw.replace("**", "").strip() for raw in text.splitlines()):
        key, colon, value = (part.strip() for part in line.partition(":"))
        is_item = line.startswith("- ")
        if colon and not value and not is_item:
            section = words.link_for(key)
        elif is_item and section:
            name, *details = (part.strip() for part in line[2:].split("|"))
            if normalise(name) not in ("none", ""):
                pairs = (d.partition(":") for d in details)
                values = {canonical(k): v.strip() for k, _, v in pairs if v.strip()}
                record.links.append((section, name, values))
        elif colon and value and not is_item and len(key.split()) <= 4:
            if canonical(key) == canonical(words.root):
                record.subject = value
            elif canonical(key) in words.attributes_of(words.root):
                record.attributes[canonical(key)] = value
            elif link := words.link_for(key):
                record.links.append((link, value, {}))
        elif line and not is_item and section is None:
            record.prose.append(line)
    return record


_NODE = r"\((\w+): (.+?)(?: \{(.*)\})?\)"
_SOURCE = r"(?:  \[.*\])?$"
_EDGE = re.compile(rf"^{_NODE} -\[(\w+)[^\]]*\]-> {_NODE}{_SOURCE}")
_ATTRIBUTE = re.compile(rf"^\((\w+): (.+?)\) has (\w+) = (.*?){_SOURCE}")


class DemoLLM(LLM):
    """Deterministic backend selected with ``llm.provider: demo``."""

    name = "demo (rules, not a language model)"

    def complete(self, call: PromptCall, schema: type[BaseModel] | None = None) -> str:
        step: Callable[[dict[str, Any]], Any] = getattr(self, f"_{call.name}")
        reply = step(call.inputs)
        return reply if isinstance(reply, str) else json.dumps(reply, ensure_ascii=False)

    def _route(self, inputs: dict[str, Any]) -> Any:
        request = inputs["request"].strip()
        writing = _WRITING.search(request) and not request.endswith("?")
        return {"task": "text_generation" if writing else "question_answering"}

    def _distill(self, inputs: dict[str, Any]) -> Any:
        return inputs["passage"]

    # Knowledge Graph

    def _extract_entities(self, inputs: dict[str, Any]) -> Any:
        words = _Vocabulary.read(inputs["schema"])
        record = _read_record(inputs["text"], words)
        found = [(name, link.ranges[0], values) for link, name, values in record.links]
        if record.subject:
            found.insert(0, (record.subject, words.root, record.attributes))
        return {
            "entities": [
                {
                    "name": name,
                    "label": label,
                    "attributes": [{"name": k, "value": v} for k, v in values.items()],
                }
                for name, label, values in found
            ]
        }

    def _extract_relations(self, inputs: dict[str, Any]) -> Any:
        words = _Vocabulary.read(inputs["schema"])
        record = _read_record(inputs["text"], words)
        known = re.search(rf"^\({words.root}: (.+?)(?: \{{.*)?\)$", inputs["entities"], re.M)
        subject = record.subject or (known.group(1) if known else "")
        return {
            "relations": [
                {"source": subject, "type": link.type, "target": name}
                for link, name, _ in record.links
                if subject
            ]
        }

    # Question answering

    def _text2cypher(self, inputs: dict[str, Any]) -> Any:
        words = _Vocabulary.read(inputs["ontology"])
        entities = re.findall(r"^\((\w+): (.+)\)$", inputs["entities"], re.M)
        question = _stems(inputs["question"])
        root = words.root
        subject = next((name for label, name in entities if label == root), None)
        if subject:
            question -= _stems(subject) | _stems(root)
            best, query = 0, ""
            where = f'WHERE toLower(s.name) CONTAINS "{subject.lower()}"'
            for attribute in words.attributes_of(root):
                comment = words.attributes[attribute][1]
                score = self._similarity(question, [attribute], [comment])
                if score > best:
                    best, query = score, f"MATCH (s:`{root}`) {where} RETURN s.name, s.{attribute}"
            for link in words.links:
                details = words.attributes_of(link.ranges[0])
                comments = [link.comment, *(words.attributes[a][1] for a in details)]
                score = self._similarity(question, [link.type, *link.ranges, *details], comments)
                if score > best:
                    returned = ", ".join(f"x.{a}" for a in ("name", *details))
                    path = f"(s:`{root}`)-[:`{link.type}`]->(x)"
                    best, query = score, f"MATCH {path} {where} RETURN {returned}"
            return {"cypher": query}
        for label, name in entities:
            for link in words.links:
                if label in link.ranges:
                    return {
                        "cypher": f"MATCH (s:`{root}`)-[:`{link.type}`]->(x:`{label}`) "
                        f'WHERE toLower(x.name) CONTAINS "{name.lower()}" RETURN DISTINCT s.name'
                    }
        return {"cypher": ""}

    @staticmethod
    def _similarity(question: set[str], names: Iterable[str], comments: Iterable[str]) -> int:
        in_names = set().union(*map(_stems, names))
        in_comments = set().union(*map(_stems, comments)) - in_names
        return 3 * len(question & in_names) + 2 * len(question & in_comments)

    def _answer(self, inputs: dict[str, Any]) -> Any:
        if inputs["rows"] == "none":
            return {"reasoning": "The graph query returned nothing.", "answer": NOT_REPORTED}
        items = []
        for line in inputs["rows"].splitlines():
            row = {k.split(".")[-1]: v for k, v in json.loads(line).items() if v}
            name = row.pop("name")
            details = ", ".join(f"{k.replace('_', ' ')}: {v}" for k, v in row.items())
            items.append(f"{name} ({details})" if details else str(name))
        answer = "\n".join(f"- {i}" for i in items) if len(items) > 1 else f"{items[0]}"
        return {
            "reasoning": f"The graph query returned {len(items)} result(s) for the question.",
            "answer": answer,
        }

    def _verify(self, inputs: dict[str, Any]) -> Any:
        draft = inputs["draft"]
        if draft == NOT_REPORTED:
            return {"claims": [{"claim": draft, "supported": inputs["rows"] == "none"}]}
        evidence = [*inputs["facts"].splitlines(), *inputs["passages"].splitlines()]
        evidence += inputs["rows"].splitlines()
        claims = []
        for item in draft.splitlines():
            item = item.removeprefix("- ")
            name = normalise(item.split(" (")[0])
            line = next((e for e in evidence if name in normalise(e)), "")
            text, _, source = line.partition("  [")
            claims.append(
                {
                    "claim": item,
                    "supported": bool(line),
                    "evidence": text.strip(),
                    "source": source.rstrip("]"),
                }
            )
        return {"claims": claims}

    # Text generation

    def _select_ontology(self, inputs: dict[str, Any]) -> Any:
        words = _Vocabulary.read(inputs["ontology"])
        request = _stems(inputs["request"])
        # The elements named in the request, or all of them when it names none.
        links = [
            link
            for link in words.links
            if request & (_stems(link.type).union(*map(_stems, link.ranges)) - _stems(words.root))
        ] or words.links
        classes = [words.root, *(r for link in links for r in link.ranges)]
        attributes = {a for c in classes for a in words.attributes_of(c)}
        return {
            "classes": list(dict.fromkeys(classes)),
            "properties": [link.type for link in links] + sorted(attributes),
        }

    def _generate(self, inputs: dict[str, Any]) -> Any:
        return self._compose(inputs, self._link_types(inputs["elements"]))

    def _revise(self, inputs: dict[str, Any]) -> Any:
        written = {
            t for t in self._links(inputs["facts"]) if f"**{self._heading(t)}:**" in inputs["draft"]
        }
        return self._compose(inputs, written | self._link_types(inputs["missing"]))

    @staticmethod
    def _link_types(description: str) -> set[str]:
        return {link.type for link in _Vocabulary.read(description).links}

    @staticmethod
    def _heading(link_type: str) -> str:
        return re.sub(r"^HAS_", "", link_type).replace("_", " ").capitalize()

    @staticmethod
    def _links(facts: str) -> dict[str, list[tuple[str, str]]]:
        links: dict[str, list[tuple[str, str]]] = {}
        for line in facts.splitlines():
            if m := _EDGE.match(line):
                details = re.sub(r", (?=\w+: )", " | ", m[7] or "").replace("_", " ")
                links.setdefault(m[4], []).append((m[6], details))
        return links

    def _compose(self, inputs: dict[str, Any], wanted: set[str]) -> str:
        attributes = [m for line in inputs["facts"].splitlines() if (m := _ATTRIBUTE.match(line))]
        if not attributes:
            return NOT_REPORTED
        label, subject = attributes[0][1], attributes[0][2]
        lines = [f"# {label} {subject}", "", f"**{label}:** {subject}  "]
        lines += [f"**{m[3].replace('_', ' ').capitalize()}:** {m[4]}  " for m in attributes]
        prose = re.search(r"Summary:\s*(.+?)\n\s*\n", inputs["passages"], re.S)
        if prose:
            lines += ["", " ".join(prose.group(1).split())]
        for link_type, items in self._links(inputs["facts"]).items():
            if link_type in wanted:
                lines += ["", f"**{self._heading(link_type)}:**", ""]
                lines += [
                    f"- {name}{f' | {details}' if details else ''}" for name, details in items
                ]
        return "\n".join(lines)
