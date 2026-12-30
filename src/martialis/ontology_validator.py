"""Ontology-Based Validator (Section 3.3 of the paper): text generation checked by an ontology.

1. The classes and properties needed by the request are selected from the ontology.
2. The text is written from the evidence, following those elements.
3. The text is converted into a Knowledge Graph with the KG-Extractor and scored against the
   ontology (Equation 1) and its SHACL shapes. A low score or a violated constraint triggers a
   revision that names what is missing.
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from martialis import prompts
from martialis.config import ValidationSettings
from martialis.kg_extractor import KGExtractor
from martialis.llm import LLM
from martialis.ontology import Ontology
from martialis.retrieval import Retriever, render_facts, render_passages
from martialis.schemas import Document, GeneratedText, OnStep, ValidationReport, silent


class _Selection(BaseModel):
    classes: list[str] = Field(default_factory=list)
    properties: list[str] = Field(default_factory=list)


class OntologyValidator:
    """``extractor`` must be guided by the same ontology, so that names can be compared."""

    def __init__(
        self,
        llm: LLM,
        ontology: Ontology,
        extractor: KGExtractor,
        retriever: Retriever | None = None,
        settings: ValidationSettings | None = None,
        preamble: str = "",
    ) -> None:
        self.llm = llm
        self.ontology = ontology
        self.extractor = extractor
        self.retriever = retriever
        self.settings = settings or ValidationSettings()
        self.preamble = preamble

    def validate(
        self, text: str, classes: list[str] | None = None, properties: list[str] | None = None
    ) -> ValidationReport:
        """Score any text, generated or not, against the ontology."""
        graph = self.extractor.extract(Document(id="text", text=text), distill=False)
        report = self.ontology.score(graph, classes, properties)
        if shapes := self.ontology.check_shapes(graph):
            report.shacl_conforms, report.shacl_violations = shapes
        return report

    def select(self, request: str) -> tuple[list[str], list[str]]:
        """Classes and properties needed by a request. Unknown names are discarded."""
        reply = self.llm.complete_json(
            prompts.PROMPTS["select_ontology"].render(
                self.preamble, ontology=self.ontology.describe(), request=request
            ),
            _Selection,
        )
        classes = [c for name in reply.classes if (c := self.ontology.find_class(name))]
        properties = [p for name in reply.properties if (p := self.ontology.find_property(name))]
        if not classes:  # nothing usable: cover the whole ontology
            return list(self.ontology.classes), list(self.ontology.properties)
        return list(dict.fromkeys(classes)), list(dict.fromkeys(properties))

    def _acceptable(self, report: ValidationReport) -> bool:
        return report.score >= self.settings.min_score and not report.shacl_violations

    @staticmethod
    def _rank(report: ValidationReport) -> tuple[float, int]:
        return report.score, -len(report.shacl_violations)

    def _describe_problems(self, report: ValidationReport) -> str:
        text = self.ontology.describe(report.missing_classes, report.missing_properties)
        if report.shacl_violations:
            text += "\nViolated constraints:\n" + "\n".join(
                f"- {v}" for v in report.shacl_violations
            )
        return text

    def generate(self, request: str, on_step: OnStep = silent) -> GeneratedText:
        if self.retriever is None:
            raise ValueError("text generation needs a retriever")
        on_step("Selecting what the text must cover")
        classes, properties = self.select(request)
        on_step("Collecting the evidence")
        evidence = self.retriever.retrieve(
            request, self.settings.max_passages, whole_documents=True
        )
        facts, passages = render_facts(evidence.facts), render_passages(evidence.passages)
        scope = (classes, properties) if self.settings.scope == "task" else (None, None)

        on_step("Writing the text")
        text = self.llm.complete(
            prompts.PROMPTS["generate"].render(
                self.preamble,
                request=request,
                elements=self.ontology.describe(classes, properties),
                facts=facts,
                passages=passages,
            )
        )
        on_step("Validating against the ontology")
        report = self.validate(text, *scope)
        scores = [report.score]
        for _ in range(self.settings.max_revisions):
            if self._acceptable(report):
                break
            on_step("Adding what is missing")
            revised = self.llm.complete(
                prompts.PROMPTS["revise"].render(
                    self.preamble,
                    request=request,
                    missing=self._describe_problems(report),
                    facts=facts,
                    passages=passages,
                    draft=text,
                )
            )
            on_step("Validating against the ontology")
            revised_report = self.validate(revised, *scope)
            scores.append(revised_report.score)
            if self._rank(revised_report) <= self._rank(report):
                break  # the sources have nothing to add: keep the previous version
            text, report = revised, revised_report
        return GeneratedText(
            text=text,
            validation=report,
            selected_classes=classes,
            selected_properties=properties,
            scores=scores,
            evidence=evidence,
        )
