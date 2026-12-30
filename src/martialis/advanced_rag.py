"""Advanced Retrieval-Augmented Generation (Section 3.3 of the paper).

A question is answered in three steps:

1. evidence is collected from the passages, with a hybrid search, and from the Domain Knowledge
   Graph, which is queried both with generated Cypher (text2cypher) and around the entities named;
2. a draft is written with a chain of thought over that evidence;
3. the claims of the draft are checked against the evidence. Unsupported claims are sent back and
   the draft is rewritten, up to ``max_iterations`` times.
"""

from __future__ import annotations

import json
import logging

from pydantic import BaseModel

from martialis import prompts
from martialis.config import RetrievalSettings
from martialis.errors import CypherError, GraphDatabaseError
from martialis.graph import CypherGraph, describe_schema
from martialis.llm import LLM
from martialis.ontology import Ontology
from martialis.retrieval import NONE, Retriever, render_facts, render_passages
from martialis.schemas import Answer, Claim, CypherTrace, Evidence, OnStep, silent
from martialis.store import Store

logger = logging.getLogger(__name__)


class _Cypher(BaseModel):
    cypher: str = ""


class _Draft(BaseModel):
    reasoning: str = ""
    answer: str


class _Claims(BaseModel):
    claims: list[Claim]


class AdvancedRAG:
    def __init__(
        self,
        llm: LLM,
        retriever: Retriever,
        store: Store,
        settings: RetrievalSettings | None = None,
        preamble: str = "",
        ontology: Ontology | None = None,
    ) -> None:
        self.llm = llm
        self.retriever = retriever
        self.store = store
        self._cypher: tuple[int, CypherGraph] | None = None
        self.settings = settings or RetrievalSettings()
        self.preamble = preamble
        self.ontology = ontology

    def answer(self, question: str, on_step: OnStep = silent) -> Answer:
        on_step("Searching the documents")
        evidence = self.retriever.retrieve(question, self.settings.top_k)
        on_step("Querying the Knowledge Graph")
        traces = self.query_graph(question, evidence)
        rows = traces[-1].rows if traces else []
        inputs = {
            "question": question,
            "rows": "\n".join(json.dumps(r, ensure_ascii=False, default=str) for r in rows) or NONE,
            "facts": render_facts(evidence.facts),
            "passages": render_passages(evidence.passages),
        }

        feedback = ""
        best: Answer | None = None
        for iteration in range(1, self.settings.max_iterations + 1):
            on_step("Writing the answer" if iteration == 1 else "Correcting the answer")
            draft = self.llm.complete_json(
                prompts.PROMPTS["answer"].render(self.preamble, feedback=feedback, **inputs), _Draft
            )
            on_step("Checking every statement")
            claims = self.llm.complete_json(
                prompts.PROMPTS["verify"].render(self.preamble, draft=draft.answer, **inputs),
                _Claims,
            ).claims
            unsupported = [c for c in claims if not c.supported]
            current = Answer(
                text=draft.answer,
                reasoning=draft.reasoning,
                verified=bool(claims) and not unsupported,
                claims=claims,
                cypher=traces,
                evidence=evidence,
            )
            if best is None or len(unsupported) < sum(not c.supported for c in best.claims):
                best = current
            best.iterations = iteration
            if not unsupported:
                break
            feedback = (
                "A previous draft was checked and these statements are not supported by the "
                "evidence. Correct or remove them:\n"
                + "\n".join(f"- {c.claim}" for c in unsupported)
                + f"\nPrevious draft:\n{draft.answer}"
            )
        assert best is not None  # max_iterations is at least 1
        return best

    def cypher(self) -> CypherGraph:
        """The graph as a Cypher database, loaded again only after a change."""
        if self._cypher is None or self._cypher[0] != self.store.version:
            self.close()
            self._cypher = self.store.version, CypherGraph(self.store.graph())
        return self._cypher[1]

    def close(self) -> None:
        if self._cypher:
            self._cypher[1].close()
            self._cypher = None

    def query_graph(self, question: str, evidence: Evidence) -> list[CypherTrace]:
        """text2cypher. A failed or empty query is sent back to the model with the reason."""
        traces: list[CypherTrace] = []
        graph = self.store.graph()
        if not graph.relations:
            return traces
        try:
            database = self.cypher()
        except GraphDatabaseError as error:
            # The passages and the facts around the entities are still available.
            logger.warning("%s. The answer does not use Cypher queries", error)
            return [CypherTrace(query="", error=str(error))]
        schema = describe_schema(graph)
        for _ in range(self.settings.cypher_attempts):
            attempts = "\n".join(f"{t.query}\n  -> {t.error or 'no rows'}" for t in traces)
            query = self.llm.complete_json(
                prompts.PROMPTS["text2cypher"].render(
                    self.preamble,
                    schema=schema,
                    ontology=self.ontology.describe() if self.ontology else NONE,
                    entities="\n".join(evidence.entities) or NONE,
                    attempts=attempts or NONE,
                    question=question,
                ),
                _Cypher,
            ).cypher.strip()
            if not query or any(query == t.query for t in traces):
                break
            trace = CypherTrace(query=query)
            try:
                trace.rows = database.query(query)
            except CypherError as error:
                trace.error = str(error)
            traces.append(trace)
            if trace.rows:
                break
        return traces
