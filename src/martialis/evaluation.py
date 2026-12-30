"""Evaluation protocol of the paper (Section 4), applicable to any set of questions.

Questions are read from a JSONL file with the fields ``question``, ``expected_output`` and,
optionally, ``expected_items``. The four metrics of Section 4.2 are computed with DeepEval, using
the configured language model as the judge.
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable
from pathlib import Path
from statistics import mean
from typing import Any

from pydantic import BaseModel, Field, ValidationError

from martialis.errors import ConfigError, MartialisError
from martialis.llm import LLM
from martialis.naming import normalise
from martialis.pipeline import Martialis
from martialis.prompts import PromptCall
from martialis.schemas import Answer, Task

METRICS = ("contextual_precision", "contextual_recall", "faithfulness", "answer_relevancy")


class Question(BaseModel):
    question: str
    expected_output: str
    expected_items: list[str] | None = None


class QuestionResult(Question):
    answer: str = ""
    verified: bool = False
    iterations: int = 0
    context: list[str] = Field(default_factory=list)
    item_recall: float | None = None
    metrics: dict[str, float] = Field(default_factory=dict)
    error: str = ""


class EvaluationReport(BaseModel):
    results: list[QuestionResult]

    def averages(self) -> dict[str, float]:
        """Mean of each metric over the questions for which it was computed."""
        done = [r for r in self.results if not r.error]
        found = {name: [r.metrics[name] for r in done if name in r.metrics] for name in METRICS}
        found["item_recall"] = [r.item_recall for r in done if r.item_recall is not None]
        return {name: mean(values) for name, values in found.items() if values}


def load_questions(path: Path) -> list[Question]:
    if not path.is_file():
        raise ConfigError(f"Questions file not found: {path}")
    questions = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if line.strip():
            try:
                questions.append(Question.model_validate_json(line))
            except ValidationError as error:
                raise ConfigError(f"{path.name}, line {number}: {error}") from error
    return questions


def item_recall(answer: str, items: list[str]) -> float:
    """Share of the expected items whose text appears in the answer. No judge is needed."""
    text = normalise(answer)
    return mean(normalise(item) in text for item in items)


def evaluate(
    framework: Martialis,
    questions: list[Question],
    deepeval: bool = False,
    progress: Callable[[int, int], None] | None = None,
) -> EvaluationReport:
    measure = _deepeval_metrics(framework.llm) if deepeval else None
    framework.build()
    results = []
    for number, question in enumerate(questions, start=1):
        result = QuestionResult(**question.model_dump())
        try:
            answer = framework.ask(question.question, Task.QUESTION_ANSWERING, build=False)
            assert isinstance(answer, Answer)
            result.answer = answer.text
            result.verified = answer.verified
            result.iterations = answer.iterations
            result.context = [p.text for p in answer.evidence.passages] + answer.evidence.facts
            if question.expected_items:
                result.item_recall = item_recall(answer.text, question.expected_items)
            if measure:
                result.metrics = measure(result)
        except MartialisError as error:
            result.error = str(error)
        results.append(result)
        if progress:
            progress(number, len(questions))
    return EvaluationReport(results=results)


def _deepeval_metrics(llm: LLM) -> Callable[[QuestionResult], dict[str, float]]:
    os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "YES")
    try:
        from deepeval.metrics import (
            AnswerRelevancyMetric,
            ContextualPrecisionMetric,
            ContextualRecallMetric,
            FaithfulnessMetric,
        )
        from deepeval.models import DeepEvalBaseLLM
        from deepeval.test_case import LLMTestCase
    except ImportError as error:
        raise ConfigError("Install the extra 'eval': pip install '.[eval]'") from error

    class Judge(DeepEvalBaseLLM):
        def __init__(self) -> None:
            super().__init__(llm.name)

        def load_model(self) -> Any:
            return llm

        def generate(self, prompt: str, schema: type[BaseModel] | None = None) -> Any:
            call = PromptCall("judge", "You are an impartial evaluator.", prompt)
            return llm.complete_json(call, schema) if schema else llm.complete(call)

        async def a_generate(self, prompt: str, schema: type[BaseModel] | None = None) -> Any:
            return self.generate(prompt, schema)

        def get_model_name(self) -> str:
            return llm.name

    judge = Judge()
    metrics = {
        name: metric(model=judge, async_mode=False, include_reason=False)
        for name, metric in zip(
            METRICS,
            (
                ContextualPrecisionMetric,
                ContextualRecallMetric,
                FaithfulnessMetric,
                AnswerRelevancyMetric,
            ),
            strict=True,
        )
    }

    def measure(result: QuestionResult) -> dict[str, float]:
        case = LLMTestCase(
            input=result.question,
            actual_output=result.answer,
            expected_output=result.expected_output,
            retrieval_context=[*(result.context or ["(nothing was retrieved)"])],
        )
        return {
            name: float(metric.measure(case, _show_indicator=False))
            for name, metric in metrics.items()
        }

    return measure


def save_report(report: EvaluationReport, path: Path) -> None:
    rows = {"averages": report.averages(), "results": [r.model_dump() for r in report.results]}
    path.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
