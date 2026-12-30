import json
import re
import subprocess
from pathlib import Path

import pytest
from typer.testing import CliRunner

from martialis.cli import app
from martialis.evaluation import QuestionResult, _deepeval_metrics
from martialis.llm import LLM

run = CliRunner().invoke


@pytest.fixture
def config(tmp_path: Path) -> str:
    assert run(app, ["init", str(tmp_path / "p"), "--example", "maintenance"]).exit_code == 0
    return str(tmp_path / "p" / "martialis.yaml")


def test_commands(config: str, tmp_path: Path) -> None:
    assert "36 entities" in run(app, ["build", "-c", config]).output
    answer = run(app, ["ask", "-c", config, "Which machine does WO-3108 concern?", "--details"])
    assert "Hydraulic press P2" in answer.output and "MATCH" in answer.output
    text = tmp_path / "report.md"
    assert (
        run(app, ["ask", "-c", config, "Write a report on WO-3108", "-o", str(text)]).exit_code == 0
    )
    assert "Ontology score 1.00" in run(app, ["validate", str(text), "-c", config]).output
    as_json = run(app, ["ask", "-c", config, "Which machine does WO-3108 concern?", "--json"])
    assert json.loads(as_json.stdout)["verified"]
    for fmt in ("ttl", "json", "dot", "cypher"):
        assert (
            run(app, ["export", str(tmp_path / f"g.{fmt}"), "-c", config, "-f", fmt]).exit_code == 0
        )
    draft = tmp_path / "draft.ttl"
    assert run(app, ["draft-ontology", str(draft), "-c", config]).exit_code == 0 and draft.is_file()
    assert run(app, ["check", "-c", config]).exit_code == 0


def test_errors_are_short(tmp_path: Path) -> None:
    result = run(app, ["ask", "-c", str(tmp_path / "none.yaml"), "x"])
    assert result.exit_code == 1 and "Traceback" not in result.output
    assert run(app, ["init", str(tmp_path / "q"), "--example", "nope"]).exit_code == 1


def test_metrics_of_the_paper() -> None:
    pytest.importorskip("deepeval")

    class Judge(LLM):
        """Says yes to everything, in the form that each metric asks for."""

        name = "judge"

        def complete(self, call, schema=None):
            fields = schema.model_json_schema()["properties"]
            verdicts = [{"verdict": "yes", "reason": "ok"}] * 2
            values = {
                "verdicts": verdicts,
                "truths": ["a"],
                "claims": ["a"],
                "statements": ["a"],
                "reason": "ok",
            }
            return json.dumps({k: values[k] for k in fields})

    result = QuestionResult(question="q", expected_output="a", answer="a", context=["a", "b"])
    scores = _deepeval_metrics(Judge())(result)
    assert set(scores) == {
        "contextual_precision",
        "contextual_recall",
        "faithfulness",
        "answer_relevancy",
    }
    assert all(v == 1.0 for v in scores.values())


def test_no_keys_in_the_repository() -> None:
    root = Path(__file__).parents[1]
    listing = subprocess.run(
        ["git", "ls-files"], cwd=root, capture_output=True, text=True, check=False
    )
    pattern = re.compile(rb"sk-[A-Za-z0-9_-]{20,}|llx-[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16}")
    found = [
        name for name in listing.stdout.splitlines()
        if (root / name).is_file() and pattern.search((root / name).read_bytes())
    ]  # fmt: skip
    assert not found
