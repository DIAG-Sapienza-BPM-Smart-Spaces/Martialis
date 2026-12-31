from __future__ import annotations

from collections.abc import Callable

import pytest

from conftest import ScriptedLLM
from martialis import Martialis, Settings, Task
from martialis.errors import ConfigError, LLMError, OntologyError
from martialis.evaluation import evaluate, load_questions
from martialis.project import EXAMPLES, create_project, update_config

Example = Callable[[str], Martialis]


@pytest.mark.parametrize("name", EXAMPLES)
def test_examples_answer_their_questions(example: Example, name: str) -> None:
    m = example(name)
    questions = load_questions(m.settings.state_dir.parent / "questions.jsonl")
    report = evaluate(m, questions)
    wrong = [
        r.question
        for r in report.results
        if r.error or not r.verified or r.item_recall not in (None, 1)
    ]
    assert not wrong and len(questions) > 30
    for r in report.results:
        if not r.expected_items:
            assert "do not report" in r.answer


def test_text_generation(example: Example) -> None:
    result = example("contracts").ask("Write a report on the penalties of CTR-2024-001")
    assert result.task is Task.TEXT_GENERATION
    assert result.scores[0] < 0.7 < result.scores[-1] and result.validation.shacl_conforms
    assert "Officine Valmarina" in result.text and "Teleria" not in result.text


def test_unknown_subject_is_not_replaced_by_another(example: Example) -> None:
    assert "do not report" in example("contracts").ask("Who is the supplier of CTR-2099-999?").text


def test_build_is_incremental(example: Example) -> None:
    m = example("maintenance")
    folder = m.settings.documents_dir
    first = m.build()
    before = m.graph
    assert len(first.added) == 5 and m.build().unchanged == first.added

    file = folder / "wo-3101.txt"
    original = file.read_text()
    file.write_text(original.replace("6 hours", "9 hours"))
    assert m.build().updated == ["wo-3101.txt"]
    assert "9 hours" in m.ask("How long was the downtime in WO-3101?").text
    file.unlink()
    assert m.build().removed == ["wo-3101.txt"]
    assert "do not report" in m.ask("How long was the downtime in WO-3101?").text
    file.write_text(original)
    m.build()
    assert m.graph.facts() == before.facts()


def test_a_bad_file_does_not_stop_the_others(example: Example) -> None:
    m = example("contracts")
    (m.settings.documents_dir / "empty.txt").write_text(" ")
    report = m.build()
    assert len(report.added) == 5 and list(report.failed) == ["empty.txt"]


def test_an_unexpected_error_does_not_stop_the_others(example: Example, monkeypatch) -> None:
    m = example("contracts")
    extract = m.extractor.extract

    def fragile(document):
        if document.id == "supply_valmarina.txt":
            raise TypeError("surprise")
        return extract(document)

    monkeypatch.setattr(m.extractor, "extract", fragile)
    report = m.build()
    assert len(report.added) == 4
    assert report.failed == {"supply_valmarina.txt": "TypeError: surprise"}


def test_rebuild_uses_the_cache(tmp_path) -> None:
    config = create_project(tmp_path / "p")
    (tmp_path / "p/documents/a.txt").write_text("Acme sells pumps.")
    update_config(config, {"embedding": {"provider": "hashing"}})
    llm = ScriptedLLM(
        distill="Acme sells pumps.",
        extract_entities={"entities": [{"name": "Acme", "label": "Company"}]},
        extract_relations={"relations": []},
    )
    m = Martialis.from_config(config, llm=llm)
    assert m.build().entities == 1
    calls = len(llm.calls)
    assert m.build(rebuild=True).entities == 1 and len(llm.calls) == calls


def test_changed_options_are_noticed(tmp_path) -> None:
    config = create_project(tmp_path / "p", "contracts")
    m = Martialis.from_config(config)
    m.build()
    assert not m.outdated
    m.close()
    update_config(config, {"domain": {"description": "something else"}})
    m = Martialis.from_config(config)
    assert m.outdated and m.build().outdated
    m.build(rebuild=True)
    assert not m.outdated
    m.close()
    update_config(config, {"extraction": {"chunk_size": 100}})
    with pytest.raises(ConfigError, match="rebuild"):
        Martialis.from_config(config).build()


def test_without_ontology(tmp_path) -> None:
    config = create_project(tmp_path / "p")
    update_config(config, {"llm": {"provider": "demo"}, "embedding": {"provider": "hashing"}})
    m = Martialis.from_config(config)
    (tmp_path / "p/documents/a.txt").write_text("Anything")
    assert "do not report" in m.ask("What?", Task.QUESTION_ANSWERING).text
    with pytest.raises(OntologyError, match="ontology"):
        m.ask("Write", Task.TEXT_GENERATION)


def test_missing_key_is_explained(tmp_path, monkeypatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    m = Martialis.from_config(create_project(tmp_path / "p"))
    (tmp_path / "p/documents/a.txt").write_text("Anything")
    with pytest.raises(ConfigError, match="OPENAI_API_KEY"):
        m.ask("What?")


def test_configuration_mistakes_are_explained(tmp_path) -> None:
    file = tmp_path / "m.yaml"
    file.write_text("retrieval: {top_kk: 3}")
    with pytest.raises(ConfigError, match="top_kk"):
        Settings.load(file)
    config = create_project(tmp_path / "p")
    before = config.read_text()
    with pytest.raises(ConfigError):
        update_config(config, {"validation": {"min_score": 7}})
    assert config.read_text() == before


def test_template_shows_the_real_defaults(tmp_path) -> None:
    loaded = Settings.load(create_project(tmp_path / "p")).model_dump()
    expected = Settings().model_dump()
    expected["paths"]["ontology"] = loaded["paths"]["ontology"]
    assert loaded == expected


def test_failing_model_is_reported_for_each_document(example: Example) -> None:
    m = example("contracts")

    class Broken(ScriptedLLM):
        def complete(self, call, schema=None):
            raise LLMError("quota exceeded")

    m._llm = Broken()
    report = m.build()
    assert len(report.failed) == 5 and "quota" in report.failed["supply_valmarina.txt"]
