"""Command line interface."""

from __future__ import annotations

import logging
import threading
import webbrowser
from collections.abc import Iterator
from contextlib import contextmanager
from enum import StrEnum
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.logging import RichHandler
from rich.markup import escape
from rich.progress import Progress
from rich.table import Table

from martialis.errors import MartialisError
from martialis.pipeline import BuildReport, Martialis
from martialis.project import CONFIG_NAME, create_project
from martialis.schemas import Answer, GeneratedText, Task, ValidationReport

app = typer.Typer(
    help="MARTIALIS: Knowledge Graph-based Retrieval Augmented Generation.",
    no_args_is_help=True,
    add_completion=False,
    pretty_exceptions_enable=False,
)
out = Console()
err = Console(stderr=True)

ConfigOption = Annotated[Path, typer.Option("--config", "-c", help="Configuration file.")]
DEFAULT = Path(CONFIG_NAME)


class ExportFormat(StrEnum):
    TURTLE = "ttl"
    JSON = "json"
    DOT = "dot"
    CYPHER = "cypher"


@app.callback()
def _setup(verbose: Annotated[bool, typer.Option("--verbose", "-v")] = False) -> None:
    handler = RichHandler(console=err, show_time=False, show_path=False)
    logging.basicConfig(level=logging.WARNING, format="%(message)s", handlers=[handler])
    logging.getLogger("martialis").setLevel(logging.DEBUG if verbose else logging.INFO)


@contextmanager
def _framework(config: Path) -> Iterator[Martialis]:
    """Expected errors are shown as a message, not as a traceback."""
    framework = None
    try:
        framework = Martialis.from_config(config)
        yield framework
    except MartialisError as error:
        err.print(f"[bold red]Error:[/] {escape(str(error))}")
        raise typer.Exit(1) from error
    finally:
        if framework:
            framework.close()


def _build(framework: Martialis, rebuild: bool = False) -> BuildReport:
    with Progress(console=err, transient=True) as bar:
        task = bar.add_task("Reading documents", total=None)

        def progress(document: str, done: int, total: int) -> None:
            bar.update(task, completed=done, total=total, description=escape(document))

        report = framework.build(rebuild=rebuild, progress=progress)
    for name, reason in report.failed.items():
        err.print(f"[red]Not processed:[/] {escape(name)}: {escape(reason)}")
    return report


@app.command()
def init(
    folder: Annotated[Path, typer.Argument(help="Folder of the new project.")],
    example: Annotated[
        str | None, typer.Option(help="Start from an example: contracts or maintenance.")
    ] = None,
) -> None:
    """Create a project with a commented configuration file."""
    try:
        config = create_project(folder, example)
    except MartialisError as error:
        err.print(f"[bold red]Error:[/] {escape(str(error))}")
        raise typer.Exit(1) from error
    out.print(f"Project created in {escape(str(folder))}")
    out.print(f"Open it with: martialis ui -c {escape(str(config))}", highlight=False)


@app.command()
def check(config: ConfigOption = DEFAULT) -> None:
    """Check the configuration and the connection to the models."""
    from martialis.prompts import PROMPTS

    with _framework(config) as m:
        failed = False

        def try_step(name: str, step: object) -> None:
            nonlocal failed
            try:
                out.print(f"[green]ok[/]      {name}: {escape(str(step()))}")  # type: ignore[operator]
            except Exception as error:  # every problem has to be reported here
                failed = True
                out.print(f"[red]failed[/]  {name}: {escape(str(error))}")

        def model() -> str:
            route = PROMPTS["route"].render(request="Which documents mention a contract?")
            return f"{m.llm.name} replied: {m.llm.complete(route)[:60]}"

        def ontology() -> str:
            o = m.ontology
            return f"{len(o.classes)} classes, {len(o.properties)} properties" if o else "not set"

        try_step("ontology", ontology)
        try_step("language model", model)
        try_step(
            "embeddings",
            lambda: f"{m.embedder.name}, {m.embedder.embed(['test']).shape[1]} dimensions",
        )
        try_step("Knowledge Graph", lambda: f"{len(m.graph)} entities")
        if failed:
            raise typer.Exit(1)


@app.command()
def build(
    config: ConfigOption = DEFAULT,
    rebuild: Annotated[bool, typer.Option(help="Process every document again.")] = False,
) -> None:
    """Preliminary step: index the documents and build the Domain Knowledge Graph."""
    with _framework(config) as m:
        report = _build(m, rebuild)
        table = Table("Documents", "", show_header=False, box=None)
        for name in ("added", "updated", "removed", "unchanged", "failed"):
            table.add_row(name, str(len(getattr(report, name))))
        out.print(table)
        out.print(
            f"Domain Knowledge Graph: {report.entities} entities, {report.relations} relations"
        )
        if report.failed:
            raise typer.Exit(1)


@app.command()
def ask(
    request: Annotated[str, typer.Argument(help="A question, or the description of a text.")],
    config: ConfigOption = DEFAULT,
    task: Annotated[Task | None, typer.Option(help="Skip the automatic routing.")] = None,
    details: Annotated[
        bool, typer.Option("--details", "-d", help="Show how it was obtained.")
    ] = False,
    output: Annotated[Path | None, typer.Option("--output", "-o", help="Save the text.")] = None,
    as_json: Annotated[bool, typer.Option("--json", help="Print the complete result.")] = False,
) -> None:
    """Answer a question or generate a text."""
    with _framework(config) as m:
        _build(m)
        with err.status("Working"):
            result = m.ask(request, task, build=False)
        if output:
            output.write_text(result.text + "\n", encoding="utf-8")
        if as_json:
            typer.echo(result.model_dump_json(indent=2))
            return
        out.print(escape(result.text), highlight=False)
        out.print()
        if isinstance(result, GeneratedText):
            _show_validation(result.validation, details)
            if details and len(result.scores) > 1:
                out.print(f"Scores of the versions: {', '.join(f'{s:.2f}' for s in result.scores)}")
        else:
            _show_answer(result, details)


def _show_answer(answer: Answer, details: bool) -> None:
    sources = sorted({p.document_id for p in answer.evidence.passages})
    if answer.verified:
        out.print("[green]Every statement is supported by the evidence.[/]")
    else:
        out.print("[yellow]Some statements could not be verified:[/]")
        for claim in answer.claims:
            if not claim.supported:
                out.print(f"  - {escape(claim.claim)}")
    out.print(f"[dim]Documents consulted: {escape(', '.join(sources) or 'none')}[/]")
    if details:
        for trace in answer.cypher:
            out.print(f"\n[bold]Cypher[/] {escape(trace.query)}", highlight=False)
            out.print(f"  {escape(trace.error) or f'{len(trace.rows)} rows'}", highlight=False)
        out.print(f"\n[bold]Reasoning[/] {escape(answer.reasoning)}", highlight=False)
        out.print("\n[bold]Facts of the Domain Knowledge Graph[/]")
        for fact in answer.evidence.facts:
            out.print(f"  {escape(fact)}", highlight=False)


def _show_validation(report: ValidationReport, details: bool) -> None:
    out.print(
        f"Ontology score {report.score:.2f} "
        f"(classes {report.entity_score:.2f}, properties {report.relation_score:.2f})",
        highlight=False,
    )
    if report.missing:
        out.print(f"[yellow]Not found in the text:[/] {escape(', '.join(report.missing))}")
    if report.shacl_conforms is not None:
        out.print(
            "SHACL shapes: " + ("satisfied" if report.shacl_conforms else "[yellow]violated[/]")
        )
        for violation in report.shacl_violations:
            out.print(f"  - {escape(violation)}")
    if details:
        out.print("\n[bold]Knowledge Graph of the text[/]")
        for fact in report.graph.facts():
            out.print(f"  {escape(fact)}", highlight=False)


@app.command()
def validate(
    text: Annotated[Path, typer.Argument(help="Text to check (any supported format).")],
    config: ConfigOption = DEFAULT,
    details: Annotated[bool, typer.Option("--details", "-d")] = False,
) -> None:
    """Score an existing text against the ontology."""
    from martialis.documents import read_document

    if not text.is_file():
        err.print(f"[red]Error:[/] {escape(str(text))} not found")
        raise typer.Exit(1)
    with _framework(config) as m:
        _show_validation(m.validate(read_document(text).text), details)


@app.command()
def export(
    output: Annotated[Path, typer.Argument(help="File to write.")],
    config: ConfigOption = DEFAULT,
    fmt: Annotated[ExportFormat, typer.Option("--format", "-f")] = ExportFormat.TURTLE,
) -> None:
    """Export the Domain Knowledge Graph."""
    from martialis.export import to_cypher, to_dot
    from martialis.ontology import Ontology

    with _framework(config) as m:
        graph = m.graph
        if fmt is ExportFormat.JSON:
            text = graph.model_dump_json(indent=2)
        elif fmt is ExportFormat.DOT:
            text = to_dot(graph)
        elif fmt is ExportFormat.CYPHER:
            text = to_cypher(graph)
        else:
            if not graph.entities:
                err.print(
                    "[red]Error:[/] the Domain Knowledge Graph is empty. Run: martialis build"
                )
                raise typer.Exit(1)
            ontology = m.ontology or Ontology.from_graph(graph)
            text = ontology.to_rdf(graph).serialize(format="turtle")
        output.write_text(text, encoding="utf-8")
        out.print(f"{len(graph.entities)} entities written to {escape(str(output))}")


@app.command("draft-ontology")
def draft(
    output: Annotated[Path, typer.Argument(help="Turtle file to write.")] = Path("draft.ttl"),
    config: ConfigOption = DEFAULT,
) -> None:
    """Draft an ontology from the Domain Knowledge Graph. Review it before using it."""
    from martialis.ontology import draft_ontology

    with _framework(config) as m:
        _build(m)
        graph = m.graph
        if not graph.entities:
            err.print("[red]Error:[/] the Domain Knowledge Graph is empty")
            raise typer.Exit(1)
        output.write_text(draft_ontology(graph), encoding="utf-8")
        out.print(f"Draft written to {escape(str(output))}. Review it before using it.")


@app.command()
def evaluate(
    questions: Annotated[Path, typer.Argument(help="JSONL file with questions and answers.")],
    config: ConfigOption = DEFAULT,
    deepeval: Annotated[bool, typer.Option(help="Compute the metrics of the paper.")] = False,
    limit: Annotated[int | None, typer.Option(help="Use only the first questions.")] = None,
    output: Annotated[Path, typer.Option("--output", "-o")] = Path("evaluation.json"),
) -> None:
    """Run a set of questions and measure the answers."""
    from martialis import evaluation

    with _framework(config) as m:
        items = evaluation.load_questions(questions)[:limit]
        with Progress(console=err, transient=True) as bar:
            task = bar.add_task("Questions", total=len(items))
            report = evaluation.evaluate(
                m, items, deepeval, lambda done, _: bar.update(task, completed=done)
            )
        evaluation.save_report(report, output)
        table = Table("Metric", "Average")
        for name, value in report.averages().items():
            table.add_row(name.replace("_", " "), f"{value:.2%}")
        out.print(table)
        errors = sum(bool(r.error) for r in report.results)
        out.print(f"{len(items)} questions, {errors} errors. Details in {escape(str(output))}")
        if errors:
            raise typer.Exit(1)


@app.command()
def ui(
    config: ConfigOption = DEFAULT,
    port: Annotated[int, typer.Option(help="Local port.")] = 8765,
    host: Annotated[str, typer.Option(help="Address to listen on.")] = "127.0.0.1",
    browser: Annotated[bool, typer.Option(help="Open the browser.")] = True,
) -> None:
    """Open the web interface. A new project is created if there is none."""
    import uvicorn

    from martialis.server import create_app

    try:
        if not config.exists():
            create_project(config.parent)
            if config.name != CONFIG_NAME:
                (config.parent / CONFIG_NAME).rename(config)
            out.print(f"New project created in {escape(str(config.parent.resolve()))}")
        local = host in ("127.0.0.1", "localhost")
        application = create_app(config, local_only=local)
    except MartialisError as error:
        err.print(f"[bold red]Error:[/] {escape(str(error))}")
        raise typer.Exit(1) from error
    if not local:
        err.print(
            "[yellow]The interface has no login: anyone who reaches this address can use it.[/]"
        )
    address = f"http://localhost:{port}"
    out.print(f"MARTIALIS is running at {address}. Press Ctrl+C to stop.")
    if browser:
        threading.Timer(1.0, webbrowser.open, [address]).start()
    uvicorn.run(application, host=host, port=port, log_level="warning")


if __name__ == "__main__":
    app()
