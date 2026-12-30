"""Configuration file (Section 3.1 of the paper)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, ValidationError

from martialis.errors import ConfigError


class _Section(BaseModel):
    # A misspelt option is an error, not a silently ignored line.
    model_config = ConfigDict(extra="forbid")


class DomainSettings(_Section):
    description: str = "general knowledge"
    language: str = "the language of the request"
    instructions: str = ""


class PathSettings(_Section):
    documents: Path = Path("documents")
    ontology: Path | None = None
    state: Path = Path(".martialis")


class LLMSettings(_Section):
    provider: Literal["openai", "openai_compatible", "demo"] = "openai"
    model: str = "gpt-6-luna"
    base_url: str | None = None
    api_key_env: str = "OPENAI_API_KEY"
    temperature: float | None = None
    reasoning_effort: str | None = "low"
    timeout: float = 180.0
    max_retries: int = 3


class EmbeddingSettings(_Section):
    provider: Literal["openai", "openai_compatible", "hashing"] = "openai"
    model: str = "text-embedding-3-small"
    base_url: str | None = None
    api_key_env: str = "OPENAI_API_KEY"


class ExtractionSettings(_Section):
    chunk_size: int = Field(default=800, ge=64)
    chunk_overlap: int = Field(default=80, ge=0)
    distill: bool = True
    guide_with_ontology: bool = True
    match_threshold: float = Field(default=0.9, ge=0.0, le=1.0)
    identity_labels: list[str] = ["Person", "Organization", "Company"]
    workers: int = Field(default=4, ge=1)


class RetrievalSettings(_Section):
    top_k: int = Field(default=5, ge=1)
    max_facts: int = Field(default=80, ge=1)
    hops: int = Field(default=2, ge=1, le=4)
    cypher_attempts: int = Field(default=3, ge=0)
    max_iterations: int = Field(default=3, ge=1)


class ValidationSettings(_Section):
    min_score: float = Field(default=0.7, ge=0.0, le=1.0)
    max_revisions: int = Field(default=2, ge=0)
    scope: Literal["ontology", "task"] = "ontology"
    max_passages: int = Field(default=12, ge=1)


class Settings(_Section):
    """All the options. Every section has working defaults."""

    domain: DomainSettings = DomainSettings()
    paths: PathSettings = PathSettings()
    llm: LLMSettings = LLMSettings()
    embedding: EmbeddingSettings = EmbeddingSettings()
    extraction: ExtractionSettings = ExtractionSettings()
    retrieval: RetrievalSettings = RetrievalSettings()
    validation: ValidationSettings = ValidationSettings()

    _root: Path = PrivateAttr(default_factory=Path.cwd)

    @classmethod
    def load(cls, path: str | Path, **overrides: Any) -> Settings:
        """Read a YAML file. Relative paths are resolved against the folder of the file."""
        path = Path(path).resolve()
        if not path.is_file():
            raise ConfigError(f"Configuration file not found: {path}")
        load_dotenv(path.parent / ".env")
        load_dotenv()
        try:
            data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
            if not isinstance(data, dict):
                raise ConfigError(f"{path.name}: expected a mapping of sections")
            settings = cls.model_validate({**data, **overrides})
        except yaml.YAMLError as error:
            raise ConfigError(f"{path.name} is not valid YAML: {error}") from error
        except ValidationError as error:
            problems = "\n".join(
                f"  {'.'.join(map(str, e['loc']))}: {e['msg']}" for e in error.errors()
            )
            raise ConfigError(f"{path.name} has invalid options:\n{problems}") from error
        settings._root = path.parent
        return settings

    def resolve(self, path: Path) -> Path:
        path = path.expanduser()
        return path if path.is_absolute() else self._root / path

    @property
    def documents_dir(self) -> Path:
        return self.resolve(self.paths.documents)

    @property
    def ontology_path(self) -> Path | None:
        return self.resolve(self.paths.ontology) if self.paths.ontology else None

    @property
    def state_dir(self) -> Path:
        return self.resolve(self.paths.state)
