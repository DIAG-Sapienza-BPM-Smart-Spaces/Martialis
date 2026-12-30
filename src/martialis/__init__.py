"""MARTIALIS: Knowledge Graph-based Retrieval Augmented Generation."""

from martialis.config import Settings
from martialis.embeddings import Embedder
from martialis.llm import LLM
from martialis.pipeline import BuildReport, Martialis
from martialis.schemas import (
    Answer,
    Document,
    Entity,
    GeneratedText,
    KnowledgeGraph,
    Relation,
    Task,
    ValidationReport,
)

__version__ = "1.0.0"

__all__ = [
    "LLM",
    "Answer",
    "BuildReport",
    "Document",
    "Embedder",
    "Entity",
    "GeneratedText",
    "KnowledgeGraph",
    "Martialis",
    "Relation",
    "Settings",
    "Task",
    "ValidationReport",
    "__version__",
]
