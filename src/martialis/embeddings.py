"""Embedding models."""

from __future__ import annotations

import hashlib
from abc import ABC, abstractmethod
from functools import lru_cache

import numpy as np
import openai

from martialis.config import EmbeddingSettings
from martialis.errors import ConfigError, LLMError
from martialis.llm import _reason, api_key
from martialis.naming import normalise


class Embedder(ABC):
    """Turns texts into vectors, one row for each text."""

    name: str = "embedder"

    @abstractmethod
    def embed(self, texts: list[str]) -> np.ndarray: ...


class HashingEmbedder(Embedder):
    """Lexical vectors computed locally from words and character trigrams.

    No download and no key. They match spelling, not meaning: use them to try the framework, and a
    neural model for real work.
    """

    name = "hashing"
    dimensions = 512

    def embed(self, texts: list[str]) -> np.ndarray:
        return np.stack([self._vector(t) for t in texts]) if texts else np.zeros((0, 512))

    def _vector(self, text: str) -> np.ndarray:
        vector = np.zeros(self.dimensions, dtype=np.float32)
        for word in normalise(text).split():
            for index, weight in _features(word, self.dimensions):
                vector[index] += weight
        return vector / max(float(np.linalg.norm(vector)), 1e-12)


@lru_cache(maxsize=50_000)
def _features(word: str, dimensions: int) -> list[tuple[int, float]]:
    padded = f"#{word}#"
    grams = [(word, 1.0), *((padded[i : i + 3], 0.4) for i in range(len(padded) - 2))]
    features = []
    for gram, weight in grams:
        value = int.from_bytes(hashlib.blake2b(gram.encode(), digest_size=8).digest())
        features.append((value % dimensions, weight if value >> 63 else -weight))
    return features


class OpenAIEmbedder(Embedder):
    """Any server with the OpenAI embeddings API."""

    batch = 96

    def __init__(self, settings: EmbeddingSettings, client: openai.OpenAI | None = None) -> None:
        self.name = settings.model
        self.client = client or openai.OpenAI(
            api_key=api_key(settings.api_key_env, settings.base_url),
            base_url=settings.base_url or "https://api.openai.com/v1",
            timeout=120.0,
            max_retries=5,
        )

    def embed(self, texts: list[str]) -> np.ndarray:
        rows: list[list[float]] = []
        try:
            for start in range(0, len(texts), self.batch):
                part = [t.replace("\0", " ") or " " for t in texts[start : start + self.batch]]
                reply = self.client.embeddings.create(
                    model=self.name, input=part, encoding_format="float"
                )
                rows += [d.embedding for d in sorted(reply.data, key=lambda d: d.index)]
        except openai.OpenAIError as error:
            raise LLMError(f"Embeddings with {self.name} failed: {_reason(error)}") from error
        if len(rows) != len(texts):
            raise LLMError(f"{self.name} returned {len(rows)} vectors for {len(texts)} texts")
        return np.array(rows, dtype=np.float32)


def cosine(rows: np.ndarray, vector: np.ndarray) -> np.ndarray:
    """Similarity of each row with a vector."""
    norms = np.linalg.norm(rows, axis=1) * float(np.linalg.norm(vector))
    return np.asarray(rows @ vector / np.maximum(norms, 1e-12))


def build_embedder(settings: EmbeddingSettings) -> Embedder:
    if settings.provider == "hashing":
        return HashingEmbedder()
    if settings.provider == "openai_compatible" and not settings.base_url:
        raise ConfigError(
            "'embedding.base_url' is required with 'embedding.provider: openai_compatible'"
        )
    return OpenAIEmbedder(settings)
