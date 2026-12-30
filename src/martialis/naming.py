"""Name normalisation.

Ontologies write ``hasSupplier``, property graphs write ``HAS_SUPPLIER`` and language models write
either.
Everything that compares names goes through :func:`canonical`.
"""

from __future__ import annotations

import re
import unicodedata

_CAMEL = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
_NON_WORD = re.compile(r"[\W_]+", re.UNICODE)


def _tokens(name: str) -> list[str]:
    return [t for t in _NON_WORD.sub(" ", _CAMEL.sub(" ", name)).split() if t]


def canonical(name: str) -> str:
    """``hasSupplier``, ``HAS_SUPPLIER`` and ``has supplier`` all become ``has_supplier``."""
    return "_".join(t.lower() for t in _tokens(name))


def label_case(name: str) -> str:
    """Node label style: ``payment term`` becomes ``PaymentTerm``."""
    return "".join(t[0].upper() + (t[1:].lower() if t.isupper() else t[1:]) for t in _tokens(name))


def relation_case(name: str) -> str:
    """Relationship type style: ``hasSupplier`` becomes ``HAS_SUPPLIER``."""
    return canonical(name).upper()


def normalise(text: str) -> str:
    """Normalise an entity name for comparison: case, accents and punctuation are ignored."""
    text = unicodedata.normalize("NFKD", text)
    text = "".join(c for c in text if not unicodedata.combining(c))
    return " ".join(_NON_WORD.sub(" ", text).lower().split())


def digits(text: str) -> tuple[str, ...]:
    """Numbers in a name. ``CTR-2024-001`` and ``CTR-2024-008`` must never be merged."""
    return tuple(re.findall(r"\d+", text))
