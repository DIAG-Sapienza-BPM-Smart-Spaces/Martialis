"""Exceptions raised by MARTIALIS. All of them carry a message meant for the end user."""


class MartialisError(Exception):
    """Base class of every error raised on purpose by the framework."""


class ConfigError(MartialisError):
    """The configuration file is missing, malformed or inconsistent."""


class DocumentError(MartialisError):
    """A document cannot be read or contains no text."""


class LLMError(MartialisError):
    """The language model failed or returned something unusable."""


class CypherError(MartialisError):
    """A Cypher query was refused or failed."""


class GraphDatabaseError(MartialisError):
    """The embedded graph database cannot start on this computer."""


class OntologyError(MartialisError):
    """The ontology is missing or cannot be parsed."""
