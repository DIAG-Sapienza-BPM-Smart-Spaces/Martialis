"""Language model access.

The modules only depend on :class:`LLM`. The default implementation speaks the OpenAI API, which is
also the API of Ollama, vLLM, LM Studio and of most providers.
"""

from __future__ import annotations

import copy
import hashlib
import json
import logging
import os
import re
from abc import ABC, abstractmethod
from dataclasses import replace
from typing import Any, Protocol, TypeVar

import openai
from pydantic import BaseModel, ValidationError

from martialis.config import LLMSettings
from martialis.errors import ConfigError, LLMError
from martialis.prompts import PromptCall

logger = logging.getLogger(__name__)
T = TypeVar("T", bound=BaseModel)
_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)
_THINKING = re.compile(r"<think>.*?</think>", re.DOTALL)


def parse_json(text: str) -> Any:
    """Read the JSON object of a reply, tolerating code fences and text around it."""
    decoder = json.JSONDecoder()
    for candidate in [text, *_FENCE.findall(text)]:
        for match in re.finditer(r"\{", candidate):
            try:
                return decoder.raw_decode(candidate, match.start())[0]
            except json.JSONDecodeError:
                continue
    raise ValueError("no JSON object found in the reply")


def strict_schema(model: type[BaseModel]) -> dict[str, Any]:
    """JSON schema in the form required by structured outputs."""

    def tighten(node: Any) -> Any:
        if isinstance(node, dict):
            node.pop("default", None)
            node.pop("title", None) if isinstance(node.get("title"), str) else None
            if node.get("type") == "object" and "properties" in node:
                node["additionalProperties"] = False
                node["required"] = list(node["properties"])
            for value in node.values():
                tighten(value)
        elif isinstance(node, list):
            for value in node:
                tighten(value)
        return node

    return tighten(copy.deepcopy(model.model_json_schema()))


class LLM(ABC):
    """What a language model must be able to do to run MARTIALIS."""

    name: str = "llm"
    json_attempts: int = 3

    @abstractmethod
    def complete(self, call: PromptCall, schema: type[BaseModel] | None = None) -> str:
        """Return the reply to a prompt. ``schema`` describes the JSON expected, if any."""

    def complete_json(self, call: PromptCall, schema: type[T]) -> T:
        """Return the reply as ``schema``. An invalid reply is sent back with its error."""
        attempt, problem = call, ""
        for _ in range(self.json_attempts):
            reply = self.complete(attempt, schema)
            try:
                return schema.model_validate(parse_json(reply))
            except (ValueError, ValidationError) as error:
                problem = str(error)
                attempt = replace(
                    call,
                    user=f"{call.user}\n\nYour previous reply was not valid: {problem}\n"
                    f"Previous reply:\n{reply[:2000]}\n\nReply again with valid JSON only.",
                )
        raise LLMError(
            f"{self.name} did not return valid JSON for the step '{call.name}' after "
            f"{self.json_attempts} attempts: {problem}"
        )


class OpenAILLM(LLM):
    """Any server with the OpenAI chat completions API.

    Servers and models differ in the options they accept. An option that is refused is dropped for
    the following requests, so the same configuration works everywhere.
    """

    def __init__(self, settings: LLMSettings, client: openai.OpenAI | None = None) -> None:
        self.settings = settings
        self.name = settings.model
        self.client = client or connect(
            api_key(settings.api_key_env, settings.base_url),
            settings.base_url,
            settings.timeout,
            settings.max_retries,
        )
        self.options: dict[str, Any] = {
            name: value
            for name, value in (
                ("temperature", settings.temperature),
                ("reasoning_effort", settings.reasoning_effort),
            )
            if value is not None
        }
        self.structured = True

    def complete(self, call: PromptCall, schema: type[BaseModel] | None = None) -> str:
        messages = [
            {"role": "system", "content": call.system},
            {"role": "user", "content": call.user},
        ]
        while True:
            options = dict(self.options)
            structured = schema is not None and self.structured
            if structured and schema is not None:
                options["response_format"] = {
                    "type": "json_schema",
                    "json_schema": {
                        "name": re.sub(r"\W", "", schema.__name__).lstrip("_") or "reply",
                        "schema": strict_schema(schema),
                        "strict": True,
                    },
                }
            try:
                response = self.client.chat.completions.create(
                    model=self.settings.model,
                    messages=messages,  # type: ignore[arg-type]
                    **options,
                )
            except openai.BadRequestError as error:
                if self._drop_refused_option(str(error), structured):
                    continue
                raise LLMError(f"{self.name} refused the request: {_reason(error)}") from error
            except openai.OpenAIError as error:
                raise LLMError(f"Call to {self.name} failed: {_reason(error)}") from error
            choice = response.choices[0] if response.choices else None
            text = _THINKING.sub("", (choice and choice.message.content) or "").strip()
            if not text:
                why = getattr(choice, "finish_reason", None) or "no reason given"
                raise LLMError(f"{self.name} returned an empty reply ({why})")
            return text

    def _drop_refused_option(self, message: str, structured: bool) -> bool:
        for name in list(self.options):
            if name in message:
                logger.info("%s does not accept %s: the option is not used", self.name, name)
                self.options.pop(name, None)
                return True
        if structured and re.search(
            r"response_format|json_schema|schema|structured", message, re.I
        ):
            logger.info("%s has no structured outputs: JSON is asked in the prompt", self.name)
            self.structured = False
            return True
        return False


def _reason(error: openai.OpenAIError) -> str:
    if isinstance(error, openai.AuthenticationError):
        return "the API key is not valid"
    if isinstance(error, openai.APITimeoutError):
        return "no reply in time"
    if isinstance(error, openai.APIConnectionError):
        return f"the server cannot be reached ({error.__cause__ or error})"
    return str(getattr(error, "message", error))


def connect(key: str, base_url: str | None, timeout: float, max_retries: int) -> openai.OpenAI:
    """Client for OpenAI or for a compatible server."""
    return openai.OpenAI(
        api_key=key,
        # Always given: the SDK would otherwise read OPENAI_BASE_URL and send data elsewhere.
        base_url=base_url or "https://api.openai.com/v1",
        timeout=timeout,
        max_retries=max_retries,
        # Brotli would be used too if its package is installed, but old versions of it, such as
        # those that come with Anaconda, make every request fail.
        default_headers={"Accept-Encoding": "gzip, deflate"},
    )


def api_key(variable: str, base_url: str | None) -> str:
    if key := os.getenv(variable, "").strip():
        return key
    if base_url:  # local servers do not check the key
        return "not-needed"
    raise ConfigError(
        f"No API key: the environment variable {variable} is not set. Write it in the settings of "
        "the web interface or in the .env file of the project."
    )


def build_llm(settings: LLMSettings) -> LLM:
    if settings.provider == "demo":
        from martialis.demo import DemoLLM

        return DemoLLM()
    if settings.provider == "openai_compatible" and not settings.base_url:
        raise ConfigError("'llm.base_url' is required with 'llm.provider: openai_compatible'")
    return OpenAILLM(settings)


class ReplyCache(Protocol):
    def get_reply(self, key: str) -> str | None: ...

    def put_reply(self, key: str, reply: str) -> None: ...


class CachedLLM(LLM):
    """Remembers the replies, so that processing the same passage again costs nothing."""

    def __init__(self, llm: LLM, cache: ReplyCache, options: str = "") -> None:
        self.llm = llm
        self.cache = cache
        self.options = options
        self.name = llm.name

    def complete(self, call: PromptCall, schema: type[BaseModel] | None = None) -> str:
        shape = json.dumps(strict_schema(schema)) if schema else ""
        parts = "\0".join((self.name, self.options, call.system, call.user, shape))
        key = hashlib.sha256(parts.encode()).hexdigest()
        reply = self.cache.get_reply(key)
        if reply is None:
            reply = self.llm.complete(call, schema)
            self.cache.put_reply(key, reply)
        return reply
