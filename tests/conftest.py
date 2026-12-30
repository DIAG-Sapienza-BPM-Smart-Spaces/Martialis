from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from martialis import LLM, Martialis
from martialis.project import create_project
from martialis.prompts import PromptCall


class ScriptedLLM(LLM):
    """Replies prepared by the test for each step. The last reply of a step is repeated."""

    name = "scripted"

    def __init__(self, **replies: Any) -> None:
        self.replies = {k: v if isinstance(v, list) else [v] for k, v in replies.items()}
        self.calls: list[PromptCall] = []

    def complete(self, call: PromptCall, schema: Any = None) -> str:
        self.calls.append(call)
        queue = self.replies[call.name]
        reply = queue.pop(0) if len(queue) > 1 else queue[0]
        if callable(reply):
            reply = reply(call)
        return reply if isinstance(reply, str) else json.dumps(reply)

    def count(self, step: str) -> int:
        return sum(c.name == step for c in self.calls)


@pytest.fixture
def example(tmp_path: Path) -> Callable[[str], Martialis]:
    opened: list[Martialis] = []

    def make(name: str = "contracts") -> Martialis:
        framework = Martialis.from_config(create_project(tmp_path / name, name))
        opened.append(framework)
        return framework

    yield make
    for framework in opened:
        framework.close()
