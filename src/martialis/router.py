"""Routing of a request to question answering or text generation (Section 3.3 of the paper)."""

from __future__ import annotations

from pydantic import BaseModel

from martialis import prompts
from martialis.llm import LLM
from martialis.schemas import Task


class _Route(BaseModel):
    task: Task


class Router:
    def __init__(self, llm: LLM, preamble: str = "") -> None:
        self.llm = llm
        self.preamble = preamble

    def route(self, request: str) -> Task:
        call = prompts.PROMPTS["route"].render(self.preamble, request=request)
        return self.llm.complete_json(call, _Route).task
