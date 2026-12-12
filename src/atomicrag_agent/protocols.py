"""Implement these methods on your existing models/retrievers; no inheritance needed."""
from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

from .models import Assessment, Attempt, Draft, Evidence, RetrievalPlan


class Planner(Protocol):
    def plan(self, question: str, history: tuple[Attempt, ...]) -> RetrievalPlan: ...


class Retriever(Protocol):
    def retrieve(self, plan: RetrievalPlan) -> Sequence[Evidence]: ...


class Answerer(Protocol):
    def answer(self, question: str, evidence: tuple[Evidence, ...]) -> Draft: ...


class SufficiencyEvaluator(Protocol):
    def evaluate(self, question: str, evidence: tuple[Evidence, ...], draft: Draft) -> Assessment: ...

