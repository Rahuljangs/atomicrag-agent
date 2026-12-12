"""A bounded synchronous plan/retrieve/answer/check loop without provider globals."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

from .models import AgentConfig, Assessment, Attempt, Draft, Evidence, Failure, RetrievalPlan, RunResult, _text
from .protocols import Answerer, Planner, Retriever, SufficiencyEvaluator


class AgentError(RuntimeError):
    """A component failed. Completed attempts and the failing stage remain available."""

    def __init__(self, attempts: tuple[Attempt, ...]):
        self.attempts = attempts
        failure = attempts[-1].error
        assert failure is not None
        self.stage = failure.stage
        super().__init__(f"{failure.stage} failed on attempt {attempts[-1].number} ({failure.error_type})")


class RetrievalAgent:
    def __init__(self, *, retriever: Retriever, answerer: Answerer,
                 planner: Planner | None = None,
                 evaluator: SufficiencyEvaluator | None = None,
                 config: AgentConfig | None = None):
        self.retriever = retriever
        self.answerer = answerer
        self.planner = planner
        self.evaluator = evaluator
        self.config = config or AgentConfig()

    def _plan(self, question: str, history: tuple[Attempt, ...]) -> RetrievalPlan:
        if self.planner is not None:
            plan = self.planner.plan(question, history)
        else:
            query = question
            if history and history[-1].assessment and history[-1].assessment.retry_query:
                query = history[-1].assessment.retry_query
            plan = RetrievalPlan(query, self.config.max_evidence_items)
        if not isinstance(plan, RetrievalPlan):
            raise TypeError("planner must return RetrievalPlan")
        return replace(plan, top_k=min(plan.top_k, self.config.max_evidence_items))

    def _select(self, items: Sequence[Evidence], limit: int) -> tuple[Evidence, ...]:
        if not isinstance(items, Sequence) or isinstance(items, (str, bytes)):
            raise TypeError("retriever must return a sequence of Evidence")
        selected: list[Evidence] = []
        seen: dict[str, Evidence] = {}
        characters = 0
        for item in items:
            if not isinstance(item, Evidence):
                raise TypeError("retriever must return Evidence items")
            if item.id in seen:
                if item.text != seen[item.id].text or item.source_id != seen[item.id].source_id:
                    raise ValueError("one evidence ID refers to conflicting source content")
                continue
            seen[item.id] = item
            # Keep whole source items; silently truncated qualifications are unsafe.
            if len(selected) < limit and characters + len(item.text) <= self.config.max_context_chars:
                selected.append(replace(item))
                characters += len(item.text)
        return tuple(selected)

    def _assess(self, question: str, evidence: tuple[Evidence, ...], draft: Draft) -> Assessment:
        if not isinstance(draft, Draft):
            raise TypeError("answerer must return Draft")
        if not draft.text.strip():
            return Assessment(False, "The answer is empty.")
        known = {item.id for item in evidence}
        if set(draft.citations) - known:
            return Assessment(False, "The answer cites evidence absent from this attempt.")
        if self.config.require_citations and not draft.citations:
            return Assessment(False, "The answer has no evidence citations.")
        if self.evaluator is None:
            return Assessment(True, "Answer shape and citation IDs checked; semantic sufficiency was not evaluated.")
        result = self.evaluator.evaluate(question, evidence, draft)
        if not isinstance(result, Assessment):
            raise TypeError("evaluator must return Assessment")
        return result

    def run(self, question: str) -> RunResult:
        """Run up to max_attempts; empty evidence never reaches the answerer.

        Each retry uses fresh retrieval evidence. No earlier answer or citation
        is silently reused. Provider calls are synchronous and must implement
        their own timeouts, cost limits, and internal retry bounds.
        """
        _text(question, "question")
        history: list[Attempt] = []
        for number in range(1, self.config.max_attempts + 1):
            plan = None
            evidence: tuple[Evidence, ...] = ()
            draft = None
            count = 0
            stage = "plan"
            try:
                plan = self._plan(question, tuple(history))
                stage = "retrieve"
                items = self.retriever.retrieve(plan)
                evidence = self._select(items, plan.top_k)
                count = len(items)
                if not evidence:
                    assessment = Assessment(False, "No evidence fits the configured context limits.")
                else:
                    stage = "answer"
                    candidate = self.answerer.answer(question, evidence)
                    if not isinstance(candidate, Draft):
                        raise TypeError("answerer must return Draft")
                    draft = candidate
                    stage = "evaluate"
                    assessment = self._assess(question, evidence, draft)
                attempt = Attempt(number, plan, count, evidence, draft, assessment)
                history.append(attempt)
                if assessment.sufficient:
                    return RunResult(question, "answered", draft, evidence, tuple(history))
            except Exception as exc:
                history.append(Attempt(number, plan, count, evidence, draft, error=Failure(stage, type(exc).__name__)))
                if self.config.failure_policy == "raise":
                    raise AgentError(tuple(history)) from exc
        return RunResult(question, "exhausted", None, (), tuple(history))

