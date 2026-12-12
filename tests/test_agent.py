import json

import pytest

from atomicrag_agent import (
    AgentConfig, AgentError, Assessment, Draft, Evidence, RetrievalAgent, RetrievalPlan,
)


class QueueRetriever:
    def __init__(self, *responses):
        self.responses = iter(responses)
        self.plans = []

    def retrieve(self, plan):
        self.plans.append(plan)
        value = next(self.responses)
        if isinstance(value, Exception):
            raise value
        return value


class CitingAnswerer:
    def __init__(self):
        self.calls = []

    def answer(self, question, evidence):
        self.calls.append((question, evidence))
        return Draft(evidence[0].text, (evidence[0].id,))


class FixedEvaluator:
    def __init__(self, sufficient=False):
        self.calls = 0
        self.sufficient = sufficient

    def evaluate(self, question, evidence, draft):
        self.calls += 1
        return Assessment(self.sufficient, "fixture judgment", "weekday schedule")


def item(id="hours", text="The example library opens at 09:00 on weekdays."):
    return Evidence(id, text, "example-handbook", 0.9, {"page": 2, "revision": "fixture-v1"})


def test_success_preserves_citations_sources_metadata_and_original_question():
    source = item()
    answerer = CitingAnswerer()
    retriever = QueueRetriever([source])
    result = RetrievalAgent(retriever=retriever, answerer=answerer).run("When does it open?")
    assert result.status == "answered"
    assert result.answer == Draft(source.text, ("hours",))
    assert result.cited_evidence == (source,)
    assert result.cited_evidence[0].metadata["page"] == 2
    assert result.cited_evidence[0].source_id == "example-handbook"
    assert len(retriever.plans) == 1
    assert answerer.calls[0][0] == "When does it open?"
    assert "semantic sufficiency was not evaluated" in result.attempts[0].assessment.reason
    assert json.loads(json.dumps(result.to_dict()))["attempts"][0]["plan"]["query"] == "When does it open?"


def test_rejected_final_attempt_is_not_forced_into_success():
    evaluator = FixedEvaluator(False)
    retriever = QueueRetriever([item()], [item()])
    result = RetrievalAgent(retriever=retriever, answerer=CitingAnswerer(), evaluator=evaluator).run("hours?")
    assert result.status == "exhausted" and result.answer is None and not result.evidence
    assert len(result.attempts) == evaluator.calls == len(retriever.plans) == 2
    assert not result.attempts[-1].assessment.sufficient
    assert retriever.plans[1].query == "weekday schedule"


def test_empty_evidence_skips_answerer_and_evaluator_for_every_attempt():
    answerer = CitingAnswerer()
    evaluator = FixedEvaluator(True)
    result = RetrievalAgent(retriever=QueueRetriever([], []), answerer=answerer, evaluator=evaluator).run("unknown")
    assert result.status == "exhausted"
    assert len(result.attempts) == 2
    assert not answerer.calls and evaluator.calls == 0


def test_planner_sees_history_and_can_recover_empty_retrieval():
    seen = []

    class Planner:
        def plan(self, question, history):
            seen.append(history)
            return RetrievalPlan("broad" if not history else "specific", 100)

    retriever = QueueRetriever([], [item()])
    result = RetrievalAgent(retriever=retriever, answerer=CitingAnswerer(), planner=Planner(),
                            config=AgentConfig(max_evidence_items=2)).run("original")
    assert result.status == "answered"
    assert [p.query for p in retriever.plans] == ["broad", "specific"]
    assert all(p.top_k == 2 for p in retriever.plans)
    assert seen[0] == () and seen[1][0].retrieved_count == 0


def test_context_limits_keep_whole_items_and_can_skip_oversized_items():
    returned = [item("large", "x" * 50), item("small", "fits"), item("third", "also"), item("fourth", "ok")]
    answerer = CitingAnswerer()
    result = RetrievalAgent(retriever=QueueRetriever(returned), answerer=answerer,
                            config=AgentConfig(max_evidence_items=2, max_context_chars=8)).run("q")
    assert [i.id for i in result.evidence] == ["small", "third"]
    assert [i.text for i in answerer.calls[0][1]] == ["fits", "also"]
    assert result.attempts[0].retrieved_count == 4


def test_all_oversized_evidence_does_not_generate_an_answer():
    answerer = CitingAnswerer()
    result = RetrievalAgent(retriever=QueueRetriever([item()]), answerer=answerer,
                            config=AgentConfig(max_attempts=1, max_context_chars=1)).run("q")
    assert result.status == "exhausted" and not answerer.calls


def test_duplicate_same_source_deduplicates_but_conflicting_ids_fail():
    result = RetrievalAgent(retriever=QueueRetriever([item(), item()]), answerer=CitingAnswerer()).run("q")
    assert len(result.evidence) == 1
    with pytest.raises(AgentError) as caught:
        RetrievalAgent(retriever=QueueRetriever([item(), item(text="conflicting text")]), answerer=CitingAnswerer()).run("q")
    assert caught.value.stage == "retrieve"
    assert isinstance(caught.value.__cause__, ValueError)


@pytest.mark.parametrize("draft", [Draft("answer", ("invented",)), Draft("answer"), Draft("", ("hours",))])
def test_bad_or_missing_citations_and_empty_answers_cannot_pass_a_permissive_judge(draft):
    class Answerer:
        def answer(self, question, evidence):
            return draft

    judge = FixedEvaluator(True)
    result = RetrievalAgent(retriever=QueueRetriever([item()]), answerer=Answerer(), evaluator=judge,
                            config=AgentConfig(max_attempts=1)).run("q")
    assert result.status == "exhausted" and judge.calls == 0


def test_citation_free_answers_are_explicitly_opt_in():
    class Answerer:
        def answer(self, question, evidence):
            return Draft("fixture answer")

    result = RetrievalAgent(retriever=QueueRetriever([item()]), answerer=Answerer(),
                            config=AgentConfig(require_citations=False)).run("q")
    assert result.status == "answered" and result.cited_evidence == ()


def test_citations_cannot_refer_to_an_earlier_attempts_evidence():
    class Answerer:
        def answer(self, question, evidence):
            return Draft("answer", ("first",))

    result = RetrievalAgent(retriever=QueueRetriever([item("first")], [item("second")]),
                            answerer=Answerer(), evaluator=FixedEvaluator(False)).run("q")
    assert result.status == "exhausted"
    assert "absent from this attempt" in result.attempts[-1].assessment.reason


def test_failure_is_raised_with_cause_and_trace_without_automatic_retries():
    original = TimeoutError("fixture")
    retriever = QueueRetriever(original, [item()])
    with pytest.raises(AgentError) as caught:
        RetrievalAgent(retriever=retriever, answerer=CitingAnswerer()).run("q")
    assert caught.value.__cause__ is original
    assert caught.value.stage == "retrieve"
    assert len(caught.value.attempts) == len(retriever.plans) == 1
    assert caught.value.attempts[0].error.error_type == "TimeoutError"


def test_opt_in_failure_retry_recovers_and_retains_failure():
    retriever = QueueRetriever(TimeoutError(), [item()])
    result = RetrievalAgent(retriever=retriever, answerer=CitingAnswerer(),
                            config=AgentConfig(failure_policy="retry")).run("q")
    assert result.status == "answered"
    assert result.attempts[0].error.stage == "retrieve"
    assert len(result.attempts) == 2


@pytest.mark.parametrize("stage", ["plan", "retrieve", "answer", "evaluate"])
def test_failures_at_every_stage_are_bounded(stage):
    class Broken:
        def plan(self, *args):
            raise RuntimeError("fixture")
        retrieve = plan
        answer = plan
        evaluate = plan

    config = AgentConfig(max_attempts=3, failure_policy="retry")
    agent = RetrievalAgent(retriever=QueueRetriever(*[[item()]] * 3), answerer=CitingAnswerer(), config=config)
    setattr(agent, {"plan": "planner", "retrieve": "retriever", "answer": "answerer", "evaluate": "evaluator"}[stage], Broken())
    result = agent.run("q")
    assert result.status == "exhausted" and len(result.attempts) == 3
    assert all(a.error.stage == stage for a in result.attempts)


def test_repeated_runs_do_not_share_history():
    agent = RetrievalAgent(retriever=QueueRetriever([item()], [item()]), answerer=CitingAnswerer())
    assert agent.run("one").attempts[0].number == agent.run("two").attempts[0].number == 1


def test_malformed_component_output_has_a_serializable_failure_trace():
    class BadAnswerer:
        def answer(self, *args):
            return object()

    result = RetrievalAgent(retriever=QueueRetriever([item()]), answerer=BadAnswerer(),
                            config=AgentConfig(max_attempts=1, failure_policy="retry")).run("q")
    assert result.attempts[0].draft is None
    assert result.attempts[0].error.stage == "answer"
    json.dumps(result.to_dict())


@pytest.mark.parametrize("kwargs", [
    {"max_attempts": 0}, {"max_attempts": True}, {"max_evidence_items": -1},
    {"max_context_chars": 1.2}, {"failure_policy": "ignore"}, {"require_citations": "yes"},
])
def test_invalid_budgets_and_policies_rejected(kwargs):
    with pytest.raises(ValueError):
        AgentConfig(**kwargs)


def test_metadata_is_detached_and_nonfinite_values_rejected():
    metadata = {"nested": {"page": 2}}
    source = Evidence("id", "text", metadata=metadata)
    metadata["nested"]["page"] = 99
    assert source.metadata["nested"]["page"] == 2
    with pytest.raises(ValueError):
        Evidence("id", "text", score=float("nan"))
    with pytest.raises(ValueError):
        RetrievalPlan("q", options={"weight": float("inf")})

