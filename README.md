# atomicrag-agent

**Plan retrieval, answer from evidence, and retry within a clear budget.**

`atomicrag-agent` is a small Python orchestration library for retrieval-assisted answers. Bring your own retriever, planner, answer model and sufficiency evaluator. An optional adapter connects the same loop to AtomicRAG's graph retrieval API.

- **Bounded attempts:** rejected answers and component failures cannot create an unbounded orchestration loop.
- **Explicit evidence:** each attempt retains its retrieval plan, selected source items, draft, judgment and failure stage.
- **Citable results:** citation IDs must resolve to that attempt's evidence. Empty retrieval never calls the answerer.
- **Small core:** Python 3.10+, no required third-party dependencies, no configured model or network service.

## Install

```sh
python -m pip install atomicrag-agent
# Optional graph retriever:
python -m pip install 'atomicrag-agent[atomicrag]'
```

The import name is `atomicrag_agent`. This is an alpha release. The optional adapter targets AtomicRAG 0.1.x; AtomicRAG itself remains a separate Apache-2.0 dependency.

## A complete offline example

```python
from atomicrag_agent import Draft, Evidence, RetrievalAgent

class Handbook:
    def retrieve(self, plan):
        return [Evidence(
            id="opening-hours",
            text="The example library opens at 09:00 on weekdays.",
            source_id="fictional-handbook",
            metadata={"section": "hours"},
        )]

class QuoteAnswerer:
    def answer(self, question, evidence):
        # A fixture answerer; replace this with your own model integration.
        return Draft(evidence[0].text, citations=(evidence[0].id,))

result = RetrievalAgent(retriever=Handbook(), answerer=QuoteAnswerer()).run(
    "When does the example library open?"
)
assert result.status == "answered"
print(result.answer.text)
print(result.cited_evidence[0].source_id)
```

This uses fictional, hand-authored data and makes no network calls. The [retry example](https://github.com/Rahuljangs/atomicrag-agent/blob/main/examples/offline.py) also demonstrates an empty first retrieval followed by a revised plan.

## The loop

Each attempt runs **plan → retrieve → answer → check**. A rejected check returns to planning, up to `max_attempts` (default: 2 total attempts, not two extra retries). A planner receives the original question and all previous attempts. An evaluator can suggest a `retry_query` when no custom planner is supplied.

```python
from atomicrag_agent import AgentConfig, Assessment, RetrievalPlan

class Planner:
    def plan(self, question, history):
        query = question if not history else question + " applicability and exceptions"
        return RetrievalPlan(query, top_k=6)

class Evaluator:
    def evaluate(self, question, evidence, draft):
        # Call your own evaluator here. It must return an Assessment.
        return Assessment(False, "Example policy requests more evidence.")

config = AgentConfig(max_attempts=3, max_evidence_items=6, max_context_chars=12000)
```

Without an evaluator, acceptance checks answer shape and citation IDs only. It **does not establish that an answer is correct, complete or entailed by its sources**. An exhausted run returns `answer=None`; drafts remain in the attempt history for inspection. Source items are kept whole, so an oversized item can be skipped rather than losing a qualification to truncation.

## Use AtomicRAG

Supply your existing `KnowledgeGraph`, AtomicRAG-compatible LLM and embedding objects:

```python
from atomicrag_agent import RetrievalAgent
from atomicrag_agent.adapters.atomicrag import AtomicRAGRetriever

retriever = AtomicRAGRetriever(graph=graph, llm=llm, embedding=embedding)
agent = RetrievalAgent(retriever=retriever, answerer=your_answerer)
result = agent.run("Your question")
```

The adapter builds a fresh `RetrievePipeline` for each plan. It preserves the source document, chunk, knowledge-unit IDs, score and source metadata, and does not mutate the supplied config. Plans can adjust traversal depth, beam size, anchor count and query-update weight within documented bounds. The adapter does not generate an answer or embed/index documents for you. See the [adapter contract](https://github.com/Rahuljangs/atomicrag-agent/blob/main/docs/atomicrag.md).

## Failures and limits

Component exceptions raise `AgentError` by default, with the original exception as its cause and the attempted work attached. `AgentConfig(failure_policy="retry")` records the failure stage/type and retries within the same total attempt budget. No raw provider error text is copied into result traces.

The iteration limit bounds calls made by this orchestrator. It cannot interrupt a synchronous component, bound its internal retries, prevent an expensive graph scan or impose a model-token budget. Configure provider timeouts and resource limits in your integrations. The character limit counts evidence text only, not metadata, prompts or generated answers. Returned traces contain source text and should follow the same access controls as the sources.

This release is synchronous and keeps run state in memory. It does not provide an autonomous tool executor, background jobs, persistent memory, streaming or a production agent service. No empirical retrieval/answer improvement is claimed for this package. The older agentic-graph-rag application motivated the separation; its domain-specific code, data and historical benchmarks are not bundled.

## Develop

```sh
python -m pip install -e '.[test,atomicrag]'
python -m pytest
python examples/offline.py
python -m pip install build twine
python -m build
python -m twine check dist/*
```

Tests cover retry exhaustion, failures at each stage, empty evidence, whole-item budgets, citation validity, provenance, independent runs and the real AtomicRAG pipeline with fixture models. Without the optional dependency, adapter tests skip explicitly. See [API details](https://github.com/Rahuljangs/atomicrag-agent/blob/main/docs/api.md) and [release instructions](https://github.com/Rahuljangs/atomicrag-agent/blob/main/docs/releasing.md).

MIT license for this package. See [NOTICE](https://github.com/Rahuljangs/atomicrag-agent/blob/main/NOTICE.md) for dependency boundaries.

