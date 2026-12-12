# API and behavioral contract

All public core types are importable from `atomicrag_agent`. Implementations use structural typing: implement the required method; no base-class inheritance is necessary.

## Components

- `Planner.plan(question, history) -> RetrievalPlan`: `history` is a tuple of prior `Attempt` records. Planning happens on every attempt, including after failures. The original user question is always passed to answering and evaluation, even when the retrieval query changes.
- `Retriever.retrieve(plan) -> Sequence[Evidence]`: return a list or tuple in ranked order. The agent enforces its own context limits even if a retriever returns more items than requested. A generator is not accepted.
- `Answerer.answer(question, evidence) -> Draft`: receives only selected evidence for this attempt. It is never called for an empty context.
- `SufficiencyEvaluator.evaluate(question, evidence, draft) -> Assessment`: optional semantic/policy check. It runs only after basic answer/citation checks succeed.

Without a planner, retrieval starts with the original question. A previous assessment's `retry_query`, when present, becomes the next query. Otherwise the original query repeats. Without an evaluator, a nonempty answer with valid citation IDs passes structural checks only.

## Data types

- `Evidence(id, text, source_id=None, score=None, metadata={})`: nonempty item ID and source text, optional document identity and finite score. Metadata is copied and must be JSON-compatible with finite values. IDs are case-sensitive. Equal IDs with equal text/source are deduplicated in ranked order; conflicting source identity or content raises an error. Metadata does not establish that a source is authoritative.
- `RetrievalPlan(query, top_k=8, options={})`: nonempty retrieval query, positive requested count and retriever-specific JSON options. The agent clamps `top_k` to `max_evidence_items`. A custom retriever owns validation of its options.
- `Draft(text, citations=())`: answer text and unique evidence IDs. Unknown citation IDs fail the attempt, including IDs from an earlier attempt. Empty text fails. Missing citations fail unless `require_citations=False` was chosen explicitly.
- `Assessment(sufficient, reason="", retry_query=None)`: an explicit boolean verdict and optional feedback. A false verdict remains false on the last attempt; exhaustion does not override it.
- `Attempt`: attempt number, effective plan, retrieved count, selected evidence, draft, assessment and optional `Failure(stage, error_type)`.
- `RunResult`: original question, `status` (`answered` or `exhausted`), accepted `answer`, accepted `evidence`, and all `attempts`. `cited_evidence` resolves accepted citations in citation order. `to_dict()` returns JSON-serializable data. On exhaustion, answer is `None` and accepted evidence is empty; rejected drafts remain in attempts.

Records are frozen dataclasses. Metadata/options are detached JSON copies, but their nested dictionaries remain ordinary mutable dictionaries; treat them as read-only. Integrations run trusted Python code, not a sandbox.

## Budgets

`AgentConfig` defaults:

- `max_attempts=2`: total loop iterations, including failed component calls.
- `max_evidence_items=8`: maximum source items passed to an answerer per attempt.
- `max_context_chars=12000`: sum of selected source-text character lengths. Whole items are selected in retrieval order; an item that does not fit is skipped, and later smaller items may still fit.
- `require_citations=True`.
- `failure_policy="raise"`: stop immediately on component/contract errors. `"retry"` permits another iteration if budget remains.

There is no evidence accumulation across attempts. This avoids silently treating an old source as part of a new retrieval context. Supply an explicit retriever that merges results if your application needs accumulation.

## Failure handling

`AgentError.stage` identifies `plan`, `retrieve`, `answer` or `evaluate`; `.attempts` includes completed work and the failing attempt. The original exception is available through `__cause__`. In retry mode, `Failure` records type and stage only. KeyboardInterrupt and other BaseException subclasses are not swallowed.

The agent does not classify a failure as transient. Opt into retry only where retrying your components is appropriate. Each `run()` has a fresh local history, but thread safety and mutable state of supplied components remain the caller's responsibility.

