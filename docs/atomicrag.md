# AtomicRAG adapter

Install `atomicrag-agent[atomicrag]`. The optional extra selects `atomicrag>=0.1.0,<0.2`. This release's integration tests use the real AtomicRAG 0.1.0 pipeline with deterministic, hand-authored vectors and a fixture entity extractor. No model API is contacted.

`AtomicRAGRetriever(graph=..., llm=..., embedding=..., config=None)` accepts AtomicRAG's existing graph and model protocols. The adapter copies the supplied `AtomicRAGConfig`, sets `result_top_n` from each plan and constructs a new pipeline. It does not modify a shared pipeline's ranker/config after construction.

Allowed `RetrievalPlan.options`:

- `traversal_depth`: integer 0–8.
- `beam_size`: integer 1–128.
- `anchor_top_k`: integer 1–128.
- `query_update_weight`: finite number 0–2.

Unknown options and out-of-range values raise `ValueError`. These limits constrain planner-generated overrides; configure other trusted settings on the base `AtomicRAGConfig`. They do not bound graph size, embedding calls or provider latency.

Grouped chunk results receive evidence IDs `chunk:<source_chunk_id>`. Ungrouped results receive `ku:<knowledge_unit_id>` and must identify exactly one knowledge unit. The original source document ID comes from `graph.get_chunk(...).doc_id`, when available. Missing chunk records do not fabricate a document ID.

Metadata preserves `source_chunk_id`, `knowledge_unit_ids`, `entity_names`, the original chunk and result metadata under separate `chunk`/`item` keys, the retrieval query, extracted query entities and graph statistics. AtomicRAG result content is retained as returned; an ungrouped result can contain a knowledge unit rather than the full original source paragraph. Citation checks validate identity, not entailment or completeness.

No upstream source code is included or relicensed. AtomicRAG remains a separate Apache-2.0 dependency. Other model integrations can satisfy the core protocols without installing AtomicRAG.

