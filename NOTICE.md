# Provenance and dependencies

The orchestration core, data types, adapter, examples and tests in this package were newly written for atomicrag-agent. The earlier agentic-graph-rag application motivated a generic separation of planning, retrieval, answering and checking; its implementation, private configuration and datasets are not copied here.

The optional adapter uses AtomicRAG's public API. AtomicRAG is distributed separately under Apache-2.0; no AtomicRAG source is bundled. Its license and notices remain with that distribution. The MIT license in this repository applies to this package's original files and does not relicense dependencies or user-supplied data/models.

