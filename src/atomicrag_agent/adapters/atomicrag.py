"""AtomicRAG 0.1.x adapter using its public config, pipeline and graph APIs."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
import math

from ..models import Evidence, RetrievalPlan


class AtomicRAGRetriever:
    """Construct a fresh pipeline for each plan; never mutate the caller's config.

    Plan options: traversal_depth (0..8), beam_size/anchor_top_k (1..128),
    query_update_weight (0..2). Other AtomicRAG settings belong in base config.
    """
    def __init__(self, *, graph, llm, embedding, config=None):
        try:
            from atomicrag import AtomicRAGConfig
        except ImportError as exc:
            raise ImportError("Install atomicrag-agent[atomicrag] to use AtomicRAGRetriever") from exc
        if config is not None and not isinstance(config, AtomicRAGConfig):
            raise TypeError("config must be AtomicRAGConfig")
        self.graph = graph
        self.llm = llm
        self.embedding = embedding
        self.config = deepcopy(config) if config is not None else AtomicRAGConfig()

    def retrieve(self, plan: RetrievalPlan) -> list[Evidence]:
        from atomicrag import RetrievePipeline

        options = dict(plan.options)
        limits = {"traversal_depth": (0, 8), "beam_size": (1, 128), "anchor_top_k": (1, 128)}
        if set(options) - (set(limits) | {"query_update_weight"}):
            raise ValueError("unsupported AtomicRAG plan option")
        for key, (low, high) in limits.items():
            if key in options:
                value = options[key]
                if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
                    raise ValueError(f"{key} must be an integer in {low}..{high}")
        if "query_update_weight" in options:
            value = options["query_update_weight"]
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 <= value <= 2:
                raise ValueError("query_update_weight must be finite and in 0..2")
        config = replace(self.config, result_top_n=plan.top_k, **options)
        pipeline = RetrievePipeline(graph=self.graph, llm=self.llm, embedding=self.embedding, config=config)
        result = pipeline.search(plan.query)
        evidence = []
        for item in result.items:
            if not item.source_chunk_id:
                raise ValueError("AtomicRAG returned an item without a source_chunk_id")
            chunk = self.graph.get_chunk(item.source_chunk_id)
            if config.group_by_chunk:
                evidence_id = "chunk:" + item.source_chunk_id
            else:
                if len(item.knowledge_unit_ids) != 1:
                    raise ValueError("ungrouped AtomicRAG items must identify one knowledge unit")
                evidence_id = "ku:" + item.knowledge_unit_ids[0]
            evidence.append(Evidence(
                id=evidence_id, text=item.content,
                source_id=chunk.doc_id or None if chunk is not None else None,
                score=float(item.score),
                metadata={
                    "source_chunk_id": item.source_chunk_id,
                    "knowledge_unit_ids": list(item.knowledge_unit_ids),
                    "entity_names": list(item.entity_names),
                    "chunk": dict(chunk.metadata) if chunk is not None else {},
                    "item": dict(item.metadata),
                    "retrieval_query": result.query,
                    "entities_extracted": list(result.entities_extracted),
                    "graph_stats": dict(result.graph_stats),
                },
            ))
        return evidence
