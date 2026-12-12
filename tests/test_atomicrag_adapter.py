"""Runs the real optional AtomicRAG pipeline using fixture models; no paid calls."""
import pytest

pytest.importorskip("atomicrag")
from atomicrag import AtomicRAGConfig
from atomicrag.models.graph import Chunk, KnowledgeGraph, KnowledgeUnit

from atomicrag_agent import RetrievalPlan
from atomicrag_agent.adapters.atomicrag import AtomicRAGRetriever


class FixtureLLM:
    def generate(self, prompt):
        return '{"entities": []}'


class FixtureEmbedding:
    def embed_text(self, text):
        return [1.0, 0.0]

    def embed_batch(self, texts):
        return [self.embed_text(text) for text in texts]


def adapter(group=True):
    graph = KnowledgeGraph(
        chunks=[Chunk(id="hours", content="Fixture weekday opening: 09:00.", doc_id="handbook", metadata={"page": 2}),
                Chunk(id="garden", content="Fixture garden is blue.", doc_id="guide")],
        knowledge_units=[KnowledgeUnit(id="hours-ku", content="Weekday opening: 09:00.", embedding=[1.0, 0.0], chunk_id="hours"),
                         KnowledgeUnit(id="garden-ku", content="Blue garden.", embedding=[0.0, 1.0], chunk_id="garden")],
    )
    config = AtomicRAGConfig(group_by_chunk=group, result_top_n=6)
    retriever = AtomicRAGRetriever(graph=graph, llm=FixtureLLM(), embedding=FixtureEmbedding(), config=config)
    return retriever, config


def test_real_pipeline_maps_source_document_chunk_and_ku_without_mutating_config():
    retriever, config = adapter()
    result = retriever.retrieve(RetrievalPlan("weekday hours", 1, {"traversal_depth": 0}))
    assert len(result) == 1
    assert result[0].id == "chunk:hours"
    assert result[0].source_id == "handbook"
    assert result[0].text == "Fixture weekday opening: 09:00."
    assert result[0].score == pytest.approx(1.0)
    assert result[0].metadata["source_chunk_id"] == "hours"
    assert result[0].metadata["knowledge_unit_ids"] == ["hours-ku"]
    assert result[0].metadata["chunk"]["page"] == 2
    assert result[0].metadata["retrieval_query"] == "weekday hours"
    assert config.result_top_n == retriever.config.result_top_n == 6
    assert config.traversal_depth == retriever.config.traversal_depth == 2


def test_real_pipeline_ungrouped_ku_ids_stay_citable():
    retriever, _ = adapter(False)
    result = retriever.retrieve(RetrievalPlan("weekday hours", 1))
    assert result[0].id == "ku:hours-ku"
    assert result[0].source_id == "handbook"
    assert result[0].text == "Weekday opening: 09:00."


@pytest.mark.parametrize("options", [
    {"unknown": 1}, {"beam_size": 1000}, {"traversal_depth": -1},
    {"anchor_top_k": True}, {"query_update_weight": 3},
])
def test_plan_options_are_validated(options):
    retriever, _ = adapter()
    with pytest.raises(ValueError):
        retriever.retrieve(RetrievalPlan("q", options=options))

