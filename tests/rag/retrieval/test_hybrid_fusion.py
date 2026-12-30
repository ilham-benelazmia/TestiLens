
import pytest

from src.rag.schemas import (
    DocumentChunk,
    RetrievalRequest,
    VectorSearchHit,
)
from src.rag.retrieval.hybrid_fusion import fuse_results


def make_hit(
    chunk_id,
    id_passage,
    similarity=0.8,
    id_dossier="CASE_001",
    id_entretien="INT_001",
):
    content = f"Texte du passage {id_passage}"

    chunk = DocumentChunk(
        chunk_id=chunk_id,
        text=content,
        id_dossier=id_dossier,
        id_entretien=id_entretien,
        id_passage=id_passage,
        source_start=0,
        source_end=len(content),
    )

    return VectorSearchHit(
        chunk=chunk,
        similarity=similarity,
    )


@pytest.fixture
def retrieval_request():
    return RetrievalRequest(
        query="question de test",
        id_dossier="CASE_001",
        top_k=10,
    )


def test_fuses_results_from_multiple_sources(retrieval_request):
    hit1 = make_hit("C1", "P1")
    hit2 = make_hit("C2", "P2")
    hit3 = make_hit("C3", "P3")

    results = fuse_results(
        retrieval_request,
        semantic_hits=[hit1, hit2],
        entity_hits=[hit1, hit3],
        temporal_hits=[hit2],
        graph_hits=[hit1, hit3],
    )

    assert len(results) == 3
    assert results[0] is hit1


def test_same_chunk_from_multiple_sources_is_deduplicated(
    retrieval_request,
):
    hit = make_hit("C1", "P1")

    results = fuse_results(
        retrieval_request,
        semantic_hits=[hit],
        entity_hits=[hit],
        temporal_hits=[hit],
        graph_hits=[hit],
    )

    assert len(results) == 1
    assert results[0] is hit


def test_preserves_original_similarity_scores(retrieval_request):
    hit1 = make_hit("C1", "P1", similarity=0.65)
    hit2 = make_hit("C2", "P2", similarity=0.92)

    results = fuse_results(
        retrieval_request,
        semantic_hits=[hit1, hit2],
        entity_hits=[hit1],
    )

    similarities = {
        hit.chunk.chunk_id: hit.similarity
        for hit in results
    }

    assert similarities["C1"] == 0.65
    assert similarities["C2"] == 0.92


def test_filters_results_by_dossier(retrieval_request):
    valid_hit = make_hit("C1", "P1")
    other_hit = make_hit(
        "C2",
        "P2",
        id_dossier="CASE_002",
    )

    results = fuse_results(
        retrieval_request,
        semantic_hits=[valid_hit, other_hit],
    )

    assert results == [valid_hit]


def test_filters_results_by_interview():
    retrieval_request = RetrievalRequest(
        query="question",
        id_dossier="CASE_001",
        id_entretien="INT_002",
    )

    hit1 = make_hit("C1", "P1", id_entretien="INT_001")
    hit2 = make_hit("C2", "P2", id_entretien="INT_002")

    results = fuse_results(
        retrieval_request,
        semantic_hits=[hit1, hit2],
    )

    assert results == [hit2]


def test_applies_minimum_similarity(retrieval_request):
    hit1 = make_hit("C1", "P1", similarity=0.9)
    hit2 = make_hit("C2", "P2", similarity=0.3)

    retrieval_request = RetrievalRequest(
        query="question",
        id_dossier="CASE_001",
        min_similarity=0.5,
    )

    results = fuse_results(
        retrieval_request,
        semantic_hits=[hit1, hit2],
    )

    assert results == [hit1]


def test_respects_top_k():
    retrieval_request = RetrievalRequest(
        query="question",
        id_dossier="CASE_001",
        top_k=2,
    )

    hits = [
        make_hit("C1", "P1"),
        make_hit("C2", "P2"),
        make_hit("C3", "P3"),
    ]

    results = fuse_results(
        retrieval_request,
        semantic_hits=hits,
    )

    assert len(results) == 2


def test_custom_weights_change_ranking(retrieval_request):
    semantic_hit = make_hit("C1", "P1")
    graph_hit = make_hit("C2", "P2")

    results = fuse_results(
        retrieval_request,
        semantic_hits=[semantic_hit],
        graph_hits=[graph_hit],
        weights={
            "semantic": 0.1,
            "entity": 1.0,
            "temporal": 1.0,
            "graph": 10.0,
        },
    )

    assert results[0] is graph_hit


def test_invalid_rrf_k_raises_error(retrieval_request):
    with pytest.raises(ValueError):
        fuse_results(
            retrieval_request,
            semantic_hits=[],
            rrf_k=0,
        )


def test_invalid_source_raises_error(retrieval_request):
    with pytest.raises(ValueError):
        fuse_results(
            retrieval_request,
            semantic_hits=[],
            weights={"unknown": 1.0},
        )


def test_invalid_weight_raises_error(retrieval_request):
    with pytest.raises(ValueError):
        fuse_results(
            retrieval_request,
            semantic_hits=[],
            weights={"semantic": -1.0},
        )


def test_invalid_hit_type_raises_error(retrieval_request):
    with pytest.raises(TypeError):
        fuse_results(
            retrieval_request,
            semantic_hits=["not a hit"],
        )


def test_empty_sources_return_empty_list(retrieval_request):
    results = fuse_results(retrieval_request)

    assert results == []
