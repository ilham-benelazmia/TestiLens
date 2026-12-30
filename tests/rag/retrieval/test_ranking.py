
"""Unit tests for TestiLens adaptive ranking."""

import pytest

from src.rag.schemas import (
    DocumentChunk,
    RetrievalRequest,
    VectorSearchHit,
)

from src.rag.retrieval.ranking import RankingConfig, rank_hits


def make_hit(
    chunk_id,
    score,
    dossier="CASE_001",
    interview="CASE_001/interview_001",
    passage="PASS_001",
    index=0,
):
    text = f"Fictional evidence fragment {chunk_id}."

    chunk = DocumentChunk(
        chunk_id=chunk_id,
        text=text,
        id_dossier=dossier,
        id_entretien=interview,
        id_passage=passage,
        source_start=0,
        source_end=len(text),
        chunk_index=index,
        metadata={},
    )

    return VectorSearchHit(chunk=chunk, similarity=score)


def test_rank_by_similarity_descending():
    hits = [
        make_hit("C1", 0.70),
        make_hit("C2", 0.95, passage="PASS_002"),
        make_hit("C3", 0.82, passage="PASS_003"),
    ]

    result = rank_hits(
        hits,
        RetrievalRequest(
            query="Jean",
            id_dossier="CASE_001",
            top_k=3,
        ),
    )

    assert [hit.similarity for hit in result] == [
        0.95, 0.82, 0.70
    ]


def test_apply_minimum_similarity():
    hits = [
        make_hit("C1", 0.90),
        make_hit("C2", 0.50, passage="PASS_002"),
    ]

    result = rank_hits(
        hits,
        RetrievalRequest(
            query="Jean",
            id_dossier="CASE_001",
            min_similarity=0.70,
        ),
    )

    assert len(result) == 1
    assert result[0].chunk.chunk_id == "C1"


def test_reject_hit_below_similarity_threshold():
    hits = [
        make_hit("C1", 0.64),
    ]

    result = rank_hits(
        hits,
        RetrievalRequest(
            query="Jean",
            id_dossier="CASE_001",
            min_similarity=0.65,
        ),
    )

    assert result == []


def test_accept_hit_equal_to_similarity_threshold():
    hits = [
        make_hit("C1", 0.65),
    ]

    result = rank_hits(
        hits,
        RetrievalRequest(
            query="Jean",
            id_dossier="CASE_001",
            min_similarity=0.65,
        ),
    )

    assert len(result) == 1
    assert result[0].chunk.chunk_id == "C1"


def test_return_empty_when_all_hits_are_below_threshold():
    hits = [
        make_hit("C1", 0.40),
        make_hit("C2", 0.55, passage="PASS_002"),
        make_hit("C3", 0.64, passage="PASS_003"),
    ]

    result = rank_hits(
        hits,
        RetrievalRequest(
            query="Jean",
            id_dossier="CASE_001",
            min_similarity=0.65,
        ),
    )

    assert result == []


def test_filter_by_dossier():
    hits = [
        make_hit("C1", 0.95, dossier="CASE_001"),
        make_hit(
            "C2",
            0.99,
            dossier="CASE_002",
            interview="CASE_002/interview_001",
        ),
    ]

    result = rank_hits(
        hits,
        RetrievalRequest(
            query="Jean",
            id_dossier="CASE_001",
        ),
    )

    assert len(result) == 1
    assert result[0].chunk.id_dossier == "CASE_001"


def test_filter_by_interview():
    hits = [
        make_hit("C1", 0.95),
        make_hit(
            "C2",
            0.90,
            interview="CASE_001/interview_002",
        ),
    ]

    result = rank_hits(
        hits,
        RetrievalRequest(
            query="Jean",
            id_dossier="CASE_001",
            id_entretien="CASE_001/interview_001",
        ),
    )

    assert len(result) == 1
    assert result[0].chunk.id_entretien == (
        "CASE_001/interview_001"
    )


def test_limit_results_with_top_k():
    hits = [
        make_hit(f"C{i}", 0.99 - i * 0.05, passage=f"P{i}")
        for i in range(5)
    ]

    result = rank_hits(
        hits,
        RetrievalRequest(
            query="Jean",
            id_dossier="CASE_001",
            top_k=3,
        ),
    )

    assert len(result) == 3


def test_remove_duplicate_chunks():
    hits = [
        make_hit("C1", 0.80),
        make_hit("C1", 0.95),
        make_hit("C2", 0.85, passage="PASS_002"),
    ]

    result = rank_hits(
        hits,
        RetrievalRequest(
            query="Jean",
            id_dossier="CASE_001",
            top_k=5,
        ),
    )

    assert len(result) == 2
    assert result[0].similarity == 0.95


def test_limit_chunks_per_passage():
    hits = [
        make_hit("C1", 0.95, passage="PASS_001"),
        make_hit("C2", 0.90, passage="PASS_001", index=1),
        make_hit("C3", 0.85, passage="PASS_002"),
    ]

    result = rank_hits(
        hits,
        RetrievalRequest(
            query="Jean",
            id_dossier="CASE_001",
            top_k=3,
        ),
        RankingConfig(max_chunks_per_passage=1),
    )

    assert len(result) == 2
    assert result[0].chunk.id_passage == "PASS_001"
    assert result[1].chunk.id_passage == "PASS_002"


def test_no_passage_limit_by_default():
    hits = [
        make_hit("C1", 0.95, passage="PASS_001"),
        make_hit("C2", 0.90, passage="PASS_001", index=1),
    ]

    result = rank_hits(
        hits,
        RetrievalRequest(
            query="Jean",
            id_dossier="CASE_001",
            top_k=3,
        ),
    )

    assert len(result) == 2


def test_empty_results_return_empty_list():
    result = rank_hits(
        [],
        RetrievalRequest(
            query="Personne inconnue",
            id_dossier="CASE_001",
        ),
    )

    assert result == []


def test_invalid_hit_raises_type_error():
    with pytest.raises(TypeError):
        rank_hits(
            ["invalid"],
            RetrievalRequest(
                query="Jean",
                id_dossier="CASE_001",
            ),
        )


@pytest.mark.parametrize("limit", [0, -1, True])
def test_invalid_diversity_limit(limit):
    with pytest.raises(ValueError):
        RankingConfig(max_chunks_per_passage=limit)


def test_rank_hits_supports_generators():
    hits = (
        hit
        for hit in [
            make_hit("C1", 0.95, passage="PASS_001"),
            make_hit("C2", 0.85, passage="PASS_002"),
            make_hit("C3", 0.75, passage="PASS_003"),
        ]
    )

    result = rank_hits(
        hits,
        RetrievalRequest(
            query="Jean",
            id_dossier="CASE_001",
            top_k=2,
        ),
    )

    assert len(result) == 2
    assert result[0].similarity == 0.95
    assert result[1].similarity == 0.85


def test_dossier_isolation_even_when_other_dossier_has_higher_score():
    hits = [
        make_hit(
            "C1",
            0.99,
            dossier="CASE_002",
            interview="CASE_002/interview_001",
        ),
        make_hit(
            "C2",
            0.75,
            dossier="CASE_001",
        ),
    ]

    result = rank_hits(
        hits,
        RetrievalRequest(
            query="Jean",
            id_dossier="CASE_001",
        ),
    )

    assert len(result) == 1
    assert result[0].chunk.chunk_id == "C2"
    assert all(
        hit.chunk.id_dossier == "CASE_001"
        for hit in result
    )
