
import pytest

from src.rag.schemas import DocumentChunk, RetrievalRequest, VectorSearchHit
from src.rag.retrieval.person_search import search_by_person


@pytest.fixture
def retrieval_request():
    return RetrievalRequest(
        query="recherche",
        id_dossier="DOSSIER_001",
        top_k=5,
        min_similarity=0.5,
    )


@pytest.fixture
def hits():
    chunk1 = DocumentChunk(
        chunk_id="C1",
        text="Passage concernant Sara",
        id_dossier="DOSSIER_001",
        id_entretien="ENT_001",
        id_passage="P1",
        source_start=0,
        source_end=25,
        metadata={"id_personne": "PERS_001"},
    )

    chunk2 = DocumentChunk(
        chunk_id="C2",
        text="Passage concernant une autre personne",
        id_dossier="DOSSIER_001",
        id_entretien="ENT_001",
        id_passage="P2",
        source_start=0,
        source_end=35,
        metadata={"id_personne": "PERS_002"},
    )

    chunk3 = DocumentChunk(
        chunk_id="C3",
        text="Passage concernant plusieurs personnes",
        id_dossier="DOSSIER_001",
        id_entretien="ENT_002",
        id_passage="P3",
        source_start=0,
        source_end=38,
        metadata={"id_personne": ["PERS_001", "PERS_003"]},
    )

    chunk4 = DocumentChunk(
        chunk_id="C4",
        text="Passage d'un autre dossier",
        id_dossier="DOSSIER_002",
        id_entretien="ENT_001",
        id_passage="P4",
        source_start=0,
        source_end=26,
        metadata={"id_personne": "PERS_001"},
    )

    return [
        VectorSearchHit(chunk=chunk1, similarity=0.9),
        VectorSearchHit(chunk=chunk2, similarity=0.8),
        VectorSearchHit(chunk=chunk3, similarity=0.7),
        VectorSearchHit(chunk=chunk4, similarity=0.95),
    ]


def test_matches_person_id(retrieval_request, hits):
    results = search_by_person(hits, retrieval_request, "PERS_001")

    assert [hit.chunk.chunk_id for hit in results] == ["C1", "C3"]


def test_returns_empty_when_person_not_found(retrieval_request, hits):
    results = search_by_person(hits, retrieval_request, "UNKNOWN")

    assert results == []


def test_enforces_dossier_isolation(retrieval_request, hits):
    results = search_by_person(hits, retrieval_request, "PERS_001")

    assert all(
        hit.chunk.id_dossier == retrieval_request.id_dossier
        for hit in results
    )
    assert "C4" not in [hit.chunk.chunk_id for hit in results]


def test_applies_optional_interview_filter(hits):
    request = RetrievalRequest(
        query="recherche",
        id_dossier="DOSSIER_001",
        id_entretien="ENT_001",
        min_similarity=0.0,
    )

    results = search_by_person(hits, request, "PERS_001")

    assert [hit.chunk.chunk_id for hit in results] == ["C1"]


def test_applies_similarity_threshold(retrieval_request, hits):
    results = search_by_person(hits, retrieval_request, "PERS_001")

    assert all(hit.similarity >= 0.5 for hit in results)


def test_preserves_original_hits_and_scores(retrieval_request, hits):
    results = search_by_person(hits, retrieval_request, "PERS_001")

    assert results[0] is hits[0]
    assert results[0].similarity == 0.9


def test_deduplicates_same_hit(retrieval_request, hits):
    duplicated_hits = hits + [hits[0]]

    results = search_by_person(
        duplicated_hits,
        retrieval_request,
        "PERS_001",
    )

    assert [hit.chunk.chunk_id for hit in results].count("C1") == 1


def test_rejects_empty_person_id(retrieval_request, hits):
    with pytest.raises(ValueError):
        search_by_person(hits, retrieval_request, "")


def test_rejects_invalid_hit_type(retrieval_request):
    with pytest.raises(TypeError):
        search_by_person(
            [object()],
            retrieval_request,
            "PERS_001",
        )


def test_rejects_invalid_request(hits):
    with pytest.raises(TypeError):
        search_by_person(hits, "invalid", "PERS_001")
