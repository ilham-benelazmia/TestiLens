
import pytest

from src.rag.schemas import DocumentChunk, RetrievalRequest, VectorSearchHit
from src.rag.retrieval.temporal_search import search_by_time


class FakeTemporalManager:
    def detecter_expressions_relatives(self, phrase):
        expressions = {
            "le lendemain": ["le lendemain"],
            "la veille": ["la veille"],
        }
        return expressions.get(phrase.casefold(), [])


def make_hit(
    chunk_id,
    text,
    metadata=None,
    similarity=0.8,
    id_dossier="CASE_001",
    id_entretien="INT_001",
):
    chunk = DocumentChunk(
        chunk_id=chunk_id,
        text=text,
        id_dossier=id_dossier,
        id_entretien=id_entretien,
        id_passage=f"PASS_{chunk_id}",
        source_start=0,
        source_end=len(text),
        metadata=metadata or {},
    )
    return VectorSearchHit(chunk=chunk, similarity=similarity)


@pytest.fixture
def request_obj():
    return RetrievalRequest(
        query="Que s'est-il passé le lendemain ?",
        id_dossier="CASE_001",
    )


def test_search_by_time_finds_direct_temporal_match(request_obj):
    hits = [
        make_hit("1", "Il est arrivé le lendemain de la réunion."),
        make_hit("2", "La personne a quitté son domicile."),
    ]

    results = search_by_time(
        hits, request_obj, "le lendemain", FakeTemporalManager()
    )

    assert len(results) == 1
    assert results[0].chunk.chunk_id == "1"


def test_search_by_time_finds_relative_expression(request_obj):
    hits = [
        make_hit("1", "Le lendemain, il a appelé son frère."),
        make_hit("2", "Il est arrivé le matin."),
    ]

    results = search_by_time(
        hits, request_obj, "le lendemain", FakeTemporalManager()
    )

    assert [hit.chunk.chunk_id for hit in results] == ["1"]


def test_search_by_time_checks_temporal_metadata(request_obj):
    hits = [
        make_hit(
            "1",
            "Un événement est rapporté.",
            metadata={"date_evenement": "12/05/2025"},
        ),
        make_hit(
            "2",
            "Un autre événement est rapporté.",
            metadata={"date_evenement": "14/05/2025"},
        ),
    ]

    results = search_by_time(
        hits, request_obj, "12/05/2025", FakeTemporalManager()
    )

    assert [hit.chunk.chunk_id for hit in results] == ["1"]


def test_search_by_time_isolates_dossier(request_obj):
    hits = [
        make_hit("1", "Le lendemain", id_dossier="CASE_001"),
        make_hit("2", "Le lendemain", id_dossier="CASE_002"),
    ]

    results = search_by_time(
        hits, request_obj, "le lendemain", FakeTemporalManager()
    )

    assert [hit.chunk.chunk_id for hit in results] == ["1"]


def test_search_by_time_applies_interview_filter():
    request = RetrievalRequest(
        query="Recherche temporelle",
        id_dossier="CASE_001",
        id_entretien="INT_001",
    )
    hits = [
        make_hit("1", "Le lendemain", id_entretien="INT_001"),
        make_hit("2", "Le lendemain", id_entretien="INT_002"),
    ]

    results = search_by_time(
        hits, request, "le lendemain", FakeTemporalManager()
    )

    assert [hit.chunk.chunk_id for hit in results] == ["1"]


def test_search_by_time_preserves_similarity(request_obj):
    original_hit = make_hit(
        "1", "Le lendemain", similarity=0.73
    )

    results = search_by_time(
        [original_hit], request_obj, "le lendemain", FakeTemporalManager()
    )

    assert results[0].similarity == 0.73


def test_search_by_time_returns_empty_for_empty_query(request_obj):
    hits = [make_hit("1", "Le lendemain")]

    results = search_by_time(
        hits, request_obj, "   ", FakeTemporalManager()
    )

    assert results == []


def test_search_by_time_rejects_invalid_query_type(request_obj):
    with pytest.raises(TypeError):
        search_by_time([], request_obj, None, FakeTemporalManager())
