
import pytest

from src.rag.schemas import DocumentChunk, RetrievalRequest, VectorSearchHit
from src.rag.retrieval.entity_search import search_by_entities


def make_hit(chunk_id, text, metadata, similarity=0.8):
    chunk = DocumentChunk(
        chunk_id=chunk_id,
        text=text,
        id_dossier=metadata.get("id_dossier", "CASE_001"),
        id_entretien=metadata.get("id_entretien") or "INT_001",
        id_passage="PASS_001",
        source_start=0,
        source_end=len(text),
        metadata=metadata,
    )
    return VectorSearchHit(chunk=chunk, similarity=similarity)

def test_search_by_person_name():
    hits = [
        make_hit("c1", "Témoin interrogé.", {
            "id_dossier": "CASE_001",
            "personne": "Ahmed Benali",
        }),
        make_hit("c2", "Autre passage.", {
            "id_dossier": "CASE_001",
            "personne": "Fatima Zahra",
        }),
    ]

    request = RetrievalRequest(
        query="Que dit Ahmed ?",
        id_dossier="CASE_001",
    )

    results = search_by_entities(hits, request, ["Ahmed Benali"])

    assert [hit.chunk.chunk_id for hit in results] == ["c1"]


def test_search_is_case_and_accent_insensitive():
    hits = [
        make_hit("c1", "Déclaration du témoin.", {
            "id_dossier": "CASE_001",
            "personne": "José García",
        }),
    ]

    request = RetrievalRequest("José", "CASE_001")

    results = search_by_entities(hits, request, ["jose garcia"])

    assert len(results) == 1


def test_search_respects_dossier_isolation():
    hits = [
        make_hit("c1", "Ahmed est présent.", {
            "id_dossier": "CASE_002",
            "personne": "Ahmed",
        }),
    ]

    request = RetrievalRequest("Ahmed", "CASE_001")

    assert search_by_entities(hits, request, ["Ahmed"]) == []


def test_search_respects_interview_filter():
    hits = [
        make_hit("c1", "Ahmed.", {
            "id_dossier": "CASE_001",
            "id_entretien": "INT_001",
            "personne": "Ahmed",
        }),
        make_hit("c2", "Ahmed.", {
            "id_dossier": "CASE_001",
            "id_entretien": "INT_002",
            "personne": "Ahmed",
        }),
    ]

    request = RetrievalRequest(
        "Ahmed",
        "CASE_001",
        id_entretien="INT_001",
    )

    results = search_by_entities(hits, request, ["Ahmed"])

    assert [hit.chunk.chunk_id for hit in results] == ["c1"]


def test_search_preserves_original_similarity():
    hit = make_hit("c1", "Ahmed.", {
        "id_dossier": "CASE_001",
        "personne": "Ahmed",
    }, similarity=0.73)

    request = RetrievalRequest("Ahmed", "CASE_001")

    results = search_by_entities([hit], request, ["Ahmed"])

    assert results[0].similarity == 0.73


def test_search_returns_empty_for_no_entities():
    hit = make_hit("c1", "Ahmed.", {
        "id_dossier": "CASE_001",
        "personne": "Ahmed",
    })

    request = RetrievalRequest("Ahmed", "CASE_001")

    assert search_by_entities([hit], request, []) == []


def test_search_rejects_string_instead_of_entity_list():
    request = RetrievalRequest("Ahmed", "CASE_001")

    with pytest.raises(TypeError):
        search_by_entities([], request, "Ahmed")
