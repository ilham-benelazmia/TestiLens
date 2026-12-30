
import pytest

from src.rag.schemas import (
    DocumentChunk,
    RetrievalRequest,
    VectorSearchHit,
)
from src.rag.retrieval.graph_search import search_by_graph


def make_hit(
    chunk_id,
    id_passage,
    id_dossier="CASE_001",
    id_entretien="INT_001",
    similarity=0.8,
):
    text = f"Texte du passage {id_passage}"

    chunk = DocumentChunk(
        chunk_id=chunk_id,
        text=text,
        id_dossier=id_dossier,
        id_entretien=id_entretien,
        id_passage=id_passage,
        source_start=0,
        source_end=len(text),
    )

    return VectorSearchHit(
        chunk=chunk,
        similarity=similarity,
    )


@pytest.fixture
def retrieval_request():
    return RetrievalRequest(
        query="rechercher un événement",
        id_dossier="CASE_001",
    )


def test_returns_chunks_referenced_by_graph(retrieval_request):
    hit1 = make_hit("C1", "PASS_001")
    hit2 = make_hit("C2", "PASS_002")
    hit3 = make_hit("C3", "PASS_003")

    graph_data = {
        "passages": [
            {"id_passage": "PASS_001", "doublon": False},
            {"id_passage": "PASS_003", "doublon": False},
        ],
        "evenements": [],
    }

    results = search_by_graph(
        [hit1, hit2, hit3],
        retrieval_request,
        graph_data,
    )

    assert results == [hit1, hit3]


def test_excludes_duplicate_passages(retrieval_request):
    hit1 = make_hit("C1", "PASS_001")
    hit2 = make_hit("C2", "PASS_002")

    graph_data = {
        "passages": [
            {"id_passage": "PASS_001", "doublon": True},
            {"id_passage": "PASS_002", "doublon": False},
        ],
        "evenements": [],
    }

    results = search_by_graph(
        [hit1, hit2],
        retrieval_request,
        graph_data,
    )

    assert results == [hit2]


def test_filters_by_dossier(retrieval_request):
    valid_hit = make_hit("C1", "PASS_001", id_dossier="CASE_001")
    other_hit = make_hit("C2", "PASS_001", id_dossier="CASE_002")

    graph_data = {
        "passages": [
            {"id_passage": "PASS_001", "doublon": False}
        ],
        "evenements": [],
    }

    results = search_by_graph(
        [valid_hit, other_hit],
        retrieval_request,
        graph_data,
    )

    assert results == [valid_hit]


def test_filters_by_interview():
    retrieval_request = RetrievalRequest(
        query="rechercher un événement",
        id_dossier="CASE_001",
        id_entretien="INT_002",
    )

    hit1 = make_hit("C1", "PASS_001", id_entretien="INT_001")
    hit2 = make_hit("C2", "PASS_001", id_entretien="INT_002")

    graph_data = {
        "passages": [
            {"id_passage": "PASS_001", "doublon": False}
        ],
        "evenements": [],
    }

    results = search_by_graph(
        [hit1, hit2],
        retrieval_request,
        graph_data,
    )

    assert results == [hit2]


def test_event_passage_reference_is_used(retrieval_request):
    hit1 = make_hit("C1", "PASS_EVENT")
    hit2 = make_hit("C2", "PASS_OTHER")

    graph_data = {
        "passages": [],
        "evenements": [
            {"id_passage": "PASS_EVENT"}
        ],
    }

    results = search_by_graph(
        [hit1, hit2],
        retrieval_request,
        graph_data,
    )

    assert results == [hit1]


def test_preserves_original_hits_and_similarity(retrieval_request):
    hit1 = make_hit("C1", "PASS_001", similarity=0.65)
    hit2 = make_hit("C2", "PASS_002", similarity=0.92)

    graph_data = {
        "passages": [
            {"id_passage": "PASS_001", "doublon": False},
            {"id_passage": "PASS_002", "doublon": False},
        ],
        "evenements": [],
    }

    results = search_by_graph(
        [hit1, hit2],
        retrieval_request,
        graph_data,
    )

    assert results == [hit2, hit1]
    assert results[0] is hit2
    assert results[1] is hit1
    assert results[0].similarity == 0.92
    assert results[1].similarity == 0.65


def test_returns_empty_when_graph_has_no_matching_passages(
    retrieval_request,
):
    hit = make_hit("C1", "PASS_001")

    graph_data = {
        "passages": [],
        "evenements": [],
    }

    results = search_by_graph(
        [hit],
        retrieval_request,
        graph_data,
    )

    assert results == []


def test_rejects_invalid_graph_data_type(retrieval_request):
    with pytest.raises(TypeError):
        search_by_graph(
            [],
            retrieval_request,
            [],
        )
