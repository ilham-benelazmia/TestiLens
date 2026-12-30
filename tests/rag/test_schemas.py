
"""Unit tests for the shared G4 RAG schemas."""

from dataclasses import FrozenInstanceError

import pytest

from src.rag.schemas import (
    DocumentChunk,
    RetrievalRequest,
    VectorSearchHit,
)


def make_chunk(**overrides):
    data = {
        "chunk_id": "CASE_001/interview_001#01:chunk:0",
        "text": "Jean arrive devant la gare.",
        "id_dossier": "CASE_001",
        "id_entretien": "CASE_001/interview_001",
        "id_passage": "CASE_001/interview_001#01",
        "source_start": 0,
        "source_end": 27,
        "chunk_index": 0,
        "metadata": {"type_passage": "declaration"},
    }
    data.update(overrides)
    return DocumentChunk(**data)


# -------------------- DocumentChunk --------------------

def test_document_chunk_creation():
    chunk = make_chunk()

    assert chunk.id_dossier == "CASE_001"
    assert chunk.id_passage == "CASE_001/interview_001#01"
    assert chunk.text == "Jean arrive devant la gare."
    assert chunk.chunk_index == 0


def test_document_chunk_rejects_empty_text():
    with pytest.raises(ValueError):
        make_chunk(text="   ")


@pytest.mark.parametrize(
    "field",
    ["chunk_id", "id_dossier", "id_entretien", "id_passage"],
)
def test_document_chunk_rejects_empty_identifiers(field):
    with pytest.raises(ValueError):
        make_chunk(**{field: "  "})


def test_document_chunk_rejects_negative_offset():
    with pytest.raises(ValueError):
        make_chunk(source_start=-1)


def test_document_chunk_rejects_invalid_offset_order():
    with pytest.raises(ValueError):
        make_chunk(source_start=20, source_end=10)


def test_document_chunk_rejects_negative_chunk_index():
    with pytest.raises(ValueError):
        make_chunk(chunk_index=-1)


def test_document_chunk_rejects_invalid_metadata():
    with pytest.raises(TypeError):
        make_chunk(metadata=["invalid"])


def test_document_chunk_is_frozen():
    chunk = make_chunk()

    with pytest.raises(FrozenInstanceError):
        chunk.text = "Modified text"


# -------------------- RetrievalRequest --------------------

def test_retrieval_request_creation():
    request = RetrievalRequest(
        query="Que sait-on de Jean ?",
        id_dossier="CASE_001",
        top_k=5,
        min_similarity=0.7,
    )

    assert request.top_k == 5
    assert request.min_similarity == 0.7
    assert request.id_dossier == "CASE_001"


def test_retrieval_request_rejects_empty_query():
    with pytest.raises(ValueError):
        RetrievalRequest(
            query="   ",
            id_dossier="CASE_001",
        )


def test_retrieval_request_rejects_invalid_top_k():
    with pytest.raises(ValueError):
        RetrievalRequest(
            query="Jean",
            id_dossier="CASE_001",
            top_k=0,
        )


@pytest.mark.parametrize(
    "score",
    [-0.1, 1.1, float("nan"), float("inf"), True],
)
def test_retrieval_request_rejects_invalid_similarity(score):
    with pytest.raises(ValueError):
        RetrievalRequest(
            query="Jean",
            id_dossier="CASE_001",
            min_similarity=score,
        )


@pytest.mark.parametrize(
    "dossier",
    [None, "", "   ", 123],
)
def test_retrieval_request_rejects_invalid_dossier(dossier):
    with pytest.raises(ValueError):
        RetrievalRequest(
            query="Jean",
            id_dossier=dossier,
        )


def test_retrieval_request_rejects_invalid_interview():
    with pytest.raises(ValueError):
        RetrievalRequest(
            query="Jean",
            id_dossier="CASE_001",
            id_entretien="   ",
        )


def test_retrieval_request_allows_optional_interview():
    request = RetrievalRequest(
        query="Jean",
        id_dossier="CASE_001",
    )

    assert request.id_entretien is None


# -------------------- VectorSearchHit --------------------

def test_vector_search_hit_creation():
    chunk = make_chunk()
    hit = VectorSearchHit(chunk=chunk, similarity=0.92)

    assert hit.chunk == chunk
    assert hit.similarity == 0.92


@pytest.mark.parametrize(
    "score",
    [-0.1, 1.1, float("nan"), float("inf"), True],
)
def test_vector_search_hit_rejects_invalid_similarity(score):
    with pytest.raises(ValueError):
        VectorSearchHit(
            chunk=make_chunk(),
            similarity=score,
        )


def test_vector_search_hit_requires_document_chunk():
    with pytest.raises(TypeError):
        VectorSearchHit(
            chunk="invalid",
            similarity=0.9,
        )
