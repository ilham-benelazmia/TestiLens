
import pytest

from src.rag.indexing.vector_store import NumpyVectorStore
from src.rag.schemas import DocumentChunk
from src.rag.retrieval.index_validation import validate_index


@pytest.fixture
def store():
    vector_store = NumpyVectorStore(
        model_name="test-model",
        dimension=3,
    )

    chunk1 = DocumentChunk(
        chunk_id="C1",
        text="Premier passage",
        id_dossier="D1",
        id_entretien="E1",
        id_passage="P1",
        source_start=0,
        source_end=15,
    )

    chunk2 = DocumentChunk(
        chunk_id="C2",
        text="Deuxième passage",
        id_dossier="D1",
        id_entretien="E1",
        id_passage="P2",
        source_start=0,
        source_end=16,
    )

    vector_store.upsert(chunk1, [1.0, 0.0, 0.0], "hash-C1")
    vector_store.upsert(chunk2, [0.0, 1.0, 0.0], "hash-C2")

    return vector_store


def test_valid_index_is_current(store):
    result = validate_index(
        store,
        {"C1": "hash-C1", "C2": "hash-C2"},
        expected_model="test-model",
        expected_dimension=3,
    )

    assert result.is_current
    assert not result.is_stale


def test_detects_missing_chunk(store):
    result = validate_index(
        store,
        {"C1": "hash-C1", "C2": "hash-C2", "C3": "hash-C3"},
    )

    assert result.is_stale
    assert result.missing_chunk_ids == ("C3",)


def test_detects_extra_chunk(store):
    result = validate_index(
        store,
        {"C1": "hash-C1"},
    )

    assert result.is_stale
    assert result.extra_chunk_ids == ("C2",)


def test_detects_changed_content_hash(store):
    result = validate_index(
        store,
        {"C1": "new-hash", "C2": "hash-C2"},
    )

    assert result.is_stale
    assert result.changed_chunk_ids == ("C1",)


def test_detects_model_mismatch(store):
    result = validate_index(
        store,
        {"C1": "hash-C1", "C2": "hash-C2"},
        expected_model="another-model",
    )

    assert result.is_stale
    assert result.model_mismatch


def test_detects_dimension_mismatch(store):
    result = validate_index(
        store,
        {"C1": "hash-C1", "C2": "hash-C2"},
        expected_dimension=10,
    )

    assert result.is_stale
    assert result.dimension_mismatch


def test_detects_multiple_stale_conditions(store):
    result = validate_index(
        store,
        {"C1": "changed", "C3": "hash-C3"},
        expected_model="wrong-model",
        expected_dimension=10,
    )

    assert result.is_stale
    assert result.missing_chunk_ids == ("C3",)
    assert result.extra_chunk_ids == ("C2",)
    assert result.changed_chunk_ids == ("C1",)
    assert result.model_mismatch
    assert result.dimension_mismatch


def test_empty_matching_index_is_current():
    empty_store = NumpyVectorStore("test-model", 3)

    result = validate_index(empty_store, {})

    assert result.is_current


def test_rejects_invalid_expected_hashes(store):
    with pytest.raises(TypeError):
        validate_index(store, ["C1", "C2"])


def test_rejects_empty_chunk_id(store):
    with pytest.raises(ValueError):
        validate_index(store, {"": "hash"})


def test_rejects_empty_fingerprint(store):
    with pytest.raises(ValueError):
        validate_index(store, {"C1": ""})


def test_does_not_modify_store(store):
    before_ids = store.chunk_ids()
    before_hashes = {
        chunk_id: store.get_hash(chunk_id)
        for chunk_id in before_ids
    }

    validate_index(
        store,
        {"C1": "hash-C1"},
    )

    assert store.chunk_ids() == before_ids
    assert {
        chunk_id: store.get_hash(chunk_id)
        for chunk_id in before_ids
    } == before_hashes
