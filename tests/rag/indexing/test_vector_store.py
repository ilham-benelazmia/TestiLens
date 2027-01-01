"""Part 2 - persistent vector store."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.rag.indexing.vector_store import NumpyVectorStore, VectorStoreError
from src.rag.schemas import DocumentChunk


def make_chunk(chunk_id, dossier="CASE_001", entretien=None, passage=None, text=None, **meta):
    entretien = entretien or f"{dossier}/interview_001"
    passage = passage or f"{entretien}#01"
    text = text or f"Fictional testimony {chunk_id}."
    return DocumentChunk(
        chunk_id=chunk_id, text=text, id_dossier=dossier, id_entretien=entretien,
        id_passage=passage, source_start=10, source_end=10 + len(text),
        metadata={"type_passage": "declaration", **meta},
    )


def make_store(entries, dim=3):
    store = NumpyVectorStore("test-model", dim)
    for chunk, vector in entries:
        store.upsert(chunk, vector, f"hash-{chunk.chunk_id}")
    return store


# ------------------------------------------------------------------ search
def test_nearest_chunk_comes_first_and_scores_are_cosines():
    store = make_store([
        (make_chunk("a"), [1, 0, 0]),
        (make_chunk("b"), [1, 1, 0]),
        (make_chunk("c"), [0, 1, 0]),
    ])

    hits = store.search([1, 0, 0], top_k=3)

    assert [h.chunk.chunk_id for h in hits] == ["a", "b", "c"]
    assert hits[0].similarity == pytest.approx(1.0)
    assert hits[1].similarity == pytest.approx(2 ** -0.5, abs=1e-6)
    assert hits[2].similarity == pytest.approx(0.0)


def test_negative_cosine_is_clamped_to_zero_and_scores_never_exceed_one():
    store = make_store([(make_chunk("a"), [1, 0, 0]), (make_chunk("b"), [-1, 0, 0])])

    hits = store.search([1, 0, 0], top_k=2)

    assert all(0.0 <= h.similarity <= 1.0 for h in hits)
    assert [h.similarity for h in hits] == [pytest.approx(1.0), 0.0]


def test_dossier_filter_is_applied_before_ranking():
    # five closer chunks in CASE_002 must not crowd out the only CASE_001 chunk
    entries = [(make_chunk(f"other{i}", dossier="CASE_002"), [1, 0.01 * i, 0]) for i in range(5)]
    entries.append((make_chunk("mine", dossier="CASE_001"), [0, 1, 0]))
    store = make_store(entries)

    hits = store.search([1, 0, 0], top_k=1, filters={"id_dossier": "CASE_001"})

    assert [h.chunk.chunk_id for h in hits] == ["mine"]


def test_interview_and_combined_filters():
    store = make_store([
        (make_chunk("a", entretien="CASE_001/interview_001"), [1, 0, 0]),
        (make_chunk("b", entretien="CASE_001/interview_002"), [1, 0, 0]),
        (make_chunk("c", dossier="CASE_002"), [1, 0, 0]),
    ])

    only_second = store.search([1, 0, 0], top_k=5, filters={"id_entretien": "CASE_001/interview_002"})
    both = store.search([1, 0, 0], top_k=5, filters={
        "id_dossier": "CASE_001", "id_entretien": "CASE_001/interview_001"})
    mismatch = store.search([1, 0, 0], top_k=5, filters={
        "id_dossier": "CASE_002", "id_entretien": "CASE_001/interview_001"})

    assert [h.chunk.chunk_id for h in only_second] == ["b"]
    assert [h.chunk.chunk_id for h in both] == ["a"]
    assert mismatch == []


def test_unknown_dossier_gives_no_results_instead_of_other_dossiers():
    store = make_store([(make_chunk("a"), [1, 0, 0])])

    assert store.search([1, 0, 0], top_k=5, filters={"id_dossier": "CASE_404"}) == []


def test_person_filter_is_applied_before_ranking():
    # five closer passages of another person must not crowd out the only passage of P2
    entries = [(make_chunk(f"p1_{i}", id_personne="CASE_001/P1"), [1, 0.01 * i, 0]) for i in range(5)]
    entries.append((make_chunk("p2", id_personne="CASE_001/P2"), [0, 1, 0]))
    entries.append((make_chunk("unknown"), [1, 0, 0]))  # no person in the metadata
    store = make_store(entries)

    hits = store.search([1, 0, 0], top_k=1,
                        filters={"id_dossier": "CASE_001", "id_personne": "CASE_001/P2"})

    assert [h.chunk.chunk_id for h in hits] == ["p2"]
    assert store.search([1, 0, 0], top_k=5, filters={
        "id_dossier": "CASE_002", "id_personne": "CASE_001/P2"}) == []


def test_dossiers_and_entretiens_list_the_content():
    store = make_store([
        (make_chunk("a", entretien="CASE_001/interview_002"), [1, 0, 0]),
        (make_chunk("b", entretien="CASE_001/interview_001"), [1, 0, 0]),
        (make_chunk("c", dossier="CASE_002"), [1, 0, 0]),
    ])

    assert store.dossiers() == ["CASE_001", "CASE_002"]
    assert store.entretiens("CASE_001") == ["CASE_001/interview_001", "CASE_001/interview_002"]
    assert store.entretiens("CASE_404") == []


@pytest.mark.parametrize("filters", [{"nope": "x"}, {"id_dossier": ""}, {"id_dossier": 3}])
def test_invalid_filters_are_rejected(filters):
    store = make_store([(make_chunk("a"), [1, 0, 0])])

    with pytest.raises(ValueError):
        store.search([1, 0, 0], top_k=1, filters=filters)


def test_ties_are_broken_by_chunk_id_and_top_k_is_respected():
    store = make_store([(make_chunk(cid), [1, 0, 0]) for cid in ("c", "a", "b")])

    assert [h.chunk.chunk_id for h in store.search([1, 0, 0], top_k=2)] == ["a", "b"]
    assert len(store.search([1, 0, 0], top_k=50)) == 3


@pytest.mark.parametrize("top_k", [0, -1, True, 2.0])
def test_invalid_top_k(top_k):
    store = make_store([(make_chunk("a"), [1, 0, 0])])

    with pytest.raises(ValueError):
        store.search([1, 0, 0], top_k=top_k)


@pytest.mark.parametrize(
    "query", [[1, 0], [1, 0, 0, 0], [0, 0, 0], [float("nan"), 0, 0], [[1, 0, 0]]]
)
def test_invalid_query_vectors(query):
    store = make_store([(make_chunk("a"), [1, 0, 0])])

    with pytest.raises(ValueError):
        store.search(query, top_k=1)


def test_empty_store_returns_nothing():
    assert NumpyVectorStore("m", 3).search([1, 0, 0], top_k=3) == []


# ------------------------------------------------------------------ content management
def test_upsert_replaces_and_remove_deletes():
    store = make_store([(make_chunk("a"), [1, 0, 0])])
    store.upsert(make_chunk("a", text="Updated text."), [0, 1, 0], "new-hash")

    assert len(store) == 1
    assert store.get_chunk("a").text == "Updated text."
    assert store.get_hash("a") == "new-hash"
    assert store.search([0, 1, 0], top_k=1)[0].similarity == pytest.approx(1.0)

    assert store.remove(["a", "missing"]) == 1
    assert len(store) == 0 and "a" not in store
    assert store.search([0, 1, 0], top_k=1) == []


def test_upsert_validation():
    store = NumpyVectorStore("m", 3)

    with pytest.raises(TypeError):
        store.upsert("not a chunk", [1, 0, 0], "h")
    with pytest.raises(ValueError):
        store.upsert(make_chunk("a"), [1, 0], "h")
    with pytest.raises(ValueError):
        store.upsert(make_chunk("a"), [0, 0, 0], "h")
    with pytest.raises(ValueError):
        store.upsert(make_chunk("a"), [1, 0, 0], "")


@pytest.mark.parametrize("model, dim", [("", 3), ("m", 0), ("m", True)])
def test_invalid_store_parameters(model, dim):
    with pytest.raises(ValueError):
        NumpyVectorStore(model, dim)


# ------------------------------------------------------------------ persistence
def sample_store():
    return make_store([
        (make_chunk("a", text="Le badge était bleu.", question="Quelle ?"), [1, 0, 0]),
        (make_chunk("b", dossier="CASE_002", text="Une enveloppe rouge."), [0, 1, 0]),
        (make_chunk("c", text="Autre déclaration é à."), [0.5, 0.5, 0]),
    ])


def test_save_and_load_roundtrip(tmp_path):
    store = sample_store()
    store.save(tmp_path / "idx")

    loaded = NumpyVectorStore.load(tmp_path / "idx", expected_model="test-model", expected_dimension=3)

    assert len(loaded) == 3 and loaded.dimension == 3 and loaded.model_name == "test-model"
    assert loaded.chunk_ids() == store.chunk_ids()
    assert loaded.get_hash("a") == "hash-a"

    for query in ([1, 0, 0], [0, 1, 0], [1, 1, 1]):
        before = [(h.chunk, h.similarity) for h in store.search(query, top_k=3)]
        after = [(h.chunk, h.similarity) for h in loaded.search(query, top_k=3)]
        assert [c for c, _ in before] == [c for c, _ in after]  # chunks, offsets, metadata identical
        assert [s for _, s in before] == pytest.approx([s for _, s in after])

    assert loaded.get_chunk("a").metadata["question"] == "Quelle ?"
    assert loaded.get_chunk("c").text == "Autre déclaration é à."


def test_overwriting_an_index_leaves_no_temporary_directories(tmp_path):
    sample_store().save(tmp_path / "idx")
    make_store([(make_chunk("z"), [1, 0, 0])]).save(tmp_path / "idx")

    assert sorted(p.name for p in tmp_path.iterdir()) == ["idx"]
    assert NumpyVectorStore.load(tmp_path / "idx").chunk_ids() == ["z"]


def test_version_information_is_kept_and_older_manifests_still_load(tmp_path):
    store = sample_store()
    store.max_chars = 800
    store.save(tmp_path / "idx")
    loaded = NumpyVectorStore.load(tmp_path / "idx")
    assert loaded.max_chars == 800 and loaded.updated_at == store.updated_at is not None

    path = tmp_path / "idx" / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    del manifest["max_chars"]  # index built before this field existed
    path.write_text(json.dumps(manifest), encoding="utf-8")
    assert NumpyVectorStore.load(tmp_path / "idx").max_chars is None


def test_previous_index_is_put_back_if_the_swap_fails(tmp_path, monkeypatch):
    sample_store().save(tmp_path / "idx")
    real_rename = Path.rename

    def fail_on_new_index(self, target):
        if self.name == "idx.tmp":
            raise PermissionError("locked by another program")
        return real_rename(self, target)

    monkeypatch.setattr(Path, "rename", fail_on_new_index)
    with pytest.raises(PermissionError):
        make_store([(make_chunk("z"), [1, 0, 0])]).save(tmp_path / "idx")

    assert NumpyVectorStore.load(tmp_path / "idx").chunk_ids() == ["a", "b", "c"]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["idx"]


def test_empty_store_roundtrip(tmp_path):
    NumpyVectorStore("m", 3).save(tmp_path / "idx")

    assert len(NumpyVectorStore.load(tmp_path / "idx")) == 0


def test_model_or_dimension_mismatch_is_refused(tmp_path):
    sample_store().save(tmp_path / "idx")

    with pytest.raises(VectorStoreError, match="Rebuild"):
        NumpyVectorStore.load(tmp_path / "idx", expected_model="another-model")
    with pytest.raises(VectorStoreError, match="dimension"):
        NumpyVectorStore.load(tmp_path / "idx", expected_dimension=8)


def test_missing_index(tmp_path):
    assert not NumpyVectorStore.exists(tmp_path / "nope")

    with pytest.raises(VectorStoreError):
        NumpyVectorStore.load(tmp_path / "nope")


def test_corrupted_files_are_reported(tmp_path):
    sample_store().save(tmp_path / "idx")
    chunks = tmp_path / "idx" / "chunks.jsonl"

    chunks.write_text(chunks.read_text(encoding="utf-8").splitlines()[0] + "\n", encoding="utf-8")
    with pytest.raises(VectorStoreError, match="inconsistent"):
        NumpyVectorStore.load(tmp_path / "idx")

    chunks.write_text("{broken\n\n\n", encoding="utf-8")
    with pytest.raises(VectorStoreError):
        NumpyVectorStore.load(tmp_path / "idx")


def test_unsupported_version_and_bad_manifest(tmp_path):
    sample_store().save(tmp_path / "idx")
    manifest = tmp_path / "idx" / "manifest.json"

    manifest.write_text(json.dumps({"version": 99}), encoding="utf-8")
    with pytest.raises(VectorStoreError, match="version"):
        NumpyVectorStore.load(tmp_path / "idx")

    manifest.write_text("nope", encoding="utf-8")
    with pytest.raises(VectorStoreError):
        NumpyVectorStore.load(tmp_path / "idx")
