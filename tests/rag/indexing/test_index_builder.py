"""Part 2 - index builder: idempotence, incremental sync, safety."""

from __future__ import annotations

from dataclasses import replace

import pytest

from src.rag.indexing.embeddings import HashingEmbeddingService
from src.rag.indexing.index_builder import (
    IndexBuildError,
    build_index,
    check_index,
    load_retriever,
)
from src.rag.indexing.vector_store import NumpyVectorStore, VectorStoreError
from src.rag.retrieval.retriever import AdaptiveRetriever
from src.rag.schemas import DocumentChunk, RetrievalRequest


class CountingEmbedder(HashingEmbeddingService):
    def __init__(self, dimension=512):
        super().__init__(dimension)
        self.embedded_texts = []

    def embed_documents(self, texts):
        self.embedded_texts.extend(texts)
        return super().embed_documents(texts)


class FailingEmbedder:
    model_name = "hashing:512"

    def embed_documents(self, texts):
        raise RuntimeError("Ollama is down")


def make_chunk(chunk_id, text, dossier="CASE_001", **meta):
    entretien = f"{dossier}/interview_001"
    return DocumentChunk(
        chunk_id=chunk_id, text=text, id_dossier=dossier, id_entretien=entretien,
        id_passage=f"{entretien}#01", source_start=0, source_end=len(text),
        metadata={"type_passage": "declaration", **meta},
    )


def corpus():
    return [
        make_chunk("c1", "J'ai remarqué un badge magnétique bleu."),
        make_chunk("c2", "Le fichier a été reçu sur une messagerie dédiée."),
        make_chunk("c3", "Une enveloppe rouge a été posée sur le comptoir.", dossier="CASE_002"),
    ]


def test_first_build_embeds_everything_and_persists(tmp_path):
    embedder = CountingEmbedder()
    report = build_index(corpus(), embedder, tmp_path / "idx")

    assert (report.total_chunks, report.embedded, report.reused, report.removed) == (3, 3, 0, 0)
    assert report.started_from_scratch and report.dimension == 512
    assert report.model_name == "hashing:512"
    assert NumpyVectorStore.exists(tmp_path / "idx")


def test_building_twice_is_idempotent(tmp_path):
    build_index(corpus(), CountingEmbedder(), tmp_path / "idx")

    embedder = CountingEmbedder()
    report = build_index(corpus(), embedder, tmp_path / "idx")

    assert (report.total_chunks, report.embedded, report.reused) == (3, 0, 3)
    assert not report.started_from_scratch
    assert embedder.embedded_texts == []  # nothing recomputed
    assert len(NumpyVectorStore.load(tmp_path / "idx")) == 3  # no duplicates


def test_only_changed_text_is_reembedded(tmp_path):
    build_index(corpus(), CountingEmbedder(), tmp_path / "idx")

    chunks = corpus()
    chunks[1] = make_chunk("c2", "Le fichier horodaté indique 02 h 41.")
    embedder = CountingEmbedder()
    report = build_index(chunks, embedder, tmp_path / "idx")

    assert (report.embedded, report.reused) == (1, 2)
    assert embedder.embedded_texts == ["Le fichier horodaté indique 02 h 41."]
    assert NumpyVectorStore.load(tmp_path / "idx").get_chunk("c2").text.endswith("02 h 41.")


def test_metadata_or_offset_change_refreshes_the_record_without_reembedding(tmp_path):
    build_index(corpus(), CountingEmbedder(), tmp_path / "idx")

    chunks = corpus()
    chunks[0] = replace(chunks[0], source_start=5, source_end=500, metadata={"type_passage": "reponse"})
    embedder = CountingEmbedder()
    report = build_index(chunks, embedder, tmp_path / "idx")

    stored = NumpyVectorStore.load(tmp_path / "idx").get_chunk("c1")
    assert report.embedded == 0 and embedder.embedded_texts == []
    assert (stored.source_start, stored.source_end) == (5, 500)
    assert stored.metadata["type_passage"] == "reponse"


def test_question_in_metadata_is_part_of_the_embedded_text(tmp_path):
    chunk = make_chunk("c1", "Je suis voisin.", question="Quel est votre lien ?")
    embedder = CountingEmbedder()

    build_index([chunk], embedder, tmp_path / "idx")

    assert embedder.embedded_texts == ["Quel est votre lien ?\nJe suis voisin."]
    assert NumpyVectorStore.load(tmp_path / "idx").get_chunk("c1").text == "Je suis voisin."


def test_chunks_that_left_the_corpus_are_removed(tmp_path):
    build_index(corpus(), CountingEmbedder(), tmp_path / "idx")

    report = build_index(corpus()[:2], CountingEmbedder(), tmp_path / "idx")

    assert (report.total_chunks, report.removed, report.embedded) == (2, 1, 0)
    assert NumpyVectorStore.load(tmp_path / "idx").chunk_ids() == ["c1", "c2"]


def test_dossier_sync_leaves_other_dossiers_untouched(tmp_path):
    build_index(corpus(), CountingEmbedder(), tmp_path / "idx")

    only_new = [make_chunk("c9", "Nouvelle déclaration du premier dossier.")]
    report = build_index(only_new, CountingEmbedder(), tmp_path / "idx", id_dossier="CASE_001")

    # c1 and c2 (CASE_001) left the scope's corpus; c3 (CASE_002) is preserved
    assert report.removed == 2
    assert NumpyVectorStore.load(tmp_path / "idx").chunk_ids() == ["c3", "c9"]


def test_chunks_of_another_dossier_are_refused_in_dossier_mode(tmp_path):
    with pytest.raises(IndexBuildError, match="CASE_002"):
        build_index(corpus(), CountingEmbedder(), tmp_path / "idx", id_dossier="CASE_001")


def test_model_change_restarts_from_scratch(tmp_path):
    build_index(corpus(), CountingEmbedder(512), tmp_path / "idx")

    report = build_index(corpus(), CountingEmbedder(256), tmp_path / "idx")

    assert report.started_from_scratch and report.embedded == 3 and report.dimension == 256
    assert NumpyVectorStore.load(tmp_path / "idx").model_name == "hashing:256"


def test_model_change_is_refused_in_dossier_mode(tmp_path):
    build_index(corpus(), CountingEmbedder(512), tmp_path / "idx")

    with pytest.raises(IndexBuildError, match="Rebuild the whole index"):
        build_index(corpus()[:2], CountingEmbedder(256), tmp_path / "idx", id_dossier="CASE_001")


def test_rebuild_flag_reembeds_everything(tmp_path):
    build_index(corpus(), CountingEmbedder(), tmp_path / "idx")

    report = build_index(corpus(), CountingEmbedder(), tmp_path / "idx", rebuild=True)

    assert report.embedded == 3 and report.started_from_scratch


def test_embedding_failure_leaves_the_existing_index_intact(tmp_path):
    build_index(corpus(), CountingEmbedder(), tmp_path / "idx")
    before = NumpyVectorStore.load(tmp_path / "idx")

    changed = corpus()
    changed[0] = make_chunk("c1", "Texte complètement différent.")

    with pytest.raises(IndexBuildError, match="not modified"):
        build_index(changed, FailingEmbedder(), tmp_path / "idx")

    after = NumpyVectorStore.load(tmp_path / "idx")
    assert after.chunk_ids() == before.chunk_ids()
    assert after.get_chunk("c1").text == before.get_chunk("c1").text


def test_input_validation(tmp_path):
    duplicated = [make_chunk("c1", "Texte un."), make_chunk("c1", "Texte deux.")]

    with pytest.raises(IndexBuildError, match="Duplicate"):
        build_index(duplicated, CountingEmbedder(), tmp_path / "idx")
    with pytest.raises(IndexBuildError, match="No chunks"):
        build_index([], CountingEmbedder(), tmp_path / "idx")
    assert not (tmp_path / "idx").exists()
    with pytest.raises(TypeError):
        build_index(corpus(), object(), tmp_path / "idx")


@pytest.mark.parametrize("dossier", [None, "CASE_001"])
def test_an_empty_input_never_erases_an_existing_index(tmp_path, dossier):
    build_index(corpus(), CountingEmbedder(), tmp_path / "idx")

    with pytest.raises(IndexBuildError, match="not modified"):
        build_index([], CountingEmbedder(), tmp_path / "idx", id_dossier=dossier)

    assert len(NumpyVectorStore.load(tmp_path / "idx")) == 3


def test_max_chars_is_recorded_and_cannot_be_mixed_between_dossiers(tmp_path):
    build_index(corpus(), CountingEmbedder(), tmp_path / "idx", max_chars=800)
    assert NumpyVectorStore.load(tmp_path / "idx").max_chars == 800

    with pytest.raises(IndexBuildError, match="max_chars=800"):
        build_index(corpus()[:2], CountingEmbedder(), tmp_path / "idx",
                    id_dossier="CASE_001", max_chars=300)


# ------------------------------------------------------------------ freshness
@pytest.fixture()
def store(tmp_path):
    build_index(corpus(), HashingEmbeddingService(), tmp_path / "idx")
    return NumpyVectorStore.load(tmp_path / "idx")


def test_a_fresh_index_is_current_for_the_corpus_and_for_one_dossier(store):
    assert check_index(store, corpus(), expected_model="hashing:512", expected_dimension=512).is_current
    assert check_index(store, corpus()[:2], id_dossier="CASE_001").is_current


def test_added_removed_and_changed_chunks_make_the_index_stale(store):
    chunks = [
        corpus()[0],
        make_chunk("c3", "Une enveloppe verte.", dossier="CASE_002"),
        make_chunk("c4", "Nouvelle déclaration."),
    ]
    status = check_index(store, chunks)

    assert not status.is_current
    assert status.validation.missing_chunk_ids == ("c4",)
    assert status.validation.extra_chunk_ids == ("c2",)
    assert status.validation.changed_chunk_ids == ("c3",)
    # CASE_002 changed too, but it is out of scope when only CASE_001 is checked
    only = check_index(store, [chunks[0], chunks[2]], id_dossier="CASE_001").validation
    assert (only.missing_chunk_ids, only.extra_chunk_ids, only.changed_chunk_ids) == (("c4",), ("c2",), ())


def test_changed_offsets_or_metadata_are_detected_even_with_the_same_text(store):
    chunks = corpus()
    chunks[0] = replace(chunks[0], source_start=5, source_end=500)
    chunks[1] = replace(chunks[1], metadata={"type_passage": "declaration", "personne": "Autre"})

    status = check_index(store, chunks)

    assert status.validation.is_current  # the hashes only cover the embedded text
    assert status.outdated_records == ("c1", "c2") and not status.is_current


def test_model_and_dimension_mismatch_are_reported(store):
    status = check_index(store, corpus(), expected_model="ollama:bge-m3", expected_dimension=1024)

    assert status.validation.model_mismatch and status.validation.dimension_mismatch
    assert not status.is_current


# ------------------------------------------------------------------ wiring
def test_load_retriever_returns_a_working_adaptive_retriever(tmp_path):
    embedder = HashingEmbeddingService()
    build_index(corpus(), embedder, tmp_path / "idx")

    retriever = load_retriever(embedder, tmp_path / "idx")
    hits = retriever.retrieve(
        RetrievalRequest(query="badge magnétique bleu", top_k=2, id_dossier="CASE_001")
    )

    assert isinstance(retriever, AdaptiveRetriever)
    assert hits[0].chunk.chunk_id == "c1"
    assert all(0.0 <= h.similarity <= 1.0 for h in hits)


def test_retriever_dossier_filter_never_leaks(tmp_path):
    embedder = HashingEmbeddingService()
    build_index(corpus(), embedder, tmp_path / "idx")
    retriever = load_retriever(embedder, tmp_path / "idx")

    hits = retriever.retrieve(
        RetrievalRequest(query="enveloppe rouge comptoir", top_k=5, id_dossier="CASE_001")
    )

    assert hits and {h.chunk.id_dossier for h in hits} == {"CASE_001"}


def test_load_retriever_refuses_a_missing_index_or_another_model(tmp_path):
    with pytest.raises(VectorStoreError, match="No index"):
        load_retriever(HashingEmbeddingService(), tmp_path / "nope")

    build_index(corpus(), HashingEmbeddingService(512), tmp_path / "idx")

    with pytest.raises(VectorStoreError, match="Rebuild"):
        load_retriever(HashingEmbeddingService(256), tmp_path / "idx")
