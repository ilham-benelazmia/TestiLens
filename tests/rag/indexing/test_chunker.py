"""Part 1 - selection and chunking rules."""

from __future__ import annotations

import pytest

from src.ingestion.text_utils import normalize_ws
from src.nlp.data_loader.interview_loader import load_interview
from src.nlp.preprocessing.text_preprocessor import preprocess_interview
from src.rag.indexing import (
    ChunkingConfig,
    build_embedding_text,
    chunk_interview,
    skip_reason,
)
from src.rag.schemas import DocumentChunk

from .conftest import add_dossier, add_interview, make_interview


def processed(Session, case="CASE_900", code="interview_001"):
    with Session() as session:
        return preprocess_interview(load_interview(session, case, f"{case}/{code}"))


def test_only_declaration_and_non_duplicate_answers_are_indexed(seeded):
    p = processed(seeded)
    chunks = chunk_interview(p)

    assert [c.id_passage for c in chunks] == [
        "CASE_900/interview_001#01",  # declaration
        "CASE_900/interview_001#03",  # answer 1
        "CASE_900/interview_001#07",  # answer 3
    ]
    assert all(isinstance(c, DocumentChunk) for c in chunks)


def test_skip_reasons(seeded):
    p = processed(seeded)
    reasons = {x.source.ordre: skip_reason(x) for x in p.passages}

    assert reasons == {
        1: None,
        2: "type_not_indexed",
        3: None,
        4: "type_not_indexed",
        5: "duplicate",  # answer == declaration
        6: "type_not_indexed",
        7: None,
    }


def test_duplicates_can_be_kept_when_configured(seeded):
    chunks = chunk_interview(
        processed(seeded), ChunkingConfig(skip_duplicates=False)
    )
    assert "CASE_900/interview_001#05" in {c.id_passage for c in chunks}


def test_identifiers_follow_the_project_conventions(seeded):
    for chunk in chunk_interview(processed(seeded)):
        assert chunk.id_dossier == "CASE_900"
        assert chunk.id_entretien == "CASE_900/interview_001"  # composed form
        assert chunk.id_passage.startswith("CASE_900/interview_001#")
        assert chunk.chunk_id == f"{chunk.id_passage}:chunk:{chunk.chunk_index}"


def test_whole_passage_keeps_g3_offsets_and_exact_text(seeded):
    p = processed(seeded)
    by_id = {x.source.id_passage: x for x in p.passages}

    for chunk in chunk_interview(p):
        passage = by_id[chunk.id_passage]
        assert chunk.text == passage.texte
        assert (chunk.source_start, chunk.source_end) == (
            passage.source.debut,
            passage.source.fin,
        )
        assert normalize_ws(
            p.transcription_originale[chunk.source_start:chunk.source_end]
        ) == chunk.text


def test_line_break_inside_a_sentence_is_normalized_but_offsets_stay_original(seeded):
    p = processed(seeded)
    declaration = chunk_interview(p)[0]

    assert "07 h 42" in declaration.text
    assert "07\nh 42" in p.transcription_originale[
        declaration.source_start:declaration.source_end
    ]


def test_metadata(seeded):
    chunks = {c.id_passage: c for c in chunk_interview(processed(seeded))}

    declaration = chunks["CASE_900/interview_001#01"]
    answer = chunks["CASE_900/interview_001#03"]

    assert declaration.metadata["type_passage"] == "declaration"
    assert declaration.metadata["personne"] == "Awa Test"
    assert declaration.metadata["role"] == "voisin de palier"
    assert declaration.metadata["id_personne"] == "CASE_900/P1"
    assert "question" not in declaration.metadata

    assert answer.metadata["type_passage"] == "reponse"
    assert answer.metadata["id_passage_question"] == "CASE_900/interview_001#02"
    assert answer.metadata["question"] == "Quel est votre lien avec cette affaire ?"


def test_embedding_text_prepends_question_without_touching_chunk_text(seeded):
    chunks = {c.id_passage: c for c in chunk_interview(processed(seeded))}
    answer = chunks["CASE_900/interview_001#03"]
    declaration = chunks["CASE_900/interview_001#01"]

    assert build_embedding_text(answer) == (
        "Quel est votre lien avec cette affaire ?\n" + answer.text
    )
    assert answer.text == "Je suis voisin de palier."
    assert build_embedding_text(declaration) == declaration.text


# ------------------------------------------------------------------ splitting
def test_long_passage_is_split_on_sentence_boundaries_with_exact_offsets(seeded):
    p = processed(seeded)
    chunks = [
        c
        for c in chunk_interview(p, ChunkingConfig(max_chars=60))
        if c.id_passage == "CASE_900/interview_001#01"
    ]

    assert len(chunks) > 1
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))
    assert len({c.chunk_id for c in chunks}) == len(chunks)

    for chunk in chunks:
        assert len(chunk.text) <= 60
        assert chunk.text.endswith((".", "!", "?"))  # never cut mid-sentence
        assert normalize_ws(
            p.transcription_originale[chunk.source_start:chunk.source_end]
        ) == chunk.text

    # chunks are ordered, non overlapping, and together cover the whole passage
    assert [c.source_start for c in chunks] == sorted(c.source_start for c in chunks)
    assert all(a.source_end <= b.source_start for a, b in zip(chunks, chunks[1:]))
    assert normalize_ws(" ".join(c.text for c in chunks)) == p.passages[0].texte


def test_sentence_longer_than_max_is_kept_whole(Session):
    long_sentence = "Je n'ai " + "vraiment " * 30 + "rien vu du tout."
    add_dossier(Session, "CASE_900")
    add_interview(Session, make_interview(declaration=[long_sentence]))

    chunks = [
        c
        for c in chunk_interview(processed(Session), ChunkingConfig(max_chars=50))
        if c.id_passage.endswith("#01")
    ]

    assert len(chunks) == 1
    assert chunks[0].text == long_sentence


def test_default_max_chars_keeps_short_passages_whole(seeded):
    assert all(c.chunk_index == 0 for c in chunk_interview(processed(seeded)))


@pytest.mark.parametrize("value", [0, -5, True, 1.5])
def test_invalid_max_chars_is_rejected(value):
    with pytest.raises(ValueError):
        ChunkingConfig(max_chars=value)


def test_empty_indexed_types_is_rejected():
    with pytest.raises(ValueError):
        ChunkingConfig(indexed_types=frozenset())
