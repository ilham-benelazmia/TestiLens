"""G4 / Part 1 - Passage selection and chunking.

Turns one preprocessed interview (G3 ``ProcessedInterview``) into the shared
``DocumentChunk`` objects defined in ``src.rag.schemas``.

Reused from the existing code (nothing is re-implemented):
    * ``preprocess_interview`` / ``ProcessedPassage`` (G3): normalized passage text,
      sentence boundaries, and the exact normalized -> original offset mapping
      (``span_original``).
    * ``normalize_ws`` (G2): used for the final integrity check.
    * ``DocumentChunk`` (G4 schemas): the output contract.

Policy (see docs/G4_part1_indexing.md):
    * index  : declarations and answers ("reponse")
    * skip   : questions (3 boilerplate sentences repeated in every interview)
    * skip   : answers flagged ``doublon_de`` (verbatim copy of the declaration)
    * split  : only passages longer than ``max_chars``, always on sentence boundaries
"""

from __future__ import annotations

from dataclasses import dataclass

from src.ingestion.text_utils import normalize_ws
from src.nlp.preprocessing.text_preprocessor import (
    ProcessedInterview,
    ProcessedPassage,
)
from src.rag.schemas import DocumentChunk

SKIP_TYPE_NOT_INDEXED = "type_not_indexed"
SKIP_DUPLICATE = "duplicate"


class ChunkingError(ValueError):
    """Chunking produced an inconsistent result (bad offsets, duplicate ids...)."""


@dataclass(frozen=True, slots=True)
class ChunkingConfig:
    """Chunking and selection options."""

    max_chars: int = 800
    indexed_types: frozenset[str] = frozenset({"declaration", "reponse"})
    skip_duplicates: bool = True

    def __post_init__(self) -> None:
        if type(self.max_chars) is not int or self.max_chars <= 0:
            raise ValueError("max_chars must be a positive integer.")
        if not self.indexed_types:
            raise ValueError("indexed_types cannot be empty.")


def skip_reason(
    passage: ProcessedPassage,
    config: ChunkingConfig | None = None,
) -> str | None:
    """Return why a passage is not indexed, or None if it must be indexed."""

    config = config or ChunkingConfig()

    if passage.source.type_passage not in config.indexed_types:
        return SKIP_TYPE_NOT_INDEXED

    if config.skip_duplicates and passage.source.doublon_de is not None:
        return SKIP_DUPLICATE

    return None


def build_embedding_text(chunk: DocumentChunk) -> str:
    """Text to embed for a chunk (used by Part 2).

    An answer such as "le registre indique une sortie à 21 h 32" only makes
    sense with its question, so the question is prepended when available.
    ``chunk.text`` itself is never altered: it stays the exact testimony shown
    to the LLM and cited back to the user.
    """

    question = chunk.metadata.get("question")

    if question:
        return f"{question}\n{chunk.text}"

    return chunk.text


def _local_spans(
    passage: ProcessedPassage,
    max_chars: int,
) -> list[tuple[int, int]]:
    """Spans (in the normalized passage text) of each chunk.

    A passage that fits in ``max_chars`` stays whole. Otherwise sentences are
    packed greedily; a single sentence longer than ``max_chars`` is kept whole
    rather than cut in the middle.
    """

    whole = (0, len(passage.texte))

    if len(passage.texte) <= max_chars or len(passage.phrases) <= 1:
        return [whole]

    spans: list[tuple[int, int]] = []
    first = passage.phrases[0]
    start, end = first.debut, first.fin

    for sentence in passage.phrases[1:]:
        if sentence.fin - start <= max_chars:
            end = sentence.fin
        else:
            spans.append((start, end))
            start, end = sentence.debut, sentence.fin

    spans.append((start, end))
    return spans


def chunk_interview(
    processed: ProcessedInterview,
    config: ChunkingConfig | None = None,
) -> list[DocumentChunk]:
    """Build the DocumentChunk list of one interview."""

    config = config or ChunkingConfig()

    source = processed.source
    transcript = processed.transcription_originale

    texts_by_id = {
        passage.source.id_passage: passage.texte
        for passage in processed.passages
    }

    context = {
        "id_personne": source.personne.get("id_personne"),
        "personne": source.personne.get("nom"),
        "role": source.personne.get("role"),
        "numero_session": source.entretien.get("numero_session"),
    }

    chunks: list[DocumentChunk] = []

    for passage in processed.passages:

        if skip_reason(passage, config) is not None:
            continue

        ref = passage.source

        metadata = {
            "type_passage": ref.type_passage,
            "section": ref.section,
            "ordre": ref.ordre,
            **context,
        }

        if ref.id_passage_question is not None:
            metadata["id_passage_question"] = ref.id_passage_question
            question = texts_by_id.get(ref.id_passage_question)
            if question:
                metadata["question"] = question

        spans = _local_spans(passage, config.max_chars)

        for index, (start, end) in enumerate(spans):

            text = passage.texte[start:end]

            if (start, end) == (0, len(passage.texte)):
                # Whole passage: use G3's own offsets (the shared contract).
                source_start, source_end = ref.debut, ref.fin
            else:
                source_start, source_end = passage.span_original(start, end)

            if normalize_ws(transcript[source_start:source_end]) != text:
                raise ChunkingError(
                    f"Offsets of {ref.id_passage} chunk {index} do not "
                    "match the original transcript."
                )

            chunks.append(
                DocumentChunk(
                    chunk_id=f"{ref.id_passage}:chunk:{index}",
                    text=text,
                    id_dossier=ref.id_dossier,
                    id_entretien=ref.id_entretien,
                    id_passage=ref.id_passage,
                    source_start=source_start,
                    source_end=source_end,
                    chunk_index=index,
                    metadata=dict(metadata),
                )
            )

    return chunks
