"""Création d'une copie de travail des passages sans modifier les sources G2."""
from __future__ import annotations

import re
from dataclasses import dataclass

from src.ingestion.text_utils import normalize_ws
from src.nlp.data_loader.interview_loader import InterviewData, SourcePassage

_SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?…])\s+")


@dataclass(frozen=True)
class SentenceText:
    texte: str
    debut: int
    fin: int


@dataclass(frozen=True)
class ProcessedPassage:
    source: SourcePassage
    texte: str
    phrases: tuple[SentenceText, ...]
    offsets_originals: tuple[tuple[int, int], ...]

    def span_original(self, debut: int, fin: int) -> tuple[int, int]:
        """Convertit un intervalle local traité en offsets absolus de transcription."""
        if not 0 <= debut < fin <= len(self.offsets_originals):
            raise ValueError("Offsets de texte traité invalides.")
        return (
            self.offsets_originals[debut][0],
            self.offsets_originals[fin - 1][1],
        )


@dataclass(frozen=True)
class ProcessedInterview:
    source: InterviewData
    transcription_originale: str
    texte_travail: str
    passages: tuple[ProcessedPassage, ...]


def preprocess_interview(interview: InterviewData) -> ProcessedInterview:
    """Normalise les espaces en copie et conserve les données source inchangées."""
    processed_passages = tuple(
        _preprocess_passage(interview.transcription_originale, source_passage)
        for source_passage in interview.passages
    )
    return ProcessedInterview(
        source=interview,
        transcription_originale=interview.transcription_originale,
        texte_travail=normalize_ws(interview.transcription_originale),
        passages=processed_passages,
    )


def _preprocess_passage(
    transcription_originale: str, source: SourcePassage
) -> ProcessedPassage:
    raw_text = transcription_originale[source.debut:source.fin]
    text, offsets_originals = _normalize_with_offsets(raw_text, source.debut)
    if text != source.texte:
        raise ValueError(
            f"Le passage {source.id_passage} ne correspond pas à sa source originale."
        )
    return ProcessedPassage(
        source=source,
        texte=text,
        phrases=_split_sentences(text),
        offsets_originals=offsets_originals,
    )


def _normalize_with_offsets(
    raw_text: str, source_start: int
) -> tuple[str, tuple[tuple[int, int], ...]]:
    characters: list[str] = []
    offsets: list[tuple[int, int]] = []
    chunks = list(re.finditer(r"\s+|\S+", raw_text))
    for index, chunk in enumerate(chunks):
        if chunk.group().isspace():
            if characters and index + 1 < len(chunks):
                characters.append(" ")
                offsets.append(
                    (source_start + chunk.start(), source_start + chunk.end())
                )
            continue
        for position, character in enumerate(chunk.group(), start=chunk.start()):
            characters.append(character)
            offsets.append((source_start + position, source_start + position + 1))
    return "".join(characters), tuple(offsets)


def _split_sentences(text: str) -> tuple[SentenceText, ...]:
    sentences: list[SentenceText] = []
    start = 0
    for boundary in _SENTENCE_BOUNDARY.finditer(text):
        end = boundary.start()
        if text[start:end].strip():
            sentences.append(SentenceText(text[start:end].strip(), start, end))
        start = boundary.end()
    if text[start:].strip():
        sentences.append(SentenceText(text[start:].strip(), start, len(text)))
    return tuple(sentences)
