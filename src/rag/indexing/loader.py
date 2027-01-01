"""G4 / Part 1 - Loading interviews and producing chunks for the whole corpus.

Two interchangeable sources feed the same chunker:

1. ``build_chunks(session)``  (default, recommended)
   Reads interviews through the existing G3 loader ``load_interview`` which sits on the
   G2 repository API. It already validates ids, dossier isolation, offsets and
   references, so nothing is re-validated here.

2. ``build_chunks_from_g3_json(directory)``
   Reads the JSON files exported by G3 (``data/processed/g3_nlp/<CASE>/<interview>.json``).
   The ``metadonnees`` and ``source`` blocks are rebuilt into the same ``InterviewData``
   object and go through the same validation rules, so the chunks are the same as with the
   database. In addition, the dates and times found by G3 (``entites``) are added to the
   chunk metadata (``G3_TIME_KEYS``), where ``search_by_time`` looks for them.

Neither source ever reads ``00_REFERENCE_JSON`` (ground truth reserved for G10).

A broken interview never stops the run: it is reported in ``ChunkingResult.errors``.
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from sqlalchemy.orm import Session

from src.ingestion import repository as repo
from src.ingestion.text_utils import normalize_ws
from src.nlp.data_loader.interview_loader import (
    InterviewData,
    InterviewDataError,
    SourcePassage,
    _validate_passage,  # reuse G3's per-passage validation
    load_interview,
)
from src.nlp.preprocessing.text_preprocessor import preprocess_interview
from src.rag.indexing.chunker import (
    ChunkingConfig,
    ChunkingError,
    chunk_interview,
    skip_reason,
)
from src.rag.schemas import DocumentChunk

# Metadata added from the G3 entities: normalized dates ("2025-03-03") and times ("07:42").
# heure_approximative repeats the times that G3 marks as approximate ("vers 20 h"), so that an
# uncertain time is never presented as an exact one (RG10, RG11).
G3_TIME_KEYS = ("date_citee", "heure", "heure_approximative")


@dataclass(frozen=True, slots=True)
class LoadFailure:
    """An interview that could not be loaded or chunked."""

    source: str  # interview id, or file path for the JSON source
    message: str


@dataclass(slots=True)
class ChunkingResult:
    """Chunks plus a report, the hand-off object for Part 2."""

    chunks: list[DocumentChunk] = field(default_factory=list)
    interviews: int = 0
    passages_seen: int = 0
    passages_indexed: int = 0
    skipped: Counter = field(default_factory=Counter)
    errors: list[LoadFailure] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors

    def summary(self) -> str:
        skipped = ", ".join(
            f"{reason}={count}" for reason, count in sorted(self.skipped.items())
        ) or "none"
        return (
            f"interviews={self.interviews} passages_seen={self.passages_seen} "
            f"passages_indexed={self.passages_indexed} chunks={len(self.chunks)} "
            f"skipped[{skipped}] errors={len(self.errors)}"
        )


def _add_interview(
    result: ChunkingResult,
    interview: InterviewData,
    config: ChunkingConfig,
    g3_file: Path | None = None,
) -> None:
    """Preprocess + chunk one validated interview and update the result.

    Nothing is added to ``result`` if anything fails (all-or-nothing per interview).
    """

    processed = preprocess_interview(interview)
    chunks = chunk_interview(processed, config)

    if g3_file is not None:
        _add_g3_times(chunks, g3_file)

    known = {chunk.chunk_id for chunk in result.chunks}
    clash = known.intersection(chunk.chunk_id for chunk in chunks)

    if clash:
        raise ChunkingError(f"Duplicate chunk ids: {sorted(clash)[:3]}")

    reasons = Counter()
    for passage in processed.passages:
        reason = skip_reason(passage, config)
        if reason is not None:
            reasons[reason] += 1

    result.chunks.extend(chunks)
    result.interviews += 1
    result.passages_seen += len(processed.passages)
    result.passages_indexed += len(processed.passages) - sum(reasons.values())
    result.skipped.update(reasons)


# --------------------------------------------------------------------------- G2 / DB source
def build_chunks(
    session: Session,
    id_dossier: str | None = None,
    config: ChunkingConfig | None = None,
) -> ChunkingResult:
    """Chunk every interview in the database (or one dossier)."""

    config = config or ChunkingConfig()
    result = ChunkingResult()

    dossiers = (
        [repo.get_dossier(session, id_dossier)]
        if id_dossier is not None
        else repo.list_dossiers(session)
    )

    for dossier in dossiers:
        for entretien in repo.list_entretiens(session, dossier.id_dossier):
            try:
                interview = load_interview(
                    session, dossier.id_dossier, entretien.id_entretien
                )
                _add_interview(result, interview, config)
            except (ValueError, repo.RepositoryError) as exc:
                result.errors.append(
                    LoadFailure(entretien.id_entretien, f"{type(exc).__name__}: {exc}")
                )

    return result


# --------------------------------------------------------------------------- G3 JSON source
def load_interview_from_g3_json(path: str | Path) -> InterviewData:
    """Rebuild an ``InterviewData`` from a G3 export file and validate it."""

    path = Path(path)

    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise InterviewDataError(f"File not found: {path}") from exc
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise InterviewDataError(f"Unreadable JSON file {path}: {exc}") from exc

    if not isinstance(payload, dict):
        raise InterviewDataError(f"{path}: the JSON root must be an object.")

    try:
        id_dossier = payload["id_dossier"]
        id_entretien = payload["id_entretien"]
        meta = payload["metadonnees"]
        source = payload["source"]
        transcript = source["transcription_originale"]
        raw_passages = source["passages"]
        dossier, entretien, personne = (
            meta["dossier"], meta["entretien"], meta["personne"],
        )
    except (KeyError, TypeError) as exc:
        raise InterviewDataError(f"{path}: missing field {exc}.") from exc

    if not isinstance(transcript, str) or not transcript:
        raise InterviewDataError(f"{path}: invalid original transcript.")
    if not isinstance(raw_passages, list) or not raw_passages:
        raise InterviewDataError(f"{path}: no source passages.")

    passages: list[SourcePassage] = []
    seen_ids: set[str] = set()

    for raw in raw_passages:
        try:
            _validate_passage(raw, transcript, id_dossier, id_entretien, seen_ids)
            passages.append(
                SourcePassage(
                    id_passage=raw["id_passage"],
                    id_entretien=raw["id_entretien"],
                    id_dossier=raw["id_dossier"],
                    ordre=raw["ordre"],
                    section=raw["section"],
                    type_passage=raw["type_passage"],
                    texte=raw["texte"],
                    debut=raw["debut"],
                    fin=raw["fin"],
                    id_passage_question=raw.get("id_passage_question"),
                    doublon_de=raw.get("doublon_de"),
                )
            )
        except (KeyError, TypeError) as exc:
            raise InterviewDataError(f"{path}: malformed passage ({exc}).") from exc

    ids = {passage.id_passage for passage in passages}

    for passage in passages:
        if normalize_ws(transcript[passage.debut:passage.fin]) != passage.texte:
            raise InterviewDataError(
                f"{path}: offsets of {passage.id_passage} do not match its text."
            )
        for reference in (passage.id_passage_question, passage.doublon_de):
            if reference is not None and reference not in ids:
                raise InterviewDataError(
                    f"{path}: {passage.id_passage} references unknown passage {reference}."
                )

    return InterviewData(
        id_dossier=id_dossier,
        id_entretien=id_entretien,
        dossier=dossier,
        entretien=entretien,
        personne=personne,
        transcription_originale=transcript,
        passages=tuple(passages),
    )


def _add_g3_times(chunks: list[DocumentChunk], path: Path) -> None:
    """Copy the dates and times that G3 found in each chunk into its metadata."""

    entities = json.loads(path.read_text(encoding="utf-8")).get("entites") or []

    for chunk in chunks:
        found: dict[str, list[str]] = {}

        for entity in entities:
            value = entity.get("valeur_normalisee")

            if (
                entity.get("statut_normalisation") != "normalized"
                or not isinstance(value, str)
                or entity.get("id_passage") != chunk.id_passage
                or not chunk.source_start <= entity["debut_original"] < chunk.source_end
            ):
                continue

            if entity.get("type_entite") == "DATE":
                keys = ["date_citee"]
            elif entity.get("type_entite") == "TIME":
                keys = ["heure"]
                if entity.get("approximative"):
                    keys.append("heure_approximative")
            else:
                continue

            for key in keys:
                values = found.setdefault(key, [])
                if value not in values:
                    values.append(value)

        chunk.metadata.update(found)


def build_chunks_from_g3_json(
    directory: str | Path,
    config: ChunkingConfig | None = None,
) -> ChunkingResult:
    """Chunk every ``<directory>/<CASE_xxx>/<interview>.json`` exported by G3."""

    config = config or ChunkingConfig()
    result = ChunkingResult()
    directory = Path(directory)

    if not directory.is_dir():
        result.errors.append(LoadFailure(str(directory), "Directory not found."))
        return result

    for path in sorted(directory.glob("*/*.json")):
        try:
            interview = load_interview_from_g3_json(path)
            _add_interview(result, interview, config, g3_file=path)
        except (ValueError, KeyError, TypeError, AttributeError) as exc:
            result.errors.append(
                LoadFailure(str(path), f"{type(exc).__name__}: {exc}")
            )

    return result
