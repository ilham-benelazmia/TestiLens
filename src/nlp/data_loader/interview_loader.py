"""Chargement et validation des entretiens exportés par G2."""
from __future__ import annotations

from dataclasses import dataclass

from sqlalchemy.orm import Session

from src.ingestion.repository import (
    DossierExport,
    EntretienExport,
    PassageExport,
    PersonneExport,
    export_interview,
)
from src.ingestion.text_utils import normalize_ws


class InterviewDataError(ValueError):
    """Les données exportées par G2 sont incomplètes ou incohérentes."""


@dataclass(frozen=True)
class SourcePassage:
    id_passage: str
    id_entretien: str
    id_dossier: str
    ordre: int
    section: str
    type_passage: str
    texte: str
    debut: int
    fin: int
    id_passage_question: str | None
    doublon_de: str | None


@dataclass(frozen=True)
class InterviewData:
    id_dossier: str
    id_entretien: str
    dossier: DossierExport
    entretien: EntretienExport
    personne: PersonneExport
    transcription_originale: str
    passages: tuple[SourcePassage, ...]


def load_interview(
    session: Session, id_dossier: str, id_entretien: str
) -> InterviewData:
    """Récupère un entretien par l'API G2 et vérifie ses passages source."""
    exported = export_interview(session, id_dossier, id_entretien)
    transcript = exported["entretien"]["transcription_originale"]

    if exported["dossier"]["id_dossier"] != id_dossier:
        raise InterviewDataError("L'export G2 contient un dossier inattendu.")
    if exported["entretien"]["id_entretien"] != id_entretien:
        raise InterviewDataError("L'export G2 contient un entretien inattendu.")
    if exported["entretien"]["id_dossier"] != id_dossier:
        raise InterviewDataError("L'entretien exporté n'appartient pas au dossier demandé.")
    if exported["personne"]["id_dossier"] != id_dossier:
        raise InterviewDataError("La personne exportée n'appartient pas au dossier demandé.")
    if not isinstance(transcript, str) or not transcript:
        raise InterviewDataError("La transcription originale est absente ou invalide.")

    passages: list[SourcePassage] = []
    seen_ids: set[str] = set()
    for passage in exported["passages"]:
        _validate_passage(passage, transcript, id_dossier, id_entretien, seen_ids)
        passages.append(
            SourcePassage(
                id_passage=passage["id_passage"],
                id_entretien=passage["id_entretien"],
                id_dossier=passage["id_dossier"],
                ordre=passage["ordre"],
                section=passage["section"],
                type_passage=passage["type_passage"],
                texte=passage["texte"],
                debut=passage["debut"],
                fin=passage["fin"],
                id_passage_question=passage["id_passage_question"],
                doublon_de=passage["doublon_de"],
            )
        )

    if not passages:
        raise InterviewDataError("L'entretien exporté ne contient aucun passage source.")

    passage_ids = {passage.id_passage for passage in passages}
    for passage in passages:
        if normalize_ws(transcript[passage.debut:passage.fin]) != passage.texte:
            raise InterviewDataError(
                f"Les offsets du passage {passage.id_passage} ne correspondent pas au texte source."
            )
        for reference in (passage.id_passage_question, passage.doublon_de):
            if reference is not None and reference not in passage_ids:
                raise InterviewDataError(
                    f"Le passage {passage.id_passage} référence un passage absent : {reference}."
                )

    return InterviewData(
        id_dossier=id_dossier,
        id_entretien=id_entretien,
        dossier=exported["dossier"],
        entretien=exported["entretien"],
        personne=exported["personne"],
        transcription_originale=transcript,
        passages=tuple(passages),
    )


def _validate_passage(
    passage: PassageExport,
    transcript: str,
    id_dossier: str,
    id_entretien: str,
    seen_ids: set[str],
) -> None:
    start, end = passage["debut"], passage["fin"]
    passage_id = passage["id_passage"]
    if passage["id_dossier"] != id_dossier or passage["id_entretien"] != id_entretien:
        raise InterviewDataError(f"Le passage {passage_id} référence un entretien inattendu.")
    if not passage_id or passage_id in seen_ids:
        raise InterviewDataError(f"Identifiant de passage absent ou répété : {passage_id!r}.")
    if not isinstance(start, int) or not isinstance(end, int) or not 0 <= start < end <= len(transcript):
        raise InterviewDataError(f"Offsets invalides pour le passage {passage_id}.")
    if not isinstance(passage["texte"], str) or not passage["texte"]:
        raise InterviewDataError(f"Texte absent pour le passage {passage_id}.")
    seen_ids.add(passage_id)
