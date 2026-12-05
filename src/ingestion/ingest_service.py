"""ETAPE 6 - Validation, audit et erreurs d'ingestion."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from sqlalchemy.orm import Session

from . import repository as repo
from .interview_parser import InterviewParseError, parse_interview
from .models import AuditIngestion
from .pdf_reader import PdfReadError, read_pdf
from .scenario_parser import ScenarioParseError, parse_scenario
from .segmenter import segment_interview


@dataclass(frozen=True)
class IngestionResult:
    ok: bool
    evenement: str
    id_dossier: str | None
    id_objet: str | None
    sha256: str | None
    erreur: str | None = None


def _audit(session: Session, *, evenement: str, statut: str,
           id_dossier: str | None, id_objet: str | None,
           sha256: str | None) -> None:
    # Aucun texte personnel ni nom n'est journalise : seulement des IDs et un statut.
    session.add(AuditIngestion(
        evenement=evenement, statut=statut, id_dossier=id_dossier,
        id_objet=id_objet, sha256=sha256,
    ))


def _audit_and_return(session: Session, result: IngestionResult,
                      statut: str) -> IngestionResult:
    with session.begin():
        _audit(session, evenement=result.evenement, statut=statut,
               id_dossier=result.id_dossier, id_objet=result.id_objet,
               sha256=result.sha256)
    return result


def ingest_scenario(session: Session, path: str | Path) -> IngestionResult:
    path = Path(path)
    try:
        pdf = read_pdf(path)
        parsed = parse_scenario(pdf.text)
    except (PdfReadError, ScenarioParseError) as exc:
        return IngestionResult(False, "scenario", None, None, None, type(exc).__name__)

    result = IngestionResult(True, "scenario", parsed.id_dossier, None, pdf.sha256)
    try:
        with session.begin():
            repo.store_scenario(session, parsed, sha256=pdf.sha256,
                                chemin_fichier=path.as_posix())
            _audit(session, evenement="scenario", statut="ingere",
                   id_dossier=parsed.id_dossier, id_objet=None, sha256=pdf.sha256)
        return result
    except repo.DoublonError:
        rejected = IngestionResult(False, "scenario", parsed.id_dossier, None,
                                   pdf.sha256, "DoublonError")
        return _audit_and_return(session, rejected, "rejet_doublon")
    except (repo.RepositoryError, ScenarioParseError, ValueError) as exc:
        rejected = IngestionResult(False, "scenario", parsed.id_dossier, None,
                                   pdf.sha256, type(exc).__name__)
        return _audit_and_return(session, rejected, "rejet_echec")


def ingest_interview(session: Session, path: str | Path) -> IngestionResult:
    path = Path(path)
    try:
        pdf = read_pdf(path)
        parsed = parse_interview(pdf.text)
        drafts = segment_interview(parsed)
    except (PdfReadError, InterviewParseError, ValueError) as exc:
        return IngestionResult(False, "entretien", None, None, None, type(exc).__name__)

    id_entretien = f"{parsed.id_dossier}/{parsed.code_entretien}"
    result = IngestionResult(True, "entretien", parsed.id_dossier,
                             id_entretien, pdf.sha256)
    try:
        with session.begin():
            repo.store_interview(session, parsed, drafts, sha256=pdf.sha256,
                                 chemin_fichier=path.as_posix())
            _audit(session, evenement="entretien", statut="ingere",
                   id_dossier=parsed.id_dossier, id_objet=id_entretien,
                   sha256=pdf.sha256)
        return result
    except repo.DoublonError:
        rejected = IngestionResult(False, "entretien", parsed.id_dossier,
                                   id_entretien, pdf.sha256, "DoublonError")
        return _audit_and_return(session, rejected, "rejet_doublon")
    except (repo.RepositoryError, ValueError) as exc:
        rejected = IngestionResult(False, "entretien", parsed.id_dossier,
                                   id_entretien, pdf.sha256, type(exc).__name__)
        return _audit_and_return(session, rejected, "rejet_echec")
