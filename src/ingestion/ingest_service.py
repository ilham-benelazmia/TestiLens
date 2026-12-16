"""ETAPE 6 - Validation, audit et erreurs d'ingestion."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from sqlalchemy.exc import IntegrityError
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


def _audit(
    session: Session,
    *,
    evenement: str,
    statut: str,
    id_dossier: str | None,
    id_objet: str | None,
    sha256: str | None,
) -> None:
    session.add(AuditIngestion(
        evenement=evenement,
        statut=statut,
        id_dossier=id_dossier,
        id_objet=id_objet,
        sha256=sha256,
    ))


def _audit_and_return(
    session: Session,
    result: IngestionResult,
    statut: str,
) -> IngestionResult:
    with session.begin():
        _audit(
            session,
            evenement=result.evenement,
            statut=statut,
            id_dossier=result.id_dossier,
            id_objet=result.id_objet,
            sha256=result.sha256,
        )
    return result


def _reject(
    session: Session,
    *,
    evenement: str,
    id_dossier: str | None,
    id_objet: str | None,
    sha256: str | None,
    erreur: str,
    statut: str = "rejet_echec",
) -> IngestionResult:
    result = IngestionResult(
        False, evenement, id_dossier, id_objet, sha256, erreur
    )
    return _audit_and_return(session, result, statut)


def _candidate_ids(path: Path, evenement: str):
    """Identifiants déduits du nom du fichier, sans lire son contenu."""
    id_dossier = path.parent.name or None

    id_objet = None
    if evenement == "entretien" and id_dossier:
        id_objet = f"{id_dossier}/{path.stem}"

    return id_dossier, id_objet


def ingest_scenario(session: Session, path: str | Path) -> IngestionResult:
    path = Path(path)

    try:
        pdf = read_pdf(path)
    except (PdfReadError, OSError) as exc:
        id_dossier, _ = _candidate_ids(path, "scenario")
        return _reject(
            session,
            evenement="scenario",
            id_dossier=id_dossier,
            id_objet=None,
            sha256=None,
            erreur=type(exc).__name__,
        )

    try:
        parsed = parse_scenario(pdf.text)
    except (ScenarioParseError, ValueError) as exc:
        id_dossier, _ = _candidate_ids(path, "scenario")
        return _reject(
            session,
            evenement="scenario",
            id_dossier=id_dossier,
            id_objet=None,
            sha256=pdf.sha256,
            erreur=type(exc).__name__,
        )

    result = IngestionResult(
        True, "scenario", parsed.id_dossier, None, pdf.sha256
    )

    try:
        with session.begin():
            repo.store_scenario(
                session,
                parsed,
                sha256=pdf.sha256,
                chemin_fichier=path.as_posix(),
            )
            _audit(
                session,
                evenement="scenario",
                statut="ingere",
                id_dossier=parsed.id_dossier,
                id_objet=None,
                sha256=pdf.sha256,
            )
        return result

    except repo.DoublonError:
        return _reject(
            session,
            evenement="scenario",
            id_dossier=parsed.id_dossier,
            id_objet=None,
            sha256=pdf.sha256,
            erreur="DoublonError",
            statut="rejet_doublon",
        )

    except (repo.RepositoryError, ValueError, IntegrityError) as exc:
        return _reject(
            session,
            evenement="scenario",
            id_dossier=parsed.id_dossier,
            id_objet=None,
            sha256=pdf.sha256,
            erreur=type(exc).__name__,
        )


def ingest_interview(session: Session, path: str | Path) -> IngestionResult:
    path = Path(path)

    try:
        pdf = read_pdf(path)
    except (PdfReadError, OSError) as exc:
        id_dossier, id_objet = _candidate_ids(path, "entretien")
        return _reject(
            session,
            evenement="entretien",
            id_dossier=id_dossier,
            id_objet=id_objet,
            sha256=None,
            erreur=type(exc).__name__,
        )

    try:
        parsed = parse_interview(pdf.text)
        drafts = segment_interview(parsed)
    except (InterviewParseError, ValueError) as exc:
        id_dossier, id_objet = _candidate_ids(path, "entretien")
        return _reject(
            session,
            evenement="entretien",
            id_dossier=id_dossier,
            id_objet=id_objet,
            sha256=pdf.sha256,
            erreur=type(exc).__name__,
        )

    id_entretien = f"{parsed.id_dossier}/{parsed.code_entretien}"

    result = IngestionResult(
        True,
        "entretien",
        parsed.id_dossier,
        id_entretien,
        pdf.sha256,
    )

    try:
        with session.begin():
            repo.store_interview(
                session,
                parsed,
                drafts,
                sha256=pdf.sha256,
                chemin_fichier=path.as_posix(),
            )
            _audit(
                session,
                evenement="entretien",
                statut="ingere",
                id_dossier=parsed.id_dossier,
                id_objet=id_entretien,
                sha256=pdf.sha256,
            )
        return result

    except repo.DoublonError:
        return _reject(
            session,
            evenement="entretien",
            id_dossier=parsed.id_dossier,
            id_objet=id_entretien,
            sha256=pdf.sha256,
            erreur="DoublonError",
            statut="rejet_doublon",
        )

    except (repo.RepositoryError, ValueError, IntegrityError) as exc:
        return _reject(
            session,
            evenement="entretien",
            id_dossier=parsed.id_dossier,
            id_objet=id_entretien,
            sha256=pdf.sha256,
            erreur=type(exc).__name__,
        )