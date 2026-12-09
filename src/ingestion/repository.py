"""ETAPE 4 - Acces aux donnees : TOUTES les ecritures et lectures de la base passent ici.

Principes :
    * Les fonctions de lecture exigent `id_dossier` (RG06 / RG20) : un dossier ne voit jamais les
      donnees d'un autre.
    * Aucune fonction ne fait de commit : l'appelant ouvre une transaction (`with session.begin():`),
      ce qui garantit qu'une erreur n'abime pas les donnees deja enregistrees (cahier des charges §8.6).
    * `store_interview` refuse un entretien dont le dossier n'existe pas (RG02), un doublon (meme
      SHA-256) et un identifiant deja pris par un autre fichier.
"""
from __future__ import annotations

from datetime import date, datetime
from typing import TypedDict

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from .interview_parser import ParsedInterview
from .models import Dossier, DocumentDossier, Entretien, PassageSource, Personne
from .scenario_parser import ParsedScenario
from .segmenter import PassageDraft, verify_offsets


class RepositoryError(Exception):
    """Erreur de regle de gestion."""


class DossierInconnu(RepositoryError):
    """RG02 : le dossier n'existe pas."""


class DoublonError(RepositoryError):
    """Un fichier avec le meme contenu (SHA-256) est deja enregistre."""


class ConflitIdentifiant(RepositoryError):
    """L'identifiant existe deja pour un fichier different."""


class AccesRefuse(RepositoryError):
    """RG06 : l'objet demande n'appartient pas au dossier indique."""


class DossierExport(TypedDict):
    id_dossier: str
    titre: str
    categorie: str | None
    date_faits_texte: str | None
    date_faits: date | None
    site: str | None
    voie: str | None
    incident: str | None
    personne_centrale: str | None
    fictif: bool
    cree_le: datetime


class PersonneExport(TypedDict):
    id_personne: str
    id_dossier: str
    nom: str
    role: str | None
    perimetre_connaissance: str | None


class EntretienExport(TypedDict):
    id_entretien: str
    id_dossier: str
    id_personne: str
    code_entretien: str
    numero_session: int
    date_entretien: date | None
    date_entretien_source: str | None
    ingere_le: datetime
    transcription_originale: str
    chemin_fichier: str
    sha256: str


class PassageExport(TypedDict):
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


class InterviewExport(TypedDict):
    dossier: DossierExport
    entretien: EntretienExport
    personne: PersonneExport
    passages: list[PassageExport]


# ----------------------------------------------------------------------------- ecriture
def store_scenario(session: Session, parsed: ParsedScenario, *, sha256: str, chemin_fichier: str) -> Dossier:
    """Cree (ou met a jour) le dossier a partir du scenario et conserve le PDF comme document de dossier."""
    if session.scalar(select(DocumentDossier).where(DocumentDossier.sha256 == sha256)):
        raise DoublonError(f"Scenario deja enregistre : {chemin_fichier}")
    if session.scalar(
        select(DocumentDossier).where(
            DocumentDossier.id_dossier == parsed.id_dossier, DocumentDossier.type_document == "scenario"
        )
    ):
        raise ConflitIdentifiant(f"{parsed.id_dossier} a deja un scenario different")

    dossier = session.get(Dossier, parsed.id_dossier)
    if dossier is None:
        dossier = Dossier(id_dossier=parsed.id_dossier, titre=parsed.titre)
        session.add(dossier)
    dossier.titre = parsed.titre
    dossier.categorie = parsed.categorie
    dossier.date_faits_texte = parsed.date_faits_texte
    dossier.date_faits = parsed.date_faits
    dossier.site = parsed.site
    dossier.voie = parsed.voie
    dossier.incident = parsed.incident
    dossier.personne_centrale = parsed.personne_centrale
    dossier.fictif = parsed.fictif

    session.add(
        DocumentDossier(
            id_dossier=parsed.id_dossier,
            type_document="scenario",
            chemin_fichier=chemin_fichier,
            sha256=sha256,
            texte_original=parsed.texte_original,
            indexable=False,
        )
    )
    session.flush()
    return dossier


def _get_or_create_personne(session: Session, parsed: ParsedInterview) -> Personne:
    pers = session.scalar(
        select(Personne).where(Personne.id_dossier == parsed.id_dossier, Personne.nom == parsed.nom)
    )
    if pers is not None:
        return pers
    n = session.scalar(select(func.count()).select_from(Personne).where(Personne.id_dossier == parsed.id_dossier))
    pers = Personne(
        id_personne=f"{parsed.id_dossier}/P{n + 1}",
        id_dossier=parsed.id_dossier,
        nom=parsed.nom,
        role=parsed.role,
        perimetre_connaissance=parsed.perimetre_connaissance,
    )
    session.add(pers)
    session.flush()
    return pers


def store_interview(
    session: Session,
    parsed: ParsedInterview,
    drafts: list[PassageDraft],
    *,
    sha256: str,
    chemin_fichier: str,
    date_entretien=None,
    date_entretien_source: str | None = None,
) -> Entretien:
    """Enregistre un entretien, sa personne et ses passages. Ne fait pas de commit."""
    id_dossier = parsed.id_dossier
    if session.get(Dossier, id_dossier) is None:  # RG02
        raise DossierInconnu(f"Le dossier {id_dossier} n'existe pas : entretien refuse")
    if session.scalar(select(Entretien).where(Entretien.sha256 == sha256)):
        raise DoublonError(f"Entretien deja enregistre (meme contenu) : {chemin_fichier}")

    id_entretien = f"{id_dossier}/{parsed.code_entretien}"
    if session.get(Entretien, id_entretien) is not None:
        raise ConflitIdentifiant(f"{id_entretien} existe deja avec un contenu different")

    verify_offsets(parsed, drafts)  # controle d'integrite avant ecriture

    pers = _get_or_create_personne(session, parsed)
    last = session.scalar(select(func.max(Entretien.numero_session)).where(Entretien.id_personne == pers.id_personne))
    entretien = Entretien(
        id_entretien=id_entretien,
        id_dossier=id_dossier,
        id_personne=pers.id_personne,
        code_entretien=parsed.code_entretien,
        numero_session=(last or 0) + 1,
        date_entretien=date_entretien,
        date_entretien_source=date_entretien_source,
        transcription_originale=parsed.texte_original,
        chemin_fichier=chemin_fichier,
        sha256=sha256,
    )
    session.add(entretien)
    session.flush()

    def pid(ordre: int | None) -> str | None:
        return None if ordre is None else f"{id_entretien}#{ordre:02d}"

    for d in sorted(drafts, key=lambda x: x.ordre):
        session.add(
            PassageSource(
                id_passage=pid(d.ordre),
                id_entretien=id_entretien,
                id_dossier=id_dossier,
                ordre=d.ordre,
                section=d.section,
                type_passage=d.type_passage,
                texte=d.texte,
                debut=d.debut,
                fin=d.fin,
                id_passage_question=pid(d.question_ordre),
                doublon_de=pid(d.doublon_de_ordre),
            )
        )
    session.flush()
    return entretien


# ----------------------------------------------------------------------------- lecture
def list_dossiers(session: Session) -> list[Dossier]:
    return list(session.scalars(select(Dossier).order_by(Dossier.id_dossier)))


def get_dossier(session: Session, id_dossier: str) -> Dossier:
    d = session.get(Dossier, id_dossier)
    if d is None:
        raise DossierInconnu(f"Dossier inconnu : {id_dossier}")
    return d


def list_personnes(session: Session, id_dossier: str) -> list[Personne]:
    get_dossier(session, id_dossier)
    return list(session.scalars(select(Personne).where(Personne.id_dossier == id_dossier).order_by(Personne.id_personne)))


def list_entretiens(session: Session, id_dossier: str) -> list[Entretien]:
    get_dossier(session, id_dossier)
    return list(
        session.scalars(select(Entretien).where(Entretien.id_dossier == id_dossier).order_by(Entretien.id_entretien))
    )


def get_entretien(session: Session, id_dossier: str, id_entretien: str) -> Entretien:
    e = session.get(Entretien, id_entretien)
    if e is None:
        raise RepositoryError(f"Entretien inconnu : {id_entretien}")
    if e.id_dossier != id_dossier:  # RG06
        raise AccesRefuse(f"{id_entretien} n'appartient pas au dossier {id_dossier}")
    return e


def list_passages(
    session: Session, id_dossier: str, id_entretien: str | None = None, types: list[str] | None = None
) -> list[PassageSource]:
    get_dossier(session, id_dossier)
    q = select(PassageSource).where(PassageSource.id_dossier == id_dossier)
    if id_entretien is not None:
        get_entretien(session, id_dossier, id_entretien)
        q = q.where(PassageSource.id_entretien == id_entretien)
    if types:
        q = q.where(PassageSource.type_passage.in_(types))
    return list(session.scalars(q.order_by(PassageSource.id_entretien, PassageSource.ordre)))


def export_interview(session: Session, id_dossier: str, id_entretien: str) -> InterviewExport:
    """Exporte les donnees G2 d'un entretien sans exposer de requetes SQL aux appelants."""
    dossier = get_dossier(session, id_dossier)
    entretien = get_entretien(session, id_dossier, id_entretien)
    personne = entretien.personne
    passages = list_passages(session, id_dossier, id_entretien)

    return {
        "dossier": {
            "id_dossier": dossier.id_dossier,
            "titre": dossier.titre,
            "categorie": dossier.categorie,
            "date_faits_texte": dossier.date_faits_texte,
            "date_faits": dossier.date_faits,
            "site": dossier.site,
            "voie": dossier.voie,
            "incident": dossier.incident,
            "personne_centrale": dossier.personne_centrale,
            "fictif": dossier.fictif,
            "cree_le": dossier.cree_le,
        },
        "entretien": {
            "id_entretien": entretien.id_entretien,
            "id_dossier": entretien.id_dossier,
            "id_personne": entretien.id_personne,
            "code_entretien": entretien.code_entretien,
            "numero_session": entretien.numero_session,
            "date_entretien": entretien.date_entretien,
            "date_entretien_source": entretien.date_entretien_source,
            "ingere_le": entretien.ingere_le,
            "transcription_originale": entretien.transcription_originale,
            "chemin_fichier": entretien.chemin_fichier,
            "sha256": entretien.sha256,
        },
        "personne": {
            "id_personne": personne.id_personne,
            "id_dossier": personne.id_dossier,
            "nom": personne.nom,
            "role": personne.role,
            "perimetre_connaissance": personne.perimetre_connaissance,
        },
        "passages": [
            {
                "id_passage": passage.id_passage,
                "id_entretien": passage.id_entretien,
                "id_dossier": passage.id_dossier,
                "ordre": passage.ordre,
                "section": passage.section,
                "type_passage": passage.type_passage,
                "texte": passage.texte,
                "debut": passage.debut,
                "fin": passage.fin,
                "id_passage_question": passage.id_passage_question,
                "doublon_de": passage.doublon_de,
            }
            for passage in passages
        ],
    }


def counts(session: Session) -> dict[str, int]:
    def n(model):
        return session.scalar(select(func.count()).select_from(model))

    return {
        "dossiers": n(Dossier),
        "documents_scenario": n(DocumentDossier),
        "personnes": n(Personne),
        "entretiens": n(Entretien),
        "passages": n(PassageSource),
    }
