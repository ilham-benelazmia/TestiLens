
import pytest

from src.comparison.event_matcher import (
    NiveauCorrespondance,
    apparier_evenements,
    comparer_evenements,
    normaliser_texte,
)
from src.graph.schemas import Evenement


def creer_evenement(
    numero: int,
    *,
    dossier: str = "CASE_001",
    entretien: str | None = None,
    action: str = "voir",
    predicat: str = "une voiture",
    qualite: str = "pertinent",
) -> Evenement:
    entretien = entretien or f"interview_{numero:03d}"
    phrase = "Il a vu une voiture"

    return Evenement(
        id_evenement=f"{dossier}:event:{numero:03d}",
        id_dossier=dossier,
        id_entretien=entretien,
        id_passage=f"{dossier}/{entretien}#01",
        action=action,
        predicat=predicat,
        phrase=phrase,
        debut_passage=0,
        fin_passage=len(phrase),
        debut_original=0,
        fin_original=len(phrase),
        nb_dates_citees=0,
        dates_citees=[],
        nb_heures_citees=0,
        heures_citees=[],
        polarite="affirmative",
        polarite_scope="proposition",
        statut_qualite=qualite,
    )


def test_normalisation_texte():
    assert normaliser_texte("  ÉVÉNEMENT, IMPORTANT ! ") == (
        "evenement important"
    )


def test_meme_action_et_predicat():
    e1 = creer_evenement(1)
    e2 = creer_evenement(2)

    resultat = comparer_evenements(e1, e2)

    assert resultat.niveau == NiveauCorrespondance.FORTE
    assert resultat.comparable is True


def test_action_differente():
    e1 = creer_evenement(1, action="voir")
    e2 = creer_evenement(2, action="entendre")

    resultat = comparer_evenements(e1, e2)

    assert resultat.niveau == NiveauCorrespondance.INSUFFISANTE


def test_predicat_different():
    e1 = creer_evenement(1, predicat="une voiture")
    e2 = creer_evenement(2, predicat="un camion")

    resultat = comparer_evenements(e1, e2)

    assert resultat.niveau == NiveauCorrespondance.POSSIBLE


def test_dossiers_differents():
    e1 = creer_evenement(1, dossier="CASE_001")
    e2 = creer_evenement(2, dossier="CASE_002")

    resultat = comparer_evenements(e1, e2)

    assert resultat.niveau == NiveauCorrespondance.INSUFFISANTE


def test_meme_entretien():
    e1 = creer_evenement(1, entretien="interview_001")
    e2 = creer_evenement(2, entretien="interview_001")

    resultat = comparer_evenements(e1, e2)

    assert resultat.niveau == NiveauCorrespondance.INSUFFISANTE


def test_evenement_bruit_extraction():
    e1 = creer_evenement(1, qualite="bruit_extraction")
    e2 = creer_evenement(2)

    resultat = comparer_evenements(e1, e2)

    assert resultat.niveau == NiveauCorrespondance.INSUFFISANTE


def test_evenement_a_verifier():
    e1 = creer_evenement(1, qualite="a_verifier")
    e2 = creer_evenement(2)

    resultat = comparer_evenements(e1, e2)

    assert resultat.niveau == NiveauCorrespondance.POSSIBLE
    assert any(
        "vérification humaine" in raison
        for raison in resultat.raisons
    )


def test_appariement_liste():
    evenements = [
        creer_evenement(1),
        creer_evenement(2),
        creer_evenement(
            3,
            entretien="interview_001",
        ),
    ]

    resultats = apparier_evenements(evenements)

    assert len(resultats) == 2

    paires = {
        (r.id_evenement_1, r.id_evenement_2)
        for r in resultats
    }

    assert paires == {
        ("CASE_001:event:001", "CASE_001:event:002"),
        ("CASE_001:event:002", "CASE_001:event:003"),
    }

    assert all(
        r.niveau == NiveauCorrespondance.FORTE
        for r in resultats
    )
