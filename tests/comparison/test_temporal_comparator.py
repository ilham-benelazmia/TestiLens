
from src.comparison.temporal_comparator import (
    comparer_dates,
    comparer_evenements_temporellement,
)
from src.graph.schemas import Evenement, ValeurTemporelle


def creer_date(
    valeur,
    *,
    precision="jour",
    approximative=False,
    statut="complete",
):
    return ValeurTemporelle(
        valeur_originale=valeur,
        valeur_normalisee=valeur,
        precision=precision,
        est_approximative=approximative,
        statut_temporel=statut,
        source_temporelle="extrait_entretien",
    )


def creer_evenement(numero, date_evenement=None, entretien=None):
    entretien = entretien or f"interview_{numero:03d}"
    phrase = "Il a vu une voiture"

    return Evenement(
        id_evenement=f"CASE_001:event:{numero:03d}",
        id_dossier="CASE_001",
        id_entretien=entretien,
        id_passage=f"CASE_001/{entretien}#01",
        action="voir",
        predicat="une voiture",
        phrase=phrase,
        debut_passage=0,
        fin_passage=len(phrase),
        debut_original=0,
        fin_original=len(phrase),
        nb_dates_citees=1 if date_evenement else 0,
        dates_citees=[date_evenement] if date_evenement else [],
        nb_heures_citees=0,
        heures_citees=[],
        date_evenement=date_evenement,
        polarite="affirmative",
        polarite_scope="proposition",
        statut_qualite="pertinent",
    )


def test_dates_identiques():
    e1 = creer_evenement(1, creer_date("2026-01-10"))
    e2 = creer_evenement(2, creer_date("2026-01-10"))

    resultat = comparer_dates(e1, e2)

    assert resultat.relation == "identique"
    assert resultat.comparable is True


def test_premier_evenement_anterieur():
    e1 = creer_evenement(1, creer_date("2026-01-10"))
    e2 = creer_evenement(2, creer_date("2026-01-15"))

    resultat = comparer_dates(e1, e2)

    assert resultat.relation == "anterieur"
    assert resultat.comparable is True


def test_premier_evenement_posterieur():
    e1 = creer_evenement(1, creer_date("2026-01-20"))
    e2 = creer_evenement(2, creer_date("2026-01-15"))

    resultat = comparer_dates(e1, e2)

    assert resultat.relation == "posterieur"


def test_date_absente():
    e1 = creer_evenement(1)
    e2 = creer_evenement(2, creer_date("2026-01-15"))

    resultat = comparer_dates(e1, e2)

    assert resultat.relation == "inconnue"
    assert resultat.comparable is False


def test_date_approximative():
    e1 = creer_evenement(
        1,
        creer_date("2026-01-10", approximative=True),
    )
    e2 = creer_evenement(2, creer_date("2026-01-15"))

    resultat = comparer_dates(e1, e2)

    assert resultat.relation == "inconnue"
    assert resultat.comparable is False


def test_date_partielle():
    e1 = creer_evenement(
        1,
        creer_date(
            "--01-10",
            precision="jour_mois",
            statut="partielle",
        ),
    )
    e2 = creer_evenement(2, creer_date("2026-01-15"))

    resultat = comparer_dates(e1, e2)

    assert resultat.relation == "inconnue"
    assert resultat.comparable is False


def test_meme_dossier_obligatoire():
    e1 = creer_evenement(1, creer_date("2026-01-10"))
    e2 = creer_evenement(2, creer_date("2026-01-15"))

    e2 = e2.model_copy(update={"id_dossier": "CASE_002"})

    resultat = comparer_evenements_temporellement(e1, e2)

    assert resultat.comparable is False


def test_entretien_different_obligatoire():
    e1 = creer_evenement(
        1,
        creer_date("2026-01-10"),
        entretien="interview_001",
    )
    e2 = creer_evenement(
        2,
        creer_date("2026-01-15"),
        entretien="interview_001",
    )

    resultat = comparer_evenements_temporellement(e1, e2)

    assert resultat.comparable is False
