
from src.comparison.classifier import classifier_paire
from src.graph.schemas import Evenement, ValeurTemporelle


def creer_date(valeur):
    return ValeurTemporelle(
        valeur_originale=valeur,
        valeur_normalisee=valeur,
        precision="jour",
        est_approximative=False,
        statut_temporel="complete",
        source_temporelle="extrait_entretien",
    )


def creer_evenement(
    numero,
    *,
    phrase="Il a vu une voiture",
    polarite="affirmative",
    date=None,
):
    entretien = f"interview_{numero:03d}"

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
        nb_dates_citees=1 if date else 0,
        dates_citees=[date] if date else [],
        nb_heures_citees=0,
        heures_citees=[],
        date_evenement=date,
        polarite=polarite,
        polarite_scope="proposition",
        statut_qualite="pertinent",
    )


def test_information_coherente():
    e1 = creer_evenement(1)
    e2 = creer_evenement(2)

    resultat = classifier_paire(e1, e2)

    assert resultat["categorie"] == "information_coherente"


def test_nouveau_detail():
    e1 = creer_evenement(1, phrase="Il a vu une voiture")
    e2 = creer_evenement(
        2,
        phrase="Il a vu une voiture rouge",
    )

    resultat = classifier_paire(e1, e2)

    assert resultat["categorie"] == "nouveau_detail"


def test_correction_explicite():
    e1 = creer_evenement(1)
    e2 = creer_evenement(
        2,
        phrase="Je corrige, il a vu une voiture",
    )

    resultat = classifier_paire(e1, e2)

    assert resultat["categorie"] == "correction"


def test_contradiction_potentielle():
    date = creer_date("2026-01-10")

    e1 = creer_evenement(
        1,
        polarite="affirmative",
        date=date,
    )
    e2 = creer_evenement(
        2,
        polarite="negative",
        date=date,
    )

    resultat = classifier_paire(e1, e2)

    assert resultat["categorie"] == "contradiction_potentielle"


def test_ambiguite_dates_differentes():
    e1 = creer_evenement(
        1,
        polarite="affirmative",
        date=creer_date("2026-01-10"),
    )
    e2 = creer_evenement(
        2,
        polarite="negative",
        date=creer_date("2026-01-15"),
    )

    resultat = classifier_paire(e1, e2)

    assert resultat["categorie"] == "ambiguite"


def test_variation_temporelle():
    e1 = creer_evenement(
        1,
        date=creer_date("2026-01-10"),
    )
    e2 = creer_evenement(
        2,
        date=creer_date("2026-01-15"),
    )

    resultat = classifier_paire(e1, e2)

    assert resultat["categorie"] == "variation_temporelle"


def test_ambiguite_polarite_inconnue():
    e1 = creer_evenement(1)
    e2 = creer_evenement(
        2,
        polarite="inconnue",
    )

    resultat = classifier_paire(e1, e2)

    assert resultat["categorie"] == "ambiguite"


def test_paire_non_comparable():
    e1 = creer_evenement(1)
    e2 = creer_evenement(2)

    e2 = e2.model_copy(update={"id_dossier": "CASE_002"})

    resultat = classifier_paire(e1, e2)

    assert resultat["comparable"] is False
