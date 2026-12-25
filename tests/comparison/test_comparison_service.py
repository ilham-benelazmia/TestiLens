
from src.comparison.comparison_service import (
    comparer_deux_evenements,
    comparer_liste_evenements,
)
from src.graph.schemas import Evenement


def creer_evenement(
    id_evenement,
    id_entretien,
    phrase,
    polarite="positive",
):
    return Evenement.model_construct(
        id_evenement=id_evenement,
        id_dossier="DOSSIER_001",
        id_entretien=id_entretien,
        id_passage=f"passage_{id_evenement}",
        action="arriver",
        predicat="arriver",
        phrase=phrase,
        debut_passage=0,
        fin_passage=len(phrase),
        debut_original=0,
        fin_original=len(phrase),
        nb_dates_citees=0,
        nb_heures_citees=0,
        polarite=polarite,
        polarite_scope="evenement",
        statut_qualite="pertinent",
    )


def test_comparer_deux_evenements():
    evenement_1 = creer_evenement(
        "event_001",
        "entretien_001",
        "La personne est arrivée le matin.",
    )
    evenement_2 = creer_evenement(
        "event_002",
        "entretien_002",
        "La personne est arrivée le matin.",
    )

    resultat = comparer_deux_evenements(
        evenement_1,
        evenement_2,
    )

    assert resultat.id_dossier == "DOSSIER_001"
    assert len(resultat.ids_evenements) == 2
    assert len(resultat.preuves) == 2
    assert resultat.necessite_verification_humaine is True


def test_comparer_evenements_dossiers_differents():
    evenement_1 = creer_evenement(
        "event_001",
        "entretien_001",
        "La personne est arrivée.",
    )
    evenement_2 = creer_evenement(
        "event_002",
        "entretien_002",
        "La personne est arrivée.",
    )
    evenement_2 = evenement_2.model_copy(
        update={"id_dossier": "DOSSIER_002"}
    )

    try:
        comparer_deux_evenements(evenement_1, evenement_2)
        assert False, "Une ValueError était attendue."
    except ValueError as erreur:
        assert "dossiers différents" in str(erreur)


def test_comparer_evenement_identique():
    evenement = creer_evenement(
        "event_001",
        "entretien_001",
        "La personne est arrivée.",
    )

    try:
        comparer_deux_evenements(evenement, evenement)
        assert False, "Une ValueError était attendue."
    except ValueError as erreur:
        assert "identiques" in str(erreur)


def test_comparer_evenements_meme_entretien():
    evenement_1 = creer_evenement(
        "event_001",
        "entretien_001",
        "La personne est arrivée.",
    )
    evenement_2 = creer_evenement(
        "event_002",
        "entretien_001",
        "La personne est arrivée.",
    )

    try:
        comparer_deux_evenements(evenement_1, evenement_2)
        assert False, "Une ValueError était attendue."
    except ValueError as erreur:
        assert "même entretien" in str(erreur)


def test_comparer_liste_evenements():
    evenements = [
        creer_evenement(
            "event_001",
            "entretien_001",
            "La personne est arrivée le matin.",
        ),
        creer_evenement(
            "event_002",
            "entretien_002",
            "La personne est arrivée le matin.",
        ),
        creer_evenement(
            "event_003",
            "entretien_002",
            "La personne est arrivée à midi.",
        ),
    ]

    resultats = comparer_liste_evenements(evenements)

    assert len(resultats) == 2

    for resultat in resultats:
        assert len(resultat.preuves) == 2
        assert resultat.id_dossier == "DOSSIER_001"
        assert resultat.necessite_verification_humaine is True


def test_comparer_liste_ignore_dossiers_differents():
    evenement_1 = creer_evenement(
        "event_001",
        "entretien_001",
        "La personne est arrivée.",
    )
    evenement_2 = creer_evenement(
        "event_002",
        "entretien_002",
        "La personne est arrivée.",
    )
    evenement_2 = evenement_2.model_copy(
        update={"id_dossier": "DOSSIER_002"}
    )

    resultats = comparer_liste_evenements(
        [evenement_1, evenement_2]
    )

    assert resultats == []
