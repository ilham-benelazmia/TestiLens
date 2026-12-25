from src.comparison.evidence_manager import (
    construire_preuve,
    construire_preuves,
    verifier_preuves,
    ajouter_preuves,
)
from src.comparison.schemas import (
    ObservationComparaison,
    PreuveSource,
)
from src.graph.schemas import Evenement


def creer_evenement(
    id_evenement="event_001",
    id_entretien="entretien_001",
    phrase="La personne est arrivée le matin.",
):
    return Evenement.model_construct(
        id_evenement=id_evenement,
        id_dossier="DOSSIER_001",
        id_entretien=id_entretien,
        id_passage="passage_001",
        phrase=phrase,
        debut_original=10,
        fin_original=45,
    )


def creer_observation(preuves=None):
    return ObservationComparaison.model_construct(
        id_observation="obs_001",
        id_dossier="DOSSIER_001",
        categorie="information_coherente",
        description="Les deux déclarations sont cohérentes.",
        justification="Les informations concordent.",
        ids_evenements=["event_001", "event_002"],
        preuves=preuves or [],
        relation_temporelle="identique",
        confiance=0.95,
        verification_humaine_requise=True,
    )


def test_construire_preuve():
    evenement = creer_evenement()

    preuve = construire_preuve(evenement)

    assert isinstance(preuve, PreuveSource)
    assert preuve.id_evenement == "event_001"
    assert preuve.id_dossier == "DOSSIER_001"
    assert preuve.id_entretien == "entretien_001"
    assert preuve.id_passage == "passage_001"
    assert preuve.extrait == evenement.phrase
    assert preuve.debut_original == 10
    assert preuve.fin_original == 45


def test_construire_preuves():
    evenement_1 = creer_evenement("event_001")
    evenement_2 = creer_evenement(
        "event_002",
        "entretien_002",
        "La personne est arrivée le matin.",
    )

    preuves = construire_preuves([evenement_1, evenement_2])

    assert len(preuves) == 2
    assert {p.id_evenement for p in preuves} == {
        "event_001",
        "event_002",
    }


def test_construire_preuves_sans_doublons():
    evenement = creer_evenement()

    preuves = construire_preuves([evenement, evenement])

    assert len(preuves) == 1


def test_verifier_preuves_valides():
    evenement_1 = creer_evenement("event_001")
    evenement_2 = creer_evenement(
        "event_002",
        "entretien_002",
    )

    observation = creer_observation(
        preuves=[
            construire_preuve(evenement_1),
            construire_preuve(evenement_2),
        ]
    )

    valide, erreurs = verifier_preuves(
        observation,
        [evenement_1, evenement_2],
    )

    assert valide is True
    assert erreurs == []


def test_verifier_preuves_manquantes():
    evenement_1 = creer_evenement("event_001")
    evenement_2 = creer_evenement("event_002", "entretien_002")

    observation = creer_observation(
        preuves=[construire_preuve(evenement_1)]
    )

    valide, erreurs = verifier_preuves(
        observation,
        [evenement_1, evenement_2],
    )

    assert valide is False
    assert any("Preuve manquante" in erreur for erreur in erreurs)


def test_verifier_preuve_evenement_introuvable():
    evenement = creer_evenement()

    observation = creer_observation(
        preuves=[
            PreuveSource(
                id_dossier="DOSSIER_001",
                id_entretien="entretien_001",
                id_passage="passage_001",
                id_evenement="event_inconnu",
                extrait="Extrait inconnu.",
                debut_original=0,
                fin_original=15,
            )
        ]
    )

    valide, erreurs = verifier_preuves(observation, [evenement])

    assert valide is False
    assert any("Événement source introuvable" in erreur for erreur in erreurs)


def test_ajouter_preuves():
    evenement_1 = creer_evenement("event_001")
    evenement_2 = creer_evenement("event_002", "entretien_002")

    observation = creer_observation()

    resultat = ajouter_preuves(
        observation,
        [evenement_1, evenement_2],
    )

    assert len(resultat.preuves) == 2
    assert {p.id_evenement for p in resultat.preuves} == {
        "event_001",
        "event_002",
    }


def test_ajouter_preuves_refuse_evenement_manquant():
    evenement = creer_evenement("event_001")
    observation = creer_observation()

    try:
        ajouter_preuves(observation, [evenement])
        assert False, "Une ValueError était attendue."
    except ValueError as erreur:
        assert "Preuve manquante" in str(erreur)