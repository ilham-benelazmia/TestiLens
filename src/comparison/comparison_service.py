
"""Service d'orchestration des comparaisons G6."""

from __future__ import annotations

from uuid import uuid4

from src.comparison.classifier import classifier_paire
from src.comparison.evidence_manager import (
    construire_preuves,
    verifier_preuves,
)
from src.comparison.schemas import ObservationComparaison
from src.graph.schemas import Evenement


def comparer_deux_evenements(
    evenement_1: Evenement,
    evenement_2: Evenement,
) -> ObservationComparaison:
    """Compare deux événements G5 et produit une observation G6 traçable."""

    if evenement_1.id_dossier != evenement_2.id_dossier:
        raise ValueError(
            "Comparaison interdite : les événements appartiennent "
            "à des dossiers différents."
        )

    if evenement_1.id_evenement == evenement_2.id_evenement:
        raise ValueError(
            "Comparaison impossible : les deux événements sont identiques."
        )

    if evenement_1.id_entretien == evenement_2.id_entretien:
        raise ValueError(
            "Comparaison impossible : les événements proviennent "
            "du même entretien."
        )

    classification = classifier_paire(evenement_1, evenement_2)

    evenements = [evenement_1, evenement_2]
    preuves = construire_preuves(evenements)

    observation = ObservationComparaison(
        id_observation=f"g6:observation:{uuid4().hex}",
        id_dossier=evenement_1.id_dossier,
        categorie=classification["categorie"],
        description=classification["description"],
        justification=classification["justification"],
        ids_evenements=[
            evenement_1.id_evenement,
            evenement_2.id_evenement,
        ],
        preuves=preuves,
        relation_temporelle=classification.get(
            "relation_temporelle",
            "inconnue",
        ),
        confiance_analyse=classification.get("confiance"),
        necessite_verification_humaine=True,
    )

    valide, erreurs = verifier_preuves(observation, evenements)

    if not valide:
        raise ValueError(
            "Preuves G6 invalides : " + " ".join(erreurs)
        )

    return observation


def comparer_liste_evenements(
    evenements: list[Evenement],
) -> list[ObservationComparaison]:
    """Compare les paires d'événements admissibles d'une liste."""

    observations: list[ObservationComparaison] = []

    for index, evenement_1 in enumerate(evenements):
        for evenement_2 in evenements[index + 1:]:

            if evenement_1.id_dossier != evenement_2.id_dossier:
                continue

            if evenement_1.id_entretien == evenement_2.id_entretien:
                continue

            if evenement_1.id_evenement == evenement_2.id_evenement:
                continue

            observation = comparer_deux_evenements(
                evenement_1,
                evenement_2,
            )
            observations.append(observation)

    return observations
