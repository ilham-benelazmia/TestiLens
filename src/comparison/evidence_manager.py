"""Gestion des preuves et de la traçabilité des comparaisons G6."""

from __future__ import annotations

from collections.abc import Iterable

from src.comparison.schemas import (
    ObservationComparaison,
    PreuveSource,
)
from src.graph.schemas import Evenement


def construire_preuve(evenement: Evenement) -> PreuveSource:
    """
    Construit une preuve source à partir d'un événement G5.

    Les positions utilisées sont les positions originales du passage,
    afin de conserver la traçabilité vers le document source.
    """
    return PreuveSource(
        id_dossier=evenement.id_dossier,
        id_entretien=evenement.id_entretien,
        id_passage=evenement.id_passage,
        id_evenement=evenement.id_evenement,
        extrait=evenement.phrase,
        debut_original=evenement.debut_original,
        fin_original=evenement.fin_original,
    )


def construire_preuves(
    evenements: Iterable[Evenement],
) -> list[PreuveSource]:
    """Construit les preuves des événements fournis, sans doublons."""
    preuves: list[PreuveSource] = []
    ids_vus: set[str] = set()

    for evenement in evenements:
        if evenement.id_evenement in ids_vus:
            continue

        preuves.append(construire_preuve(evenement))
        ids_vus.add(evenement.id_evenement)

    return preuves


def verifier_preuves(
    observation: ObservationComparaison,
    evenements: Iterable[Evenement],
) -> tuple[bool, list[str]]:
    """
    Vérifie que les preuves d'une observation correspondent aux événements
    fournis et que leur provenance est cohérente.

    Retourne :
        (True, []) si toutes les vérifications passent ;
        (False, erreurs) sinon.
    """
    erreurs: list[str] = []
    evenements_par_id = {
        evenement.id_evenement: evenement
        for evenement in evenements
    }

    if not observation.preuves:
        erreurs.append("Aucune preuve source associée à l'observation.")

    ids_evenements = set(observation.ids_evenements)

    for preuve in observation.preuves:
        evenement = evenements_par_id.get(preuve.id_evenement)

        if evenement is None:
            erreurs.append(
                f"Événement source introuvable : {preuve.id_evenement}."
            )
            continue

        if preuve.id_dossier != evenement.id_dossier:
            erreurs.append(
                f"Dossier incohérent pour la preuve {preuve.id_evenement}."
            )

        if preuve.id_entretien != evenement.id_entretien:
            erreurs.append(
                f"Entretien incohérent pour la preuve {preuve.id_evenement}."
            )

        if preuve.id_passage != evenement.id_passage:
            erreurs.append(
                f"Passage incohérent pour la preuve {preuve.id_evenement}."
            )

        if preuve.extrait != evenement.phrase:
            erreurs.append(
                f"Extrait incohérent pour la preuve {preuve.id_evenement}."
            )

        if (
            preuve.debut_original != evenement.debut_original
            or preuve.fin_original != evenement.fin_original
        ):
            erreurs.append(
                f"Positions source incohérentes pour {preuve.id_evenement}."
            )

        if preuve.id_dossier != observation.id_dossier:
            erreurs.append(
                f"La preuve {preuve.id_evenement} appartient à un autre dossier."
            )

        if preuve.id_evenement not in ids_evenements:
            erreurs.append(
                f"La preuve {preuve.id_evenement} ne figure pas "
                "dans les événements de l'observation."
            )

    ids_preuves = {preuve.id_evenement for preuve in observation.preuves}

    for id_evenement in ids_evenements:
        if id_evenement not in ids_preuves:
            erreurs.append(
                f"Preuve manquante pour l'événement {id_evenement}."
            )

    return len(erreurs) == 0, erreurs


def ajouter_preuves(
    observation: ObservationComparaison,
    evenements: Iterable[Evenement],
) -> ObservationComparaison:
    """
    Ajoute les preuves des événements concernés à une observation.

    L'observation est reconstruite avec les preuves vérifiées.
    Une erreur de provenance déclenche une ValueError.
    """
    evenements_liste = list(evenements)

    evenements_cibles = [
        evenement
        for evenement in evenements_liste
        if evenement.id_evenement in observation.ids_evenements
    ]

    preuves = construire_preuves(evenements_cibles)

    observation_avec_preuves = observation.model_copy(
        update={"preuves": preuves}
    )

    valide, erreurs = verifier_preuves(
        observation_avec_preuves,
        evenements_liste,
    )

    if not valide:
        raise ValueError(
            "Impossible de valider les preuves : " + " ".join(erreurs)
        )

    return observation_avec_preuves