
"""G6 - Comparaison temporelle prudente des événements."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

from src.graph.schemas import Evenement, ValeurTemporelle


@dataclass(frozen=True)
class ResultatTemporel:
    """Résultat de comparaison temporelle."""

    relation: str
    date_1: str | None
    date_2: str | None
    justification: str
    comparable: bool


def _date_complete_fiable(
    valeur: ValeurTemporelle | None,
) -> date | None:
    """Retourne une date uniquement si elle est complète et fiable."""

    if valeur is None:
        return None

    if valeur.statut_temporel != "complete":
        return None

    if valeur.est_approximative:
        return None

    if valeur.precision != "jour":
        return None

    if not valeur.valeur_normalisee:
        return None

    try:
        return date.fromisoformat(valeur.valeur_normalisee)
    except ValueError:
        return None


def _extraire_date(
    evenement: Evenement,
) -> ValeurTemporelle | None:
    """Extrait exclusivement la date de l'événement."""

    return evenement.date_evenement


def comparer_dates(
    evenement_1: Evenement,
    evenement_2: Evenement,
) -> ResultatTemporel:
    """Compare les dates de deux événements."""

    date_1 = _extraire_date(evenement_1)
    date_2 = _extraire_date(evenement_2)

    date_fiable_1 = _date_complete_fiable(date_1)
    date_fiable_2 = _date_complete_fiable(date_2)

    valeur_1 = (
        date_1.valeur_originale
        if date_1 is not None
        else None
    )
    valeur_2 = (
        date_2.valeur_originale
        if date_2 is not None
        else None
    )

    if date_fiable_1 is None or date_fiable_2 is None:
        return ResultatTemporel(
            relation="inconnue",
            date_1=valeur_1,
            date_2=valeur_2,
            justification=(
                "Les deux dates ne sont pas disponibles sous une forme "
                "complète, exacte et non approximative."
            ),
            comparable=False,
        )

    if date_fiable_1 == date_fiable_2:
        return ResultatTemporel(
            relation="identique",
            date_1=valeur_1,
            date_2=valeur_2,
            justification="Les deux événements ont la même date complète.",
            comparable=True,
        )

    if date_fiable_1 < date_fiable_2:
        return ResultatTemporel(
            relation="anterieur",
            date_1=valeur_1,
            date_2=valeur_2,
            justification=(
                "La date du premier événement est antérieure "
                "à celle du second."
            ),
            comparable=True,
        )

    return ResultatTemporel(
        relation="posterieur",
        date_1=valeur_1,
        date_2=valeur_2,
        justification=(
            "La date du premier événement est postérieure "
            "à celle du second."
        ),
        comparable=True,
    )


def comparer_evenements_temporellement(
    evenement_1: Evenement,
    evenement_2: Evenement,
) -> ResultatTemporel:
    """Vérifie le périmètre avant la comparaison temporelle."""

    if evenement_1.id_dossier != evenement_2.id_dossier:
        return ResultatTemporel(
            relation="inconnue",
            date_1=None,
            date_2=None,
            justification="Les événements appartiennent à des dossiers différents.",
            comparable=False,
        )

    if evenement_1.id_evenement == evenement_2.id_evenement:
        return ResultatTemporel(
            relation="inconnue",
            date_1=None,
            date_2=None,
            justification="Les deux identifiants d'événement sont identiques.",
            comparable=False,
        )

    if evenement_1.id_entretien == evenement_2.id_entretien:
        return ResultatTemporel(
            relation="inconnue",
            date_1=None,
            date_2=None,
            justification="Les événements proviennent du même entretien.",
            comparable=False,
        )

    return comparer_dates(evenement_1, evenement_2)
