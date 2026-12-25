
"""G6 - Appariement prudent des événements entre entretiens.

Cette première version :
- compare uniquement les événements du même dossier ;
- exige des entretiens différents ;
- utilise action et prédicat normalisés ;
- ne fusionne jamais les événements ;
- distingue une correspondance forte d'une correspondance possible ;
- conserve les raisons de la décision.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from enum import Enum

from src.graph.schemas import Evenement


class NiveauCorrespondance(str, Enum):
    """Niveau de confiance structurelle de l'appariement."""

    FORTE = "forte"
    POSSIBLE = "possible"
    INSUFFISANTE = "insuffisante"


@dataclass(frozen=True)
class CorrespondanceEvenements:
    """Résultat de l'analyse de deux événements."""

    id_evenement_1: str
    id_evenement_2: str
    niveau: NiveauCorrespondance
    score: float
    raisons: tuple[str, ...]

    @property
    def comparable(self) -> bool:
        """Indique si la comparaison peut être proposée au moteur G6."""
        return self.niveau != NiveauCorrespondance.INSUFFISANTE


def normaliser_texte(texte: str | None) -> str:
    """Normalise un texte sans supprimer les informations lexicales."""

    if not texte:
        return ""

    texte = texte.casefold().strip()

    texte = unicodedata.normalize("NFKD", texte)
    texte = "".join(
        caractere
        for caractere in texte
        if not unicodedata.combining(caractere)
    )

    texte = re.sub(r"[^\w\s]", " ", texte)
    texte = re.sub(r"\s+", " ", texte)

    return texte.strip()


def _qualite_acceptable(evenement: Evenement) -> bool:
    """Écarte les événements manifestement non exploitables."""

    return evenement.statut_qualite in {
        "pertinent",
        "a_verifier",
    }


def comparer_evenements(
    evenement_1: Evenement,
    evenement_2: Evenement,
) -> CorrespondanceEvenements:
    """Évalue si deux événements peuvent être comparés.

    Le score est un indicateur de correspondance structurelle,
    pas une probabilité ni une mesure de véracité.
    """

    raisons: list[str] = []
    score = 0.0

    def resultat(
        niveau: NiveauCorrespondance,
        score_final: float,
    ) -> CorrespondanceEvenements:
        return CorrespondanceEvenements(
            id_evenement_1=evenement_1.id_evenement,
            id_evenement_2=evenement_2.id_evenement,
            niveau=niveau,
            score=round(score_final, 2),
            raisons=tuple(raisons),
        )

    # 1. Contrôle du dossier
    if evenement_1.id_dossier != evenement_2.id_dossier:
        raisons.append("Les événements appartiennent à des dossiers différents.")
        return resultat(NiveauCorrespondance.INSUFFISANTE, 0.0)

    raisons.append("Les événements appartiennent au même dossier.")

    # 2. Contrôle des identifiants
    if evenement_1.id_evenement == evenement_2.id_evenement:
        raisons.append("Les deux identifiants d'événement sont identiques.")
        return resultat(NiveauCorrespondance.INSUFFISANTE, 0.0)

    # 3. Contrôle des entretiens
    if evenement_1.id_entretien == evenement_2.id_entretien:
        raisons.append("Les événements proviennent du même entretien.")
        return resultat(NiveauCorrespondance.INSUFFISANTE, 0.0)

    score += 0.20
    raisons.append("Les événements proviennent de deux entretiens différents.")

    # 4. Contrôle qualité
    if not _qualite_acceptable(evenement_1):
        raisons.append("Le premier événement est de qualité non exploitable.")
        return resultat(NiveauCorrespondance.INSUFFISANTE, score)

    if not _qualite_acceptable(evenement_2):
        raisons.append("Le second événement est de qualité non exploitable.")
        return resultat(NiveauCorrespondance.INSUFFISANTE, score)

    if (
        evenement_1.statut_qualite == "a_verifier"
        or evenement_2.statut_qualite == "a_verifier"
    ):
        raisons.append(
            "Au moins un événement nécessite une vérification humaine."
        )

    # 5. Comparaison des actions
    action_1 = normaliser_texte(evenement_1.action)
    action_2 = normaliser_texte(evenement_2.action)

    if not action_1 or not action_2:
        raisons.append("Une action est absente.")
        return resultat(NiveauCorrespondance.INSUFFISANTE, score)

    if action_1 != action_2:
        raisons.append("Les actions normalisées sont différentes.")
        return resultat(NiveauCorrespondance.INSUFFISANTE, score)

    score += 0.35
    raisons.append("Les actions normalisées sont identiques.")

    # 6. Comparaison des prédicats
    predicat_1 = normaliser_texte(evenement_1.predicat)
    predicat_2 = normaliser_texte(evenement_2.predicat)

    if not predicat_1 or not predicat_2:
        raisons.append("Un prédicat est absent.")
        return resultat(NiveauCorrespondance.INSUFFISANTE, score)

    if predicat_1 == predicat_2:
        score += 0.45
        raisons.append("Les prédicats normalisés sont identiques.")

        niveau = (
            NiveauCorrespondance.FORTE
            if score >= 0.95
            and evenement_1.statut_qualite == "pertinent"
            and evenement_2.statut_qualite == "pertinent"
            else NiveauCorrespondance.POSSIBLE
        )

        return resultat(niveau, score)

    # 7. Une différence de prédicat ne suffit pas à conclure.
    raisons.append(
        "Les actions correspondent, mais les prédicats diffèrent."
    )

    return resultat(NiveauCorrespondance.POSSIBLE, score)


def apparier_evenements(
    evenements: list[Evenement],
) -> list[CorrespondanceEvenements]:
    """Produit les paires candidates d'un même dossier.

    Les événements d'un même entretien ne sont pas comparés.
    Les paires insuffisantes sont écartées.
    """

    resultats: list[CorrespondanceEvenements] = []

    for index, evenement_1 in enumerate(evenements):
        for evenement_2 in evenements[index + 1:]:
            correspondance = comparer_evenements(
                evenement_1,
                evenement_2,
            )

            if correspondance.comparable:
                resultats.append(correspondance)

    return resultats
