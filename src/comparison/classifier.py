
"""G6 - Classification des observations entre événements."""

from __future__ import annotations

import re
import unicodedata

from src.graph.schemas import Evenement
from src.comparison.event_matcher import (
    NiveauCorrespondance,
    comparer_evenements,
)
from src.comparison.temporal_comparator import (
    comparer_evenements_temporellement,
)


CATEGORIES = {
    "information_coherente",
    "nouveau_detail",
    "correction",
    "ambiguite",
    "variation_temporelle",
    "contradiction_potentielle",
}


def _normaliser(texte: str | None) -> str:
    if not texte:
        return ""

    texte = unicodedata.normalize("NFKD", texte.casefold())
    texte = "".join(
        c for c in texte if not unicodedata.combining(c)
    )
    texte = re.sub(r"[^\w\s]", " ", texte)
    return re.sub(r"\s+", " ", texte).strip()


def _correction_explicite(texte: str) -> bool:
    """Repère des marqueurs linguistiques de correction."""

    motifs = (
        r"\bje me suis trompe\b",
        r"\bje corrige\b",
        r"\ben realite\b",
        r"\bje rectifie\b",
        r"\bplutot\b",
        r"\bce n etait pas\b",
        r"\bje confirme la correction\b",
    )

    texte_normalise = _normaliser(texte)

    return any(
        re.search(motif, texte_normalise)
        for motif in motifs
    )


def _negation(texte: str) -> bool:
    """Détection lexicale prudente de marqueurs de négation."""

    texte_normalise = _normaliser(texte)

    motifs = (
        r"\bne\b",
        r"\bn\b",
        r"\bpas\b",
        r"\bjamais\b",
        r"\baucun\b",
        r"\baucune\b",
        r"\bplus\b",
        r"\bni\b",
    )

    return any(
        re.search(motif, texte_normalise)
        for motif in motifs
    )


def _preuves_disponibles(
    evenement: Evenement,
) -> bool:
    return bool(
        evenement.id_dossier
        and evenement.id_entretien
        and evenement.id_passage
        and evenement.phrase.strip()
    )


def classifier_paire(
    evenement_1: Evenement,
    evenement_2: Evenement,
) -> dict[str, object]:
    """Classe une paire d'événements comparables.

    Cette fonction produit une observation indicative.
    Elle ne conclut jamais à une véracité ou à une culpabilité.
    """

    appariement = comparer_evenements(
        evenement_1,
        evenement_2,
    )

    if appariement.niveau == NiveauCorrespondance.INSUFFISANTE:
        return {
            "categorie": "ambiguite",
            "description": "Paire non suffisamment comparable.",
            "justification": "Les critères d'appariement ne sont pas satisfaits.",
            "comparable": False,
            "relation_temporelle": "inconnue",
            "raisons_appariement": list(appariement.raisons),
        }

    if not _preuves_disponibles(evenement_1) or not _preuves_disponibles(
        evenement_2
    ):
        return {
            "categorie": "ambiguite",
            "description": "Les preuves sources sont insuffisantes.",
            "justification": (
                "Les identifiants de source ou le texte des événements "
                "sont incomplets."
            ),
            "comparable": False,
            "relation_temporelle": "inconnue",
            "raisons_appariement": list(appariement.raisons),
        }

    temporel = comparer_evenements_temporellement(
        evenement_1,
        evenement_2,
    )

    relation_temporelle = temporel.relation

    phrase_1 = _normaliser(evenement_1.phrase)
    phrase_2 = _normaliser(evenement_2.phrase)

    correction = (
        _correction_explicite(evenement_1.phrase)
        or _correction_explicite(evenement_2.phrase)
    )

    if correction:
        return {
            "categorie": "correction",
            "description": "Une déclaration contient un marqueur explicite de correction.",
            "justification": (
                "Un marqueur linguistique de rectification a été détecté. "
                "La portée de cette correction doit être vérifiée."
            ),
            "comparable": True,
            "relation_temporelle": relation_temporelle,
            "raisons_appariement": list(appariement.raisons),
        }

    if (
        evenement_1.polarite == "inconnue"
        or evenement_2.polarite == "inconnue"
        or evenement_1.polarite == "incertaine"
        or evenement_2.polarite == "incertaine"
        or evenement_1.polarite_scope == "non_resolue"
        or evenement_2.polarite_scope == "non_resolue"
    ):
        return {
            "categorie": "ambiguite",
            "description": "La polarité d'une déclaration est incertaine.",
            "justification": (
                "La polarité ou sa portée ne permet pas une comparaison "
                "suffisamment fiable."
            ),
            "comparable": True,
            "relation_temporelle": relation_temporelle,
            "raisons_appariement": list(appariement.raisons),
        }

    polarites_opposees = (
        evenement_1.polarite == "affirmative"
        and evenement_2.polarite == "negative"
    ) or (
        evenement_1.polarite == "negative"
        and evenement_2.polarite == "affirmative"
    )

    negations_opposees = (
        _negation(evenement_1.phrase)
        != _negation(evenement_2.phrase)
    )

    if polarites_opposees or negations_opposees:
        if relation_temporelle == "identique":
            return {
                "categorie": "contradiction_potentielle",
                "description": (
                    "Les déclarations présentent des polarités opposées "
                    "pour des événements datés de manière identique."
                ),
                "justification": (
                    "Les éléments textuels et temporels indiquent une "
                    "incompatibilité potentielle. Une vérification humaine "
                    "du contexte reste nécessaire."
                ),
                "comparable": True,
                "relation_temporelle": relation_temporelle,
                "raisons_appariement": list(appariement.raisons),
            }

        return {
            "categorie": "ambiguite",
            "description": "Les déclarations présentent des polarités opposées.",
            "justification": (
                "Les dates ne permettent pas d'établir que les deux "
                "déclarations concernent le même moment."
            ),
            "comparable": True,
            "relation_temporelle": relation_temporelle,
            "raisons_appariement": list(appariement.raisons),
        }

    if (
        temporel.comparable
        and relation_temporelle in {"anterieur", "posterieur"}
        and phrase_1 == phrase_2
    ):
        return {
            "categorie": "variation_temporelle",
            "description": "Les déclarations situent l'événement à des dates différentes.",
            "justification": (
                "Les descriptions sont identiques, mais les dates "
                "complètes et fiables diffèrent."
            ),
            "comparable": True,
            "relation_temporelle": relation_temporelle,
            "raisons_appariement": list(appariement.raisons),
        }

    if phrase_1 == phrase_2:
        return {
            "categorie": "information_coherente",
            "description": "Les formulations normalisées sont identiques.",
            "justification": (
                "Les déclarations présentent le même contenu textuel "
                "et aucune incompatibilité détectée."
            ),
            "comparable": True,
            "relation_temporelle": relation_temporelle,
            "raisons_appariement": list(appariement.raisons),
        }

    detail_1_dans_2 = phrase_1 in phrase_2
    detail_2_dans_1 = phrase_2 in phrase_1

    if detail_1_dans_2 or detail_2_dans_1:
        return {
            "categorie": "nouveau_detail",
            "description": "Une déclaration contient des informations textuelles supplémentaires.",
            "justification": (
                "Une formulation contient l'autre et apporte des éléments "
                "supplémentaires. Leur pertinence doit être vérifiée."
            ),
            "comparable": True,
            "relation_temporelle": relation_temporelle,
            "raisons_appariement": list(appariement.raisons),
        }

    return {
        "categorie": "ambiguite",
        "description": "Les formulations présentent des différences non résolues.",
        "justification": (
            "Les éléments disponibles ne permettent pas de déterminer "
            "si les différences sont compatibles."
        ),
        "comparable": True,
        "relation_temporelle": relation_temporelle,
        "raisons_appariement": list(appariement.raisons),
    }
