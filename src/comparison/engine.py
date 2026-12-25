
"""G6 - Moteur déterministe de comparaison inter-entretiens.

Le moteur compare des événements G5 d'un même dossier.
Les observations restent liées à leurs preuves sources.

Principe de prudence :
- une omission n'est jamais une contradiction ;
- une différence lexicale ne suffit pas à conclure ;
- une contradiction potentielle exige des éléments compatibles ;
- les dates partielles ou approximatives ne sont pas traitées comme exactes.
"""

from __future__ import annotations

import re
from collections import defaultdict
from datetime import date
from itertools import combinations

from src.graph.schemas import Evenement, ValeurTemporelle

from .schemas import (
    DemandeComparaison,
    ObservationComparaison,
    PreuveSource,
    ResultatComparaison,
)


class MoteurComparaison:
    """Moteur initial G6 fondé sur des règles explicables et prudentes."""

    MARQUEURS_CORRECTION = (
        "je corrige",
        "je me suis trompe",
        "je me suis trompé",
        "en réalité",
        "pour être exact",
        "je rectifie",
    )

    MARQUEURS_NEGATION = {
        "ne",
        "n",
        "pas",
        "jamais",
        "aucun",
        "aucune",
        "sans",
        "ni",
        "plus",
    }

    def comparer(
        self,
        demande: DemandeComparaison,
    ) -> ResultatComparaison:
        """Compare les événements et retourne les observations étayées."""

        evenements = demande.evenements
        observations: list[ObservationComparaison] = []

        groupes = self._regrouper_evenements(evenements)

        for groupe in groupes:
            for event_a, event_b in combinations(groupe, 2):
                observation = self._comparer_paire(event_a, event_b)

                if observation is not None:
                    observations.append(observation)

        evenements_exclus = any(
            event.statut_qualite != "pertinent"
            for event in evenements
        )

        if observations and evenements_exclus:
            statut = "partiel"
            message = (
                "La comparaison est partielle : certains événements "
                "ont été exclus en raison de leur statut qualité."
            )

        elif observations:
            statut = "termine"
            message = None

        else:
            statut = "insuffisant"
            message = (
                "Les éléments disponibles ne permettent pas d'établir "
                "une observation de comparaison suffisamment étayée."
            )

        return ResultatComparaison(
            id_dossier=demande.id_dossier,
            ids_evenements_analyses=[
                event.id_evenement for event in evenements
            ],
            observations=observations,
            statut=statut,
            message=message,
        )

    def _regrouper_evenements(
        self,
        evenements: list[Evenement],
    ) -> list[list[Evenement]]:
        """Regroupe les événements partageant action et prédicat."""

        groupes: dict[tuple[str, str], list[Evenement]] = defaultdict(list)

        for event in evenements:
            if event.statut_qualite != "pertinent":
                continue

            cle = (
                self._normaliser(event.action),
                self._normaliser(event.predicat),
            )

            if not all(cle):
                continue

            groupes[cle].append(event)

        return [
            groupe
            for groupe in groupes.values()
            if len(groupe) >= 2
        ]

    def _comparer_paire(
        self,
        event_a: Evenement,
        event_b: Evenement,
    ) -> ObservationComparaison | None:
        """Compare deux événements de deux entretiens distincts."""

        if event_a.id_entretien == event_b.id_entretien:
            return None

        relation_temporelle = self._relation_temporelle(
            event_a.date_evenement,
            event_b.date_evenement,
        )

        categorie: str | None = None
        justification = ""

        # Une correction explicite doit être vérifiée dans son contexte.
        if self._est_correction_explicite(event_a, event_b):
            categorie = "correction"
            justification = (
                "Un marqueur explicite de correction apparaît dans "
                "l'une des formulations. Le contexte complet doit être "
                "vérifié avant toute interprétation."
            )

        # Une polarité incertaine ou non résolue appelle à la prudence.
        elif self._ambiguite_detectee(event_a, event_b):
            categorie = "ambiguite"
            justification = (
                "La polarité ou sa portée n'est pas suffisamment résolue "
                "pour établir une relation factuelle fiable."
            )

        # Des polarités opposées ne sont pas automatiquement une contradiction.
        elif self._polarites_opposees(event_a, event_b):
            if relation_temporelle == "identique":
                categorie = "contradiction_potentielle"
                justification = (
                    "Les événements partagent la même action, le même "
                    "prédicat et la même date complète, mais présentent "
                    "des polarités opposées. Il s'agit d'une contradiction "
                    "potentielle à examiner humainement."
                )
            else:
                categorie = "ambiguite"
                justification = (
                    "Les polarités sont opposées, mais les éléments "
                    "temporels ne permettent pas d'établir qu'il s'agit "
                    "de la même occurrence. Aucune contradiction ne "
                    "peut être conclue à ce stade."
                )

        elif self._faits_identiques(event_a, event_b):
            if relation_temporelle in {"anterieur", "posterieur"}:
                categorie = "variation_temporelle"
                justification = (
                    "Les formulations factuelles sont identiques, mais "
                    "les dates complètes indiquent des temporalités différentes."
                )
            else:
                categorie = "information_coherente"
                justification = (
                    "Les événements présentent la même action, le même "
                    "prédicat, la même formulation et la même polarité. "
                    "Aucune incompatibilité n'a été détectée."
                )

        elif self._detail_additionnel(event_a, event_b):
            categorie = "nouveau_detail"
            justification = (
                "Une formulation contient des éléments textuels "
                "supplémentaires par rapport à l'autre, sans différence "
                "de polarité détectée. Ce détail doit être vérifié "
                "dans le contexte des entretiens."
            )

        else:
            # Une simple différence de texte ne suffit pas.
            return None

        return self._creer_observation(
            event_a=event_a,
            event_b=event_b,
            categorie=categorie,
            justification=justification,
            relation_temporelle=relation_temporelle,
        )

    def _creer_observation(
        self,
        event_a: Evenement,
        event_b: Evenement,
        categorie: str,
        justification: str,
        relation_temporelle: str,
    ) -> ObservationComparaison:
        """Construit une observation avec ses deux preuves sources."""

        preuves = [
            self._creer_preuve(event_a),
            self._creer_preuve(event_b),
        ]

        return ObservationComparaison(
            id_observation=(
                f"{event_a.id_evenement}::"
                f"{event_b.id_evenement}::g6"
            ),
            id_dossier=event_a.id_dossier,
            categorie=categorie,
            description=(
                f"Comparaison entre les événements "
                f"{event_a.id_evenement} et {event_b.id_evenement}."
            ),
            justification=justification,
            ids_evenements=[
                event_a.id_evenement,
                event_b.id_evenement,
            ],
            preuves=preuves,
            relation_temporelle=relation_temporelle,
            necessite_verification_humaine=True,
        )

    @staticmethod
    def _creer_preuve(event: Evenement) -> PreuveSource:
        """Conserve la provenance exacte de l'événement."""

        return PreuveSource(
            id_dossier=event.id_dossier,
            id_entretien=event.id_entretien,
            id_passage=event.id_passage,
            id_evenement=event.id_evenement,
            extrait=event.phrase,
            debut_original=event.debut_original,
            fin_original=event.fin_original,
        )

    @staticmethod
    def _normaliser(texte: str) -> str:
        """Normalisation lexicale minimale, sans interprétation sémantique."""

        return " ".join(texte.casefold().split())

    def _faits_identiques(
        self,
        event_a: Evenement,
        event_b: Evenement,
    ) -> bool:
        """Vérifie une identité textuelle et une polarité compatible."""

        return (
            self._normaliser(event_a.action)
            == self._normaliser(event_b.action)
            and self._normaliser(event_a.predicat)
            == self._normaliser(event_b.predicat)
            and self._normaliser(event_a.phrase)
            == self._normaliser(event_b.phrase)
            and event_a.polarite == event_b.polarite
        )

    def _detail_additionnel(
        self,
        event_a: Evenement,
        event_b: Evenement,
    ) -> bool:
        """Détecte une inclusion textuelle simple et conservatrice."""

        if event_a.polarite != event_b.polarite:
            return False

        if self._ambiguite_detectee(event_a, event_b):
            return False

        phrase_a = self._normaliser(event_a.phrase)
        phrase_b = self._normaliser(event_b.phrase)

        if not phrase_a or not phrase_b or phrase_a == phrase_b:
            return False

        mots_a = set(phrase_a.split())
        mots_b = set(phrase_b.split())

        # Une différence de négation interdit la classification en détail.
        negations_a = mots_a.intersection(self.MARQUEURS_NEGATION)
        negations_b = mots_b.intersection(self.MARQUEURS_NEGATION)

        if negations_a != negations_b:
            return False

        # Inclusion stricte : une phrase doit contenir l'autre.
        return phrase_a in phrase_b or phrase_b in phrase_a

    def _est_correction_explicite(
        self,
        event_a: Evenement,
        event_b: Evenement,
    ) -> bool:
        """Repère un marqueur de correction en début de proposition."""

        textes = (
            self._normaliser(event_a.phrase),
            self._normaliser(event_b.phrase),
        )

        for texte in textes:
            for marqueur in self.MARQUEURS_CORRECTION:
                motif = (
                    r"(?:^|[.!?;:,]\s*)"
                    + re.escape(marqueur)
                    + r"\b"
                )

                if re.search(motif, texte):
                    return True

        return False

    @staticmethod
    def _polarites_opposees(
        event_a: Evenement,
        event_b: Evenement,
    ) -> bool:
        """Détecte uniquement les polarités affirmative et négative."""

        return {
            event_a.polarite,
            event_b.polarite,
        } == {"affirmative", "negative"}

    @staticmethod
    def _ambiguite_detectee(
        event_a: Evenement,
        event_b: Evenement,
    ) -> bool:
        """Repère les cas où la polarité ne peut pas être interprétée."""

        return (
            event_a.polarite in {"incertaine", "inconnue"}
            or event_b.polarite in {"incertaine", "inconnue"}
            or event_a.polarite_scope == "non_resolue"
            or event_b.polarite_scope == "non_resolue"
        )

    def _relation_temporelle(
        self,
        date_a: ValeurTemporelle | None,
        date_b: ValeurTemporelle | None,
    ) -> str:
        """Compare uniquement deux dates complètes au format ISO AAAA-MM-JJ."""

        if date_a is None or date_b is None:
            return "inconnue"

        dates = (date_a, date_b)

        for valeur in dates:
            if (
                valeur.statut_temporel != "complete"
                or valeur.est_approximative
                or valeur.precision != "jour"
                or not valeur.valeur_normalisee
            ):
                return "incomparable"

        try:
            jour_a = date.fromisoformat(date_a.valeur_normalisee)
            jour_b = date.fromisoformat(date_b.valeur_normalisee)
        except (TypeError, ValueError):
            return "incomparable"

        if jour_a == jour_b:
            return "identique"

        if jour_a < jour_b:
            return "anterieur"

        return "posterieur"


def comparer_evenements(
    demande: DemandeComparaison,
) -> ResultatComparaison:
    """Point d'entrée public du moteur G6."""

    return MoteurComparaison().comparer(demande)
