"""G5 - Gestionnaire des temporalités du graphe de connaissances temporel.

Structure les informations temporelles des événements et entretiens
conformément au contrat G5 v1.1 (§6).

Sépare strictement date_faits, date_evenement, heure_evenement et date_entretien.
Ne complète jamais une date partielle, ne substitue jamais date_entretien par
date_faits, et ne convertit pas les expressions relatives en dates absolues.

Utilise exclusivement le modèle ValeurTemporelle existant (schemas.py).
"""

from __future__ import annotations

import re
from datetime import date, time
from typing import Any

from .schemas import ValeurTemporelle


# Marqueurs d'approximation applicables uniquement à la valeur temporelle
# qu'ils qualifient directement (§6.5).
MARQUEURS_APPROXIMATION: frozenset[str] = frozenset({
    "vers",
    "environ",
    "aux alentours de",
    "approximativement",
    "à peu près",
})


# Expressions temporelles relatives : détectées, jamais converties (§6.6).
EXPRESSIONS_RELATIVES: list[re.Pattern[str]] = [
    re.compile(r"\ble lendemain\b", re.IGNORECASE),
    re.compile(r"\bla veille\b", re.IGNORECASE),
    re.compile(r"\ble surlendemain\b", re.IGNORECASE),
    re.compile(r"\bjuste après\b", re.IGNORECASE),
    re.compile(r"\bpeu après\b", re.IGNORECASE),
    re.compile(r"\bplus tard\b", re.IGNORECASE),
    re.compile(r"\bauparavant\b", re.IGNORECASE),
    re.compile(r"\ble jour suivant\b", re.IGNORECASE),
]


# Format ISO date complète YYYY-MM-DD.
REGEX_DATE_COMPLETE: re.Pattern[str] = re.compile(r"^\d{4}-\d{2}-\d{2}$")

# Format date partielle --MM-DD.
REGEX_DATE_PARTIELLE: re.Pattern[str] = re.compile(r"^--\d{2}-\d{2}$")

# Format heure complète HH:MM.
REGEX_HEURE_COMPLETE: re.Pattern[str] = re.compile(r"^\d{2}:\d{2}$")


def _est_date_complete_valide(valeur: str) -> bool:
    """Vérifie qu'une date ISO YYYY-MM-DD est valide au calendrier."""
    try:
        date.fromisoformat(valeur)
        return True
    except ValueError:
        return False


def _est_date_partielle_valide(valeur: str) -> bool:
    """Vérifie qu'une date partielle --MM-DD est cohérente (mois/jour valides)."""
    try:
        # date.fromisoformat ne gère pas --MM-DD ; on reconstruit avec une
        # année arbitraire non bissextile pour valider le mois et le jour.
        mois = int(valeur[2:4])
        jour = int(valeur[5:7])
        date(2000, mois, jour)  # 2000 est bissextile
        return True
    except (ValueError, TypeError):
        return False

def _est_heure_valide(valeur: str) -> bool:
    """Vérifie qu'une heure HH:MM respecte les plages horaires valides."""
    try:
        heures = int(valeur[0:2])
        minutes = int(valeur[3:5])
        time(heures, minutes)
        return True
    except (ValueError, TypeError):
        return False


class TemporalManager:
    """Gestionnaire des temporalités G5.

    Structure les dates et heures issues des données G3 en objets
    ValeurTemporelle conformes au contrat G5 v1.1 (§6).

    Sépare strictement :
    - date_faits (nœud Dossier, metadonnees.dossier)
    - date_evenement / heure_evenement (nœud Evenement, entités G3 DATE/TIME)
    - date_entretien (nœud Entretien, metadonnees.entretien)

    Ne complète jamais une date partielle, ne substitue jamais
    date_entretien par date_faits, et ne convertit pas les expressions
    relatives en dates absolues.
    """

    # ------------------------------------------------------------------
    # Date de faits du dossier (§6.1)
    # ------------------------------------------------------------------

    def structurer_date_faits(
        self,
        metadonnees_dossier: dict[str, Any],
    ) -> ValeurTemporelle:
        """Structure la date des faits du dossier à partir des métadonnées.

        Retourne une ValeurTemporelle construite depuis
        metadonnees.dossier.date_faits / date_faits_texte.

        Le statut est "complete" lorsque la date ISO est disponible,
        "inconnue" sinon.

        Ne doit jamais être utilisée pour compléter une date d'événement.
        """
        date_faits_iso = metadonnees_dossier.get("date_faits")
        date_faits_texte = metadonnees_dossier.get("date_faits_texte")

        if not date_faits_iso:
            return self._valeur_temporelle_inconnue(
                source_temporelle="metadonnees_dossier",
            )

        est_approximative = self._detecter_approximation(
            date_faits_texte or ""
        )

        return ValeurTemporelle(
            valeur_originale=date_faits_texte,
            valeur_normalisee=date_faits_iso,
            precision="jour",
            est_approximative=est_approximative,
            statut_temporel="complete",
            source_temporelle="metadonnees_dossier",
            id_entite_g3=None,
            id_relation_g3=None,
        )

    # ------------------------------------------------------------------
    # Date d'entretien (§6.6)
    # ------------------------------------------------------------------

    def structurer_date_entretien(
        self,
        metadonnees_entretien: dict[str, Any],
    ) -> ValeurTemporelle | None:
        """Structure la date d'entretien si une valeur exploitable est fournie.

        Retourne None lorsque la date est absente (§6.6).
        Ne remplace jamais date_entretien par date_faits, cree_le,
        ingere_le ou une date citée dans le témoignage.
        """
        date_entretien_iso = metadonnees_entretien.get("date_entretien")
        date_entretien_texte = metadonnees_entretien.get("date_entretien_source")

        if not date_entretien_iso:
            return None

        est_approximative = self._detecter_approximation(
            date_entretien_texte or ""
        )

        return ValeurTemporelle(
            valeur_originale=date_entretien_texte,
            valeur_normalisee=date_entretien_iso,
            precision="jour",
            est_approximative=est_approximative,
            statut_temporel="complete",
            source_temporelle="metadonnees_entretien",
            id_entite_g3=None,
            id_relation_g3=None,
        )

    # ------------------------------------------------------------------
    # Normalisation d'entités G3 DATE / TIME (§6.1-6.5)
    # ------------------------------------------------------------------

    def normaliser_entite_date(
        self,
        entite_g3: dict[str, Any],
        id_relation_g3: str | None = None,
        source_temporelle: str | None = None,
    ) -> ValeurTemporelle:
        """Structure une entité G3 de type DATE en ValeurTemporelle.

        Respecte strictement le validateur Pydantic de ValeurTemporelle :
        - statut "inconnue" -> valeur_originale=None, valeur_normalisee=None
        - statut "complete" -> valeur_normalisee obligatoire
        - precision ∈ {"jour", "jour_mois", "inconnue", "heure_minute"}

        Ne complète jamais une date partielle (§6.2).
        """
        type_entite = entite_g3.get("type_entite")
        if type_entite != "DATE":
            return self._valeur_temporelle_inconnue(
                source_temporelle=source_temporelle,
                id_entite_g3=entite_g3.get("id_entite"),
                id_relation_g3=id_relation_g3,
            )

        valeur_originale = entite_g3.get("valeur_originale")
        valeur_normalisee = entite_g3.get("valeur_normalisee")
        statut_normalisation = entite_g3.get("statut_normalisation")

        est_approximative = self._detecter_approximation(
            valeur_originale or ""
        )

        if (
            statut_normalisation == "normalized"
            and REGEX_DATE_COMPLETE.match(valeur_normalisee or "")
            and _est_date_complete_valide(valeur_normalisee)
        ):
            return ValeurTemporelle(
                valeur_originale=valeur_originale,
                valeur_normalisee=valeur_normalisee,
                precision="jour",
                est_approximative=est_approximative,
                statut_temporel="complete",
                source_temporelle=source_temporelle or "OCCURS_ON",
                id_entite_g3=entite_g3.get("id_entite"),
                id_relation_g3=id_relation_g3,
            )

        if (
            statut_normalisation == "partial"
            and REGEX_DATE_PARTIELLE.match(valeur_normalisee or "")
            and _est_date_partielle_valide(valeur_normalisee)
        ):
            return ValeurTemporelle(
                valeur_originale=valeur_originale,
                valeur_normalisee=valeur_normalisee,
                precision="jour_mois",
                est_approximative=est_approximative,
                statut_temporel="partielle",
                source_temporelle=source_temporelle or "OCCURS_ON",
                id_entite_g3=entite_g3.get("id_entite"),
                id_relation_g3=id_relation_g3,
            )

        # Cas non reconnu ou incohérent : statut inconnu.
        return self._valeur_temporelle_inconnue(
            source_temporelle=source_temporelle or "OCCURS_ON",
            id_entite_g3=entite_g3.get("id_entite"),
            id_relation_g3=id_relation_g3,
        )

    def normaliser_entite_heure(
        self,
        entite_g3: dict[str, Any],
        id_relation_g3: str | None = None,
        source_temporelle: str | None = None,
    ) -> ValeurTemporelle:
        """Structure une entité G3 de type TIME en ValeurTemporelle.

        Même logique que normaliser_entite_date pour les heures
        (§6.3). Précision "heure_minute", statut "complete".
        """
        type_entite = entite_g3.get("type_entite")
        if type_entite != "TIME":
            return self._valeur_temporelle_inconnue(
                source_temporelle=source_temporelle,
                id_entite_g3=entite_g3.get("id_entite"),
                id_relation_g3=id_relation_g3,
            )

        valeur_originale = entite_g3.get("valeur_originale")
        valeur_normalisee = entite_g3.get("valeur_normalisee")
        statut_normalisation = entite_g3.get("statut_normalisation")

        est_approximative = self._detecter_approximation(
            valeur_originale or ""
        )

        if (
            statut_normalisation == "normalized"
            and REGEX_HEURE_COMPLETE.match(valeur_normalisee or "")
            and _est_heure_valide(valeur_normalisee)
        ):
            return ValeurTemporelle(
                valeur_originale=valeur_originale,
                valeur_normalisee=valeur_normalisee,
                precision="heure_minute",
                est_approximative=est_approximative,
                statut_temporel="complete",
                source_temporelle=source_temporelle or "OCCURS_AT_TIME",
                id_entite_g3=entite_g3.get("id_entite"),
                id_relation_g3=id_relation_g3,
            )

        return self._valeur_temporelle_inconnue(
            source_temporelle=source_temporelle or "OCCURS_AT_TIME",
            id_entite_g3=entite_g3.get("id_entite"),
            id_relation_g3=id_relation_g3,
        )

    # ------------------------------------------------------------------
    # Temporalités d'un événement (§6.6, §8)
    # ------------------------------------------------------------------

    def structurer_dates_evenement(
        self,
        evenement_g3: dict[str, Any],
        relations_g3: list[dict[str, Any]] | None = None,
    ) -> list[ValeurTemporelle]:
        """Structure toutes les dates d'un événement, ordre d'origine conservé.

        Pour chaque entrée de evenement_g3["dates_citees"], retrouve la
        relation G3 correspondante (OCCURS_ON, id_evenement + valeur_cible
        == valeur_originale de la date citée) pour obtenir id_entite_g3
        et id_relation_g3.

        Les relations déjà consommées par une occurrence précédente ne sont
        pas réutilisées, afin qu'un même id_relation_g3 ne serve pas pour
        deux occurrences distinctes ayant la même valeur temporelle (§7).

        Les entrées mal formées (non-dict) produisent une ValeurTemporelle
        au statut "inconnue" plutôt que d'être ignorées silencieusement.

        Ne trie pas, ne complète aucune année, n'effectue aucune déduplication.
        """
        dates_citees = evenement_g3.get("dates_citees", []) or []
        id_evenement = evenement_g3.get("id_evenement")
        relations = relations_g3 or []

        relations_consommees: set[int] = set()

        resultats: list[ValeurTemporelle] = []

        for index, date_citee in enumerate(dates_citees):
            if not isinstance(date_citee, dict):
                resultats.append(
                    self._valeur_temporelle_inconnue(
                        source_temporelle="OCCURS_ON",
                    )
                )
                continue

            valeur_originale = date_citee.get("valeur_originale", "")

            relation = self._trouver_relation_temporelle(
                relations,
                id_evenement,
                "OCCURS_ON",
                valeur_originale,
                relations_consommees,
            )

            if relation is not None:
                relations_consommees.add(index)

            id_entite_g3 = relation.get("id_entite") if relation else None
            id_relation_g3 = relation.get("id_relation") if relation else None
            source_temporelle = (
                relation.get("type_relation") if relation else "OCCURS_ON"
            )

            entite_date = {
                "type_entite": "DATE",
                "id_entite": id_entite_g3,
                "valeur_originale": date_citee.get("valeur_originale"),
                "valeur_normalisee": date_citee.get("valeur_normalisee"),
                "statut_normalisation": date_citee.get(
                    "statut_normalisation"
                ),
            }

            resultats.append(
                self.normaliser_entite_date(
                    entite_date,
                    id_relation_g3=id_relation_g3,
                    source_temporelle=source_temporelle,
                )
            )

        return resultats

    def structurer_heures_evenement(
        self,
        evenement_g3: dict[str, Any],
        relations_g3: list[dict[str, Any]] | None = None,
    ) -> list[ValeurTemporelle]:
        """Structure toutes les heures d'un événement, ordre d'origine conservé.

        Même logique que structurer_dates_evenement pour les heures
        (relations OCCURS_AT_TIME).

        Les relations déjà consommées ne sont pas réutilisées.
        Les entrées mal formées produisent une ValeurTemporelle inconnue.
        """
        heures_citees = evenement_g3.get("heures_citees", []) or []
        id_evenement = evenement_g3.get("id_evenement")
        relations = relations_g3 or []

        relations_consommees: set[int] = set()

        resultats: list[ValeurTemporelle] = []

        for index, heure_citee in enumerate(heures_citees):
            if not isinstance(heure_citee, dict):
                resultats.append(
                    self._valeur_temporelle_inconnue(
                        source_temporelle="OCCURS_AT_TIME",
                    )
                )
                continue

            valeur_originale = heure_citee.get("valeur_originale", "")

            relation = self._trouver_relation_temporelle(
                relations,
                id_evenement,
                "OCCURS_AT_TIME",
                valeur_originale,
                relations_consommees,
            )

            if relation is not None:
                relations_consommees.add(index)

            id_entite_g3 = relation.get("id_entite") if relation else None
            id_relation_g3 = relation.get("id_relation") if relation else None
            source_temporelle = (
                relation.get("type_relation") if relation else "OCCURS_AT_TIME"
            )

            entite_heure = {
                "type_entite": "TIME",
                "id_entite": id_entite_g3,
                "valeur_originale": heure_citee.get("valeur_originale"),
                "valeur_normalisee": heure_citee.get("valeur_normalisee"),
                "statut_normalisation": heure_citee.get(
                    "statut_normalisation"
                ),
            }

            resultats.append(
                self.normaliser_entite_heure(
                    entite_heure,
                    id_relation_g3=id_relation_g3,
                    source_temporelle=source_temporelle,
                )
            )

        return resultats

    def premiere_date_evenement(
        self,
        evenement_g3: dict[str, Any],
        relations_g3: list[dict[str, Any]] | None = None,
    ) -> ValeurTemporelle | None:
        """Accesseur : retourne la première date de l'événement."""
        dates = self.structurer_dates_evenement(
            evenement_g3, relations_g3
        )
        return dates[0] if dates else None

    def premiere_heure_evenement(
        self,
        evenement_g3: dict[str, Any],
        relations_g3: list[dict[str, Any]] | None = None,
    ) -> ValeurTemporelle | None:
        """Accesseur : retourne la première heure de l'événement."""
        heures = self.structurer_heures_evenement(
            evenement_g3, relations_g3
        )
        return heures[0] if heures else None

    # ------------------------------------------------------------------
    # Expressions temporelles relatives (§6.6)
    # ------------------------------------------------------------------

    def detecter_expressions_relatives(
        self,
        phrase: str,
    ) -> list[str]:
        """Détecte les expressions temporelles relatives dans une phrase.

        Les expressions sont conservées dans leur formulation originale,
        jamais converties en dates absolues (§6.6).

        Retourne la liste des expressions trouvées, dans l'ordre réel
        d'apparition dans la phrase (tri par position, pas par ordre de
        pattern).
        """
        if not phrase:
            return []

        trouvées_avec_position: list[tuple[int, str]] = []
        for pattern in EXPRESSIONS_RELATIVES:
            for match in pattern.finditer(phrase):
                trouvées_avec_position.append(
                    (match.start(), match.group(0))
                )

        # Tri par position d'apparition dans la phrase.
        trouvées_avec_position.sort(key=lambda item: item[0])

        return [expression for _position, expression in trouvées_avec_position]

    # ------------------------------------------------------------------
    # Utilitaires privés
    # ------------------------------------------------------------------

    @staticmethod
    def _valeur_temporelle_inconnue(
        source_temporelle: str | None,
        id_entite_g3: str | None = None,
        id_relation_g3: str | None = None,
    ) -> ValeurTemporelle:
        """Retourne une ValeurTemporelle au statut inconnu, conforme au
        validateur Pydantic (valeurs originales et normalisées à None)."""
        return ValeurTemporelle(
            valeur_originale=None,
            valeur_normalisee=None,
            precision="inconnue",
            est_approximative=False,
            statut_temporel="inconnue",
            source_temporelle=source_temporelle,
            id_entite_g3=id_entite_g3,
            id_relation_g3=id_relation_g3,
        )

    @staticmethod
    def _detecter_approximation(texte: str) -> bool:
        """Détecte un marqueur d'approximation devant la valeur temporelle.

        Appliqué uniquement à la valeur concernée, jamais à toutes les
        dates d'une phrase (§6.5).
        """
        if not texte:
            return False

        texte_lower = texte.lower().strip()
        for marqueur in MARQUEURS_APPROXIMATION:
            if (
                texte_lower.startswith(marqueur + " ")
                or texte_lower == marqueur
            ):
                return True

        return False

    @staticmethod
    def _trouver_relation_temporelle(
        relations: list[dict[str, Any]],
        id_evenement: str | None,
        type_relation: str,
        valeur_cible: str,
        relations_consommees: set[int] | None = None,
    ) -> dict[str, Any] | None:
        """Trouve la relation G3 temporelle correspondant à une valeur citée.

        La correspondance utilise id_evenement + type_relation + valeur_cible,
        jamais la simple similarité textuelle (§7).

        Les relations dont l'index figure dans relations_consommees ne sont
        pas retournées, afin d'éviter de réutiliser le même id_relation_g3
        pour plusieurs occurrences distinctes ayant la même valeur
        temporelle.
        """
        if not id_evenement or not valeur_cible:
            return None

        consommees = relations_consommees or set()

        for index, relation in enumerate(relations):
            if index in consommees:
                continue
            if not isinstance(relation, dict):
                continue
            if (
                relation.get("type_relation") == type_relation
                and relation.get("id_evenement") == id_evenement
                and relation.get("valeur_cible") == valeur_cible
            ):
                return relation

        return None
