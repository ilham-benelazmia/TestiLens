
"""G5 - Constructeur de nœuds du graphe de connaissances temporel.

Construit les six types de nœuds G5 (Dossier, Personne, Entretien, Passage,
Evenement, Lieu) à partir des données G3 validées par l'étape 2.

Contrat : docs/G5/G5_DATA_CONTRACT.md (version 1.1).
Règles implémentées : §5 (identifiants), §8.1 (polarité), §8.2 (qualité),
§8.3 (V1-V5), §10.1 (correspondance G3 → G5).

Ce module ne construit pas les relations Neo4j (étape 4) et ne modifie pas
les fichiers G2, G3 ou G4.
"""

from __future__ import annotations

import re
import unicodedata
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any

from .schemas import Dossier, Entretien, Evenement, Lieu, Passage, Personne
from .validator import GraphValidationError, validate_g3_file


# ---------------------------------------------------------------------------
# Utilitaire : slug conforme à §5.1
# ---------------------------------------------------------------------------

def slug(texte: str) -> str:
    """Convertit un texte en slug conforme à §5.1."""
    nfkd = unicodedata.normalize("NFKD", texte or "")
    sans_diacritiques = "".join(
        c for c in nfkd if not unicodedata.combining(c)
    )
    minuscules = sans_diacritiques.lower()
    remplace = "".join(c if c.isalnum() else "_" for c in minuscules)
    reduit = "_".join(partie for partie in remplace.split("_") if partie)
    return reduit.strip("_")


# ---------------------------------------------------------------------------
# Constantes de polarité et qualité
# ---------------------------------------------------------------------------

SEPARATEURS_PROPOSITION: list[str] = [
    " et non ",
    " cependant ",
    " pourtant ",
    " alors que ",
    " tandis que ",
    ";",
    ", mais ",
    ":",
]

MARQUEURS_INCERTAINE: frozenset[str] = frozenset({
    "ne peux pas affirmer",
    "ne peut pas confirmer",
    "ne dispose pas d'un élément indépendant",
    "probable",
    "semble",
    "suppose",
    "selon un tiers",
})

PATTERNS_NEGATION: list[re.Pattern[str]] = [
    re.compile(
        r"\bn['’]\s*\w+(?:\s+\w+){0,4}\s+"
        r"(?:pas|jamais|aucun|aucune|plus|rien)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bne\s+\w+(?:\s+\w+){0,4}\s+"
        r"(?:pas|jamais|aucun|aucune|plus|rien)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bne\s+(?:pas|jamais|aucun|aucune|plus|rien)\b",
        re.IGNORECASE,
    ),
]

ACTIONS_BRUIT: frozenset[str] = frozenset({
    "palier",
    "boulevard",
    "avoir accè",
    "plier",
})

VERBES_METADISCURSIFS: frozenset[str] = frozenset({
    "permettre",
    "disposer",
    "lever",
    "affirmer",
    "situer",
    "indique",
    "mentionner",
    "provenir",
    "conserver",
})

PATTERNS_PERIMETRE: list[re.Pattern[str]] = [
    re.compile(r"mon rôle m'a donné accès", re.IGNORECASE),
    re.compile(
        r"je ne dispose pas d'un élément indépendant",
        re.IGNORECASE,
    ),
    re.compile(r"périmètre de connaissance", re.IGNORECASE),
]

# Ponctuation en bordure de token : ignorée pour la comparaison
# prédicat ↔ token d'entité (§8.2). Normalisation légère, non agressive :
# ne rend pas deux mots différents identiques.
PONCTUATION_BORDS: str = ".,;:!?()[]«»\"'"


# ---------------------------------------------------------------------------
# Structure de retour
# ---------------------------------------------------------------------------

@dataclass
class G5Nodes:
    """Résultat de la construction des six types de nœuds G5."""

    dossiers: list[Dossier] = field(default_factory=list)
    entretiens: list[Entretien] = field(default_factory=list)
    passages: list[Passage] = field(default_factory=list)
    evenements: list[Evenement] = field(default_factory=list)
    personnes: list[Personne] = field(default_factory=list)
    lieux: list[Lieu] = field(default_factory=list)
    audit_reclassification: list[dict[str, Any]] = field(default_factory=list)


# ---------------------------------------------------------------------------
# NodeBuilder
# ---------------------------------------------------------------------------

class NodeBuilder:
    """Construit les nœuds G5 à partir d'un JSON G3 validé."""

    def __init__(self) -> None:
        self._audit: list[dict[str, Any]] = []

    # ------------------------------------------------------------------
    # Utilitaires d'identifiants
    # ------------------------------------------------------------------

    @staticmethod
    def _id_entite_compact(id_entite: str, id_dossier: str) -> str:
        """Retourne la forme compacte de l'id_entite G3 (§5.2).

        Ne pas appliquer slug() à cet identifiant.
        """
        if not id_entite or not id_dossier:
            return id_entite

        compact = id_entite
        prefixe = f"{id_dossier}/"

        if compact.startswith(prefixe):
            compact = compact[len(prefixe):]

        return compact.replace(":entity:", ":")

    @staticmethod
    def _source_verification_personne(type_origine: str) -> str:
        """Retourne la source de vérification selon le type G3 d'origine."""
        if type_origine == "LOCATION":
            return "ner_g3_reclassifie_depuis_location"
        return "ner_g3_verifie"

    @staticmethod
    def _ajouter_entite_personne(
        personne: Personne,
        id_entite: str,
        source: str,
    ) -> None:
        """Ajoute une entité et sa source sans créer de doublon."""
        if id_entite and id_entite not in personne.ids_entites_g3:
            personne.ids_entites_g3.append(id_entite)

        if source not in personne.sources_verification:
            personne.sources_verification.append(source)

    @staticmethod
    def _ajouter_entite_lieu(
        lieu: Lieu,
        id_entite: str,
        source: str,
    ) -> None:
        """Ajoute une entité et sa source sans créer de doublon."""
        if id_entite and id_entite not in lieu.ids_entites_g3:
            lieu.ids_entites_g3.append(id_entite)

        if source not in lieu.sources_verification:
            lieu.sources_verification.append(source)

    # ------------------------------------------------------------------
    # Point d'entrée
    # ------------------------------------------------------------------

    def build_from_g3(self, raw: dict[str, Any]) -> G5Nodes:
        """Construit les six types de nœuds G5 à partir d'un JSON G3.

        validate_g3_file (validator.py) effectue la conversion mécanique G3→G5.
        Ce module (NodeBuilder) applique ensuite les règles de classification
        et de reclassification V1, V2 et V3 (§8.3) pour les nœuds Personne
        et Lieu : reclassification PERSON→Lieu (V1), LOCATION→Personne (V2),
        et lieu tronqué→mention (V3). Aucun comportement fonctionnel n'est
        modifié par cette clarification.
        """

        if not isinstance(raw, dict):
            raise GraphValidationError(
                "Le fichier G3 doit être un objet JSON."
            )

        self._audit = []

        validated = validate_g3_file(raw)

        id_dossier = raw.get("id_dossier")
        metadonnees = raw.get("metadonnees", {}) or {}
        entites_brutes = raw.get("entites", []) or []

        md_dossier = metadonnees.get("dossier", {}) or {}
        md_personne = metadonnees.get("personne", {}) or {}

        site = md_dossier.get("site", "")
        voie = md_dossier.get("voie", "")
        personne_centrale = md_dossier.get("personne_centrale", "")

        sites_dossier = {slug(site)} if site else set()
        voies_dossier = {slug(voie)} if voie else set()
        personne_centrale_dossier = (
            {slug(personne_centrale)} if personne_centrale else set()
        )

        references_lieux = []
        if site:
            references_lieux.append(("site", slug(site)))
        if voie:
            references_lieux.append(("voie", slug(voie)))

        sites_ou_voies_dossier = sites_dossier | voies_dossier

        declarants_dossier: dict[str, dict[str, Any]] = {}
        nom_personne = md_personne.get("nom", "")
        id_personne = md_personne.get("id_personne", "")

        if nom_personne and id_personne:
            declarants_dossier[slug(nom_personne)] = {
                "id_personne": id_personne,
                "nom": nom_personne,
                "role": md_personne.get("role"),
                "perimetre_connaissance": md_personne.get(
                    "perimetre_connaissance"
                ),
            }

        nodes = G5Nodes(
            dossiers=list(validated["dossiers"]),
            entretiens=list(validated["entretiens"]),
            passages=list(validated["passages"]),
            evenements=list(validated["evenements"]),
        )

        nodes.evenements = self._completer_evenements(
            nodes.evenements,
            entites_brutes,
            raw.get("relations", []) or [],
        )

        nodes.personnes = self._construire_personnes(
            id_dossier=id_dossier,
            md_personne=md_personne,
            md_dossier=md_dossier,
            entites_brutes=entites_brutes,
            sites_dossier=sites_dossier,
            voies_dossier=voies_dossier,
            personne_centrale_dossier=personne_centrale_dossier,
            sites_ou_voies_dossier=sites_ou_voies_dossier,
            declarants_dossier=declarants_dossier,
            personne_centrale_nom=personne_centrale,
        )

        nodes.lieux = self._construire_lieux(
            id_dossier=id_dossier,
            md_dossier=md_dossier,
            entites_brutes=entites_brutes,
            sites_dossier=sites_dossier,
            voies_dossier=voies_dossier,
            personne_centrale_dossier=personne_centrale_dossier,
            declarants_dossier=declarants_dossier,
            references_lieux=references_lieux,
        )

        nodes.audit_reclassification = list(self._audit)
        return nodes

    # ------------------------------------------------------------------
    # Complétion des événements
    # ------------------------------------------------------------------

    def _completer_evenements(
        self,
        evenements: list[Evenement],
        entites_brutes: list[dict[str, Any]],
        relations_brutes: list[dict[str, Any]] | None = None,
    ) -> list[Evenement]:
        """Complète polarité et qualité sans perdre les données G3.

        La classification de qualité (§8.2) utilise les textes des entités
        PERSON/LOCATION réellement liées à l'événement par une relation G3
        avec id_entite non nul. La simple présence d'une entité dans le
        passage ne suffit pas à classer l'événement comme bruit.
        """

        # Index des entités PERSON/LOCATION par id_entite.
        textes_entites_par_id: dict[str, str] = {}

        for entite in entites_brutes:
            if not isinstance(entite, dict):
                continue

            if entite.get("type_entite") not in {"PERSON", "LOCATION"}:
                continue

            id_entite = entite.get("id_entite")
            texte = entite.get("texte", "")

            if id_entite and texte:
                textes_entites_par_id[id_entite] = texte

        # Index : id_evenement -> textes des entités PERSON/LOCATION liées
        # par une relation G3 avec id_entite != null.
        textes_entites_par_evenement: dict[str, set[str]] = defaultdict(set)

        for relation in relations_brutes or []:
            if not isinstance(relation, dict):
                continue

            if relation.get("id_entite") is None:
                continue

            # Les relations brutes G3 portent `type_relation`, pas
            # `type_cible` : on mappe les deux types vers le type d'entité
            # cible. Les relations déjà validées (avec type_cible) restent
            # acceptées telles quelles.
            type_cible = relation.get("type_cible")
            if type_cible is None:
                type_relation = relation.get("type_relation")
                if type_relation == "PARTICIPANT_IN":
                    type_cible = "PERSON"
                elif type_relation == "OCCURS_AT":
                    type_cible = "LOCATION"

            if type_cible not in {"PERSON", "LOCATION"}:
                continue

            id_evenement = relation.get("id_evenement")
            id_entite = relation.get("id_entite")

            if not id_evenement or not id_entite:
                continue

            texte = textes_entites_par_id.get(id_entite, "")

            if texte:
                textes_entites_par_evenement[id_evenement].add(texte)

        completes: list[Evenement] = []

        for ev in evenements:
            polarite = ev.polarite
            polarite_scope = ev.polarite_scope
            indices = list(ev.indices_polarite)

            if polarite == "inconnue" and polarite_scope == "non_resolue":
                polarite, polarite_scope, indices = self.calculer_polarite(
                    ev.phrase or "",
                    ev.predicat or "",
                    ev.debut_passage,
                    ev.fin_passage,
                )

            statut_qualite = ev.statut_qualite
            motifs = list(ev.motifs_qualite)

            if statut_qualite == "a_verifier" and not motifs:
                textes_entites = textes_entites_par_evenement.get(
                    ev.id_evenement,
                    set(),
                )

                statut_qualite, motifs = self.classifie_qualite(
                    ev.action or "",
                    ev.predicat or "",
                    ev.phrase or "",
                    textes_entites_person_location=textes_entites,
                )

            completes.append(
                ev.model_copy(
                    update={
                        "polarite": polarite,
                        "polarite_scope": polarite_scope,
                        "indices_polarite": indices,
                        "statut_qualite": statut_qualite,
                        "motifs_qualite": motifs,
                    }
                )
            )

        return completes

    # ------------------------------------------------------------------
    # Construction des personnes
    # ------------------------------------------------------------------

    def _construire_personnes(
        self,
        id_dossier: str,
        md_personne: dict[str, Any],
        md_dossier: dict[str, Any],
        entites_brutes: list[dict[str, Any]],
        sites_dossier: set[str],
        voies_dossier: set[str],
        personne_centrale_dossier: set[str],
        sites_ou_voies_dossier: set[str],
        declarants_dossier: dict[str, dict[str, Any]],
        personne_centrale_nom: str,
    ) -> list[Personne]:
        """Construit les nœuds Personne selon §3.2 et §8.3."""

        personnes: list[Personne] = []
        personnes_par_id: dict[str, Personne] = {}

        nom_personne = md_personne.get("nom", "")
        id_personne_g3 = md_personne.get("id_personne", "")

        # 1. Déclarant.
        if nom_personne and id_personne_g3:
            declarant = Personne(
                id_personne_g5=id_personne_g3,
                id_personne_g3=id_personne_g3,
                id_dossier=id_dossier,
                nom=nom_personne,
                nom_normalise=slug(nom_personne),
                origine_personne="declarant",
                role=md_personne.get("role"),
                perimetre_connaissance=md_personne.get(
                    "perimetre_connaissance"
                ),
                statut_resolution="identifiee",
                ids_entites_g3=[],
                sources_verification=["metadonnees_personne"],
            )
            personnes.append(declarant)
            personnes_par_id[declarant.id_personne_g5] = declarant

        # 2. Personne centrale.
        if personne_centrale_nom:
            id_centrale = (
                f"{id_dossier}/personne:central:"
                f"{slug(personne_centrale_nom)}"
            )

            if id_centrale not in personnes_par_id:
                centrale = Personne(
                    id_personne_g5=id_centrale,
                    id_personne_g3=None,
                    id_dossier=id_dossier,
                    nom=personne_centrale_nom,
                    nom_normalise=slug(personne_centrale_nom),
                    origine_personne="personne_centrale",
                    role=None,
                    perimetre_connaissance=None,
                    statut_resolution="identifiee",
                    nom_complet_candidat=None,
                    ids_entites_g3=[],
                    sources_verification=["metadonnees_dossier"],
                )
                personnes.append(centrale)
                personnes_par_id[id_centrale] = centrale

        # 3. Préparation des entités PERSON et LOCATION.
        entites_personnes = []

        for entite in entites_brutes:
            if not isinstance(entite, dict):
                continue

            if entite.get("type_entite") not in {"PERSON", "LOCATION"}:
                continue

            texte = entite.get("texte", "")
            if texte:
                entites_personnes.append(entite)

        # Les collisions sont traitées dans l'ordre d'apparition :
        # la première occurrence est conservée comme identifiée,
        # les occurrences suivantes deviennent ambiguës.
        noms_personnes_deja_rencontres: set[str] = set()

        # 4. Construction et rattachement des entités.
        ids_entites_deja_traitees: set[str] = set()

        for entite in entites_personnes:
            type_entite = entite.get("type_entite")
            texte_entite = entite.get("texte", "")
            texte_norm = slug(texte_entite)
            id_entite = entite.get("id_entite", "")
            id_passage = entite.get("id_passage", "")

            if not texte_entite:
                continue

            if id_entite and id_entite in ids_entites_deja_traitees:
                continue

            if id_entite:
                ids_entites_deja_traitees.add(id_entite)

            # V1 : PERSON classé comme site ou voie.
            if (
                type_entite == "PERSON"
                and texte_norm in sites_ou_voies_dossier
            ):
                continue

            # V2 : LOCATION correspondant à la personne centrale ou au
            # déclarant est une personne (jamais un PERSON, §8.3 point 2).
            if type_entite == "LOCATION":
                match_centrale = texte_norm in personne_centrale_dossier
                match_declarant = texte_norm in declarants_dossier
                jeton_centrale = self._est_jeton_de(
                    texte_norm, slug(personne_centrale_nom)
                )

                source = self._source_verification_personne(type_entite)

                if match_centrale and match_declarant:
                    id_g5 = (
                        f"{id_dossier}/personne:entity:"
                        f"{self._id_entite_compact(id_entite, id_dossier)}"
                    )

                    if id_g5 not in personnes_par_id:
                        personne_ambigue = Personne(
                            id_personne_g5=id_g5,
                            id_personne_g3=None,
                            id_dossier=id_dossier,
                            nom=texte_entite,
                            nom_normalise=texte_norm,
                            origine_personne="entite_mentionnee",
                            role=None,
                            perimetre_connaissance=None,
                            statut_resolution="ambigue",
                            nom_complet_candidat=None,
                            ids_entites_g3=[id_entite] if id_entite else [],
                            sources_verification=[source],
                        )
                        personnes.append(personne_ambigue)
                        personnes_par_id[id_g5] = personne_ambigue

                    self._audit_reclassification(
                        id_entite, texte_entite, type_entite,
                        "Personne", "V2-ambigue", id_dossier, id_passage,
                    )
                    continue

                if match_centrale:
                    id_centrale = (
                        f"{id_dossier}/personne:central:"
                        f"{slug(personne_centrale_nom)}"
                    )
                    personne_cible = personnes_par_id.get(id_centrale)

                    if personne_cible:
                        self._ajouter_entite_personne(
                            personne_cible, id_entite, source
                        )

                    self._audit_reclassification(
                        id_entite, texte_entite, type_entite,
                        "Personne", "V2-centrale", id_dossier, id_passage,
                    )
                    continue

                # Cas limite V2 : jeton de la personne centrale qui chevauche
                # aussi un déclarant → ambigue, nom_complet_candidat omis (§8.3).
                if jeton_centrale and match_declarant:
                    id_g5 = (
                        f"{id_dossier}/personne:entity:"
                        f"{self._id_entite_compact(id_entite, id_dossier)}"
                    )

                    if id_g5 not in personnes_par_id:
                        personne_ambigue = Personne(
                            id_personne_g5=id_g5,
                            id_personne_g3=None,
                            id_dossier=id_dossier,
                            nom=texte_entite,
                            nom_normalise=texte_norm,
                            origine_personne="entite_mentionnee",
                            role=None,
                            perimetre_connaissance=None,
                            statut_resolution="ambigue",
                            nom_complet_candidat=None,
                            ids_entites_g3=[id_entite] if id_entite else [],
                            sources_verification=[source],
                        )
                        personnes.append(personne_ambigue)
                        personnes_par_id[id_g5] = personne_ambigue

                    self._audit_reclassification(
                        id_entite, texte_entite, type_entite,
                        "Personne", "V2-ambigue-chevauchement", id_dossier, id_passage,
                    )
                    continue

                if match_declarant:
                    info_declarant = declarants_dossier[texte_norm]
                    id_declarant = info_declarant["id_personne"]
                    personne_cible = personnes_par_id.get(id_declarant)

                    if personne_cible:
                        self._ajouter_entite_personne(
                            personne_cible, id_entite, source
                        )

                    self._audit_reclassification(
                        id_entite, texte_entite, type_entite,
                        "Personne", "V2-declarant", id_dossier, id_passage,
                    )
                    continue

                # V2b : jeton ou suffixe exact de la personne centrale.
                if self._est_jeton_de(
                    texte_norm, slug(personne_centrale_nom)
                ):
                    id_g5 = (
                        f"{id_dossier}/personne:entity:"
                        f"{self._id_entite_compact(id_entite, id_dossier)}"
                    )

                    if id_g5 not in personnes_par_id:
                        personne_partielle = Personne(
                            id_personne_g5=id_g5,
                            id_personne_g3=None,
                            id_dossier=id_dossier,
                            nom=texte_entite,
                            nom_normalise=texte_norm,
                            origine_personne="entite_mentionnee",
                            role=None,
                            perimetre_connaissance=None,
                            statut_resolution="partielle",
                            nom_complet_candidat=personne_centrale_nom,
                            ids_entites_g3=[id_entite] if id_entite else [],
                            sources_verification=[
                                "ner_g3_reclassifie_depuis_location"
                            ],
                        )
                        personnes.append(personne_partielle)
                        personnes_par_id[id_g5] = personne_partielle

                    self._audit_reclassification(
                        id_entite, texte_entite, type_entite,
                        "Personne", "V2-jeton", id_dossier, id_passage,
                    )
                    continue

            # PERSON correspondant exactement à la personne centrale :
            # réutilise l'ID centrale (§5.2 règle 1, pas de reclassification).
            if (
                type_entite == "PERSON"
                and texte_norm in personne_centrale_dossier
            ):
                id_centrale = (
                    f"{id_dossier}/personne:central:"
                    f"{slug(personne_centrale_nom)}"
                )
                personne_cible = personnes_par_id.get(id_centrale)

                if personne_cible and id_entite:
                    self._ajouter_entite_personne(
                        personne_cible, id_entite, "ner_g3_verifie"
                    )
                continue

            # PERSON correspondant exactement à un déclarant :
            # réutilise l'ID déclarant (§5.2 règle 2, pas de reclassification).
            if type_entite == "PERSON" and texte_norm in declarants_dossier:
                info_declarant = declarants_dossier[texte_norm]
                id_declarant = info_declarant["id_personne"]
                personne_cible = personnes_par_id.get(id_declarant)

                if personne_cible and id_entite:
                    self._ajouter_entite_personne(
                        personne_cible, id_entite, "ner_g3_verifie"
                    )
                continue

            # Entité PERSON ordinaire.
            if type_entite == "PERSON":
                id_g5 = (
                    f"{id_dossier}/personne:entity:"
                    f"{self._id_entite_compact(id_entite, id_dossier)}"
                )

                if id_g5 in personnes_par_id:
                    continue

                statut = (
                    "ambigue"
                    if texte_norm in noms_personnes_deja_rencontres
                    else "identifiee"
                )
                noms_personnes_deja_rencontres.add(texte_norm)

                personne = Personne(
                    id_personne_g5=id_g5,
                    id_personne_g3=None,
                    id_dossier=id_dossier,
                    nom=texte_entite,
                    nom_normalise=texte_norm,
                    origine_personne="entite_mentionnee",
                    role=None,
                    perimetre_connaissance=None,
                    statut_resolution=statut,
                    nom_complet_candidat=None,
                    ids_entites_g3=[id_entite] if id_entite else [],
                    sources_verification=["ner_g3_verifie"],
                )

                personnes.append(personne)
                personnes_par_id[id_g5] = personne

        return personnes

    @staticmethod
    def _est_jeton_de(texte_norm: str, reference_norm: str) -> bool:
        """Vérifie si texte_norm est un jeton/suffixe exact de reference_norm."""
        if not texte_norm or not reference_norm or len(texte_norm) < 2:
            return False

        parties_reference = reference_norm.split("_")

        return (
            texte_norm in parties_reference
            or reference_norm.endswith("_" + texte_norm)
        )

    # ------------------------------------------------------------------
    # Construction des lieux
    # ------------------------------------------------------------------

    def _construire_lieux(
        self,
        id_dossier: str,
        md_dossier: dict[str, Any],
        entites_brutes: list[dict[str, Any]],
        sites_dossier: set[str],
        voies_dossier: set[str],
        personne_centrale_dossier: set[str],
        declarants_dossier: dict[str, dict[str, Any]],
        references_lieux: list[tuple[str, str]],
    ) -> list[Lieu]:
        """Construit les nœuds Lieu selon §3.6 et §8.3."""

        lieux: list[Lieu] = []
        lieux_par_id: dict[str, Lieu] = {}

        # 1. Site de référence.
        site = md_dossier.get("site", "")

        if site:
            id_lieu = f"{id_dossier}/lieu:site:{slug(site)}"

            lieu = Lieu(
                id_lieu_g5=id_lieu,
                id_dossier=id_dossier,
                nom=site,
                nom_normalise=slug(site),
                type_lieu="site",
                statut_resolution="identifie",
                lieu_parent_candidat=None,
                ids_entites_g3=[],
                sources_verification=["metadonnees_dossier"],
            )

            lieux.append(lieu)
            lieux_par_id[id_lieu] = lieu

        # 2. Voie de référence.
        voie = md_dossier.get("voie", "")

        if voie:
            id_lieu = f"{id_dossier}/lieu:voie:{slug(voie)}"

            lieu = Lieu(
                id_lieu_g5=id_lieu,
                id_dossier=id_dossier,
                nom=voie,
                nom_normalise=slug(voie),
                type_lieu="voie",
                statut_resolution="identifie",
                lieu_parent_candidat=None,
                ids_entites_g3=[],
                sources_verification=["metadonnees_dossier"],
            )

            lieux.append(lieu)
            lieux_par_id[id_lieu] = lieu

        # Index des lieux par nom normalisé.
        noms_lieux_crees: dict[str, list[str]] = defaultdict(list)

        for lieu in lieux:
            noms_lieux_crees[lieu.nom_normalise].append(lieu.id_lieu_g5)

        ids_entites_deja_traitees: set[str] = set()

        # 3. Entités G3.
        for entite in entites_brutes:
            if not isinstance(entite, dict):
                continue

            type_entite = entite.get("type_entite")
            texte_entite = entite.get("texte", "")
            texte_norm = slug(texte_entite)
            id_entite = entite.get("id_entite", "")
            id_passage = entite.get("id_passage", "")

            if not texte_entite or type_entite not in {"PERSON", "LOCATION"}:
                continue

            if id_entite and id_entite in ids_entites_deja_traitees:
                continue

            if id_entite:
                ids_entites_deja_traitees.add(id_entite)

            # V1 : PERSON correspondant exactement à un site ou une voie.
            if (
                type_entite == "PERSON"
                and texte_norm in sites_dossier | voies_dossier
            ):
                types_correspondants = []

                if texte_norm in sites_dossier:
                    types_correspondants.append("site")

                if texte_norm in voies_dossier:
                    types_correspondants.append("voie")

                if len(types_correspondants) != 1:
                    self._audit_reclassification(
                        id_entite, texte_entite, "PERSON",
                        "Lieu", "V1-ambigue", id_dossier, id_passage,
                    )
                    continue

                type_lieu = types_correspondants[0]
                id_lieu = (
                    f"{id_dossier}/lieu:{type_lieu}:{texte_norm}"
                )

                lieu = lieux_par_id.get(id_lieu)

                if lieu:
                    self._ajouter_entite_lieu(
                        lieu,
                        id_entite,
                        "ner_g3_reclassifie_depuis_person",
                    )
                else:
                    lieu = Lieu(
                        id_lieu_g5=id_lieu,
                        id_dossier=id_dossier,
                        nom=texte_entite,
                        nom_normalise=texte_norm,
                        type_lieu=type_lieu,
                        statut_resolution="identifie",
                        lieu_parent_candidat=None,
                        ids_entites_g3=[id_entite] if id_entite else [],
                        sources_verification=[
                            "ner_g3_reclassifie_depuis_person"
                        ],
                    )
                    lieux.append(lieu)
                    lieux_par_id[id_lieu] = lieu

                if id_lieu not in noms_lieux_crees[texte_norm]:
                    noms_lieux_crees[texte_norm].append(id_lieu)

                self._audit_reclassification(
                    id_entite, texte_entite, "PERSON",
                    "Lieu", "V1", id_dossier, id_passage,
                )
                continue

            if type_entite != "LOCATION":
                continue

            # V2 : une LOCATION correspondant à la personne centrale
            # ou au déclarant est une personne, jamais un lieu.
            if (
                texte_norm in personne_centrale_dossier
                or texte_norm in declarants_dossier
            ):
                continue

            # Correspondance exacte avec le site.
            if texte_norm in sites_dossier:
                id_lieu = f"{id_dossier}/lieu:site:{texte_norm}"
                lieu = lieux_par_id.get(id_lieu)

                if lieu:
                    self._ajouter_entite_lieu(
                        lieu, id_entite, "ner_g3_verifie"
                    )

                self._audit_reclassification(
                    id_entite, texte_entite, "LOCATION",
                    "Lieu", "correspondance_exacte_site",
                    id_dossier, id_passage,
                )
                continue

            # Correspondance exacte avec la voie.
            if texte_norm in voies_dossier:
                id_lieu = f"{id_dossier}/lieu:voie:{texte_norm}"
                lieu = lieux_par_id.get(id_lieu)

                if lieu:
                    self._ajouter_entite_lieu(
                        lieu, id_entite, "ner_g3_verifie"
                    )

                self._audit_reclassification(
                    id_entite, texte_entite, "LOCATION",
                    "Lieu", "correspondance_exacte_voie",
                    id_dossier, id_passage,
                )
                continue

            # V3 : sous-chaîne d'un unique lieu de référence.
            matches = [
                (type_ref, nom_ref)
                for type_ref, nom_ref in references_lieux
                if len(texte_norm) >= 4 and texte_norm in nom_ref
            ]

            if len(matches) == 1:
                type_parent, nom_parent = matches[0]

                id_parent = (
                    f"{id_dossier}/lieu:{type_parent}:{nom_parent}"
                )

                id_lieu = (
                    f"{id_dossier}/lieu:mention:{texte_norm}"
                )

                if id_lieu not in lieux_par_id:
                    lieu = Lieu(
                        id_lieu_g5=id_lieu,
                        id_dossier=id_dossier,
                        nom=texte_entite,
                        nom_normalise=texte_norm,
                        type_lieu="lieu_mentionne",
                        statut_resolution="partiel",
                        lieu_parent_candidat=id_parent,
                        ids_entites_g3=[id_entite] if id_entite else [],
                        sources_verification=["ner_g3_verifie"],
                    )
                    lieux.append(lieu)
                    lieux_par_id[id_lieu] = lieu
                else:
                    self._ajouter_entite_lieu(
                        lieux_par_id[id_lieu],
                        id_entite,
                        "ner_g3_verifie",
                    )

                self._audit_reclassification(
                    id_entite, texte_entite, "LOCATION",
                    "Lieu", "V3", id_dossier, id_passage,
                )
                continue

            # V3 ambiguë : plusieurs références correspondent.
            if len(matches) > 1:
                id_lieu = (
                    f"{id_dossier}/lieu:mention:{texte_norm}"
                )

                if id_lieu not in lieux_par_id:
                    lieu = Lieu(
                        id_lieu_g5=id_lieu,
                        id_dossier=id_dossier,
                        nom=texte_entite,
                        nom_normalise=texte_norm,
                        type_lieu="lieu_mentionne",
                        statut_resolution="ambigue",
                        lieu_parent_candidat=None,
                        ids_entites_g3=[id_entite] if id_entite else [],
                        sources_verification=["ner_g3_verifie"],
                    )
                    lieux.append(lieu)
                    lieux_par_id[id_lieu] = lieu
                else:
                    self._ajouter_entite_lieu(
                        lieux_par_id[id_lieu],
                        id_entite,
                        "ner_g3_verifie",
                    )

                self._audit_reclassification(
                    id_entite, texte_entite, "LOCATION",
                    "Lieu", "V3-ambigue", id_dossier, id_passage,
                )
                continue

            # LOCATION ordinaire : lieu mentionné non résolu.
            id_lieu = (
                f"{id_dossier}/lieu:mention:{texte_norm}"
            )

            if id_lieu not in lieux_par_id:
                lieu = Lieu(
                    id_lieu_g5=id_lieu,
                    id_dossier=id_dossier,
                    nom=texte_entite,
                    nom_normalise=texte_norm,
                    type_lieu="lieu_mentionne",
                    statut_resolution="ambigue",
                    lieu_parent_candidat=None,
                    ids_entites_g3=[id_entite] if id_entite else [],
                    sources_verification=["ner_g3_verifie"],
                )
                lieux.append(lieu)
                lieux_par_id[id_lieu] = lieu
            else:
                self._ajouter_entite_lieu(
                    lieux_par_id[id_lieu],
                    id_entite,
                    "ner_g3_verifie",
                )

        return lieux

    # ------------------------------------------------------------------
    # Audit de reclassification (§8.3 V5)
    # ------------------------------------------------------------------

    def _audit_reclassification(
        self,
        id_entite: str,
        texte: str,
        type_origine: str,
        type_cible: str,
        rule: str,
        id_dossier: str,
        id_passage: str,
    ) -> None:
        """Enregistre une trace d'audit de reclassification."""

        self._audit.append({
            "id_entite_g3": id_entite,
            "texte_entite": texte,
            "type_origine": type_origine,
            "type_cible": type_cible,
            "rule": rule,
            "id_dossier": id_dossier,
            "id_passage": id_passage,
        })

    # ------------------------------------------------------------------
    # Polarité (§8.1.2)
    # ------------------------------------------------------------------

    def calculer_polarite(
        self,
        phrase: str,
        predicat: str,
        debut_passage: int,
        fin_passage: int,
    ) -> tuple[str, str, list[str]]:
        """Calcule la polarité de la proposition contenant le prédicat.

        Les offsets G3 (debut_passage/fin_passage) sont des offsets dans
        passage.texte et ne sont donc jamais utilisés directement comme
        offsets dans phrase (§8.1.2). Le prédicat est localisé dans phrase
        par recherche textuelle, puis la polarité est évaluée sur la
        proposition qui le contient.

        Limites de la heuristique regle_lexicale_v1 (§8.1.1) :
        - phrases multi-propositions à polarités mixtes : seule la
          proposition contenant le prédicat est évaluée ;
        - négations d'un complément/objet plutôt que du prédicat principal ;
        - discours rapporté et modalisation ;
        - négations implicites/lexicales non couvertes par ne...pas ;
        - double négation/litote : classée incertaine ou inconnue, jamais
          negative aveugle.

        Retourne ("inconnue", "non_resolue", []) dans les cas suivants :
        - phrase vide ou tronquée ;
        - prédicat vide ou absent de phrase ;
        - prédicat présent plusieurs fois ou zéro fois dans phrase ;
        - ancre impossible à localiser dans une proposition résoluble.
        """

        if not phrase or not phrase.strip():
            return "inconnue", "non_resolue", []

        if not predicat or not predicat.strip():
            return "inconnue", "non_resolue", []

        predicat_nettoye = predicat.strip()

        motif = re.compile(
            r"(?<!\w)" + re.escape(predicat_nettoye) + r"(?!\w)",
            flags=re.IGNORECASE,
        )

        positions = [
            match.start()
            for match in motif.finditer(phrase)
        ]

        if len(positions) != 1:
            return "inconnue", "non_resolue", []

        idx_predicat = positions[0]
        fin_ancre = idx_predicat + len(predicat_nettoye)

        propositions = self._segmenter_propositions(phrase)

        if not propositions:
            return "inconnue", "non_resolue", []

        proposition_cible = None

        for debut, fin, texte in propositions:
            if debut <= idx_predicat and fin_ancre <= fin:
                proposition_cible = texte
                break

        if proposition_cible is None:
            return "inconnue", "non_resolue", []

        scope = (
            "proposition"
            if len(propositions) > 1
            else "phrase_entiere"
        )

        polarite = self._evaluer_polarite_texte(proposition_cible)
        indices = self._indices_polarite(
            proposition_cible,
            polarite,
        )

        return polarite, scope, indices

    @staticmethod
    def _segmenter_propositions(
        phrase: str,
    ) -> list[tuple[int, int, str]]:
        """Découpe la phrase en propositions et conserve leurs offsets."""

        if not phrase:
            return []

        motifs = [
            re.escape(separateur)
            for separateur in SEPARATEURS_PROPOSITION
        ]

        motif = re.compile(
            "|".join(motifs),
            flags=re.IGNORECASE,
        )

        propositions: list[tuple[int, int, str]] = []
        debut_courant = 0

        for match in motif.finditer(phrase):
            if match.start() > debut_courant:
                texte = phrase[debut_courant:match.start()]
                propositions.append((
                    debut_courant,
                    match.start(),
                    texte,
                ))

            debut_courant = match.end()

        if debut_courant < len(phrase):
            propositions.append((
                debut_courant,
                len(phrase),
                phrase[debut_courant:],
            ))

        if not propositions:
            propositions.append((0, len(phrase), phrase))

        return propositions

    @classmethod
    def _evaluer_polarite_texte(cls, texte: str) -> str:
        """Évalue la polarité d'une proposition."""

        texte_lower = texte.lower()

        for marqueur in MARQUEURS_INCERTAINE:
            if marqueur in texte_lower:
                return "incertaine"

        if re.search(
            r"\bne\b.*?\bpas\b.*?\b(?:impossible|sans)\b",
            texte_lower,
        ) or re.search(
            r"\bn['’]\w+.*?\bpas\b.*?\b(?:impossible|sans)\b",
            texte_lower,
        ):
            return "incertaine"

        for pattern in PATTERNS_NEGATION:
            if pattern.search(texte_lower):
                return "negative"

        return "affirmative"

    @classmethod
    def _indices_polarite(
        cls,
        texte: str,
        polarite: str,
    ) -> list[str]:
        """Retourne les marqueurs ayant justifié la polarité."""

        indices: list[str] = []
        texte_lower = texte.lower()

        for marqueur in MARQUEURS_INCERTAINE:
            if marqueur in texte_lower:
                indices.append(marqueur)

        for pattern in PATTERNS_NEGATION:
            for match in pattern.finditer(texte_lower):
                valeur = match.group(0)
                if valeur not in indices:
                    indices.append(valeur)

        return indices

    # ------------------------------------------------------------------
    # Qualité (§8.2)
    # ------------------------------------------------------------------

    @classmethod
    def classifie_qualite(
        cls,
        action: str,
        predicat: str,
        phrase: str,
        textes_entites_person_location: set[str] | None = None,
    ) -> tuple[str, list[str]]:
        """Classifie la qualité d'un événement selon §8.2.

        Règle bruit_extraction (§8.2) :
        - action dans la liste connue, ou
        - prédicat égal à un token d'entité PERSON/LOCATION liée.
        La simple présence d'une entité PERSON/LOCATION liée ne suffit pas.
        """
        action_lower = (action or "").strip().lower()
        predicat_lower = (predicat or "").strip().lower()

        # 1. Bruit connu de lemmatisation/POS (§8.2).
        if action_lower in ACTIONS_BRUIT:
            return (
                "bruit_extraction",
                [f"action_bruite:{action_lower}"],
            )

        # 2. Prédicat égal à un token d'entité PERSON/LOCATION (§8.2).
        tokens = textes_entites_person_location or set()
        if predicat_lower:
            # Ponctuation en bordure : ignorée pour la comparaison
            # (victime. == victime). Casse déjà normalisée par .lower().
            predicat_clean = predicat_lower.strip(PONCTUATION_BORDS)
            if predicat_clean:
                for texte_entite in tokens:
                    for token in texte_entite.lower().split():
                        token_clean = token.strip(PONCTUATION_BORDS)
                        if predicat_clean == token_clean:
                            return (
                                "bruit_extraction",
                                [f"predicat_token_entite:{predicat_clean}"],
                            )

        # 3. Verbes métadiscursifs (§8.2).
        if action_lower in VERBES_METADISCURSIFS:
            return (
                "metadiscursif",
                [f"verbe_cadrage:{action_lower}"],
            )

        # 4. Phrases standardisées de périmètre (§8.2).
        for pattern in PATTERNS_PERIMETRE:
            if pattern.search(phrase or ""):
                return "metadiscursif", ["phrase_perimetre"]

        # 5. Verbe d'état générique (§8.2).
        if action_lower == "être":
            return "a_verifier", ["verbe_etat_generique"]

        # 6. Événement pertinent par défaut (§8.2).
        return "pertinent", []
