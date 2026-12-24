"""G5 - Construction et chargement des relations (étape 8, Mohammed).

Une relation n'est créée que si G3 la fournit avec une entité identifiée.
Les participants sans `id_entite` (« Je », « on »...) ne sont jamais résolus
par ressemblance de noms : ils sont comptés comme ignorés.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable
from typing import Any

from .loader import TYPES_NOEUDS, executer_par_lots
from .node_builder import G5Nodes
from .provenance_builder import ProvenanceBuilder
from .provenance_manager import (
    TYPES_RELATIONS,
    RelationJustifiee,
    proprietes_relation,
)
from .schemas import Evenement, Personne
from .validator import GraphValidationError, validate_relation

# type G3 -> type G5 ; les relations temporelles G3 sont portées par
# les propriétés de l'événement et ne deviennent pas des arêtes.
_TYPES_G3 = {
    "PARTICIPANT_IN": "IMPLIQUE_PERSONNE",
    "OCCURS_AT": "A_LIEU",
}
_TYPES_G3_TEMPORELS = frozenset({"OCCURS_ON", "OCCURS_AT_TIME"})


class RelationshipBuilder:
    """Construit les relations d'un entretien à partir de ses nœuds G5."""

    def __init__(self, raw: dict[str, Any], noeuds: G5Nodes) -> None:
        self.raw = raw
        self.noeuds = noeuds
        self.dossier = noeuds.dossiers[0]
        self.entretien = noeuds.entretiens[0]
        self.ignorees: Counter[str] = Counter()

        self._entites = {e["id_entite"]: e for e in raw.get("entites", [])}
        self._evenements = {e.id_evenement: e for e in noeuds.evenements}
        self._passages_doublons = {
            p.id_passage for p in noeuds.passages if p.est_doublon
        }
        # Le lien entité -> nœud vient des identifiants, jamais des noms.
        self._cible_par_entite = {
            id_entite: noeud
            for noeud in [*noeuds.lieux, *noeuds.personnes]
            for id_entite in noeud.ids_entites_g3
        }
        self._provenances = ProvenanceBuilder(
            dossiers=noeuds.dossiers,
            entretiens=noeuds.entretiens,
            passages=noeuds.passages,
            evenements=noeuds.evenements,
            relations_g3=raw.get("relations", []),
            entites_g3=raw.get("entites", []),
        )

    def construire(self) -> list[RelationJustifiee]:
        return [
            *self._relations_metadonnees(),
            *self._relations_passages(),
            *self._relations_evenements(),
            *self._relations_mentions(),
            *self._relations_g3(),
        ]

    # ------------------------------------------------------------------
    # Relations structurelles
    # ------------------------------------------------------------------

    def _structurelle(
        self, type_g5: str, depart: str, arrivee: str, source_type: str, **champs: Any
    ) -> RelationJustifiee:
        return RelationJustifiee(
            validate_relation(
                {
                    "id_relation_g5": f"{depart}:{type_g5}:{arrivee}",
                    "type": type_g5,
                    "depart": depart,
                    "arrivee": arrivee,
                    "id_dossier": self.dossier.id_dossier,
                    "id_entretien": self.entretien.id_entretien,
                    "source_type": source_type,
                    **champs,
                }
            )
        )

    def _relations_metadonnees(self) -> list[RelationJustifiee]:
        id_dossier = self.dossier.id_dossier
        id_entretien = self.entretien.id_entretien

        relations = [
            self._structurelle(
                "CONTIENT_ENTRETIEN",
                id_dossier,
                id_entretien,
                "metadonnees_entretien",
                chemin_fichier=self.entretien.chemin_fichier,
                sha256=self.entretien.sha256,
            )
        ]
        relations += [
            self._structurelle(
                "A_LIEU_REFERENCE",
                id_dossier,
                lieu.id_lieu_g5,
                "metadonnees_dossier",
                role_relation=lieu.type_lieu,
            )
            for lieu in self.noeuds.lieux
            if "metadonnees_dossier" in lieu.sources_verification
        ]
        relations += [
            self._structurelle(
                "A_PERSONNE_CENTRALE",
                id_dossier,
                personne.id_personne_g5,
                "metadonnees_dossier",
            )
            for personne in self.noeuds.personnes
            if personne.origine_personne == "personne_centrale"
        ]
        relations += [
            self._structurelle(
                "A_DECLARANT",
                id_entretien,
                personne.id_personne_g5,
                "metadonnees_personne",
            )
            for personne in self.noeuds.personnes
            if personne.id_personne_g5 == self.entretien.id_personne_declarant
        ]
        return relations

    def _relations_passages(self) -> list[RelationJustifiee]:
        relations = []
        for passage in self.noeuds.passages:
            source = {
                "id_passage": passage.id_passage,
                "debut_original": passage.debut_original,
                "fin_original": passage.fin_original,
            }
            relations.append(
                self._structurelle(
                    "CONTIENT_PASSAGE",
                    self.entretien.id_entretien,
                    passage.id_passage,
                    "metadonnees_entretien",
                    **source,
                )
            )
            for type_g5, cible in (
                ("REPOND_A", passage.id_passage_question),
                ("DOUBLON_DE", passage.doublon_de),
            ):
                if cible is not None:
                    relations.append(
                        self._structurelle(
                            type_g5,
                            passage.id_passage,
                            cible,
                            "metadonnees_entretien",
                            **source,
                        )
                    )
        return relations

    # ------------------------------------------------------------------
    # Relations déclaratives : provenance obligatoire
    # ------------------------------------------------------------------

    def _declarative(
        self,
        type_g5: str,
        id_relation_g5: str,
        depart: str,
        arrivee: str,
        id_passage: str,
        positions: dict[str, Any],
        *,
        evenement: Evenement | None = None,
        id_relation_g3: str | None = None,
        id_entite_g3: str | None = None,
        source_type: str = "extraction_g3",
        role_relation: str | None = None,
    ) -> RelationJustifiee:
        provenance = self._provenances.construire_provenance(
            id_dossier=self.dossier.id_dossier,
            id_entretien=self.entretien.id_entretien,
            id_passage=id_passage,
            id_evenement_g3=evenement.id_evenement if evenement else None,
            id_relation_g3=id_relation_g3,
            id_entite_g3=id_entite_g3,
            source_type=source_type,
            **positions,
        )
        relation = validate_relation(
            {
                "id_relation_g5": id_relation_g5,
                "type": type_g5,
                "depart": depart,
                "arrivee": arrivee,
                "role_relation": role_relation,
                # Une simple mention n'a pas de prédicat, donc pas de polarité.
                "polarite": evenement.polarite if evenement else "inconnue",
                "polarite_scope": (
                    evenement.polarite_scope if evenement else "non_resolue"
                ),
                "methode_polarite": (
                    evenement.methode_polarite if evenement else "non_applicable"
                ),
                "statut_qualite_evenement": (
                    evenement.statut_qualite if evenement else None
                ),
                **provenance.model_dump(exclude={"debut_passage", "fin_passage"}),
            }
        )
        return RelationJustifiee(relation, provenance)

    def _relations_evenements(self) -> list[RelationJustifiee]:
        relations = []
        for evenement in self.noeuds.evenements:
            if evenement.id_passage in self._passages_doublons:
                self.ignorees["evenement_sur_passage_doublon"] += 1
                continue
            relations.append(
                self._declarative(
                    "CITE_EVENEMENT",
                    f"{evenement.id_passage}:CITE_EVENEMENT:{evenement.id_evenement}",
                    evenement.id_passage,
                    evenement.id_evenement,
                    evenement.id_passage,
                    {
                        "debut_original": evenement.debut_original,
                        "fin_original": evenement.fin_original,
                        "debut_passage": evenement.debut_passage,
                        "fin_passage": evenement.fin_passage,
                    },
                    evenement=evenement,
                )
            )
        return relations

    @staticmethod
    def _cible(noeud: Any) -> tuple[str, str]:
        """Retourne (label, identifiant) d'une Personne ou d'un Lieu."""
        if isinstance(noeud, Personne):
            return "Personne", noeud.id_personne_g5
        return "Lieu", noeud.id_lieu_g5

    def _source_type(self, id_entite: str, label: str) -> str:
        attendu = "PERSON" if label == "Personne" else "LOCATION"
        if self._entites[id_entite]["type_entite"] == attendu:
            return "extraction_g3"
        return "extraction_g3_reclassifiee"

    @staticmethod
    def _positions_entite(entite: dict[str, Any]) -> dict[str, Any]:
        return {
            "debut_original": entite["debut_original"],
            "fin_original": entite["fin_original"],
            "debut_passage": entite["debut"],
            "fin_passage": entite["fin"],
        }

    def _relations_mentions(self) -> list[RelationJustifiee]:
        relations = []
        for id_entite, entite in self._entites.items():
            if entite["type_entite"] not in {"PERSON", "LOCATION"}:
                continue
            noeud = self._cible_par_entite.get(id_entite)
            if noeud is None:
                self.ignorees["mention_sans_noeud"] += 1
                continue
            id_passage = entite["id_passage"]
            if id_passage in self._passages_doublons:
                self.ignorees["mention_sur_passage_doublon"] += 1
                continue
            label, id_cible = self._cible(noeud)
            type_g5 = f"MENTIONNE_{label.upper()}"
            relations.append(
                self._declarative(
                    type_g5,
                    f"{id_passage}:{type_g5}:{id_entite}",
                    id_passage,
                    id_cible,
                    id_passage,
                    self._positions_entite(entite),
                    id_entite_g3=id_entite,
                    source_type=self._source_type(id_entite, label),
                )
            )
        return relations

    def _relations_g3(self) -> list[RelationJustifiee]:
        relations = []
        for relation in self.raw.get("relations", []):
            type_g3 = relation["type_relation"]
            if type_g3 in _TYPES_G3_TEMPORELS:
                continue
            type_g5 = _TYPES_G3.get(type_g3)
            if type_g5 is None:
                self.ignorees[f"type_g3_inconnu:{type_g3}"] += 1
                continue

            id_entite = relation.get("id_entite")
            if id_entite is None:
                self.ignorees[f"{type_g3}_sans_entite"] += 1
                continue

            noeud = self._cible_par_entite.get(id_entite)
            evenement = self._evenements.get(relation["id_evenement"])
            if noeud is None or evenement is None:
                self.ignorees[f"{type_g3}_reference_introuvable"] += 1
                continue

            label, id_cible = self._cible(noeud)
            if label != TYPES_RELATIONS[type_g5][1]:
                # Ex. participant reclassé en lieu : G3 ne dit pas que
                # l'événement s'y déroule, donc on ne le déduit pas.
                self.ignorees[f"{type_g3}_cible_reclassifiee"] += 1
                continue

            relations.append(
                self._declarative(
                    type_g5,
                    f"{evenement.id_evenement}:{type_g5}:{relation['id_relation']}",
                    evenement.id_evenement,
                    id_cible,
                    relation["id_passage"],
                    self._positions_entite(self._entites[id_entite]),
                    evenement=evenement,
                    id_relation_g3=relation["id_relation"],
                    id_entite_g3=id_entite,
                    source_type=self._source_type(id_entite, label),
                    role_relation=(
                        "participant_cite_g3"
                        if type_g5 == "IMPLIQUE_PERSONNE"
                        else None
                    ),
                )
            )
        return relations


def fusionner_relations(
    elements: Iterable[RelationJustifiee],
) -> list[RelationJustifiee]:
    """Réunit les relations de plusieurs entretiens par identifiant.

    Seules les relations de niveau dossier (lieu de référence, personne
    centrale) se répètent : on garde le premier entretien comme source.
    """
    uniques: dict[str, RelationJustifiee] = {}
    for element in elements:
        cle = element.relation.id_relation_g5
        existant = uniques.get(cle)
        if existant is None:
            uniques[cle] = element
            continue

        a, b = existant.relation, element.relation
        if a.model_dump(exclude={"id_entretien"}) != b.model_dump(
            exclude={"id_entretien"}
        ):
            raise GraphValidationError(
                f"Relation {cle} : contenus différents pour le même identifiant."
            )
        if b.id_entretien < a.id_entretien:
            uniques[cle] = element
    return list(uniques.values())


# ---------------------------------------------------------------------------
# Écriture Neo4j
# ---------------------------------------------------------------------------

def requete_relations(type_relation: str) -> str:
    """MATCH strict des extrémités puis MERGE sur l'identifiant de relation."""
    label_depart, label_arrivee = TYPES_RELATIONS[type_relation]
    cle_depart = TYPES_NOEUDS[label_depart][1]
    cle_arrivee = TYPES_NOEUDS[label_arrivee][1]
    return "\n".join(
        [
            "UNWIND $lignes AS ligne",
            f"MATCH (a:{label_depart} {{{cle_depart}: ligne.depart}})",
            f"MATCH (b:{label_arrivee} {{{cle_arrivee}: ligne.arrivee}})",
            f"MERGE (a)-[r:{type_relation} {{id_relation_g5: ligne.id}}]->(b)",
            "WITH r, ligne, r.id_entretien AS ancien",
            "SET r += ligne.props",
            "SET r.id_entretien = CASE WHEN ancien < ligne.props.id_entretien "
            "THEN ancien ELSE ligne.props.id_entretien END",
            "RETURN count(r) AS total",
        ]
    )


def charger_relations(
    tx: Any, elements: Iterable[RelationJustifiee]
) -> dict[str, int]:
    """Charge les relations ; erreur si une extrémité manque dans Neo4j."""
    lignes: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for element in elements:
        relation = element.relation
        lignes[relation.type].append(
            {
                "id": relation.id_relation_g5,
                "depart": relation.depart,
                "arrivee": relation.arrivee,
                "props": proprietes_relation(element),
            }
        )
    return {
        type_relation: executer_par_lots(
            tx, requete_relations(type_relation), lignes[type_relation], type_relation
        )
        for type_relation in TYPES_RELATIONS
        if lignes[type_relation]
    }
