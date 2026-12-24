"""G5 - Orchestration : JSON G3 -> nœuds -> relations -> Neo4j (Mohammed).

    fichiers G3 -> NodeBuilder -> TemporalManager -> RelationshipBuilder
                -> fusion par dossier -> contrôles -> Neo4j

Un fichier invalide est signalé et écarté, sans bloquer les autres.
Chaque dossier est écrit dans une seule transaction : il est chargé en entier
ou pas du tout.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .loader import (
    LABELS_CUMULATIFS,
    LISTES_CUMULATIVES,
    TYPES_NOEUDS,
    charger_noeuds,
    creer_contraintes,
)
from .node_builder import G5Nodes, NodeBuilder
from .provenance_manager import (
    RELATIONS_DECLARATIVES,
    TYPES_RELATIONS,
    RelationJustifiee,
)
from .relationship_builder import (
    RelationshipBuilder,
    charger_relations,
    fusionner_relations,
)
from .schemas import Evenement
from .temporal_manager import TemporalManager
from .validator import GraphValidationError


@dataclass
class GrapheG5:
    """Graphe d'un ou plusieurs entretiens, prêt à être chargé."""

    noeuds: G5Nodes = field(default_factory=G5Nodes)
    relations: list[RelationJustifiee] = field(default_factory=list)
    ignorees: Counter[str] = field(default_factory=Counter)

    def volumes_noeuds(self) -> dict[str, int]:
        return {
            label: len(getattr(self.noeuds, attribut))
            for label, (attribut, _cle) in TYPES_NOEUDS.items()
        }

    def volumes_relations(self) -> dict[str, int]:
        volumes = Counter(e.relation.type for e in self.relations)
        return {t: volumes[t] for t in TYPES_RELATIONS if volumes[t]}


@dataclass
class RapportConstruction:
    """Bilan d'une exécution : volumes, éléments ignorés et erreurs."""

    entretiens_traites: int = 0
    noeuds: Counter[str] = field(default_factory=Counter)
    relations: Counter[str] = field(default_factory=Counter)
    ignorees: Counter[str] = field(default_factory=Counter)
    erreurs: list[dict[str, str]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "entretiens_traites": self.entretiens_traites,
            "noeuds": dict(self.noeuds),
            "relations": dict(self.relations),
            "ignorees": dict(self.ignorees),
            "erreurs": self.erreurs,
        }


# ---------------------------------------------------------------------------
# Un entretien
# ---------------------------------------------------------------------------

def _completer_temporalites(raw: dict[str, Any], noeuds: G5Nodes) -> None:
    """Ajoute aux événements les références G3 et les expressions relatives.

    NodeBuilder conserve les dates mais pas l'entité ni la relation G3 dont
    elles viennent ; TemporalManager (étape 4) les retrouve.
    """
    temporel = TemporalManager()
    evenements_g3 = {e["id_evenement"]: e for e in raw["evenements"]}
    relations_g3 = raw.get("relations", [])

    completes = []
    for evenement in noeuds.evenements:
        brut = evenements_g3[evenement.id_evenement]
        dates = temporel.structurer_dates_evenement(brut, relations_g3)
        heures = temporel.structurer_heures_evenement(brut, relations_g3)
        completes.append(
            Evenement.model_validate(
                {
                    **evenement.model_dump(),
                    "dates_citees": [d.model_dump() for d in dates],
                    "date_evenement": dates[0].model_dump() if dates else None,
                    "heures_citees": [h.model_dump() for h in heures],
                    "heure_evenement": heures[0].model_dump() if heures else None,
                    "expressions_temporelles_relatives": (
                        temporel.detecter_expressions_relatives(evenement.phrase)
                    ),
                }
            )
        )
    noeuds.evenements = completes


def _retirer_faux_lieux(noeuds: G5Nodes) -> int:
    """Retire les lieux dont l'entité a été reclassée en personne.

    NodeBuilder crée à la fois une Personne et un Lieu pour un fragment du nom
    de la personne centrale étiqueté LOCATION (ex. « Jade »). Sa règle V2
    tranche : c'est une personne.
    """
    ids_personnes = {i for p in noeuds.personnes for i in p.ids_entites_g3}
    conserves = []
    for lieu in noeuds.lieux:
        restants = [i for i in lieu.ids_entites_g3 if i not in ids_personnes]
        if lieu.ids_entites_g3 and not restants and lieu.type_lieu == "lieu_mentionne":
            continue
        conserves.append(lieu.model_copy(update={"ids_entites_g3": restants}))
    retires = len(noeuds.lieux) - len(conserves)
    noeuds.lieux = conserves
    return retires


def construire_entretien(raw: dict[str, Any]) -> GrapheG5:
    """Construit les nœuds et relations d'un JSON G3."""
    noeuds = NodeBuilder().build_from_g3(raw)
    _completer_temporalites(raw, noeuds)
    faux_lieux = _retirer_faux_lieux(noeuds)

    constructeur = RelationshipBuilder(raw, noeuds)
    relations = constructeur.construire()
    ignorees = constructeur.ignorees
    if faux_lieux:
        ignorees["lieu_reclassifie_en_personne"] += faux_lieux
    return GrapheG5(noeuds, relations, ignorees)


# ---------------------------------------------------------------------------
# Fusion de plusieurs entretiens
# ---------------------------------------------------------------------------

def _fusionner_noeuds(label: str, noeuds: Iterable[Any]) -> list[Any]:
    """Fusionne par identifiant stable uniquement, jamais par nom."""
    cle = TYPES_NOEUDS[label][1]
    uniques: dict[str, Any] = {}
    for noeud in noeuds:
        identifiant = getattr(noeud, cle)
        existant = uniques.get(identifiant)
        if existant is None:
            uniques[identifiant] = noeud
            continue

        variables: set[str] = set()
        fusion: dict[str, Any] = {}
        if label in LABELS_CUMULATIFS:
            variables = set(LISTES_CUMULATIVES)
            fusion = {
                liste: list(
                    dict.fromkeys(getattr(existant, liste) + getattr(noeud, liste))
                )
                for liste in LISTES_CUMULATIVES
            }
        elif label == "Dossier":
            variables = {"id_entretien_reference"}
            fusion = {
                "id_entretien_reference": min(
                    existant.id_entretien_reference, noeud.id_entretien_reference
                )
            }

        if existant.model_dump(exclude=variables) != noeud.model_dump(
            exclude=variables
        ):
            raise GraphValidationError(
                f"{label} {identifiant} : descriptions contradictoires "
                "entre deux entretiens."
            )
        uniques[identifiant] = existant.model_copy(update=fusion)
    return list(uniques.values())


def fusionner(graphes: Iterable[GrapheG5]) -> GrapheG5:
    graphes = list(graphes)
    noeuds = G5Nodes(
        **{
            attribut: _fusionner_noeuds(
                label, (n for g in graphes for n in getattr(g.noeuds, attribut))
            )
            for label, (attribut, _cle) in TYPES_NOEUDS.items()
        },
        audit_reclassification=[
            a for g in graphes for a in g.noeuds.audit_reclassification
        ],
    )
    return GrapheG5(
        noeuds,
        fusionner_relations(r for g in graphes for r in g.relations),
        sum((g.ignorees for g in graphes), Counter()),
    )


# ---------------------------------------------------------------------------
# Contrôle avant chargement
# ---------------------------------------------------------------------------

def controler(graphe: GrapheG5) -> None:
    """Refuse un graphe avec extrémité absente ou provenance manquante."""
    identifiants = {
        label: {getattr(n, cle) for n in getattr(graphe.noeuds, attribut)}
        for label, (attribut, cle) in TYPES_NOEUDS.items()
    }
    erreurs = []
    for element in graphe.relations:
        r = element.relation
        label_depart, label_arrivee = TYPES_RELATIONS[r.type]
        if r.depart not in identifiants[label_depart]:
            erreurs.append(f"{r.id_relation_g5} : {label_depart} {r.depart} absent.")
        if r.arrivee not in identifiants[label_arrivee]:
            erreurs.append(f"{r.id_relation_g5} : {label_arrivee} {r.arrivee} absent.")
        if r.type in RELATIONS_DECLARATIVES and element.provenance is None:
            erreurs.append(f"{r.id_relation_g5} : provenance absente.")
    if erreurs:
        raise GraphValidationError(
            "Graphe G5 incohérent :\n" + "\n".join(f"  - {e}" for e in erreurs)
        )


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------

def lister_fichiers(
    dossier_g3: Path,
    *,
    dossiers: Iterable[str] | None = None,
    entretien: str | None = None,
    limite: int | None = None,
) -> list[Path]:
    """Sélectionne les JSON G3 dans un ordre stable.

    `limite` prend les entretiens à tour de rôle dans les dossiers, pour
    obtenir un petit lot varié plutôt que les premiers d'un même dossier.
    """
    if entretien is not None:
        chemin = dossier_g3 / f"{entretien}.json"
        if not chemin.is_file():
            raise FileNotFoundError(f"Entretien G3 introuvable : {chemin}")
        return [chemin]

    if dossiers is not None:
        fichiers = []
        for id_dossier in sorted(set(dossiers)):
            trouves = sorted((dossier_g3 / id_dossier).glob("interview_*.json"))
            if not trouves:
                raise FileNotFoundError(f"Aucun entretien G3 pour {id_dossier}.")
            fichiers += trouves
    else:
        fichiers = sorted(dossier_g3.glob("CASE_*/interview_*.json"))
        if not fichiers:
            raise FileNotFoundError(f"Aucun JSON G3 dans {dossier_g3}.")

    if limite is not None:
        fichiers = sorted(fichiers, key=lambda f: (f.name, f.parent.name))[:limite]
    return fichiers


def construire_par_dossier(
    fichiers: Iterable[Path], rapport: RapportConstruction
) -> Iterator[tuple[str, GrapheG5]]:
    """Construit un graphe contrôlé par dossier et complète le rapport."""
    groupes: dict[str, list[Path]] = defaultdict(list)
    for fichier in fichiers:
        groupes[fichier.parent.name].append(fichier)

    for id_dossier in sorted(groupes):
        graphes = []
        for fichier in sorted(groupes[id_dossier]):
            try:
                with fichier.open(encoding="utf-8") as flux:
                    graphes.append(construire_entretien(json.load(flux)))
            except (
                OSError,
                ValueError,
                KeyError,
                TypeError,
                AttributeError,
                GraphValidationError,
            ) as exc:
                rapport.erreurs.append(
                    {
                        "source": f"{id_dossier}/{fichier.stem}",
                        "message": f"{type(exc).__name__} : {exc}",
                    }
                )
        if not graphes:
            continue
        try:
            graphe = fusionner(graphes)
            controler(graphe)
        except GraphValidationError as exc:
            rapport.erreurs.append({"source": id_dossier, "message": str(exc)})
            continue

        yield id_dossier, graphe

        # Compté après le yield : l'appelant a fini de charger ce dossier.
        rapport.entretiens_traites += len(graphes)
        rapport.noeuds.update(graphe.volumes_noeuds())
        rapport.relations.update(graphe.volumes_relations())
        rapport.ignorees.update(graphe.ignorees)


def _ecrire(tx: Any, graphe: GrapheG5) -> None:
    charger_noeuds(tx, graphe.noeuds)
    charger_relations(tx, graphe.relations)


def construire_graphe(
    fichiers: Iterable[Path], session: Any | None = None
) -> RapportConstruction:
    """Construit le graphe et le charge si une session Neo4j est fournie."""
    rapport = RapportConstruction()
    if session is not None:
        creer_contraintes(session, TYPES_RELATIONS)
    for _id_dossier, graphe in construire_par_dossier(fichiers, rapport):
        if session is not None:
            session.execute_write(_ecrire, graphe)
    return rapport
