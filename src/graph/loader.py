"""G5 - Chargement idempotent des nœuds dans Neo4j (étape 7, Mohammed).

Une propriété Neo4j ne peut contenir ni objet, ni liste d'objets, ni liste
avec null. Les ValeurTemporelle sont donc aplaties :
- champ simple   : `date_faits` -> `date_faits_originale`, `date_faits_normalisee`...
- liste          : listes parallèles `dates_citees_originales`,
                   `dates_citees_normalisees`... où "" signifie « inconnu ».
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from .node_builder import G5Nodes
from .schemas import G5Model, ValeurTemporelle

# Présent sur chaque nœud G5 : --reset n'efface que ces nœuds.
MARQUEUR_GRAPHE = "TestiLens-G5"

TAILLE_LOT = 500

# label -> (attribut de G5Nodes, propriété identifiante)
TYPES_NOEUDS: dict[str, tuple[str, str]] = {
    "Dossier": ("dossiers", "id_dossier"),
    "Personne": ("personnes", "id_personne_g5"),
    "Entretien": ("entretiens", "id_entretien"),
    "Passage": ("passages", "id_passage"),
    "Evenement": ("evenements", "id_evenement"),
    "Lieu": ("lieux", "id_lieu_g5"),
}

# Un même nœud peut être cité dans plusieurs entretiens : ces listes se
# complètent d'un entretien à l'autre au lieu de s'écraser.
LISTES_CUMULATIVES = ("ids_entites_g3", "sources_verification")
LABELS_CUMULATIFS = frozenset({"Personne", "Lieu"})

_CHAMPS_TEMPORELS = {
    "valeur_originale": "originale",
    "valeur_normalisee": "normalisee",
    "precision": "precision",
    "est_approximative": "approximative",
    "statut_temporel": "statut",
    "source_temporelle": "source",
    "id_entite_g3": "id_entite_g3",
    "id_relation_g3": "id_relation_g3",
}

_SUFFIXES_LISTE = {
    "valeur_originale": "originales",
    "valeur_normalisee": "normalisees",
    "precision": "precisions",
    "est_approximative": "approximatives",
    "statut_temporel": "statuts",
    "id_entite_g3": "ids_entites_g3",
    "id_relation_g3": "ids_relations_g3",
}

_CHAMPS_VALEUR_UNIQUE = frozenset(
    {"date_faits", "date_entretien", "date_evenement", "heure_evenement"}
)
_CHAMPS_VALEURS_LISTE = frozenset({"dates_citees", "heures_citees"})


class ChargementError(Exception):
    """Le contenu écrit dans Neo4j ne correspond pas au contenu attendu."""


# ---------------------------------------------------------------------------
# Aplatissement
# ---------------------------------------------------------------------------

def _aplatir_valeur(nom: str, valeur: ValeurTemporelle | None) -> dict[str, Any]:
    props = {
        f"{nom}_{suffixe}": getattr(valeur, champ) if valeur else None
        for champ, suffixe in _CHAMPS_TEMPORELS.items()
    }
    # L'absence de date est explicite dans le graphe, jamais devinée.
    if valeur is None:
        props[f"{nom}_statut"] = "inconnue"
    return props


def _aplatir_liste(nom: str, valeurs: list[ValeurTemporelle]) -> dict[str, Any]:
    return {
        f"{nom}_{suffixe}": [
            "" if (v := getattr(valeur, champ)) is None else v
            for valeur in valeurs
        ]
        for champ, suffixe in _SUFFIXES_LISTE.items()
    }


def aplatir_noeud(noeud: G5Model) -> dict[str, Any]:
    """Convertit un nœud G5 en propriétés acceptées par Neo4j."""
    props: dict[str, Any] = {"graphe": MARQUEUR_GRAPHE}
    for nom in type(noeud).model_fields:
        valeur = getattr(noeud, nom)
        if nom in _CHAMPS_VALEUR_UNIQUE:
            props.update(_aplatir_valeur(nom, valeur))
        elif nom in _CHAMPS_VALEURS_LISTE:
            props.update(_aplatir_liste(nom, valeur))
        else:
            props[nom] = valeur
    return props


# ---------------------------------------------------------------------------
# Requêtes
# ---------------------------------------------------------------------------

def requetes_contraintes(types_relations: Iterable[str]) -> list[str]:
    """Contraintes d'unicité des nœuds et des relations."""
    noeuds = [
        f"CREATE CONSTRAINT g5_{label.lower()}_id IF NOT EXISTS "
        f"FOR (n:{label}) REQUIRE n.{cle} IS UNIQUE"
        for label, (_attribut, cle) in TYPES_NOEUDS.items()
    ]
    relations = [
        f"CREATE CONSTRAINT g5_rel_{type_relation.lower()}_id IF NOT EXISTS "
        f"FOR ()-[r:{type_relation}]-() REQUIRE r.id_relation_g5 IS UNIQUE"
        for type_relation in types_relations
    ]
    return noeuds + relations


def requete_noeuds(label: str) -> str:
    """MERGE sur l'identifiant stable : relancer ne crée aucun doublon."""
    _attribut, cle = TYPES_NOEUDS[label]
    lignes = [
        "UNWIND $lignes AS ligne",
        f"MERGE (n:{label} {{{cle}: ligne.id}})",
    ]
    if label == "Dossier":
        # Chaque entretien décrit son dossier : on garde le premier entretien
        # comme référence, quel que soit l'ordre de chargement.
        lignes += [
            "WITH n, ligne, n.id_entretien_reference AS ancien",
            "SET n += ligne.props",
            "SET n.id_entretien_reference = CASE "
            "WHEN ancien < ligne.props.id_entretien_reference THEN ancien "
            "ELSE ligne.props.id_entretien_reference END",
        ]
    else:
        lignes.append("SET n += ligne.props")
    if label in LABELS_CUMULATIFS:
        lignes += [
            f"SET n.{liste} = coalesce(n.{liste}, []) + "
            f"[x IN ligne.cumul.{liste} WHERE NOT x IN coalesce(n.{liste}, [])]"
            for liste in LISTES_CUMULATIVES
        ]
    lignes.append("RETURN count(n) AS total")
    return "\n".join(lignes)


def lignes_noeuds(label: str, noeuds: Iterable[G5Model]) -> list[dict[str, Any]]:
    """Prépare les paramètres de `requete_noeuds`."""
    cle = TYPES_NOEUDS[label][1]
    lignes = []
    for noeud in noeuds:
        props = aplatir_noeud(noeud)
        ligne: dict[str, Any] = {"id": props[cle], "props": props}
        if label in LABELS_CUMULATIFS:
            ligne["cumul"] = {
                liste: props.pop(liste) for liste in LISTES_CUMULATIVES
            }
        lignes.append(ligne)
    return lignes


def executer_par_lots(
    tx: Any, requete: str, lignes: list[dict[str, Any]], libelle: str
) -> int:
    """Exécute une requête UNWIND par lots et vérifie le nombre traité."""
    total = 0
    for debut in range(0, len(lignes), TAILLE_LOT):
        lot = lignes[debut : debut + TAILLE_LOT]
        total += tx.run(requete, lignes=lot).single()["total"]
    if total != len(lignes):
        raise ChargementError(
            f"{libelle} : {len(lignes)} éléments attendus, {total} chargés."
        )
    return total


# ---------------------------------------------------------------------------
# Écriture
# ---------------------------------------------------------------------------

def creer_contraintes(session: Any, types_relations: Iterable[str]) -> None:
    for requete in requetes_contraintes(types_relations):
        session.run(requete).consume()


def charger_noeuds(tx: Any, noeuds: G5Nodes) -> dict[str, int]:
    """Charge les six types de nœuds dans la transaction fournie."""
    return {
        label: executer_par_lots(
            tx,
            requete_noeuds(label),
            lignes_noeuds(label, getattr(noeuds, attribut)),
            label,
        )
        for label, (attribut, _cle) in TYPES_NOEUDS.items()
    }


def supprimer_graphe_g5(session: Any) -> int:
    """Supprime uniquement les nœuds créés par G5 (marqueur `graphe`)."""
    total = 0
    while True:
        supprimes = session.execute_write(
            lambda tx: tx.run(
                "MATCH (n {graphe: $graphe}) WITH n LIMIT 1000 "
                "DETACH DELETE n RETURN count(*) AS total",
                graphe=MARQUEUR_GRAPHE,
            ).single()["total"]
        )
        total += supprimes
        if supprimes == 0:
            return total
