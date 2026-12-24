"""G5 - Provenance des relations (étape 9, Mohammed).

Chaque arête Neo4j porte sa propre justification : entretien, passage,
positions dans la transcription et identifiants G3. Si plusieurs passages
justifient un même fait, il y a une arête par passage.

Les cinq types déclaratifs passent par le ProvenanceBuilder de l'étape 5, qui
vérifie toutes les références. Les sept types structurels viennent des
métadonnées ou du découpage : ils portent l'entretien, et le passage s'il existe.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .loader import MARQUEUR_GRAPHE
from .schemas import Provenance, Relation

# type de relation -> (label de départ, label d'arrivée)
TYPES_RELATIONS: dict[str, tuple[str, str]] = {
    "CONTIENT_ENTRETIEN": ("Dossier", "Entretien"),
    "A_LIEU_REFERENCE": ("Dossier", "Lieu"),
    "A_PERSONNE_CENTRALE": ("Dossier", "Personne"),
    "A_DECLARANT": ("Entretien", "Personne"),
    "CONTIENT_PASSAGE": ("Entretien", "Passage"),
    "REPOND_A": ("Passage", "Passage"),
    "DOUBLON_DE": ("Passage", "Passage"),
    "CITE_EVENEMENT": ("Passage", "Evenement"),
    "MENTIONNE_PERSONNE": ("Passage", "Personne"),
    "MENTIONNE_LIEU": ("Passage", "Lieu"),
    "IMPLIQUE_PERSONNE": ("Evenement", "Personne"),
    "A_LIEU": ("Evenement", "Lieu"),
}

RELATIONS_DECLARATIVES = (
    "CITE_EVENEMENT",
    "MENTIONNE_PERSONNE",
    "MENTIONNE_LIEU",
    "IMPLIQUE_PERSONNE",
    "A_LIEU",
)


@dataclass(frozen=True)
class RelationJustifiee:
    """Relation G5 et sa provenance (None pour une relation structurelle)."""

    relation: Relation
    provenance: Provenance | None = None


def proprietes_relation(element: RelationJustifiee) -> dict[str, Any]:
    """Propriétés de l'arête, provenance comprise."""
    props = element.relation.model_dump(exclude={"type", "depart", "arrivee"})
    props["graphe"] = MARQUEUR_GRAPHE
    if element.provenance is not None:
        # Inclut debut_passage / fin_passage, absents du modèle Relation.
        props.update(element.provenance.model_dump())
    return props


REQUETE_REMONTER_SOURCE = """
MATCH (depart)-[r {id_relation_g5: $id_relation_g5}]->(arrivee)
WHERE r.graphe = $graphe
MATCH (e:Entretien {id_entretien: r.id_entretien})
OPTIONAL MATCH (p:Passage {id_passage: r.id_passage})
RETURN type(r) AS type_relation,
       labels(depart)[0] AS type_depart, labels(arrivee)[0] AS type_arrivee,
       e.id_entretien AS id_entretien, e.chemin_fichier AS chemin_fichier,
       p.id_passage AS id_passage, p.texte AS texte_passage,
       r.debut_original AS debut_original, r.fin_original AS fin_original,
       r.debut_passage AS debut_passage, r.fin_passage AS fin_passage
"""


def remonter_source(session: Any, id_relation_g5: str) -> dict[str, Any] | None:
    """Retrouve la déclaration source d'une relation, ou None."""
    enregistrement = session.run(
        REQUETE_REMONTER_SOURCE,
        id_relation_g5=id_relation_g5,
        graphe=MARQUEUR_GRAPHE,
    ).single()
    return dict(enregistrement) if enregistrement else None
