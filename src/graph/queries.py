"""G5 - Requêtes Cypher de consultation et de contrôle (étape 10, Mohammed)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .loader import MARQUEUR_GRAPHE, TYPES_NOEUDS
from .provenance_manager import RELATIONS_DECLARATIVES, TYPES_RELATIONS

# ---------------------------------------------------------------------------
# Consultation d'un dossier (paramètre : $id_dossier)
# ---------------------------------------------------------------------------

CONSULTATION: dict[str, str] = {
    "dossier": """
MATCH (d:Dossier {id_dossier: $id_dossier})
RETURN d.id_dossier AS id_dossier, d.titre AS titre, d.categorie AS categorie,
       d.date_faits_normalisee AS date_faits
""",
    "entretiens": """
MATCH (:Dossier {id_dossier: $id_dossier})-[:CONTIENT_ENTRETIEN]->(e:Entretien)
MATCH (e)-[:A_DECLARANT]->(p:Personne)
RETURN e.id_entretien AS id_entretien, p.nom AS declarant, p.role AS role,
       e.date_entretien_statut AS statut_date_entretien
ORDER BY id_entretien
""",
    "passages": """
MATCH (:Dossier {id_dossier: $id_dossier})-[:CONTIENT_ENTRETIEN]->(e:Entretien)
MATCH (e)-[:CONTIENT_PASSAGE]->(p:Passage)
RETURN p.id_passage AS id_passage, p.type_passage AS type,
       p.est_doublon AS doublon, p.texte AS texte
ORDER BY id_passage
""",
    "personnes": """
MATCH (p:Personne {id_dossier: $id_dossier})
OPTIONAL MATCH (:Passage)-[m:MENTIONNE_PERSONNE]->(p)
RETURN p.id_personne_g5 AS id_personne, p.nom AS nom,
       p.origine_personne AS origine, p.statut_resolution AS statut,
       count(m) AS mentions
ORDER BY id_personne
""",
    "lieux": """
MATCH (l:Lieu {id_dossier: $id_dossier})
OPTIONAL MATCH (:Evenement)-[a:A_LIEU]->(l)
RETURN l.id_lieu_g5 AS id_lieu, l.nom AS nom, l.type_lieu AS type,
       l.statut_resolution AS statut, count(a) AS evenements
ORDER BY id_lieu
""",
    "evenements": """
MATCH (p:Passage {id_dossier: $id_dossier})-[:CITE_EVENEMENT]->(e:Evenement)
WHERE e.statut_qualite = 'pertinent'
RETURN e.id_evenement AS id_evenement, e.action AS action,
       e.polarite AS polarite, e.dates_citees_originales AS dates,
       e.heures_citees_originales AS heures, p.id_passage AS id_passage
ORDER BY id_evenement
""",
}


# ---------------------------------------------------------------------------
# Contrôles : chaque requête retourne `total`, attendu à 0
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Controle:
    description: str
    requete: str


def _controle_extremites() -> str:
    """Relations dont les extrémités n'ont pas les labels du contrat."""
    conditions = "\n   OR ".join(
        f"(type(r) = '{t}' AND NOT (a:{depart} AND b:{arrivee}))"
        for t, (depart, arrivee) in TYPES_RELATIONS.items()
    )
    return (
        "MATCH (a)-[r {graphe: $graphe}]->(b)\n"
        f"WHERE {conditions}\nRETURN count(r) AS total"
    )


def _controle_identifiants() -> str:
    conditions = "\n   OR ".join(
        f"(n:{label} AND n.{cle} IS NULL)"
        for label, (_attribut, cle) in TYPES_NOEUDS.items()
    )
    return (
        "MATCH (n {graphe: $graphe})\n"
        f"WHERE {conditions}\nRETURN count(n) AS total"
    )


CONTROLES: dict[str, Controle] = {
    "identifiants_manquants": Controle(
        "Nœuds sans identifiant stable", _controle_identifiants()
    ),
    "extremites_invalides": Controle(
        "Relations reliant de mauvais types de nœuds", _controle_extremites()
    ),
    "relations_sans_entretien": Controle(
        "Relations dont l'entretien source est absent",
        """
MATCH ()-[r {graphe: $graphe}]->()
OPTIONAL MATCH (e:Entretien {id_entretien: r.id_entretien})
WITH r, e WHERE e IS NULL
RETURN count(r) AS total
""",
    ),
    "declaratives_sans_provenance": Controle(
        "Relations déclaratives sans passage ou sans positions",
        """
MATCH ()-[r {graphe: $graphe}]->()
WHERE type(r) IN $declaratives
OPTIONAL MATCH (p:Passage {id_passage: r.id_passage})
WITH r, p
WHERE p IS NULL OR p.id_entretien <> r.id_entretien
   OR r.debut_original IS NULL OR r.fin_original IS NULL
RETURN count(r) AS total
""",
    ),
    "positions_hors_passage": Controle(
        "Relations dont les positions sortent du passage source",
        """
MATCH ()-[r {graphe: $graphe}]->()
WHERE type(r) IN $declaratives
MATCH (p:Passage {id_passage: r.id_passage})
WITH r, p
WHERE r.debut_original < p.debut_original OR r.fin_original > p.fin_original
RETURN count(r) AS total
""",
    ),
    "justification_par_doublon": Controle(
        "Relations déclaratives justifiées par un passage doublon",
        """
MATCH ()-[r {graphe: $graphe}]->()
WHERE type(r) IN $declaratives
MATCH (p:Passage {id_passage: r.id_passage})
WHERE p.est_doublon
RETURN count(r) AS total
""",
    ),
    "melange_de_dossiers": Controle(
        "Relations reliant deux dossiers différents",
        """
MATCH (a)-[r {graphe: $graphe}]->(b)
WHERE a.id_dossier <> b.id_dossier OR r.id_dossier <> a.id_dossier
RETURN count(r) AS total
""",
    ),
    "evenements_isoles": Controle(
        "Événements non rattachés à un passage",
        """
MATCH (e:Evenement {graphe: $graphe})
WHERE NOT (:Passage)-[:CITE_EVENEMENT]->(e)
RETURN count(e) AS total
""",
    ),
    "temporalites_melangees": Controle(
        "Date d'entretien ou d'événement prise dans la mauvaise source",
        """
MATCH (n {graphe: $graphe})
WHERE (n:Entretien AND n.date_entretien_normalisee IS NOT NULL
       AND n.date_entretien_source <> 'metadonnees_entretien')
   OR (n:Evenement AND n.date_evenement_normalisee IS NOT NULL
       AND n.date_evenement_source <> 'OCCURS_ON')
   OR (n:Entretien AND n.date_entretien_normalisee IS NULL
       AND n.date_entretien_statut <> 'inconnue')
RETURN count(n) AS total
""",
    ),
    "temporalites_sans_source": Controle(
        "Événements datés sans entité G3 correspondante",
        """
MATCH (e:Evenement {graphe: $graphe})
WHERE '' IN e.dates_citees_ids_entites_g3 OR '' IN e.heures_citees_ids_entites_g3
RETURN count(e) AS total
""",
    ),
}

# Informations à examiner : un total non nul n'est pas une erreur.
INFORMATIONS: dict[str, Controle] = {
    "personnes_a_verifier": Controle(
        "Personnes au statut partiel ou ambigu",
        "MATCH (p:Personne {graphe: $graphe}) "
        "WHERE p.statut_resolution <> 'identifiee' RETURN count(p) AS total",
    ),
    "lieux_a_verifier": Controle(
        "Lieux au statut partiel ou ambigu",
        "MATCH (l:Lieu {graphe: $graphe}) "
        "WHERE l.statut_resolution <> 'identifie' RETURN count(l) AS total",
    ),
    "dates_partielles": Controle(
        "Événements avec une date incomplète",
        "MATCH (e:Evenement {graphe: $graphe}) "
        "WHERE 'partielle' IN e.dates_citees_statuts RETURN count(e) AS total",
    ),
    "evenements_bruit": Controle(
        "Événements classés bruit d'extraction",
        "MATCH (e:Evenement {graphe: $graphe}) "
        "WHERE e.statut_qualite = 'bruit_extraction' RETURN count(e) AS total",
    ),
    "entretiens_sans_date": Controle(
        "Entretiens dont la date est inconnue",
        "MATCH (e:Entretien {graphe: $graphe}) "
        "WHERE e.date_entretien_statut = 'inconnue' RETURN count(e) AS total",
    ),
}

REQUETE_VOLUMES_NOEUDS = (
    "MATCH (n {graphe: $graphe}) "
    "RETURN labels(n)[0] AS type, count(n) AS total ORDER BY type"
)
REQUETE_VOLUMES_RELATIONS = (
    "MATCH ()-[r {graphe: $graphe}]->() "
    "RETURN type(r) AS type, count(r) AS total ORDER BY type"
)


# ---------------------------------------------------------------------------
# Exécution
# ---------------------------------------------------------------------------

def consulter_dossier(session: Any, id_dossier: str) -> dict[str, list[dict]]:
    return {
        nom: session.run(requete, id_dossier=id_dossier).data()
        for nom, requete in CONSULTATION.items()
    }


def _totaux(session: Any, controles: dict[str, Controle]) -> dict[str, int]:
    return {
        nom: session.run(
            controle.requete,
            graphe=MARQUEUR_GRAPHE,
            declaratives=list(RELATIONS_DECLARATIVES),
        ).single()["total"]
        for nom, controle in controles.items()
    }


def rapport_validation(session: Any) -> dict[str, Any]:
    """Volumes, contrôles et informations du graphe chargé.

    `valide` est faux si le graphe est vide ou si un contrôle échoue.
    """
    volumes = {
        nom: {
            ligne["type"]: ligne["total"]
            for ligne in session.run(requete, graphe=MARQUEUR_GRAPHE).data()
        }
        for nom, requete in (
            ("noeuds", REQUETE_VOLUMES_NOEUDS),
            ("relations", REQUETE_VOLUMES_RELATIONS),
        )
    }
    controles = _totaux(session, CONTROLES)
    return {
        "valide": bool(volumes["noeuds"]) and not any(controles.values()),
        **volumes,
        "controles": controles,
        "informations": _totaux(session, INFORMATIONS),
    }
