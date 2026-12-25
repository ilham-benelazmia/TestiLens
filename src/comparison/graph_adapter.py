
"""G6 - Adaptateur de lecture du graphe G5 depuis Neo4j.

Lecture seule : aucune création, modification ou suppression dans Neo4j.
Les événements sont isolés par dossier et reconstruits selon les schémas G5.
"""

from __future__ import annotations

from typing import Any

from src.graph.loader import MARQUEUR_GRAPHE
from src.graph.schemas import Evenement, ValeurTemporelle


REQUETE_EVENEMENTS_DOSSIER = """
MATCH (p:Passage)-[r:CITE_EVENEMENT]->(e:Evenement)
WHERE p.graphe = $marqueur
  AND r.graphe = $marqueur
  AND e.graphe = $marqueur
  AND p.id_dossier = $id_dossier
  AND e.id_dossier = $id_dossier
  AND r.id_dossier = $id_dossier
  AND r.id_passage = p.id_passage
  AND r.id_evenement_g3 = e.id_evenement
  AND coalesce(p.est_doublon, false) = false
RETURN DISTINCT properties(e) AS proprietes
ORDER BY e.id_entretien, p.ordre, e.debut_passage, e.id_evenement
"""


def _valeur_temporelle(
    proprietes: dict[str, Any],
    nom: str,
) -> ValeurTemporelle | None:
    """Reconstruit une valeur temporelle aplatie dans Neo4j."""

    statut = proprietes.get(f"{nom}_statut", "inconnue")
    originale = proprietes.get(f"{nom}_originale")
    normalisee = proprietes.get(f"{nom}_normalisee")

    if statut == "inconnue" and originale is None and normalisee is None:
        return None

    return ValeurTemporelle(
        valeur_originale=originale,
        valeur_normalisee=normalisee,
        precision=proprietes.get(f"{nom}_precision", "inconnue"),
        est_approximative=proprietes.get(
            f"{nom}_approximative", False
        ),
        statut_temporel=statut,
        source_temporelle=proprietes.get(f"{nom}_source"),
        id_entite_g3=proprietes.get(f"{nom}_id_entite_g3"),
        id_relation_g3=proprietes.get(f"{nom}_id_relation_g3"),
    )


def _valeurs_temporelles_liste(
    proprietes: dict[str, Any],
    nom: str,
) -> list[ValeurTemporelle]:
    """Reconstruit les listes de valeurs temporelles aplaties."""

    suffixes = {
        "originale": proprietes.get(f"{nom}_originales", []),
        "normalisee": proprietes.get(f"{nom}_normalisees", []),
        "precision": proprietes.get(f"{nom}_precisions", []),
        "approximative": proprietes.get(f"{nom}_approximatives", []),
        "statut": proprietes.get(f"{nom}_statuts", []),
        "id_entite_g3": proprietes.get(f"{nom}_ids_entites_g3", []),
        "id_relation_g3": proprietes.get(f"{nom}_ids_relations_g3", []),
    }

    longueurs = {len(valeurs) for valeurs in suffixes.values()}
    if len(longueurs) > 1:
        raise ValueError(
            f"Listes temporelles incohérentes pour {nom}."
        )

    resultat = []
    for index in range(next(iter(longueurs), 0)):
        originale = suffixes["originale"][index] or None
        normalisee = suffixes["normalisee"][index] or None
        statut = suffixes["statut"][index] or "inconnue"

        # Une liste G5 peut contenir une valeur partielle ou inconnue.
        if statut == "inconnue" and originale is None and normalisee is None:
            resultat.append(ValeurTemporelle())
            continue

        resultat.append(
            ValeurTemporelle(
                valeur_originale=originale,
                valeur_normalisee=normalisee,
                precision=suffixes["precision"][index] or "inconnue",
                est_approximative=suffixes["approximative"][index],
                statut_temporel=statut,
                id_entite_g3=suffixes["id_entite_g3"][index] or None,
                id_relation_g3=suffixes["id_relation_g3"][index] or None,
            )
        )

    return resultat


def reconstruire_evenement(
    proprietes: dict[str, Any],
    id_dossier_attendu: str,
) -> Evenement:
    """Convertit les propriétés Neo4j en objet Evenement G5."""

    proprietes = dict(proprietes)

    if proprietes.get("graphe") != MARQUEUR_GRAPHE:
        raise ValueError("Le nœud fourni ne provient pas du graphe G5.")

    if proprietes.get("id_dossier") != id_dossier_attendu:
        raise ValueError("L'événement ne correspond pas au dossier demandé.")

    date_evenement = _valeur_temporelle(
        proprietes, "date_evenement"
    )
    heure_evenement = _valeur_temporelle(
        proprietes, "heure_evenement"
    )

    dates_citees = _valeurs_temporelles_liste(
        proprietes, "dates_citees"
    )
    heures_citees = _valeurs_temporelles_liste(
        proprietes, "heures_citees"
    )

    # Suppression des propriétés Neo4j techniques et temporelles aplaties.
    champs_temporels = {
        cle
        for nom in (
            "date_evenement",
            "heure_evenement",
            "dates_citees",
            "heures_citees",
        )
        for cle in proprietes
        if cle.startswith(f"{nom}_")
    }

    champs_techniques = {"graphe"}
    donnees = {
        cle: valeur
        for cle, valeur in proprietes.items()
        if cle not in champs_techniques
        and cle not in champs_temporels
    }

    donnees["date_evenement"] = date_evenement
    donnees["heure_evenement"] = heure_evenement
    donnees["dates_citees"] = dates_citees
    donnees["heures_citees"] = heures_citees

    return Evenement.model_validate(donnees)


def charger_evenements_dossier(
    session: Any,
    id_dossier: str,
) -> list[Evenement]:
    """Charge les événements G5 d'un dossier, sans modifier Neo4j."""

    if not id_dossier or not id_dossier.strip():
        raise ValueError("L'identifiant du dossier est obligatoire.")

    resultat = session.run(
        REQUETE_EVENEMENTS_DOSSIER,
        marqueur=MARQUEUR_GRAPHE,
        id_dossier=id_dossier,
    )

    evenements = [
        reconstruire_evenement(
            dict(enregistrement["proprietes"]),
            id_dossier,
        )
        for enregistrement in resultat
    ]

    identifiants = [e.id_evenement for e in evenements]
    if len(identifiants) != len(set(identifiants)):
        raise ValueError(
            f"Événements dupliqués détectés dans le dossier {id_dossier}."
        )

    return evenements
