"""Test d'intégration G5 sur un vrai serveur Neo4j.

Ignoré si NEO4J_TEST_URI n'est pas défini. La base doit être vide : le test
refuse de toucher à une base qui contient déjà des données.

    NEO4J_TEST_URI=bolt://localhost:7687 NEO4J_TEST_PASSWORD=... \
        python -m pytest tests/graph/test_neo4j_reel.py
"""

from __future__ import annotations

import os

import pytest

from src.graph.config import G3_DIR, Neo4jConfig
from src.graph.connection import Neo4jConnection
from src.graph.graph_builder import construire_graphe, lister_fichiers
from src.graph.loader import supprimer_graphe_g5
from src.graph.provenance_manager import remonter_source
from src.graph.queries import consulter_dossier, rapport_validation

URI = os.environ.get("NEO4J_TEST_URI")
pytestmark = pytest.mark.skipif(not URI, reason="NEO4J_TEST_URI non défini")


@pytest.fixture()
def session():
    config = Neo4jConfig(
        URI,
        os.environ.get("NEO4J_TEST_USERNAME", "neo4j"),
        os.environ.get("NEO4J_TEST_PASSWORD", ""),
        os.environ.get("NEO4J_TEST_DATABASE", "neo4j"),
    )
    with Neo4jConnection(config) as connexion, connexion.session() as s:
        if s.run("MATCH (n) RETURN count(n) AS total").single()["total"]:
            pytest.skip("base de test non vide")
        try:
            yield s
        finally:
            supprimer_graphe_g5(s)


def _contenu(session) -> tuple[list, list]:
    """Contenu complet, indépendant de l'ordre dans les listes cumulées."""

    def normaliser(props):
        return sorted(
            (k, sorted(v) if k in {"ids_entites_g3", "sources_verification"} else v)
            for k, v in props.items()
        )

    noeuds = session.run("MATCH (n) RETURN labels(n) AS l, properties(n) AS p")
    noeuds = sorted(repr((r["l"], normaliser(r["p"]))) for r in noeuds)
    relations = session.run("MATCH ()-[r]->() RETURN type(r) AS t, properties(r) AS p")
    relations = sorted(repr((r["t"], normaliser(r["p"]))) for r in relations)
    return noeuds, relations


def test_chargement_idempotent_et_controles(session):
    fichiers = lister_fichiers(G3_DIR, dossiers=["CASE_001", "CASE_003"])
    rapport = construire_graphe(fichiers, session)
    assert rapport.erreurs == []

    validation = rapport_validation(session)
    assert validation["valide"], validation["controles"]
    assert validation["noeuds"] == dict(rapport.noeuds)
    assert validation["relations"] == dict(rapport.relations)

    premier = _contenu(session)
    construire_graphe(fichiers, session)
    assert _contenu(session) == premier


def test_chargement_progressif_equivaut_au_chargement_global(session):
    """Charger les entretiens un par un, à l'envers, donne le même graphe."""
    fichiers = lister_fichiers(G3_DIR, dossiers=["CASE_001"])
    construire_graphe(fichiers, session)
    global_ = _contenu(session)

    supprimer_graphe_g5(session)
    for fichier in reversed(fichiers):
        construire_graphe([fichier], session)
    assert _contenu(session) == global_


def test_remonter_a_la_source_et_consulter(session):
    construire_graphe(lister_fichiers(G3_DIR, dossiers=["CASE_001"]), session)
    id_relation = session.run(
        "MATCH ()-[r:A_LIEU]->() RETURN r.id_relation_g5 AS id ORDER BY id LIMIT 1"
    ).single()["id"]
    source = remonter_source(session, id_relation)
    assert source["texte_passage"]
    assert source["id_passage"].startswith(source["id_entretien"])
    assert remonter_source(session, "inconnu") is None

    contenu = consulter_dossier(session, "CASE_001")
    assert all(contenu.values())
    assert len(contenu["entretiens"]) == 3


def test_controles_detectent_les_defauts(session):
    construire_graphe(
        lister_fichiers(G3_DIR, entretien="CASE_001/interview_001"), session
    )
    session.run(
        "MATCH ()-[r:CITE_EVENEMENT]->() WITH r LIMIT 1 REMOVE r.id_passage"
    ).consume()
    validation = rapport_validation(session)
    assert not validation["valide"]
    assert validation["controles"]["declaratives_sans_provenance"] == 1


def test_reset_preserve_les_autres_donnees(session):
    session.run("CREATE (:Personne {id_personne_g5: 'autre', nom: 'hors G5'})").consume()
    try:
        construire_graphe(
            lister_fichiers(G3_DIR, entretien="CASE_001/interview_001"), session
        )
        assert supprimer_graphe_g5(session) == 28
        restant = session.run("MATCH (n) RETURN count(n) AS total").single()["total"]
        assert restant == 1
    finally:
        session.run("MATCH (n:Personne {id_personne_g5: 'autre'}) DELETE n").consume()
