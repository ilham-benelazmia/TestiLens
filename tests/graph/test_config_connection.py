"""Tests G5 - étape 6 : configuration et connexion."""

from __future__ import annotations

import pytest

from src.graph.config import ConfigurationError, Neo4jConfig, charger_config
from src.graph.connection import (
    ConnexionNeo4jError,
    Neo4jConnection,
    verifier_version,
)

ENV = {
    "NEO4J_URI": "bolt://localhost:7687",
    "NEO4J_USERNAME": "neo4j",
    "NEO4J_PASSWORD": "valeur-de-test",
}


class FauxResultat:
    def single(self):
        return {"version": "5.26.0"}


class FausseSession:
    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        return None

    def run(self, *_args, **_kwargs):
        return FauxResultat()


class FauxDriver:
    def __init__(self):
        self.ferme = False
        self.base = None

    def verify_connectivity(self):
        return None

    def session(self, database):
        self.base = database
        return FausseSession()

    def close(self):
        self.ferme = True


def test_config_depuis_environnement():
    config = charger_config(ENV, fichier_env=None)
    assert config.uri == ENV["NEO4J_URI"]
    assert config.database == "neo4j"


def test_mot_de_passe_absent_du_repr():
    assert "valeur-de-test" not in repr(charger_config(ENV, fichier_env=None))


def test_variables_manquantes_nommees():
    with pytest.raises(ConfigurationError, match="NEO4J_USERNAME, NEO4J_PASSWORD"):
        charger_config({"NEO4J_URI": "bolt://x"}, fichier_env=None)


def test_fichier_env_et_priorite_environnement(tmp_path):
    fichier = tmp_path / ".env"
    fichier.write_text(
        "# commentaire\nNEO4J_URI=bolt://fichier\nNEO4J_USERNAME='neo4j'\n"
        "NEO4J_PASSWORD=a=b\n",
        encoding="utf-8",
    )
    config = charger_config({"NEO4J_URI": "bolt://env"}, fichier_env=fichier)
    assert config.uri == "bolt://env"
    assert config.username == "neo4j"
    assert config.password == "a=b"


@pytest.mark.parametrize("version", ["5.7.0", "5.26.1", "2025.10.1"])
def test_versions_acceptees(version):
    verifier_version(version)


@pytest.mark.parametrize("version", ["4.4.30", "5.6.0", "", None])
def test_versions_refusees(version):
    with pytest.raises(ConnexionNeo4jError):
        verifier_version(version)


def test_ouverture_et_fermeture():
    pytest.importorskip("neo4j")
    driver = FauxDriver()
    config = Neo4jConfig("bolt://x", "neo4j", "p", "base_test")
    with Neo4jConnection(config, driver) as connexion:
        assert connexion.version == "5.26.0"
        assert driver.base == "base_test"
        assert not driver.ferme
    assert driver.ferme


def test_fermeture_apres_erreur():
    pytest.importorskip("neo4j")
    driver = FauxDriver()
    with pytest.raises(RuntimeError):
        with Neo4jConnection(Neo4jConfig("bolt://x", "neo4j", "p"), driver):
            raise RuntimeError
    assert driver.ferme


def test_erreur_neo4j_pendant_utilisation_traduite():
    exceptions = pytest.importorskip("neo4j.exceptions")
    driver = FauxDriver()
    with pytest.raises(ConnexionNeo4jError, match="serveur arrêté"):
        with Neo4jConnection(Neo4jConfig("bolt://x", "neo4j", "p"), driver):
            raise exceptions.ServiceUnavailable("serveur arrêté")
    assert driver.ferme


def test_serveur_absent_message_clair():
    pytest.importorskip("neo4j")
    # Port 1 : rien n'y écoute.
    config = Neo4jConfig("bolt://127.0.0.1:1", "neo4j", "p")
    with pytest.raises(ConnexionNeo4jError, match="inaccessible"):
        with Neo4jConnection(config):
            pass
