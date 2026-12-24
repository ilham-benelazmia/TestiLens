"""G5 - Connexion à Neo4j (étape 6, Mohammed)."""

from __future__ import annotations

import logging
import re
from typing import Any

from .config import Neo4jConfig

# Les contraintes d'unicité sur les relations existent depuis Neo4j 5.7.
VERSION_MINIMALE = (5, 7)

# Le driver journalise un avertissement pour toute propriété absente de la base,
# ce qui est normal ici (G3 ne fournit aucune date d'entretien). Les vraies
# erreurs restent levées comme exceptions.
logging.getLogger("neo4j.notifications").setLevel(logging.ERROR)


class ConnexionNeo4jError(Exception):
    """Connexion impossible ou serveur incompatible."""


class Neo4jConnection:
    """Ouvre et ferme le driver Neo4j ; à utiliser avec `with`."""

    def __init__(self, config: Neo4jConfig, driver: Any | None = None) -> None:
        self.config = config
        self._driver = driver
        self.version: str | None = None

    def __enter__(self) -> "Neo4jConnection":
        try:
            self.ouvrir()
        except BaseException:
            self.fermer()
            raise
        return self

    def __exit__(self, _type: object, exc: BaseException | None, _tb: object) -> None:
        self.fermer()
        if exc is not None and type(exc).__module__.startswith("neo4j."):
            # Ex. serveur arrêté pendant le chargement : message clair.
            raise ConnexionNeo4jError(f"Erreur Neo4j : {exc}") from exc

    def ouvrir(self) -> None:
        """Ouvre la connexion et vérifie l'accès et la version du serveur."""
        # Import tardif : le mode --dry-run fonctionne sans le driver.
        try:
            from neo4j import GraphDatabase
            from neo4j.exceptions import AuthError, DriverError, Neo4jError
        except ImportError as exc:
            raise ConnexionNeo4jError(
                "Driver Python absent : pip install -r requirements.txt"
            ) from exc

        try:
            if self._driver is None:
                self._driver = GraphDatabase.driver(
                    self.config.uri,
                    auth=(self.config.username, self.config.password),
                )
            self._driver.verify_connectivity()
            with self.session() as session:
                self.version = session.run(
                    "CALL dbms.components() YIELD name, versions "
                    "WHERE name = 'Neo4j Kernel' RETURN versions[0] AS version"
                ).single()["version"]
        except AuthError as exc:
            raise ConnexionNeo4jError(
                "Identifiants Neo4j refusés (NEO4J_USERNAME / NEO4J_PASSWORD)."
            ) from exc
        except (DriverError, Neo4jError, OSError, ValueError) as exc:
            raise ConnexionNeo4jError(
                f"Neo4j inaccessible sur {self.config.uri} "
                f"(base {self.config.database}) : {exc}"
            ) from exc

        verifier_version(self.version)

    def session(self) -> Any:
        if self._driver is None:
            raise ConnexionNeo4jError("Connexion Neo4j non ouverte.")
        return self._driver.session(database=self.config.database)

    def fermer(self) -> None:
        if self._driver is not None:
            self._driver.close()
            self._driver = None


def verifier_version(version: str | None) -> None:
    """Refuse un serveur trop ancien pour les contraintes utilisées."""
    nombres = tuple(int(n) for n in re.findall(r"\d+", version or "")[:2])
    if nombres < VERSION_MINIMALE:
        raise ConnexionNeo4jError(
            f"Neo4j {version} est trop ancien : version 5.7 ou plus requise."
        )
