"""G5 - Configuration Neo4j (étape 6, Mohammed).

Les paramètres viennent des variables d'environnement, ou d'un fichier `.env`
local à la racine du projet (ignoré par Git). Une variable d'environnement
déjà définie l'emporte sur le fichier. Aucun secret n'est écrit dans le dépôt.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

RACINE_PROJET = Path(__file__).resolve().parents[2]
FICHIER_ENV = RACINE_PROJET / ".env"
G3_DIR = RACINE_PROJET / "data" / "processed" / "g3_nlp"


class ConfigurationError(Exception):
    """Configuration Neo4j absente ou incomplète."""


@dataclass(frozen=True)
class Neo4jConfig:
    uri: str
    username: str
    # repr=False : le mot de passe n'apparaît ni dans les logs ni les erreurs.
    password: str = field(repr=False)
    database: str = "neo4j"


def lire_fichier_env(chemin: Path) -> dict[str, str]:
    """Lit un fichier `.env` simple (CLE=valeur, commentaires avec #)."""
    if not chemin.is_file():
        return {}

    valeurs: dict[str, str] = {}
    for ligne in chemin.read_text(encoding="utf-8").splitlines():
        ligne = ligne.strip()
        if not ligne or ligne.startswith("#") or "=" not in ligne:
            continue
        cle, valeur = ligne.split("=", 1)
        valeur = valeur.strip()
        if len(valeur) >= 2 and valeur[0] == valeur[-1] and valeur[0] in "\"'":
            valeur = valeur[1:-1]
        valeurs[cle.strip()] = valeur
    return valeurs


def charger_config(
    environ: Mapping[str, str] | None = None,
    fichier_env: Path | None = FICHIER_ENV,
) -> Neo4jConfig:
    """Construit la configuration ; erreur explicite si un paramètre manque."""
    valeurs = lire_fichier_env(fichier_env) if fichier_env else {}
    valeurs.update(os.environ if environ is None else environ)

    manquantes = [
        cle
        for cle in ("NEO4J_URI", "NEO4J_USERNAME", "NEO4J_PASSWORD")
        if not valeurs.get(cle)
    ]
    if manquantes:
        raise ConfigurationError(
            f"Variables Neo4j manquantes : {', '.join(manquantes)}. "
            "Copier .env.example en .env et le compléter."
        )

    return Neo4jConfig(
        uri=valeurs["NEO4J_URI"],
        username=valeurs["NEO4J_USERNAME"],
        password=valeurs["NEO4J_PASSWORD"],
        database=valeurs.get("NEO4J_DATABASE") or "neo4j",
    )
