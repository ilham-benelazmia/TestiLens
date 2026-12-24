"""Consulte et contrôle le graphe G5 déjà chargé dans Neo4j (lecture seule).

Usage (depuis la racine du projet) :
    python scripts/inspect_graph.py                       # volumes et contrôles
    python scripts/inspect_graph.py --dossier CASE_001    # contenu d'un dossier
    python scripts/inspect_graph.py --relation "<id_relation_g5>"   # source d'une relation
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.graph.config import ConfigurationError, charger_config
from src.graph.connection import ConnexionNeo4jError, Neo4jConnection
from src.graph.provenance_manager import remonter_source
from src.graph.queries import consulter_dossier, rapport_validation


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    choix = parser.add_mutually_exclusive_group()
    choix.add_argument("--dossier", help="ex. CASE_001")
    choix.add_argument("--relation", help="identifiant id_relation_g5")
    args = parser.parse_args(argv)

    try:
        with Neo4jConnection(charger_config()) as connexion:
            with connexion.session() as session:
                if args.dossier:
                    resultat = consulter_dossier(session, args.dossier)
                    trouve = bool(resultat["dossier"])
                elif args.relation:
                    resultat = remonter_source(session, args.relation)
                    trouve = resultat is not None
                else:
                    resultat = rapport_validation(session)
                    trouve = resultat["valide"]
    except (ConfigurationError, ConnexionNeo4jError) as exc:
        print(f"ERREUR : {exc}")
        return 1

    print(json.dumps(resultat, ensure_ascii=False, indent=2))
    return 0 if trouve else 1


if __name__ == "__main__":
    raise SystemExit(main())
