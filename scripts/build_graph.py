"""Construit le graphe temporel G5 dans Neo4j à partir des JSON G3.

Usage (depuis la racine du projet) :
    python scripts/build_graph.py --dry-run                            # sans Neo4j
    python scripts/build_graph.py --entretien CASE_001/interview_001   # un entretien
    python scripts/build_graph.py --limite 10                          # petit lot varié
    python scripts/build_graph.py --dossier CASE_001 --dossier CASE_002
    python scripts/build_graph.py                                      # tout le corpus
    python scripts/build_graph.py --reset                              # efface G5 puis recharge

Relancer la commande ne crée pas de doublons. Code de sortie 1 en cas d'erreur.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.graph.config import G3_DIR, ConfigurationError, charger_config
from src.graph.connection import ConnexionNeo4jError, Neo4jConnection
from src.graph.graph_builder import (
    RapportConstruction,
    construire_graphe,
    lister_fichiers,
)
from src.graph.loader import ChargementError, supprimer_graphe_g5
from src.graph.queries import CONTROLES, rapport_validation


def _entier_positif(texte: str) -> int:
    valeur = int(texte)
    if valeur < 1:
        raise argparse.ArgumentTypeError("la limite doit être au moins 1")
    return valeur


def _afficher(titre: str, volumes: dict[str, int]) -> None:
    print(f"\n{titre}")
    for nom, total in volumes.items():
        print(f"  {nom:<36}{total:>7}")


def _afficher_rapport(rapport: RapportConstruction) -> None:
    print(f"Entretiens traités : {rapport.entretiens_traites}")
    _afficher("Nœuds", rapport.noeuds)
    _afficher("Relations", rapport.relations)
    if rapport.ignorees:
        _afficher("Éléments ignorés", rapport.ignorees)
    for erreur in rapport.erreurs:
        print(f"ERREUR {erreur['source']} : {erreur['message']}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--entretien", help="ex. CASE_001/interview_001")
    selection.add_argument("--dossier", action="append", help="ex. CASE_001 (répétable)")
    selection.add_argument("--limite", type=_entier_positif, help="petit lot varié")
    parser.add_argument("--g3-dir", type=Path, default=G3_DIR)
    parser.add_argument("--rapport", type=Path, help="écrit le bilan en JSON")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="construit sans charger")
    mode.add_argument(
        "--reset", action="store_true", help="efface d'abord les nœuds créés par G5"
    )
    args = parser.parse_args(argv)

    validation = None
    try:
        fichiers = lister_fichiers(
            args.g3_dir,
            dossiers=args.dossier,
            entretien=args.entretien,
            limite=args.limite,
        )
        if args.dry_run:
            rapport = construire_graphe(fichiers)
        else:
            with Neo4jConnection(charger_config()) as connexion:
                print(f"Neo4j {connexion.version} - base {connexion.config.database}")
                with connexion.session() as session:
                    if args.reset:
                        print(f"Nœuds G5 effacés : {supprimer_graphe_g5(session)}")
                    rapport = construire_graphe(fichiers, session)
                    validation = rapport_validation(session)
    except (
        ConfigurationError,
        ConnexionNeo4jError,
        ChargementError,
        FileNotFoundError,
    ) as exc:
        print(f"ERREUR : {exc}")
        return 1

    _afficher_rapport(rapport)
    if validation is not None:
        print("\nContrôles Neo4j (attendu : 0)")
        for nom, total in validation["controles"].items():
            etat = "OK" if total == 0 else "ÉCHEC"
            print(f"  {etat:<6}{total:>6}  {CONTROLES[nom].description}")

    if args.rapport:
        args.rapport.parent.mkdir(parents=True, exist_ok=True)
        contenu = {**rapport.to_dict(), "validation_neo4j": validation}
        args.rapport.write_text(
            json.dumps(contenu, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )

    echec_controle = validation is not None and not validation["valide"]
    return 1 if rapport.erreurs or echec_controle else 0


if __name__ == "__main__":
    raise SystemExit(main())
