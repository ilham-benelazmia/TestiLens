
"""Chargeur robuste : 60 dossiers, 60 scénarios et 215 entretiens."""
from __future__ import annotations

import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sqlalchemy import select

from src.ingestion.config import DATASET_DIR, DB_PATH, INPUT_SUBDIR
from src.ingestion.db import init_db, make_engine, make_session_factory
from src.ingestion.models import AuditIngestion
from src.ingestion import repository as repo
from src.ingestion.ingest_service import (
    ingest_interview,
    ingest_scenario,
)

TARGET = (60, 215, 60)


def qc_expected_counts() -> tuple[int, int, int]:
    qc = DATASET_DIR / "02_QUALITY_CONTROL" / "quality_control_60_cases.csv"

    if not qc.is_file():
        raise FileNotFoundError(f"Fichier QC absent : {qc}")

    with qc.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f, delimiter=";")

        required = {"case_id", "interviews", "scenario_pdf"}
        missing = required - set(reader.fieldnames or [])

        if missing:
            raise ValueError(f"Colonnes QC manquantes : {missing}")

        rows = list(reader)

    if not rows:
        raise ValueError("Le fichier QC ne contient aucune ligne.")

    cases = sum(
        1 for r in rows if (r.get("case_id") or "").strip()
    )

    interviews = sum(
        int((r.get("interviews") or "0").strip())
        for r in rows
        if (r.get("case_id") or "").strip()
    )

    scenarios = sum(
        1 for r in rows
        if (r.get("scenario_pdf") or "").strip().upper() == "OK"
    )

    return cases, interviews, scenarios


def discover_files(input_dir: Path):
    case_dirs = sorted(
        p for p in input_dir.iterdir() if p.is_dir()
    )

    scenarios = []
    interviews = []

    for case_dir in case_dirs:
        scenario = case_dir / "scenario.pdf"

        if scenario.is_file():
            scenarios.append(scenario)

        interviews.extend(
            sorted(case_dir.glob("interview_*.pdf"))
        )

    return case_dirs, scenarios, interviews


def record_unexpected_audit(Session, evenement: str, path: Path):
    """Journalise une erreur inattendue sans stocker de texte personnel."""
    id_dossier = path.parent.name or None

    id_objet = (
        f"{id_dossier}/{path.stem}"
        if evenement == "entretien" and id_dossier
        else None
    )

    try:
        with Session() as session:
            with session.begin():
                session.add(
                    AuditIngestion(
                        evenement=evenement,
                        statut="rejet_echec",
                        id_dossier=id_dossier,
                        id_objet=id_objet,
                        sha256=None,
                    )
                )
    except Exception as exc:
        print(
            f"ATTENTION : audit impossible pour {path.name} : "
            f"{type(exc).__name__}"
        )


def process_file(Session, path: Path, evenement: str, function, stats):
    """Traite un fichier indépendamment des autres."""
    try:
        with Session() as session:
            result = function(session, path)

    except Exception as exc:
        stats["erreurs"] += 1

        print(
            f"ERREUR INATTENDUE [{evenement}] {path.name} : "
            f"{type(exc).__name__}"
        )

        record_unexpected_audit(Session, evenement, path)
        return

    if result.ok:
        stats["scenarios_charges" if evenement == "scenario"
              else "entretiens_charges"] += 1

    elif result.erreur == "DoublonError":
        stats["doublons"] += 1

    else:
        stats["erreurs"] += 1
        print(
            f"REJET [{evenement}] {path.name} : "
            f"{result.erreur or 'Erreur inconnue'}"
        )


def main() -> int:
    if "--reset" in sys.argv[1:]:
        print("SECURITE : --reset est interdit dans ce chargeur.")
        return 2

    if len(sys.argv) > 1:
        print("Aucun argument supplémentaire n'est accepté.")
        return 2

    input_dir = DATASET_DIR / INPUT_SUBDIR

    if not input_dir.is_dir():
        print(f"Dossier introuvable : {input_dir}")
        return 1

    # Prévalidation : aucune ingestion ne commence si le corpus
    # ne correspond pas aux nombres attendus.
    try:
        qc_counts = qc_expected_counts()
        case_dirs, scenarios, interviews = discover_files(input_dir)

    except (OSError, ValueError, KeyError) as exc:
        print(f"ERREUR DE VALIDATION : {type(exc).__name__}")
        return 1

    actual_counts = (
        len(case_dirs),
        len(interviews),
        len(scenarios),
    )

    print("=== VALIDATION DU CORPUS ===")
    print("QC :", qc_counts)
    print("Fichiers détectés :", actual_counts)
    print("Objectif :", TARGET)

    if qc_counts != TARGET:
        print("ARRÊT : les nombres du fichier QC sont incorrects.")
        return 1

    if actual_counts != TARGET:
        print("ARRÊT : les fichiers détectés ne correspondent pas au QC.")
        return 1

    print("Validation réussie. Début de l'ingestion.\n")

    DB_PATH.parent.mkdir(parents=True, exist_ok=True)

    engine = make_engine()
    Session = None

    stats = {
        "scenarios_charges": 0,
        "entretiens_charges": 0,
        "doublons": 0,
        "erreurs": 0,
    }

    try:
        init_db(engine)
        Session = make_session_factory(engine)

        for case_dir in case_dirs:
            scenario = case_dir / "scenario.pdf"

            if scenario.is_file():
                process_file(
                    Session,
                    scenario,
                    "scenario",
                    ingest_scenario,
                    stats,
                )

            for interview in sorted(
                case_dir.glob("interview_*.pdf")
            ):
                process_file(
                    Session,
                    interview,
                    "entretien",
                    ingest_interview,
                    stats,
                )

        with Session() as session:
            counts = repo.counts(session)

        print("\n=== BILAN FINAL ===")
        print(
            f"Dossiers : {counts['dossiers']} / 60"
        )
        print(
            f"Scénarios : {counts['documents_scenario']} / 60"
        )
        print(
            f"Entretiens : {counts['entretiens']} / 215"
        )
        print(
            f"Personnes : {counts['personnes']}"
        )
        print(
            f"Passages sources : {counts['passages']}"
        )

        print("\n=== CETTE EXECUTION ===")
        print(
            f"Scénarios chargés : {stats['scenarios_charges']}"
        )
        print(
            f"Entretiens chargés : {stats['entretiens_charges']}"
        )
        print(f"Doublons reconnus : {stats['doublons']}")
        print(f"Erreurs : {stats['erreurs']}")

        success = (
            counts["dossiers"] == 60
            and counts["documents_scenario"] == 60
            and counts["entretiens"] == 215
            and stats["erreurs"] == 0
        )

        if success:
            print("\nSUCCES : ingestion complete et controlee.")
            return 0

        print("\nATTENTION : ingestion incomplete ou erreurs detectees.")
        return 1

    finally:
        engine.dispose()


if __name__ == "__main__":
    raise SystemExit(main())
