"""Chargeur G2 : ingestion complète des 60 cas, 215 entretiens et 60 scénarios."""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.ingestion.config import DATASET_DIR, DB_PATH, INPUT_SUBDIR  # noqa: E402
from src.ingestion.db import init_db, make_engine, make_session_factory  # noqa: E402
from src.ingestion import repository as repo  # noqa: E402
from src.ingestion.ingest_service import ingest_interview, ingest_scenario  # noqa: E402


def qc_expected_counts() -> tuple[int, int, int]:
    qc = DATASET_DIR / "02_QUALITY_CONTROL" / "quality_control_60_cases.csv"
    with qc.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f, delimiter=";"))
    cases = sum(1 for r in rows if r.get("case_id"))
    interviews = sum(int(r["interviews"] or 0) for r in rows)
    scenarios = sum(1 for r in rows if r.get("scenario_pdf") == "OK")
    return cases, interviews, scenarios


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reset", action="store_true")
    args = parser.parse_args()

    input_dir = DATASET_DIR / INPUT_SUBDIR
    if not input_dir.is_dir():
        print(f"Dossier introuvable : {input_dir}")
        return 1

    DB_PATH.parent.mkdir(parents=True, exist_ok=True)

    if args.reset and DB_PATH.exists():
        DB_PATH.unlink()

    engine = make_engine()
    init_db(engine)
    Session = make_session_factory(engine)

    ingested_scenarios = ingested_interviews = rejected = 0
    for case_dir in sorted(p for p in input_dir.iterdir() if p.is_dir()):
        scenario = case_dir / "scenario.pdf"
        if scenario.is_file():
            with Session() as session:
                result = ingest_scenario(session, scenario)
            if result.ok:
                ingested_scenarios += 1
            else:
                rejected += 1

        for interview in sorted(case_dir.glob("interview_*.pdf")):
            with Session() as session:
                result = ingest_interview(session, interview)
            if result.ok:
                ingested_interviews += 1
            else:
                rejected += 1

    with Session() as session:
        counts = repo.counts(session)

    qc_cases, qc_interviews, qc_scenarios = qc_expected_counts()
    print(f"{counts['dossiers']} cases / {counts['entretiens']} interviews / {counts['documents_scenario']} scenarios")
    print(f"QC check: {qc_cases} cases / {qc_interviews} interviews / {qc_scenarios} scenarios")
    print(f"Chargés cette exécution: {ingested_scenarios} scenarios / {ingested_interviews} interviews")
    print(f"Rejets: {rejected}")

    ok = (
        counts["dossiers"] == 60
        and counts["entretiens"] == 215
        and counts["documents_scenario"] == 60
        and (qc_cases, qc_interviews, qc_scenarios) == (60, 215, 60)
    )
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
