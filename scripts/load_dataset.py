"""Chargement du corpus dans la base (etapes 1 a 4).

    python scripts/load_dataset.py [--reset]

Pour chaque dossier : scenario.pdf d'abord (cree le dossier), puis les interviews.
Chaque fichier est enregistre dans sa propre transaction : une erreur n'affecte pas les autres.
Les etapes suivantes (journal d'audit, controles detailles, copies des originaux) viennent ensuite.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.ingestion import repository as repo  # noqa: E402
from src.ingestion.config import DATASET_DIR, DB_PATH, INPUT_SUBDIR  # noqa: E402
from src.ingestion.db import init_db, make_engine, make_session_factory  # noqa: E402
from src.ingestion.interview_parser import InterviewParseError, parse_interview  # noqa: E402
from src.ingestion.pdf_reader import PdfReadError, read_pdf  # noqa: E402
from src.ingestion.scenario_parser import ScenarioParseError, parse_scenario  # noqa: E402
from src.ingestion.segmenter import segment_interview  # noqa: E402

KNOWN_ERRORS = (PdfReadError, InterviewParseError, ScenarioParseError, repo.RepositoryError)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reset", action="store_true", help="supprime la base avant de charger")
    args = ap.parse_args()

    input_dir = DATASET_DIR / INPUT_SUBDIR
    if not input_dir.is_dir():
        print(f"Dossier introuvable : {input_dir}\nPlacez le corpus dans data/raw/ ou definissez RAG_DATASET_DIR.")
        return 1

    if args.reset and DB_PATH.exists():
        DB_PATH.unlink()
    engine = make_engine()
    init_db(engine)
    Session = make_session_factory(engine)

    errors: list[str] = []
    ok_scn = ok_int = dup = 0
    for case_dir in sorted(p for p in input_dir.iterdir() if p.is_dir()):
        scenario = case_dir / "scenario.pdf"
        if scenario.exists():
            try:
                pdf = read_pdf(scenario)
                with Session() as s, s.begin():
                    repo.store_scenario(s, parse_scenario(pdf.text), sha256=pdf.sha256,
                                        chemin_fichier=scenario.relative_to(DATASET_DIR).as_posix())
                ok_scn += 1
            except repo.DoublonError:
                dup += 1
            except KNOWN_ERRORS as exc:
                errors.append(f"{scenario.relative_to(DATASET_DIR)} : {exc}")
        for pdf_path in sorted(case_dir.glob("interview_*.pdf")):
            try:
                pdf = read_pdf(pdf_path)
                parsed = parse_interview(pdf.text)
                drafts = segment_interview(parsed)
                with Session() as s, s.begin():
                    repo.store_interview(s, parsed, drafts, sha256=pdf.sha256,
                                         chemin_fichier=pdf_path.relative_to(DATASET_DIR).as_posix())
                ok_int += 1
            except repo.DoublonError:
                dup += 1
            except KNOWN_ERRORS as exc:
                errors.append(f"{pdf_path.relative_to(DATASET_DIR)} : {exc}")

    with Session() as s:
        totals = repo.counts(s)
    print(f"Scenarios charges : {ok_scn} | Entretiens charges : {ok_int} | Deja presents : {dup} | Erreurs : {len(errors)}")
    print("Contenu de la base :", totals)
    for e in errors:
        print("  ERREUR", e)
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
