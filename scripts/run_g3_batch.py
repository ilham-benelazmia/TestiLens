"""Run the G3 NLP pipeline on every interview stored in SQLite and export one JSON each.

    python scripts/run_g3_batch.py                      # all interviews -> data/processed/g3_nlp/
    python scripts/run_g3_batch.py --dossier CASE_025   # one dossier
    python scripts/run_g3_batch.py --skip-existing      # resume: keep valid files already exported
    python scripts/run_g3_batch.py --limit 5            # quick trial on the first 5 interviews

It loads the French spaCy model ONCE, then for each interview calls the existing
``run_pipeline()`` and ``export_interview_json()`` (both unchanged) and re-checks the
written file. The database is only read. A summary and a machine-readable report
(<output-dir>/_batch_report.json) list the exported files and the failures.

Exit code: 0 if every interview succeeded, 1 otherwise.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.ingestion import repository as repo
from src.ingestion.config import DB_PATH
from src.ingestion.db import make_engine, make_session_factory
from src.nlp.batch import run_batch

DEFAULT_OUTPUT_DIR = Path("data/processed/g3_nlp")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dossier", help="only this dossier, e.g. CASE_001")
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--skip-existing", action="store_true",
                        help="do not recompute interviews whose valid JSON already exists")
    parser.add_argument("--limit", type=int, help="process only the first N interviews")
    parser.add_argument("--model", default=None, help="spaCy model (default: fr_core_news_sm)")
    args = parser.parse_args(argv)

    if not DB_PATH.is_file():
        # make_engine() would silently create an empty SQLite file
        print(f"Database not found: {DB_PATH}. Run scripts/load_dataset.py first.")
        return 1

    # Imported here so that --help and the module import stay light.
    from src.nlp.export.json_exporter import export_interview_json
    from src.nlp.extraction.ner_extractor import NLPModelError, load_french_model
    from src.nlp.main import run_pipeline

    try:
        nlp = load_french_model(args.model) if args.model else load_french_model()
    except NLPModelError as exc:
        print(f"ERROR: {exc}")
        return 1

    def progress(index: int, total: int, entretien_id: str, status: str) -> None:
        print(f"[{index}/{total}] {entretien_id} {status.upper()}", flush=True)

    engine = make_engine()
    try:
        try:
            report = run_batch(
                make_session_factory(engine),
                nlp=nlp,
                run_pipeline_fn=run_pipeline,
                export_fn=export_interview_json,
                output_dir=args.output_dir,
                id_dossier=args.dossier,
                skip_existing=args.skip_existing,
                limit=args.limit,
                on_progress=progress,
            )
        except repo.DossierInconnu as exc:
            print(f"ERROR: {exc}")
            return 1
    finally:
        engine.dispose()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = output_dir / "_batch_report.json"
    report_path.write_text(
        json.dumps(report.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("\n=== G3 BATCH REPORT ===")
    print(report.summary())
    print(f"Report file: {report_path.as_posix()}")

    for failure in report.failures:
        print(f"FAILED {failure.id_entretien} [{failure.stage}] "
              f"{failure.error_type}: {failure.message.splitlines()[0] if failure.message else ''}")

    return 0 if report.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
