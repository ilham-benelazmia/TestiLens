"""Part 1 check: build the chunks from the corpus and print a report.

Usage (from the project root):
    python scripts/build_chunks.py                       # all dossiers from the G2 database
    python scripts/build_chunks.py --dossier CASE_001    # one dossier
    python scripts/build_chunks.py --g3-json data/processed/g3_nlp_final   # from G3 JSON exports
    python scripts/build_chunks.py --preview 5           # show the first 5 chunks

The database is the one built by ``scripts/load_dataset.py`` (data/db/app.sqlite).
Nothing is written: this is a read-only dry run that also validates Part 1.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.ingestion.config import DB_PATH
from src.ingestion.db import make_engine, make_session_factory
from src.ingestion.repository import DossierInconnu
from src.rag.indexing import (
    ChunkingConfig,
    build_chunks,
    build_chunks_from_g3_json,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dossier", help="only this dossier, e.g. CASE_001")
    parser.add_argument("--g3-json", help="read G3 JSON exports from this directory")
    parser.add_argument("--max-chars", type=int, default=ChunkingConfig().max_chars)
    parser.add_argument("--preview", type=int, default=0, help="print N chunks")
    args = parser.parse_args(argv)

    if args.max_chars <= 0:
        parser.error("--max-chars must be a positive integer")

    config = ChunkingConfig(max_chars=args.max_chars)

    if args.g3_json:
        result = build_chunks_from_g3_json(args.g3_json, config)
    else:
        if not DB_PATH.is_file():
            print(f"Database not found: {DB_PATH}. Run scripts/load_dataset.py first.")
            return 1
        engine = make_engine()
        try:
            with make_session_factory(engine)() as session:
                result = build_chunks(session, args.dossier, config)
        except DossierInconnu:
            print(f"ERROR: {args.dossier} is not in the database.")
            return 1
        finally:
            engine.dispose()

    print(result.summary())

    for chunk in result.chunks[: args.preview]:
        print("-" * 70)
        print(chunk.chunk_id, f"[{chunk.source_start}:{chunk.source_end}]")
        print("  question:", chunk.metadata.get("question"))
        print("  text    :", chunk.text)

    for failure in result.errors:
        print(f"ERROR {failure.source}: {failure.message}")

    return 0 if result.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
