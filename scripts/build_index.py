"""Part 2: build (or synchronize) the vector index from the interviews.

    chunks (Part 1)  ->  embeddings  ->  data/index/g4/  (vectors + chunks + manifest)

Usage (from the project root):
    python scripts/build_index.py                         # Ollama bge-m3, whole corpus
    python scripts/build_index.py --embedder hashing      # offline lexical fallback, no model needed
    python scripts/build_index.py --model nomic-embed-text
    python scripts/build_index.py --dossier CASE_025      # synchronize one dossier only
    python scripts/build_index.py --g3-json data/processed/g3_nlp_final   # chunks from the G3 JSON
                                                          # exports, with the G3 dates and times
    python scripts/build_index.py --rebuild               # ignore the existing index
    python scripts/build_index.py --check                 # is the index up to date? (writes nothing,
                                                          # Ollama not needed; exit code 1 if not)

Running it twice is safe: unchanged chunks are not embedded again.
For real semantic search with Ollama: `ollama pull bge-m3` once beforehand.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.ingestion.config import DB_PATH
from src.ingestion.db import make_engine, make_session_factory
from src.ingestion.repository import DossierInconnu
from src.rag.indexing.chunker import ChunkingConfig
from src.rag.indexing.embeddings import EmbeddingError, create_embedding_service
from src.rag.indexing.index_builder import (
    DEFAULT_INDEX_DIR,
    IndexBuildError,
    build_index,
    check_index,
)
from src.rag.indexing.loader import build_chunks, build_chunks_from_g3_json
from src.rag.indexing.vector_store import NumpyVectorStore, VectorStoreError


def print_check(chunks, service, index_dir, id_dossier) -> int:
    """Print the version and freshness of the index; 0 = up to date."""

    store = NumpyVectorStore.load(index_dir)
    status = check_index(
        store,
        chunks,
        id_dossier=id_dossier,
        expected_model=service.model_name,
        # only the hashing embedder knows its dimension without computing an embedding
        expected_dimension=getattr(service, "dimension", None),
    )

    print(
        f"INDEX  : model={store.model_name} dim={store.dimension} "
        f"index_chunks={len(store)} updated_at={store.updated_at} dir={index_dir}"
    )
    print("CHECK  :", status.summary())

    v = status.validation
    for label, ids in (
        ("missing", v.missing_chunk_ids),
        ("extra", v.extra_chunk_ids),
        ("changed", v.changed_chunk_ids),
        ("outdated record", status.outdated_records),
    ):
        for chunk_id in ids[:5]:
            print(f"  {label}: {chunk_id}")
        if len(ids) > 5:
            print(f"  {label}: ... and {len(ids) - 5} more")

    if status.is_current:
        print("The index is up to date.")
        return 0

    print("The index is out of date: run scripts/build_index.py again.")
    return 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dossier", help="synchronize only this dossier, e.g. CASE_001")
    parser.add_argument("--g3-json", help="read chunks from G3 JSON exports in this directory")
    parser.add_argument("--index-dir", default=str(DEFAULT_INDEX_DIR))
    parser.add_argument("--embedder", choices=["ollama", "hashing"], default="ollama")
    parser.add_argument("--model", help="Ollama embedding model (default: bge-m3)")
    parser.add_argument("--max-chars", type=int, default=ChunkingConfig().max_chars)
    parser.add_argument("--rebuild", action="store_true", help="ignore the existing index")
    parser.add_argument("--check", action="store_true",
                        help="only report whether the index is up to date (writes nothing)")
    args = parser.parse_args(argv)

    if args.max_chars <= 0:
        parser.error("--max-chars must be a positive integer")

    config = ChunkingConfig(max_chars=args.max_chars)

    # 1. Chunks (Part 1)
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

    print("CHUNKS :", result.summary())

    if not result.ok:
        for failure in result.errors:
            print(f"ERROR {failure.source}: {failure.message}")
        print("Aborted: fix the errors first (a partial index would drop their chunks).")
        return 1

    if args.dossier and args.g3_json:
        result.chunks[:] = [c for c in result.chunks if c.id_dossier == args.dossier]

    # 2. Embeddings + index (Part 2)
    try:
        service = create_embedding_service(args.embedder, args.model)

        if args.check:
            return print_check(result.chunks, service, args.index_dir, args.dossier)

        report = build_index(
            result.chunks,
            service,
            args.index_dir,
            id_dossier=args.dossier,
            rebuild=args.rebuild,
            max_chars=config.max_chars,
        )
    except (EmbeddingError, IndexBuildError, VectorStoreError) as exc:
        print(f"ERROR: {exc}")
        return 1

    print("INDEX  :", report.summary())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
