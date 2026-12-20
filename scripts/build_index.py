"""Part 2: build (or synchronize) the vector index from the interviews.

    chunks (Part 1)  ->  embeddings  ->  data/index/g4/  (vectors + chunks + manifest)

Usage (from the project root):
    python scripts/build_index.py                         # Ollama bge-m3, whole corpus
    python scripts/build_index.py --embedder hashing      # offline lexical fallback, no model needed
    python scripts/build_index.py --model nomic-embed-text
    python scripts/build_index.py --dossier CASE_025      # synchronize one dossier only
    python scripts/build_index.py --g3-json data/processed/g3_nlp   # chunks from G3 JSON exports
    python scripts/build_index.py --rebuild               # ignore the existing index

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
from src.rag.indexing.chunker import ChunkingConfig
from src.rag.indexing.embeddings import EmbeddingError, create_embedding_service
from src.rag.indexing.index_builder import (
    DEFAULT_INDEX_DIR,
    IndexBuildError,
    build_index,
)
from src.rag.indexing.loader import build_chunks, build_chunks_from_g3_json
from src.rag.indexing.vector_store import VectorStoreError


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dossier", help="synchronize only this dossier, e.g. CASE_001")
    parser.add_argument("--g3-json", help="read chunks from G3 JSON exports in this directory")
    parser.add_argument("--index-dir", default=str(DEFAULT_INDEX_DIR))
    parser.add_argument("--embedder", choices=["ollama", "hashing"], default="ollama")
    parser.add_argument("--model", help="Ollama embedding model (default: bge-m3)")
    parser.add_argument("--max-chars", type=int, default=ChunkingConfig().max_chars)
    parser.add_argument("--rebuild", action="store_true", help="ignore the existing index")
    args = parser.parse_args(argv)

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
        report = build_index(
            result.chunks,
            service,
            args.index_dir,
            id_dossier=args.dossier,
            rebuild=args.rebuild,
        )
    except (EmbeddingError, IndexBuildError, VectorStoreError) as exc:
        print(f"ERROR: {exc}")
        return 1

    print("INDEX  :", report.summary())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
