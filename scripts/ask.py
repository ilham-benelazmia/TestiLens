"""Ask a question to the RAG: retrieval -> memory -> context (-> LLM answer).

    python scripts/ask.py "Qui a vu un badge bleu ?" --dossier CASE_025
    python scripts/ask.py "Quelle heure indique le fichier ?" --dossier CASE_025 --generate

--dossier is required: a search never mixes several cases (RG06, RG20).
If the reranker is installed (scripts/download_reranker.py), it keeps only the passages that
answer the question. Otherwise passages below --min-similarity are ignored. If no passage is
left, the LLM is not called.
A witness of the case can be named by name or role ("Que dit le gardien sur le badge ?"):
only their passages are then searched.
With --generate, each statement of the LLM is checked against one exact sentence of a
testimony. If the check fails twice, the exact words are shown instead.
A warning is printed when the interviews of the dossier changed since the index was built.
Without --generate only the retrieved evidence (the context sent to the LLM) is printed,
which is the best way to check the retrieval. With --generate the grounded answer is produced
by the local Ollama LLM (same pipeline as src/rag/pipeline).
The embedder must be the one used by scripts/build_index.py.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.ingestion.config import DB_PATH
from src.ingestion.db import make_engine, make_session_factory
from src.ingestion.repository import DossierInconnu
from src.rag.context.context_manager import ContextManager
from src.rag.indexing.embeddings import create_embedding_service
from src.rag.indexing.index_builder import DEFAULT_INDEX_DIR, check_index, load_retriever
from src.rag.indexing.chunker import ChunkingConfig
from src.rag.indexing.loader import build_chunks
from src.rag.indexing.vector_store import VectorStoreError
from src.rag.memory.memory_manager import MemoryManager
from src.rag.pipeline.rag_pipeline import RAGPipeline
from src.rag.retrieval.reranker import OnnxReranker, RerankerError
from src.rag.retrieval.witness_search import WitnessRetriever
from src.rag.schemas import DEFAULT_MIN_SIMILARITY, RetrievalRequest


def scope_error(store, id_dossier: str, id_entretien: str | None) -> str | None:
    """Why the requested dossier / interview cannot be searched, or None."""

    if id_dossier not in store.dossiers():
        return (
            f"{id_dossier} is not in the index. Check the identifier (e.g. CASE_001) "
            "or run scripts/build_index.py."
        )

    if id_entretien is not None and id_entretien not in store.entretiens(id_dossier):
        return (
            f"{id_entretien} is not in the index for {id_dossier}. "
            f"Available: {', '.join(store.entretiens(id_dossier))}."
        )

    return None


def freshness_warning(store, id_dossier: str) -> str | None:
    """Compare the indexed dossier with the database; None if it is up to date."""

    if not DB_PATH.is_file():
        return "the database was not found, so the freshness of the index was not checked."

    config = (
        ChunkingConfig() if store.max_chars is None
        else ChunkingConfig(max_chars=store.max_chars)
    )
    engine = make_engine()

    try:
        with make_session_factory(engine)() as session:
            result = build_chunks(session, id_dossier, config)
    except DossierInconnu:
        return f"{id_dossier} is in the index but no longer in the database."
    finally:
        engine.dispose()

    if not result.ok:
        return f"some interviews of {id_dossier} are unreadable, freshness not checked."

    if check_index(store, result.chunks, id_dossier=id_dossier).is_current:
        return None

    return (
        f"the interviews of {id_dossier} changed since the index was built "
        f"({store.updated_at}). Run scripts/build_index.py to update it."
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("question")
    parser.add_argument("--dossier", required=True, help="dossier to search, e.g. CASE_025")
    parser.add_argument("--entretien", help="restrict to one interview, e.g. interview_001")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument(
        "--min-similarity",
        type=float,
        help=f"ignore passages below this score (default: {DEFAULT_MIN_SIMILARITY} "
        "with bge-m3 without reranker, else 0)",
    )
    parser.add_argument("--no-reranker", action="store_true", help="use the similarity only")
    parser.add_argument("--index-dir", default=str(DEFAULT_INDEX_DIR))
    parser.add_argument("--embedder", choices=["ollama", "hashing"], default="ollama")
    parser.add_argument("--model", help="Ollama embedding model (default: bge-m3)")
    parser.add_argument("--generate", action="store_true", help="also call the Ollama LLM")
    parser.add_argument(
        "--no-check", action="store_true", help="with --generate: raw LLM answer, not checked"
    )
    args = parser.parse_args(argv)

    if args.entretien and "/" not in args.entretien:
        args.entretien = f"{args.dossier}/{args.entretien}"

    try:
        service = create_embedding_service(args.embedder, args.model)
        retriever = load_retriever(service, args.index_dir)

        reranker = None
        if not args.no_reranker and args.embedder == "ollama":
            try:
                reranker = OnnxReranker()
            except RerankerError as exc:
                print(f"NOTE: reranker not used, similarity only. {exc}\n")

        if args.min_similarity is None:
            # The reranker decides alone. The default was measured for bge-m3; other models have other scales.
            if reranker is None and service.model_name.removesuffix(":latest") == "ollama:bge-m3":
                args.min_similarity = DEFAULT_MIN_SIMILARITY
            else:
                args.min_similarity = 0.0

        search = WitnessRetriever(retriever, reranker)

        error = scope_error(retriever.vector_store, args.dossier, args.entretien)
        if error:
            print(f"ERROR: {error}")
            return 1

        warning = freshness_warning(retriever.vector_store, args.dossier)
        if warning:
            print(f"WARNING: {warning}\n")

        generator = None
        if args.generate:
            from src.rag.generation.response_generator import ResponseGenerator
            from src.rag.generation.verified_generator import VerifiedResponseGenerator

            generator = ResponseGenerator() if args.no_check else VerifiedResponseGenerator()

        pipeline = RAGPipeline(
            retriever=search,
            context_manager=ContextManager(MemoryManager()),
            response_generator=generator,
            min_similarity=args.min_similarity,
        )

        request = RetrievalRequest(
            query=args.question,
            top_k=args.top_k,
            min_similarity=args.min_similarity,
            id_dossier=args.dossier,
            id_entretien=args.entretien,
        )

        run = pipeline.run_and_generate if args.generate else pipeline.run
        result = run("cli_session", request)

    except (VectorStoreError, RuntimeError, ValueError) as exc:
        print(f"ERROR: {exc}")

        # "Adaptive retrieval failed." alone does not say that Ollama is stopped.
        cause = exc.__cause__
        while cause is not None:
            print(f"  cause: {cause}")
            cause = cause.__cause__

        return 1

    mode = "reranker" if reranker is not None else "no reranker"
    asked = search.analyze(request)
    if asked.speakers:
        print(f"WITNESS: {', '.join(w.label for w in asked.speakers)}")
        print(f"SEARCHED: {asked.topic or 'all their passages'}\n")

    print(f"RETRIEVED ({mode}, similarity >= {args.min_similarity:g}):")
    for hit in result.retrieved_hits:
        chunk = hit.chunk
        print(f"  {hit.similarity:.3f}  {chunk.chunk_id}  {chunk.text[:90]}")

    if not result.retrieved_hits:
        print("  (no passage answers the question)")
        message = search.no_answer_message(request)
        if message:
            print(f"  {message}")

    print("\nCONTEXT:\n" + (result.context or "(empty)"))

    if args.generate:
        print("\nANSWER:\n" + result.answer)
        print("\nSOURCES:")
        for source in result.generated_response.sources:
            print(" ", source)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
