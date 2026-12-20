"""Ask a question to the RAG: retrieval -> memory -> context (-> LLM answer).

    python scripts/ask.py "Qui a vu un badge bleu ?" --dossier CASE_025
    python scripts/ask.py "Quelle heure indique le fichier ?" --dossier CASE_025 --generate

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

from src.rag.context.context_manager import ContextManager
from src.rag.indexing.embeddings import create_embedding_service
from src.rag.indexing.index_builder import DEFAULT_INDEX_DIR, load_retriever
from src.rag.indexing.vector_store import VectorStoreError
from src.rag.memory.memory_manager import MemoryManager
from src.rag.pipeline.rag_pipeline import RAGPipeline
from src.rag.schemas import RetrievalRequest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("question")
    parser.add_argument("--dossier", help="restrict to one dossier, e.g. CASE_025")
    parser.add_argument("--entretien", help="restrict to one interview, e.g. CASE_025/interview_001")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--min-similarity", type=float, default=0.0)
    parser.add_argument("--index-dir", default=str(DEFAULT_INDEX_DIR))
    parser.add_argument("--embedder", choices=["ollama", "hashing"], default="ollama")
    parser.add_argument("--model", help="Ollama embedding model (default: bge-m3)")
    parser.add_argument("--generate", action="store_true", help="also call the Ollama LLM")
    args = parser.parse_args(argv)

    try:
        service = create_embedding_service(args.embedder, args.model)
        retriever = load_retriever(service, args.index_dir)

        generator = None
        if args.generate:
            from src.rag.generation.response_generator import ResponseGenerator

            generator = ResponseGenerator()

        pipeline = RAGPipeline(
            retriever=retriever,
            context_manager=ContextManager(MemoryManager()),
            response_generator=generator,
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
        return 1

    print("RETRIEVED:")
    for hit in result.retrieved_hits:
        chunk = hit.chunk
        print(f"  {hit.similarity:.3f}  {chunk.chunk_id}  {chunk.text[:90]}")

    print("\nCONTEXT:\n" + (result.context or "(empty)"))

    if args.generate:
        print("\nANSWER:\n" + result.answer)
        print("\nSOURCES:")
        for source in result.sources:
            print(" ", source)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
