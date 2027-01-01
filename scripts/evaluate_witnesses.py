"""Measure the questions about a witness ("Que dit Amira ?", "Que dit Amira sur le badge ?").

    python scripts/evaluate_witnesses.py
    python scripts/evaluate_witnesses.py --no-reranker

Needs Ollama open with bge-m3, and the reranker (scripts/download_reranker.py). The LLM is
never called and nothing is written. Each line of data/evaluation/questions_temoins_g4.json
has a category:
    tout          : all the passages of the witness, and only these, are expected
    sujet_present : the right passage of this witness is expected (passage_attendu)
    sujet_absent  : the witness does not talk about it, no passage is expected
    refus         : person not interviewed, or not mentioned by anybody
WITNESS_MIN_RELEVANCE was chosen with "calibration"; "test" uses other cases.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.rag.indexing.embeddings import create_embedding_service
from src.rag.indexing.index_builder import DEFAULT_INDEX_DIR, load_retriever
from src.rag.retrieval.reranker import OnnxReranker
from src.rag.retrieval.witness_search import WitnessRetriever
from src.rag.schemas import DEFAULT_MIN_SIMILARITY, RetrievalRequest

QUESTIONS = ROOT / "data" / "evaluation" / "questions_temoins_g4.json"


def is_right(row: dict, hits, passages_of: dict) -> bool:
    """Compare the passages found with what the question expects."""

    if row["categorie"] in ("sujet_absent", "refus"):
        return not hits

    if any(h.chunk.metadata["personne"] != row["temoin"] for h in hits):
        return False

    if row["categorie"] == "tout":
        return {h.chunk.chunk_id for h in hits} == passages_of[row["id_dossier"], row["temoin"]]

    return any(row["passage_attendu"] in h.chunk.text for h in hits)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--index-dir", default=str(DEFAULT_INDEX_DIR))
    parser.add_argument("--no-reranker", action="store_true", help="use the similarity only")
    args = parser.parse_args(argv)

    try:
        rows = json.loads(QUESTIONS.read_text(encoding="utf-8"))
        retriever = load_retriever(create_embedding_service("ollama"), args.index_dir)
        search = WitnessRetriever(retriever, None if args.no_reranker else OnnxReranker())
        minimum = DEFAULT_MIN_SIMILARITY if args.no_reranker else 0.0

        passages_of: dict = {}
        for chunk in map(retriever.vector_store.get_chunk, retriever.vector_store.chunk_ids()):
            key = (chunk.id_dossier, chunk.metadata["personne"])
            passages_of.setdefault(key, set()).add(chunk.chunk_id)

        table: dict = {}
        wrong = []
        for number, row in enumerate(rows, start=1):
            hits = search.retrieve(RetrievalRequest(
                query=row["question"], id_dossier=row["id_dossier"], min_similarity=minimum
            ))
            right = is_right(row, hits, passages_of)
            table.setdefault((row["partie"], row["categorie"]), []).append(right)
            if not right:
                wrong.append(row)
            if number % 50 == 0:
                print(f"  {number}/{len(rows)}", flush=True)
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"ERROR: {exc}")
        if exc.__cause__ is not None:
            print(f"  cause: {exc.__cause__}")
        return 1

    for (part, category), results in table.items():
        print(f"{part:<12} {category:<14} {sum(results)}/{len(results)} right")

    for row in wrong:
        print(f"  wrong: {row['id_dossier']} {row['categorie']:<14} {row['question']}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
