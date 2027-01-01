"""Measure which threshold separates related from unrelated questions.

    python scripts/evaluate_threshold.py
    python scripts/evaluate_threshold.py --details

Needs Ollama open with bge-m3. The second table needs the reranker
(scripts/download_reranker.py). Only the search is measured: the LLM is never called and
nothing is written. Run it again after changing the embedding model or adding cases, and
update DEFAULT_MIN_SIMILARITY (src/rag/schemas.py) or DEFAULT_MIN_RELEVANCE
(src/rag/retrieval/reranker.py) if the results change.

Each line of data/evaluation/questions_seuil_g4.json has a category:
    liee       : the case contains the answer (passage_attendu = words of the right passage)
    hors_sujet : nothing to do with the case
    absente    : sounds like the case, but no testimony gives the answer
The thresholds were chosen with "calibration" and "validation". "test" was written
afterwards, on other cases, and was not used to choose anything.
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
from src.rag.retrieval.reranker import (
    DEFAULT_MIN_RELEVANCE,
    OnnxReranker,
    RerankerError,
    RerankingRetriever,
)
from src.rag.schemas import DEFAULT_MIN_SIMILARITY, RetrievalRequest

QUESTIONS = ROOT / "data" / "evaluation" / "questions_seuil_g4.json"
CATEGORIES = ("liee", "hors_sujet", "absente")


def similarity_scores(retriever):
    return lambda request: [(h, h.similarity) for h in retriever.retrieve(request)]


def relevance_scores(retriever, reranker):
    search = RerankingRetriever(retriever, reranker)
    return lambda request: [(item.hit, item.relevance) for item in search.rerank(request)]


def measure(score, rows: list[dict], top_k: int = 5) -> list[dict]:
    """Add to each question its best score and the score of the expected passage."""

    results = []

    for row in rows:
        hits = score(
            RetrievalRequest(query=row["question"], id_dossier=row["id_dossier"], top_k=top_k)
        )
        expected = row.get("passage_attendu", "").lower()
        results.append({
            **row,
            "score": max((s for _, s in hits), default=0.0),
            "score_attendu": max(
                (s for h, s in hits if expected and expected in h.chunk.text.lower()),
                default=0.0,
            ),
        })

    return results


def counts(results: list[dict], threshold: float) -> dict[str, tuple[int, int]]:
    """Per category: (questions that get through, total). For liee, the right passage must."""

    table = {}

    for category in CATEGORIES:
        rows = [r for r in results if r["categorie"] == category]
        key = "score_attendu" if category == "liee" else "score"
        table[category] = (sum(r[key] >= threshold for r in rows), len(rows))

    return table


def show(title: str, results: list[dict], thresholds, default: float, details: bool) -> None:
    print(f"\n===== {title} =====")

    for part in dict.fromkeys(r["partie"] for r in results):
        print(f"\n{part.upper()}")
        print("threshold   related kept   unrelated let through   absent let through")
        subset = [r for r in results if r["partie"] == part]

        for threshold in thresholds:
            table = counts(subset, threshold)
            cells = ["{}/{}".format(*table[c]) for c in CATEGORIES]
            mark = "  <- default" if threshold == default else ""
            print(f"{threshold:9g}   {cells[0]:>12}   {cells[1]:>21}   {cells[2]:>18}{mark}")

    if details:
        print("\nscore   category    case      question")
        for r in sorted(results, key=lambda r: r["score"]):
            print(f"{r['score']:.4f}  {r['categorie']:<10}  {r['id_dossier']}  {r['question']}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--index-dir", default=str(DEFAULT_INDEX_DIR))
    parser.add_argument("--questions", default=str(QUESTIONS))
    parser.add_argument("--details", action="store_true", help="also print every score")
    args = parser.parse_args(argv)

    try:
        rows = json.loads(Path(args.questions).read_text(encoding="utf-8"))
        retriever = load_retriever(create_embedding_service("ollama"), args.index_dir)
        results = measure(similarity_scores(retriever), rows)
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"ERROR: {exc}")
        if exc.__cause__ is not None:
            print(f"  cause: {exc.__cause__}")
        return 1

    show("SIMILARITY ONLY", results, (0, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55),
         DEFAULT_MIN_SIMILARITY, args.details)

    try:
        reranker = OnnxReranker()
    except RerankerError as exc:
        print(f"\nReranker not measured. {exc}")
        return 0

    show("RERANKER", measure(relevance_scores(retriever, reranker), rows),
         (0, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3), DEFAULT_MIN_RELEVANCE, args.details)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
