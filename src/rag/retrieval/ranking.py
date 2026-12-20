
"""
G4 - Adaptive Ranking for TestiLens.

Ranks vector search results while preserving source traceability.
The ranking logic is independent of the vector database.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Iterable

from src.rag.schemas import RetrievalRequest, VectorSearchHit


@dataclass(frozen=True, slots=True)
class RankingConfig:
    """Configuration for ranking and result diversity."""

    max_chunks_per_passage: int | None = None

    def __post_init__(self) -> None:
        if self.max_chunks_per_passage is not None:
            if (
                type(self.max_chunks_per_passage) is not int
                or self.max_chunks_per_passage <= 0
            ):
                raise ValueError(
                    "max_chunks_per_passage must be a positive "
                    "integer or None."
                )


def _matches_request(
    hit: VectorSearchHit,
    request: RetrievalRequest,
) -> bool:
    """Apply dossier, interview and similarity filters."""

    chunk = hit.chunk

    if (
        request.id_dossier is not None
        and chunk.id_dossier != request.id_dossier
    ):
        return False

    if (
        request.id_entretien is not None
        and chunk.id_entretien != request.id_entretien
    ):
        return False

    if hit.similarity < request.min_similarity:
        return False

    return True


def _deduplicate_hits(
    hits: Iterable[VectorSearchHit],
) -> list[VectorSearchHit]:
    """
    Remove duplicate chunks while keeping the highest score.

    The compound key prevents collisions between different
    source documents.
    """

    best_hits: dict[
        tuple[str, str, str, str],
        VectorSearchHit
    ] = {}

    for hit in hits:

        if not isinstance(hit, VectorSearchHit):
            raise TypeError(
                "Every result must be a VectorSearchHit."
            )

        chunk = hit.chunk

        key = (
            chunk.id_dossier,
            chunk.id_entretien,
            chunk.id_passage,
            chunk.chunk_id,
        )

        previous = best_hits.get(key)

        if (
            previous is None
            or hit.similarity > previous.similarity
        ):
            best_hits[key] = hit

    return list(best_hits.values())


def rank_hits(
    hits: Iterable[VectorSearchHit],
    request: RetrievalRequest,
    config: RankingConfig | None = None,
) -> list[VectorSearchHit]:
    """
    Filter, deduplicate and rank vector search results.

    Ranking pipeline:
    1. Validate the request and configuration.
    2. Validate and deduplicate search results.
    3. Apply dossier and interview filters.
    4. Apply the minimum similarity threshold.
    5. Sort results by descending similarity.
    6. Optionally limit chunks per source passage.
    7. Return at most top_k results.

    Similarity scores remain unchanged.
    """

    if not isinstance(request, RetrievalRequest):
        raise TypeError(
            "request must be a RetrievalRequest."
        )

    if config is None:
        config = RankingConfig()

    if not isinstance(config, RankingConfig):
        raise TypeError(
            "config must be a RankingConfig."
        )

    # Validate and deduplicate the input exactly once.
    # This also supports generators and other iterables.
    unique_hits = _deduplicate_hits(hits)

    # Apply request filters.
    candidates = [
        hit
        for hit in unique_hits
        if _matches_request(hit, request)
    ]

    # Sort by similarity, highest score first.
    # Secondary keys guarantee deterministic ordering.
    candidates.sort(
        key=lambda hit: (
            -hit.similarity,
            hit.chunk.id_dossier,
            hit.chunk.id_entretien,
            hit.chunk.id_passage,
            hit.chunk.chunk_index,
            hit.chunk.chunk_id,
        )
    )

    selected: list[VectorSearchHit] = []

    passage_counts: dict[
        tuple[str, str, str], int
    ] = defaultdict(int)

    for hit in candidates:

        chunk = hit.chunk

        passage_key = (
            chunk.id_dossier,
            chunk.id_entretien,
            chunk.id_passage,
        )

        limit = config.max_chunks_per_passage

        # Optional diversity constraint.
        if (
            limit is not None
            and passage_counts[passage_key] >= limit
        ):
            continue

        selected.append(hit)
        passage_counts[passage_key] += 1

        # Stop when the requested number of results is reached.
        if len(selected) >= request.top_k:
            break

    return selected
