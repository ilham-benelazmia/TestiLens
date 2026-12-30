
"""
G4.3 - Hybrid Retrieval Fusion using Reciprocal Rank Fusion (RRF).

Combines semantic, entity, temporal and graph search results.
Original cosine similarity scores are never modified.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from math import isfinite
from numbers import Real

from src.rag.schemas import RetrievalRequest, VectorSearchHit


DEFAULT_WEIGHTS = {
    "semantic": 1.0,
    "entity": 1.0,
    "temporal": 1.0,
    "graph": 1.0,
}


def _validate_hits(hits: Iterable[VectorSearchHit]) -> list[VectorSearchHit]:
    if isinstance(hits, (str, bytes, Mapping)):
        raise TypeError("Search results must be an iterable of VectorSearchHit.")

    try:
        results = list(hits)
    except TypeError as exc:
        raise TypeError("Search results must be iterable.") from exc

    if any(not isinstance(hit, VectorSearchHit) for hit in results):
        raise TypeError("Every search result must be a VectorSearchHit.")

    return results


def _hit_key(hit: VectorSearchHit) -> tuple[str, str, str, str]:
    chunk = hit.chunk
    return (
        chunk.id_dossier,
        chunk.id_entretien,
        chunk.id_passage,
        chunk.chunk_id,
    )


def fuse_results(
    request: RetrievalRequest,
    *,
    semantic_hits: Iterable[VectorSearchHit] = (),
    entity_hits: Iterable[VectorSearchHit] = (),
    temporal_hits: Iterable[VectorSearchHit] = (),
    graph_hits: Iterable[VectorSearchHit] = (),
    rrf_k: int = 60,
    weights: Mapping[str, float] | None = None,
) -> list[VectorSearchHit]:
    """
    Fuse several ranked result lists using Reciprocal Rank Fusion.

    RRF score:
        weight / (rrf_k + rank)

    Ranks start at 1.

    The RRF score is used only for ordering.
    The original VectorSearchHit and its similarity are preserved.
    """

    if not isinstance(request, RetrievalRequest):
        raise TypeError("request must be a RetrievalRequest.")

    if type(rrf_k) is not int or rrf_k < 1:
        raise ValueError("rrf_k must be a positive integer.")

    source_lists = {
        "semantic": _validate_hits(semantic_hits),
        "entity": _validate_hits(entity_hits),
        "temporal": _validate_hits(temporal_hits),
        "graph": _validate_hits(graph_hits),
    }

    selected_weights = (
        DEFAULT_WEIGHTS if weights is None else weights
    )

    if not isinstance(selected_weights, Mapping):
        raise TypeError("weights must be a mapping.")

    for source, weight in selected_weights.items():
        if source not in DEFAULT_WEIGHTS:
            raise ValueError(f"Unknown search source: {source}")

        if (
            isinstance(weight, bool)
            or not isinstance(weight, Real)
            or not isfinite(float(weight))
            or weight <= 0
        ):
            raise ValueError(
                f"Weight for {source} must be a positive finite number."
            )

    fused_scores: dict[tuple[str, str, str, str], float] = {}
    best_hits: dict[
        tuple[str, str, str, str],
        VectorSearchHit,
    ] = {}
    first_seen: dict[tuple[str, str, str, str], int] = {}

    sequence = 0

    for source, hits in source_lists.items():
        weight = float(selected_weights.get(source, 1.0))

        # Apply request filters before assigning ranks.
        eligible = [
            hit
            for hit in hits
            if (
                hit.chunk.id_dossier == request.id_dossier
                and (
                    request.id_entretien is None
                    or hit.chunk.id_entretien == request.id_entretien
                )
                and hit.similarity >= request.min_similarity
            )
        ]

        # A chunk must contribute at most once per source.
        source_seen: set[tuple[str, str, str, str]] = set()
        unique_eligible = []

        for hit in eligible:
            key = _hit_key(hit)

            if key in source_seen:
                continue

            source_seen.add(key)
            unique_eligible.append(hit)

        for rank, hit in enumerate(unique_eligible, start=1):
            key = _hit_key(hit)

            fused_scores[key] = (
                fused_scores.get(key, 0.0)
                + weight / (rrf_k + rank)
            )

            if key not in first_seen:
                first_seen[key] = sequence
                sequence += 1

            previous = best_hits.get(key)

            if previous is None or hit.similarity > previous.similarity:
                best_hits[key] = hit

    ordered_keys = sorted(
        fused_scores,
        key=lambda key: (
            -fused_scores[key],
            -best_hits[key].similarity,
            first_seen[key],
        ),
    )

    return [
        best_hits[key]
        for key in ordered_keys[:request.top_k]
    ]
