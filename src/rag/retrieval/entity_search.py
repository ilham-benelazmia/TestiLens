
"""
G4.3 - Entity-based retrieval for TestiLens.

Searches for requested entities in retrieved RAG passages.
Preserves original similarity scores and source traceability.
"""

from __future__ import annotations

import unicodedata
from collections.abc import Iterable

from src.rag.schemas import RetrievalRequest, VectorSearchHit


ENTITY_FIELDS = (
    "id_personne",
    "personne",
    "role",
    "question",
)


def _normalize(value: str) -> str:
    """Normalize text for case- and accent-insensitive matching."""

    value = unicodedata.normalize("NFKD", value.casefold())

    return "".join(
        char
        for char in value
        if not unicodedata.combining(char)
    ).strip()


def search_by_entities(
    hits: Iterable[VectorSearchHit],
    request: RetrievalRequest,
    entities: Iterable[str],
) -> list[VectorSearchHit]:
    """
    Filter retrieved passages according to requested entities.

    Processing:
    1. Validate the retrieval request and entities.
    2. Normalize entities (case and accents).
    3. Enforce mandatory dossier isolation.
    4. Apply optional interview filtering.
    5. Search in passage text and entity metadata.
    6. Rank by number of matched entities, then similarity.
    7. Preserve original VectorSearchHit objects and scores.
    """

    if not isinstance(request, RetrievalRequest):
        raise TypeError(
            "request must be a RetrievalRequest."
        )

    if isinstance(entities, (str, bytes)):
        raise TypeError(
            "entities must be an iterable of strings, not a string."
        )

    try:
        entity_values = list(entities)
    except TypeError as exc:
        raise TypeError(
            "entities must be iterable."
        ) from exc

    normalized_entities: list[str] = []

    for entity in entity_values:
        if not isinstance(entity, str):
            raise TypeError(
                "Each entity must be a string."
            )

        normalized = _normalize(entity)

        if normalized and normalized not in normalized_entities:
            normalized_entities.append(normalized)

    if not normalized_entities:
        return []

    results: list[
        tuple[int, float, int, VectorSearchHit]
    ] = []

    seen: set[tuple[str, str, str, str]] = set()

    for position, hit in enumerate(hits):

        if not isinstance(hit, VectorSearchHit):
            raise TypeError(
                "hits must contain VectorSearchHit instances."
            )

        chunk = hit.chunk

        # Mandatory dossier isolation.
        if chunk.id_dossier != request.id_dossier:
            continue

        # Optional interview filtering.
        if (
            request.id_entretien is not None
            and chunk.id_entretien != request.id_entretien
        ):
            continue

        # Avoid duplicate source chunks.
        key = (
            chunk.id_dossier,
            chunk.id_entretien,
            chunk.id_passage,
            chunk.chunk_id,
        )

        if key in seen:
            continue

        metadata = chunk.metadata

        searchable_parts = [chunk.text]

        searchable_parts.extend(
            str(metadata[field])
            for field in ENTITY_FIELDS
            if metadata.get(field) is not None
        )

        searchable_text = _normalize(
            " ".join(searchable_parts)
        )

        matched = sum(
            1
            for entity in normalized_entities
            if entity in searchable_text
        )

        if matched > 0:
            seen.add(key)

            results.append(
                (
                    matched,
                    hit.similarity,
                    position,
                    hit,
                )
            )

    # More matched entities first, then higher similarity.
    # Original similarity values are never modified.
    results.sort(
        key=lambda item: (
            -item[0],
            -item[1],
            item[2],
        )
    )

    return [
        item[3]
        for item in results
    ]
