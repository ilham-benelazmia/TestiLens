
"""
G4.4 - Person-based retrieval for TestiLens.

Filters RAG passages using the person identifier stored
in DocumentChunk.metadata["id_personne"].
"""

from __future__ import annotations

from collections.abc import Iterable

from src.rag.schemas import RetrievalRequest, VectorSearchHit


def search_by_person(
    hits: Iterable[VectorSearchHit],
    request: RetrievalRequest,
    id_personne: str,
) -> list[VectorSearchHit]:
    """
    Return passages associated with a specific person.

    Enforces dossier isolation, optional interview filtering
    and the minimum similarity threshold.

    The original hits and similarity scores are preserved.
    """

    if not isinstance(request, RetrievalRequest):
        raise TypeError("request must be a RetrievalRequest.")

    if not isinstance(id_personne, str) or not id_personne.strip():
        raise ValueError("id_personne must be a non-empty string.")

    results: list[VectorSearchHit] = []
    seen: set[tuple[str, str, str, str]] = set()

    for hit in hits:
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

        # Apply the minimum semantic similarity.
        if hit.similarity < request.min_similarity:
            continue

        metadata_person = chunk.metadata.get("id_personne")

        # Support a single ID or a collection of IDs.
        if isinstance(metadata_person, str):
            matches = metadata_person == id_personne

        elif isinstance(metadata_person, (list, tuple, set, frozenset)):
            matches = id_personne in metadata_person

        else:
            matches = False

        if not matches:
            continue

        key = (
            chunk.id_dossier,
            chunk.id_entretien,
            chunk.id_passage,
            chunk.chunk_id,
        )

        if key in seen:
            continue

        seen.add(key)
        results.append(hit)

    return results
