
"""
G4.3 - Graph-based retrieval for TestiLens.

Maps graph passage identifiers returned by G5 to existing RAG chunks.
Does not modify the graph or the vector index.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from src.rag.schemas import RetrievalRequest, VectorSearchHit


def search_by_graph(
    hits: Iterable[VectorSearchHit],
    request: RetrievalRequest,
    graph_data: Mapping[str, object],
) -> list[VectorSearchHit]:
    """
    Select RAG chunks referenced by the G5 graph consultation.

    Expected graph_data structure:
        {
            "passages": [
                {"id_passage": "...", "doublon": False}
            ],
            "evenements": [
                {"id_passage": "..."}
            ]
        }

    The original VectorSearchHit objects and similarity scores are preserved.
    """

    if not isinstance(request, RetrievalRequest):
        raise TypeError("request must be a RetrievalRequest.")

    if not isinstance(graph_data, Mapping):
        raise TypeError("graph_data must be a mapping.")

    passages = graph_data.get("passages", [])
    evenements = graph_data.get("evenements", [])

    if not isinstance(passages, Iterable) or isinstance(passages, (str, bytes, Mapping)):
        raise TypeError("graph_data['passages'] must be iterable.")

    if not isinstance(evenements, Iterable) or isinstance(evenements, (str, bytes, Mapping)):
        raise TypeError("graph_data['evenements'] must be iterable.")

    # Keep only passage IDs belonging to non-duplicate graph passages.
    eligible_ids: set[str] = set()

    for passage in passages:
        if not isinstance(passage, Mapping):
            continue

        passage_id = passage.get("id_passage")
        is_duplicate = passage.get("doublon", False)

        if not isinstance(passage_id, str) or not passage_id.strip():
            continue

        if is_duplicate is True:
            continue

        eligible_ids.add(passage_id)

    # Events can reference passages even if the passage list is incomplete.
    # An event reference is accepted only when its passage is not explicitly
    # marked as a duplicate in the passage records.
    known_duplicate_ids = {
        passage.get("id_passage")
        for passage in passages
        if isinstance(passage, Mapping)
        and passage.get("doublon") is True
        and isinstance(passage.get("id_passage"), str)
    }

    for event in evenements:
        if not isinstance(event, Mapping):
            continue

        passage_id = event.get("id_passage")

        if (
            isinstance(passage_id, str)
            and passage_id.strip()
            and passage_id not in known_duplicate_ids
        ):
            eligible_ids.add(passage_id)

    if not eligible_ids:
        return []

    results: list[tuple[float, int, VectorSearchHit]] = []
    seen: set[str] = set()

    for position, hit in enumerate(hits):
        if not isinstance(hit, VectorSearchHit):
            raise TypeError("hits must contain VectorSearchHit objects.")

        chunk = hit.chunk

        if chunk.id_dossier != request.id_dossier:
            continue

        if (
            request.id_entretien is not None
            and chunk.id_entretien != request.id_entretien
        ):
            continue

        if chunk.id_passage not in eligible_ids:
            continue

        if chunk.chunk_id in seen:
            continue

        seen.add(chunk.chunk_id)
        results.append((hit.similarity, position, hit))

    results.sort(key=lambda item: (-item[0], item[1]))

    return [item[2] for item in results]
