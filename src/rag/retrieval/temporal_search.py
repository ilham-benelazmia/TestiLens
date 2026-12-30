
"""G4.3 - Recherche temporelle dans les passages récupérés."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from src.rag.schemas import RetrievalRequest, VectorSearchHit
from src.graph.temporal_manager import TemporalManager


TEMPORAL_FIELDS = (
    "date",
    "date_evenement",
    "date_faits",
    "date_entretien",
    "date_citee",
    "heure",
    "heure_evenement",
    "expression_temporelle",
)


def search_by_time(
    hits: Iterable[VectorSearchHit],
    request: RetrievalRequest,
    temporal_query: str,
    temporal_manager: TemporalManager | None = None,
) -> list[VectorSearchHit]:
    """Recherche les passages correspondant à une information temporelle.

    Les valeurs temporelles sont comparées sans inventer ni compléter
    des dates partielles. La similarité originale est conservée.
    """

    if not isinstance(request, RetrievalRequest):
        raise TypeError("request must be a RetrievalRequest.")

    if not isinstance(temporal_query, str):
        raise TypeError("temporal_query must be a string.")

    query = temporal_query.strip().casefold()

    if not query:
        return []

    manager = temporal_manager or TemporalManager()

    expressions = manager.detecter_expressions_relatives(temporal_query)
    normalized_expressions = {
        expression.casefold() for expression in expressions
    }

    results = []
    seen = set()

    for position, hit in enumerate(hits):
        if not isinstance(hit, VectorSearchHit):
            raise TypeError("hits must contain VectorSearchHit instances.")

        chunk = hit.chunk

        if chunk.id_dossier != request.id_dossier:
            continue

        if (
            request.id_entretien is not None
            and chunk.id_entretien != request.id_entretien
        ):
            continue

        if chunk.chunk_id in seen:
            continue

        metadata = chunk.metadata

        temporal_values: list[str] = []

        for field in TEMPORAL_FIELDS:
            value: Any = metadata.get(field)

            if isinstance(value, str):
                temporal_values.append(value)
            elif isinstance(value, (list, tuple)):
                temporal_values.extend(
                    item for item in value if isinstance(item, str)
                )

        searchable_text = " ".join(
            [chunk.text, *temporal_values]
        ).casefold()

        direct_match = query in searchable_text

        relative_match = any(
            expression in searchable_text
            for expression in normalized_expressions
        )

        if direct_match or relative_match:
            seen.add(chunk.chunk_id)
            results.append((hit.similarity, position, hit))

    results.sort(key=lambda item: (-item[0], item[1]))

    return [item[2] for item in results]
