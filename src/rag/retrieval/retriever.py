
"""
G4 - Adaptive Retriever for TestiLens.

Coordinates semantic, entity, temporal, graph and person-based
retrieval while preserving dossier isolation and source traceability.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from math import isfinite
from numbers import Real
from typing import Protocol

from src.rag.schemas import RetrievalRequest, VectorSearchHit

from src.rag.retrieval.ranking import RankingConfig, rank_hits
from src.rag.retrieval.entity_search import search_by_entities
from src.rag.retrieval.temporal_search import search_by_time
from src.rag.retrieval.graph_search import search_by_graph
from src.rag.retrieval.person_search import search_by_person
from src.rag.retrieval.hybrid_fusion import fuse_results


class RetrievalError(RuntimeError):
    """Raised when query retrieval cannot be completed."""


class EmbeddingService(Protocol):
    """Contract expected from the embedding service."""

    def embed_query(self, text: str) -> Iterable[float]:
        """Convert a text query into a numeric embedding."""
        ...


class VectorStore(Protocol):
    """Contract expected from the vector store."""

    def search(
        self,
        query_embedding: tuple[float, ...],
        *,
        top_k: int,
        filters: Mapping[str, str] | None = None,
    ) -> Iterable[VectorSearchHit]:
        """Return candidate chunks with similarity scores in [0, 1]."""
        ...


@dataclass(frozen=True, slots=True)
class RetrieverConfig:
    """Configuration of candidate retrieval."""

    candidate_multiplier: int = 3
    max_candidate_k: int = 100

    def __post_init__(self) -> None:
        if (
            type(self.candidate_multiplier) is not int
            or self.candidate_multiplier < 1
        ):
            raise ValueError(
                "candidate_multiplier must be a positive integer."
            )

        if (
            type(self.max_candidate_k) is not int
            or self.max_candidate_k < 1
        ):
            raise ValueError(
                "max_candidate_k must be a positive integer."
            )


class AdaptiveRetriever:
    """
    Retrieve relevant source chunks for a user question.

    Optional retrieval strategies:
    - Entity-based retrieval.
    - Temporal retrieval.
    - Graph-based retrieval.
    - Person-based filtering.

    Semantic retrieval remains the initial candidate source.
    """

    def __init__(
        self,
        embedding_service: EmbeddingService,
        vector_store: VectorStore,
        *,
        config: RetrieverConfig | None = None,
        ranking_config: RankingConfig | None = None,
    ) -> None:

        if not callable(
            getattr(embedding_service, "embed_query", None)
        ):
            raise TypeError(
                "embedding_service must implement embed_query()."
            )

        if not callable(
            getattr(vector_store, "search", None)
        ):
            raise TypeError(
                "vector_store must implement search()."
            )

        self.embedding_service = embedding_service
        self.vector_store = vector_store

        self.config = (
            RetrieverConfig() if config is None else config
        )

        self.ranking_config = (
            RankingConfig() if ranking_config is None
            else ranking_config
        )

        if not isinstance(self.config, RetrieverConfig):
            raise TypeError("config must be a RetrieverConfig.")

        if not isinstance(self.ranking_config, RankingConfig):
            raise TypeError(
                "ranking_config must be a RankingConfig."
            )

    @staticmethod
    def _validate_embedding(raw_embedding) -> tuple[float, ...]:
        """Validate and normalize the query embedding."""

        if isinstance(raw_embedding, (str, bytes)):
            raise RetrievalError(
                "The query embedding must be a numeric iterable."
            )

        try:
            values = tuple(raw_embedding)
        except TypeError as exc:
            raise RetrievalError(
                "The query embedding must be iterable."
            ) from exc

        if not values:
            raise RetrievalError(
                "The query embedding cannot be empty."
            )

        normalized = []

        for value in values:
            if (
                isinstance(value, bool)
                or not isinstance(value, Real)
            ):
                raise RetrievalError(
                    "The query embedding contains a non-numeric value."
                )

            number = float(value)

            if not isfinite(number):
                raise RetrievalError(
                    "The query embedding contains a non-finite value."
                )

            normalized.append(number)

        return tuple(normalized)

    @staticmethod
    def _build_filters(
        request: RetrievalRequest,
    ) -> dict[str, str]:
        """Build mandatory dossier and optional interview filters."""

        if not isinstance(request, RetrievalRequest):
            raise TypeError(
                "request must be a RetrievalRequest."
            )

        filters = {
            "id_dossier": request.id_dossier,
        }

        if request.id_entretien is not None:
            filters["id_entretien"] = request.id_entretien

        return filters

    def _candidate_count(
        self,
        request: RetrievalRequest,
    ) -> int:
        """Retrieve extra candidates before final ranking."""

        multiplied = (
            request.top_k * self.config.candidate_multiplier
        )

        return max(
            request.top_k,
            min(multiplied, self.config.max_candidate_k),
        )

    @staticmethod
    def _validate_candidates(
        candidates: Iterable[VectorSearchHit],
    ) -> list[VectorSearchHit]:
        """Materialize and validate semantic candidates."""

        if isinstance(candidates, (str, bytes)):
            raise TypeError(
                "Vector search must return an iterable of hits."
            )

        try:
            results = list(candidates)
        except TypeError as exc:
            raise TypeError(
                "Vector search must return an iterable of hits."
            ) from exc

        if any(
            not isinstance(hit, VectorSearchHit)
            for hit in results
        ):
            raise TypeError(
                "Vector search returned an invalid result."
            )

        return results

    def retrieve(
        self,
        request: RetrievalRequest,
        *,
        entities: Iterable[str] | None = None,
        temporal_query: str | None = None,
        graph_data: Mapping[str, object] | None = None,
        id_personne: str | None = None,
        rrf_k: int = 60,
        weights: Mapping[str, float] | None = None,
    ) -> list[VectorSearchHit]:
        """
        Execute semantic retrieval and optional adaptive strategies.

        When no optional strategy is supplied, the original semantic
        ranking behavior is preserved.
        """

        if not isinstance(request, RetrievalRequest):
            raise TypeError(
                "request must be a RetrievalRequest."
            )

        # Validate optional parameters before retrieval.
        if entities is not None:
            if isinstance(entities, (str, bytes)):
                raise TypeError(
                    "entities must be an iterable of entity strings."
                )
            entities = tuple(entities)

        if temporal_query is not None:
            if (
                not isinstance(temporal_query, str)
                or not temporal_query.strip()
            ):
                raise ValueError(
                    "temporal_query must be a non-empty string."
                )

        if graph_data is not None and not isinstance(
            graph_data, Mapping
        ):
            raise TypeError("graph_data must be a mapping.")

        if id_personne is not None:
            if (
                not isinstance(id_personne, str)
                or not id_personne.strip()
            ):
                raise ValueError(
                    "id_personne must be a non-empty string."
                )

        # 1. Generate query embedding.
        try:
            raw_embedding = (
                self.embedding_service.embed_query(request.query)
            )
        except Exception as exc:
            raise RetrievalError(
                "Failed to generate the query embedding."
            ) from exc

        query_embedding = self._validate_embedding(raw_embedding)

        # 2. Build mandatory dossier and optional interview filters.
        filters = self._build_filters(request)

        # Filter by person before the selection, or their passages could be missed.
        if id_personne is not None:
            filters["id_personne"] = id_personne

        # 3. Retrieve semantic candidates.
        candidate_k = self._candidate_count(request)

        try:
            raw_candidates = self.vector_store.search(
                query_embedding,
                top_k=candidate_k,
                filters=filters,
            )
        except Exception as exc:
            raise RetrievalError(
                "Vector search failed."
            ) from exc

        candidates = self._validate_candidates(raw_candidates)

        # 4. Preserve the original semantic-only behavior.
        adaptive_enabled = any(
            value is not None
            for value in (
                entities,
                temporal_query,
                graph_data,
            )
        )

        if not adaptive_enabled:
            results = rank_hits(
                candidates,
                request,
                self.ranking_config,
            )

            if id_personne is not None:
                results = search_by_person(
                    results,
                    request,
                    id_personne,
                )

            return results

        # 5. Rank the complete semantic candidate pool.
        # Use a larger internal top_k so fusion does not lose candidates.
        from dataclasses import replace

        expanded_request = replace(
            request,
            top_k=max(len(candidates), request.top_k),
        )

        semantic_hits = rank_hits(
            candidates,
            expanded_request,
            self.ranking_config,
        )

        # 6. Run optional retrieval strategies.
        entity_hits = []
        temporal_hits = []
        graph_hits = []

        if entities is not None:
            entity_hits = search_by_entities(
                semantic_hits,
                request,
                entities,
            )

        if temporal_query is not None:
            temporal_hits = search_by_time(
                semantic_hits,
                request,
                temporal_query,
            )

        if graph_data is not None:
            graph_hits = search_by_graph(
                semantic_hits,
                request,
                graph_data,
            )

        # 7. Fuse the semantic and adaptive result lists.
        results = fuse_results(
            request,
            semantic_hits=semantic_hits,
            entity_hits=entity_hits,
            temporal_hits=temporal_hits,
            graph_hits=graph_hits,
            rrf_k=rrf_k,
            weights=weights,
        )

        # 8. Apply optional person restriction.
        if id_personne is not None:
            results = search_by_person(
                results,
                request,
                id_personne,
            )

        # 9. Apply final ranking and diversity constraints.
        return rank_hits(
            results,
            request,
            self.ranking_config,
        )
