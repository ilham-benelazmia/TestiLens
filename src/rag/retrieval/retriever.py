
"""
G4 - Adaptive Retriever for TestiLens.

Coordinates query embeddings, vector search and adaptive ranking.
Independent from any concrete vector database implementation.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from math import isfinite
from numbers import Real
from typing import Protocol

from src.rag.schemas import RetrievalRequest, VectorSearchHit
from src.rag.retrieval.ranking import RankingConfig, rank_hits


class RetrievalError(RuntimeError):
    """Raised when query retrieval cannot be completed."""


class EmbeddingService(Protocol):
    """Contract expected from Ilham's embedding service."""

    def embed_query(self, text: str) -> Iterable[float]:
        """Convert a text query into a numeric embedding."""
        ...


class VectorStore(Protocol):
    """Contract expected from Ilham's vector store."""

    def search(
        self,
        query_embedding: tuple[float, ...],
        *,
        top_k: int,
        filters: Mapping[str, str] | None = None,
    ) -> Iterable[VectorSearchHit]:
        """
        Return candidate chunks with similarity scores in [0, 1].

        A higher similarity score must indicate a better match.
        """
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

    Processing:
    1. Validate the request.
    2. Generate the query embedding.
    3. Build metadata filters.
    4. Retrieve vector candidates.
    5. Apply adaptive ranking.
    6. Return traceable search results.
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

        self.config = config or RetrieverConfig()
        self.ranking_config = ranking_config or RankingConfig()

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
        """Build metadata filters from the retrieval request."""

        filters = {}

        if request.id_dossier is not None:
            filters["id_dossier"] = request.id_dossier

        if request.id_entretien is not None:
            filters["id_entretien"] = request.id_entretien

        return filters

    def _candidate_count(
        self,
        request: RetrievalRequest,
    ) -> int:
        """
        Retrieve extra candidates before final ranking.

        Never request fewer candidates than the desired top_k.
        """

        multiplied = (
            request.top_k * self.config.candidate_multiplier
        )

        return max(
            request.top_k,
            min(multiplied, self.config.max_candidate_k),
        )

    def retrieve(
        self,
        request: RetrievalRequest,
    ) -> list[VectorSearchHit]:
        """Execute the complete retrieval pipeline."""

        if not isinstance(request, RetrievalRequest):
            raise TypeError(
                "request must be a RetrievalRequest."
            )

        # 1. Generate the query embedding.
        try:
            raw_embedding = (
                self.embedding_service.embed_query(request.query)
            )

        except Exception as exc:
            raise RetrievalError(
                "Failed to generate the query embedding."
            ) from exc

        query_embedding = self._validate_embedding(raw_embedding)

        # 2. Build filters.
        filters = self._build_filters(request)

        # 3. Retrieve candidate chunks.
        candidate_k = self._candidate_count(request)

        try:
            candidates = self.vector_store.search(
                query_embedding,
                top_k=candidate_k,
                filters=filters or None,
            )

        except Exception as exc:
            raise RetrievalError(
                "Vector search failed."
            ) from exc

        # 4. Apply filters, deduplication, threshold and ranking.
        results = rank_hits(
            candidates,
            request,
            self.ranking_config,
        )

        # 5. Return traceable chunks with their original scores.
        return results
