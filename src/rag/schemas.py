
"""
G4 - Shared data contracts for TestiLens RAG.

These schemas define the interface between:
- Data ingestion and vector indexing (Ilham)
- Adaptive retrieval and memory (Sara)
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from math import isfinite
from typing import Any


# Lowest similarity a passage must reach to support an answer (used by RAGPipeline).
# Measured for bge-m3 only, with scripts/evaluate_threshold.py. Another embedding
# model has another score scale and needs its own value.
DEFAULT_MIN_SIMILARITY = 0.45


@dataclass(frozen=True, slots=True)
class DocumentChunk:
    """
    A searchable text fragment originating from a G3 source passage.

    Traceability:
    - source_start/source_end correspond to G3 debut/fin.
    - These offsets refer to the original transcription.
    - chunk_index identifies a fragment within its source passage.
    """

    chunk_id: str
    text: str

    id_dossier: str
    id_entretien: str
    id_passage: str

    source_start: int
    source_end: int

    chunk_index: int = 0

    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Validate the chunk and its source references."""

        required_strings = {
            "chunk_id": self.chunk_id,
            "text": self.text,
            "id_dossier": self.id_dossier,
            "id_entretien": self.id_entretien,
            "id_passage": self.id_passage,
        }

        for name, value in required_strings.items():
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string.")

        if type(self.source_start) is not int:
            raise TypeError("source_start must be an integer.")

        if type(self.source_end) is not int:
            raise TypeError("source_end must be an integer.")

        if self.source_start < 0:
            raise ValueError("source_start cannot be negative.")

        if self.source_end <= self.source_start:
            raise ValueError("source_end must be greater than source_start.")

        if type(self.chunk_index) is not int or self.chunk_index < 0:
            raise ValueError("chunk_index must be a non-negative integer.")

        if not isinstance(self.metadata, Mapping):
            raise TypeError("metadata must be a mapping.")


@dataclass(frozen=True, slots=True)
class RetrievalRequest:
    """Parameters defining a retrieval request."""

    query: str
    id_dossier: str
    top_k: int = 5
    min_similarity: float = 0.0
    id_entretien: str | None = None

    def __post_init__(self) -> None:
        """Validate the retrieval request."""

        if not isinstance(self.query, str) or not self.query.strip():
            raise ValueError("query cannot be empty.")

        if not isinstance(self.id_dossier, str) or not self.id_dossier.strip():
            raise ValueError("id_dossier must be a non-empty string.")

        if type(self.top_k) is not int or self.top_k <= 0:
            raise ValueError("top_k must be a positive integer.")

        if (
            isinstance(self.min_similarity, bool)
            or not isinstance(self.min_similarity, (int, float))
            or not isfinite(self.min_similarity)
            or not 0.0 <= self.min_similarity <= 1.0
        ):
            raise ValueError("min_similarity must be between 0 and 1.")

        if self.id_entretien is not None and (
            not isinstance(self.id_entretien, str)
            or not self.id_entretien.strip()
        ):
            raise ValueError("id_entretien must be a non-empty string.")


@dataclass(frozen=True, slots=True)
class VectorSearchHit:
    """
    Result returned by the vector store.

    similarity is normalized between 0 and 1:
    1.0 = highest similarity.
    0.0 = lowest similarity.
    """

    chunk: DocumentChunk
    similarity: float

    def __post_init__(self) -> None:
        """Validate the vector search result."""

        if not isinstance(self.chunk, DocumentChunk):
            raise TypeError("chunk must be a DocumentChunk.")

        if (
            isinstance(self.similarity, bool)
            or not isinstance(self.similarity, (int, float))
            or not isfinite(self.similarity)
            or not 0.0 <= self.similarity <= 1.0
        ):
            raise ValueError("similarity must be between 0 and 1.")
