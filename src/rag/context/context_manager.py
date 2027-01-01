
"""
G4 - Context Manager for TestiLens.

Builds a traceable, deduplicated and token-bounded context
from retrieved chunks and conversational session memory.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from math import ceil

from src.rag.schemas import VectorSearchHit
from src.rag.memory.memory_manager import MemoryManager


class ContextError(RuntimeError):
    """Raised when context construction fails."""


@dataclass(frozen=True, slots=True)
class ContextConfig:
    """Configuration of context construction."""

    max_tokens: int = 4000
    max_memory_items: int = 10
    include_source_metadata: bool = True

    def __post_init__(self) -> None:
        if type(self.max_tokens) is not int or self.max_tokens <= 0:
            raise ValueError("max_tokens must be a positive integer.")

        if (
            type(self.max_memory_items) is not int
            or self.max_memory_items < 0
        ):
            raise ValueError(
                "max_memory_items must be a non-negative integer."
            )

        if type(self.include_source_metadata) is not bool:
            raise TypeError(
                "include_source_metadata must be a boolean."
            )


@dataclass(frozen=True, slots=True)
class ContextResult:
    """Final context and its source traceability."""

    text: str
    hits: tuple[VectorSearchHit, ...]
    token_count: int

    @property
    def is_empty(self) -> bool:
        return not self.hits

    @property
    def sources(self) -> tuple[tuple[str, str, str, str], ...]:
        """Return unique source identifiers."""

        return tuple(
            (
                hit.chunk.id_dossier,
                hit.chunk.id_entretien,
                hit.chunk.id_passage,
                hit.chunk.chunk_id,
            )
            for hit in self.hits
        )


class ContextManager:
    """
    Assemble a bounded context from retrieval and session memory.

    Current retrieval results have priority over remembered results.
    Duplicate chunks are included only once.
    Source identifiers are preserved for traceability.
    """

    def __init__(
        self,
        memory_manager: MemoryManager,
        *,
        config: ContextConfig | None = None,
        token_counter: Callable[[str], int] | None = None,
    ) -> None:

        if not isinstance(memory_manager, MemoryManager):
            raise TypeError(
                "memory_manager must be a MemoryManager."
            )

        if config is None:
            config = ContextConfig()

        if not isinstance(config, ContextConfig):
            raise TypeError("config must be a ContextConfig.")

        if token_counter is not None and not callable(token_counter):
            raise TypeError(
                "token_counter must be callable or None."
            )

        self.memory_manager = memory_manager
        self.config = config
        self.token_counter = (
            token_counter or self._estimate_tokens
        )

    @staticmethod
    def _estimate_tokens(text: str) -> int:
        """
        Approximate token count.

        Production applications should inject the actual LLM tokenizer.
        """

        if not text:
            return 0

        return ceil(len(text) / 4)

    @staticmethod
    def _validate_session_id(session_id: str) -> None:
        if (
            not isinstance(session_id, str)
            or not session_id.strip()
        ):
            raise ValueError(
                "session_id must be a non-empty string."
            )

    def _count_tokens(self, text: str) -> int:
        try:
            count = self.token_counter(text)

        except Exception as exc:
            raise ContextError(
                "Token counting failed."
            ) from exc

        if type(count) is not int or count < 0:
            raise ContextError(
                "token_counter must return a non-negative integer."
            )

        return count

    @staticmethod
    def _validate_hits(
        hits: Iterable[VectorSearchHit],
    ) -> list[VectorSearchHit]:

        if isinstance(hits, (str, bytes)):
            raise TypeError(
                "hits must be an iterable of VectorSearchHit."
            )

        try:
            results = list(hits)

        except TypeError as exc:
            raise TypeError(
                "hits must be iterable."
            ) from exc

        if any(
            not isinstance(hit, VectorSearchHit)
            for hit in results
        ):
            raise TypeError(
                "Every item must be a VectorSearchHit."
            )

        return results

    @staticmethod
    def _make_key(
        hit: VectorSearchHit,
    ) -> tuple[str, str, str, str]:

        chunk = hit.chunk

        return (
            chunk.id_dossier,
            chunk.id_entretien,
            chunk.id_passage,
            chunk.chunk_id,
        )

    def _format_hit(
        self,
        hit: VectorSearchHit,
    ) -> str:

        chunk = hit.chunk

        if self.config.include_source_metadata:
            # Witnesses say "je": without their name the LLM cannot tell who speaks.
            nom = chunk.metadata.get("personne")
            role = chunk.metadata.get("role")
            speaker = ""

            if nom:
                speaker = f"Témoin: {nom}" + (f" ({role})" if role else "") + " | "

            header = (
                f"[{speaker}Dossier: {chunk.id_dossier} | "
                f"Entretien: {chunk.id_entretien} | "
                f"Passage: {chunk.id_passage} | "
                f"Chunk: {chunk.chunk_id} | "
                f"Score: {hit.similarity:.4f} | "
                f"Offsets: {chunk.source_start}-{chunk.source_end}]"
            )

            return f"{header}\n{chunk.text}"

        return chunk.text

    def build_context(
        self,
        session_id: str,
        retrieved_hits: Iterable[VectorSearchHit],
    ) -> ContextResult:
        """
        Build a context within the configured token budget.

        Processing:
        1. Validate retrieved chunks.
        2. Store current results in session memory.
        3. Retrieve remembered evidence.
        4. Deduplicate chunks.
        5. Respect the token budget.
        """

        self._validate_session_id(session_id)

        retrieved = self._validate_hits(retrieved_hits)

        try:
            self.memory_manager.remember(
                session_id,
                retrieved,
            )

            if self.config.max_memory_items > 0:
                remembered = self.memory_manager.get(
                    session_id,
                    limit=self.config.max_memory_items,
                )
            else:
                remembered = []

        except Exception as exc:
            raise ContextError(
                "Failed to access conversational memory."
            ) from exc

        # Current retrieval results always have priority.
        candidates = retrieved + remembered

        unique_candidates = []
        seen = set()

        for hit in candidates:
            key = self._make_key(hit)

            if key in seen:
                continue

            seen.add(key)
            unique_candidates.append(hit)

        selected = []
        formatted_blocks = []

        for hit in unique_candidates:

            block = self._format_hit(hit)

            candidate_blocks = formatted_blocks + [block]

            candidate_text = "\n\n".join(
                candidate_blocks
            )

            candidate_tokens = self._count_tokens(
                candidate_text
            )

            if candidate_tokens > self.config.max_tokens:
                continue

            selected.append(hit)
            formatted_blocks.append(block)

        final_text = "\n\n".join(formatted_blocks)

        final_tokens = self._count_tokens(final_text)

        return ContextResult(
            text=final_text,
            hits=tuple(selected),
            token_count=final_tokens,
        )
