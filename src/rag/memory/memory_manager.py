
"""
G4 - Adaptive Session Memory Manager for TestiLens.

Stores and manages retrieved source chunks independently
for each conversation session.

Memory is temporary and kept in process RAM.
No source text is persisted by this module.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Iterable
from dataclasses import dataclass
from math import isfinite
from numbers import Real
from time import monotonic
from typing import Callable

from src.rag.schemas import VectorSearchHit


@dataclass(frozen=True, slots=True)
class MemoryConfig:
    """Configuration of session memory."""

    max_items_per_session: int = 50
    ttl_seconds: float | None = 3600.0

    def __post_init__(self) -> None:
        if (
            type(self.max_items_per_session) is not int
            or self.max_items_per_session <= 0
        ):
            raise ValueError(
                "max_items_per_session must be a positive integer."
            )

        if self.ttl_seconds is not None:
            if (
                isinstance(self.ttl_seconds, bool)
                or not isinstance(self.ttl_seconds, Real)
                or not isfinite(self.ttl_seconds)
                or self.ttl_seconds <= 0
            ):
                raise ValueError(
                    "ttl_seconds must be a positive finite number or None."
                )


@dataclass(frozen=True, slots=True)
class _MemoryRecord:
    """Internal record used to manage a retrieved source chunk."""

    hit: VectorSearchHit
    stored_at: float
    last_accessed_at: float


MemoryKey = tuple[str, str, str, str]


class MemoryManager:
    """
    Manage retrieved evidence independently for each session.

    Features:
    - Session isolation.
    - Duplicate prevention.
    - Highest-score preservation.
    - Optional expiration using an inactivity TTL.
    - Least-recently-used eviction when capacity is reached.
    - Dossier and interview filtering.
    - Preservation of source identifiers and scores.
    """

    def __init__(
        self,
        config: MemoryConfig | None = None,
        *,
        clock: Callable[[], float] = monotonic,
    ) -> None:

        if config is None:
            config = MemoryConfig()

        if not isinstance(config, MemoryConfig):
            raise TypeError("config must be a MemoryConfig.")

        if not callable(clock):
            raise TypeError("clock must be callable.")

        self.config = config
        self._clock = clock

        self._sessions: dict[
            str,
            OrderedDict[MemoryKey, _MemoryRecord],
        ] = {}

    @staticmethod
    def _validate_session_id(session_id: str) -> None:
        if (
            not isinstance(session_id, str)
            or not session_id.strip()
        ):
            raise ValueError(
                "session_id must be a non-empty string."
            )

    @staticmethod
    def _validate_optional_filter(
        name: str,
        value: str | None,
    ) -> None:

        if value is not None:
            if (
                not isinstance(value, str)
                or not value.strip()
            ):
                raise ValueError(
                    f"{name} must be a non-empty string or None."
                )

    def _now(self) -> float:
        """Get a validated monotonic timestamp."""

        value = self._clock()

        if (
            isinstance(value, bool)
            or not isinstance(value, Real)
            or not isfinite(value)
        ):
            raise ValueError(
                "The memory clock must return a finite number."
            )

        return float(value)

    @staticmethod
    def _make_key(hit: VectorSearchHit) -> MemoryKey:
        """Build a source-aware identity for a chunk."""

        chunk = hit.chunk

        return (
            chunk.id_dossier,
            chunk.id_entretien,
            chunk.id_passage,
            chunk.chunk_id,
        )

    def _prune_expired(
        self,
        session_id: str,
        now: float,
    ) -> None:
        """Remove records that exceeded the inactivity TTL."""

        session = self._sessions.get(session_id)

        if session is None:
            return

        ttl = self.config.ttl_seconds

        if ttl is not None:
            expired_keys = [
                key
                for key, record in session.items()
                if now - record.last_accessed_at >= ttl
            ]

            for key in expired_keys:
                del session[key]

        if not session:
            self._sessions.pop(session_id, None)

    def remember(
        self,
        session_id: str,
        hits: Iterable[VectorSearchHit],
    ) -> list[VectorSearchHit]:
        """
        Add retrieved results to a session.

        For duplicate chunks, retain the highest similarity score.
        Repeated access refreshes the inactivity expiration time.
        """

        self._validate_session_id(session_id)

        if isinstance(hits, (str, bytes)):
            raise TypeError(
                "hits must be an iterable of VectorSearchHit objects."
            )

        now = self._now()

        self._prune_expired(session_id, now)

        session = self._sessions.get(
            session_id,
            OrderedDict(),
        )

        for hit in hits:

            if not isinstance(hit, VectorSearchHit):
                raise TypeError(
                    "Every memory item must be a VectorSearchHit."
                )

            key = self._make_key(hit)

            previous = session.pop(key, None)

            if previous is None:
                selected_hit = hit
                stored_at = now

            else:
                selected_hit = (
                    hit
                    if hit.similarity > previous.hit.similarity
                    else previous.hit
                )

                stored_at = previous.stored_at

            session[key] = _MemoryRecord(
                hit=selected_hit,
                stored_at=stored_at,
                last_accessed_at=now,
            )

            # Evict the least recently used entry.
            while (
                len(session)
                > self.config.max_items_per_session
            ):
                session.popitem(last=False)

        if session:
            self._sessions[session_id] = session

        return self.get(session_id)

    def get(
        self,
        session_id: str,
        *,
        id_dossier: str | None = None,
        id_entretien: str | None = None,
        limit: int | None = None,
    ) -> list[VectorSearchHit]:
        """
        Retrieve remembered chunks for one session.

        Results are ordered by similarity, highest score first.
        Access refreshes the inactivity TTL.
        """

        self._validate_session_id(session_id)

        self._validate_optional_filter(
            "id_dossier",
            id_dossier,
        )

        self._validate_optional_filter(
            "id_entretien",
            id_entretien,
        )

        if limit is not None:
            if type(limit) is not int or limit <= 0:
                raise ValueError(
                    "limit must be a positive integer or None."
                )

        now = self._now()

        self._prune_expired(session_id, now)

        session = self._sessions.get(session_id)

        if session is None:
            return []

        matching_records = []

        for key, record in session.items():

            hit = record.hit
            chunk = hit.chunk

            if (
                id_dossier is not None
                and chunk.id_dossier != id_dossier
            ):
                continue

            if (
                id_entretien is not None
                and chunk.id_entretien != id_entretien
            ):
                continue

            matching_records.append((key, record))

        matching_records.sort(
            key=lambda item: (
                -item[1].hit.similarity,
                item[1].hit.chunk.id_dossier,
                item[1].hit.chunk.id_entretien,
                item[1].hit.chunk.id_passage,
                item[1].hit.chunk.chunk_index,
                item[1].hit.chunk.chunk_id,
            )
        )

        if limit is not None:
            matching_records = matching_records[:limit]

        results = []

        for key, record in matching_records:

            session[key] = _MemoryRecord(
                hit=record.hit,
                stored_at=record.stored_at,
                last_accessed_at=now,
            )

            session.move_to_end(key)
            results.append(record.hit)

        return results

    def clear_session(self, session_id: str) -> bool:
        """
        Clear one session.

        Returns True when a session existed, otherwise False.
        """

        self._validate_session_id(session_id)

        return self._sessions.pop(session_id, None) is not None

    def clear_all(self) -> int:
        """Clear every session and return the number of removed chunks."""

        removed = sum(
            len(session)
            for session in self._sessions.values()
        )

        self._sessions.clear()

        return removed

    def session_size(self, session_id: str) -> int:
        """Return the number of active chunks in one session."""

        self._validate_session_id(session_id)

        self._prune_expired(
            session_id,
            self._now(),
        )

        session = self._sessions.get(session_id)

        return len(session) if session is not None else 0
