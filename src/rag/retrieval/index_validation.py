
"""
G4.4 - Validate whether a retrieval index is up to date.

This module only reads the vector store.
It never modifies or rebuilds the index.
"""

from collections.abc import Mapping
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class IndexValidationResult:
    is_current: bool
    missing_chunk_ids: tuple[str, ...]
    extra_chunk_ids: tuple[str, ...]
    changed_chunk_ids: tuple[str, ...]
    model_mismatch: bool
    dimension_mismatch: bool

    @property
    def is_stale(self) -> bool:
        return not self.is_current


def validate_index(
    store,
    expected_hashes: Mapping[str, str],
    *,
    expected_model: str | None = None,
    expected_dimension: int | None = None,
) -> IndexValidationResult:

    if not isinstance(expected_hashes, Mapping):
        raise TypeError("expected_hashes must be a mapping.")

    for chunk_id, fingerprint in expected_hashes.items():
        if not isinstance(chunk_id, str) or not chunk_id.strip():
            raise ValueError("Expected chunk IDs must be non-empty strings.")

        if not isinstance(fingerprint, str) or not fingerprint.strip():
            raise ValueError("Expected fingerprints must be non-empty strings.")

    if not callable(getattr(store, "chunk_ids", None)):
        raise TypeError("store must implement chunk_ids().")

    if not callable(getattr(store, "get_hash", None)):
        raise TypeError("store must implement get_hash().")

    actual_ids = set(store.chunk_ids())
    expected_ids = set(expected_hashes)

    missing = tuple(sorted(expected_ids - actual_ids))
    extra = tuple(sorted(actual_ids - expected_ids))

    changed = tuple(sorted(
        chunk_id
        for chunk_id in expected_ids & actual_ids
        if store.get_hash(chunk_id) != expected_hashes[chunk_id]
    ))

    model_mismatch = (
        expected_model is not None
        and getattr(store, "model_name", None) != expected_model
    )

    dimension_mismatch = (
        expected_dimension is not None
        and getattr(store, "dimension", None) != expected_dimension
    )

    is_current = not (
        missing
        or extra
        or changed
        or model_mismatch
        or dimension_mismatch
    )

    return IndexValidationResult(
        is_current=is_current,
        missing_chunk_ids=missing,
        extra_chunk_ids=extra,
        changed_chunk_ids=changed,
        model_mismatch=model_mismatch,
        dimension_mismatch=dimension_mismatch,
    )
