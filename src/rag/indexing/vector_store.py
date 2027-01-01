"""G4 / Part 2 - Persistent vector store (numpy, brute-force cosine search).

The corpus is small (about 650 chunks), so an exact brute-force search is both fast
and simple. It implements the ``VectorStore`` contract of ``AdaptiveRetriever``:

    search(query_embedding, *, top_k, filters) -> list[VectorSearchHit]

Guarantees
* Metadata **pre-filtering**: ``id_dossier`` / ``id_entretien`` / ``id_personne`` filters are
  applied BEFORE ranking, so another dossier (or another person) can never crowd out the
  right one in the top-k.
* Scores are cosine similarities **clamped to [0, 1]** (``VectorSearchHit`` rejects
  anything else): ``max(0, cos)``. A negative cosine means "unrelated" and becomes 0.
* Deterministic ordering: ties are broken by ``chunk_id``.
* The model name and the vector dimension are stored with the index and checked on load
  and on every search.
* Saving is atomic at directory level (write to a temporary directory, then swap); if the
  swap itself fails, the previous index is put back.
* ``updated_at`` and ``max_chars`` tell when and how the index was built.

On-disk layout of an index directory::

    manifest.json    version, model_name, dimension, count, updated_at, max_chars
    vectors.npy      float32 matrix (count, dimension), L2-normalized, rows sorted by chunk_id
    chunks.jsonl     one DocumentChunk (+ content_hash) per line, same order as the rows
"""

from __future__ import annotations

import json
import shutil
from collections.abc import Iterable, Mapping
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from src.rag.schemas import DocumentChunk, VectorSearchHit

STORE_VERSION = 1
FILTER_FIELDS = ("id_dossier", "id_entretien", "id_passage", "id_personne")

_MANIFEST = "manifest.json"
_VECTORS = "vectors.npy"
_CHUNKS = "chunks.jsonl"


class VectorStoreError(RuntimeError):
    """Raised for an invalid, corrupted or incompatible index."""


def _filter_value(chunk: DocumentChunk, name: str):
    """Value of a filterable field; the person is stored in the chunk metadata."""

    if name == "id_personne":
        return chunk.metadata.get("id_personne")

    return getattr(chunk, name)


class NumpyVectorStore:
    """In-memory index with save/load; chunk_id is the unique key."""

    def __init__(self, model_name: str, dimension: int) -> None:
        if not isinstance(model_name, str) or not model_name.strip():
            raise ValueError("model_name must be a non-empty string.")

        if type(dimension) is not int or dimension <= 0:
            raise ValueError("dimension must be a positive integer.")

        self.model_name = model_name
        self.dimension = dimension

        # Set by save() / load(). max_chars is None for an index built before it was recorded.
        self.updated_at: str | None = None
        self.max_chars: int | None = None

        self._chunks: dict[str, DocumentChunk] = {}
        self._vectors: dict[str, np.ndarray] = {}
        self._hashes: dict[str, str] = {}
        self._cache = None

    # ------------------------------------------------------------------ content
    def __len__(self) -> int:
        return len(self._chunks)

    def __contains__(self, chunk_id: object) -> bool:
        return chunk_id in self._chunks

    def chunk_ids(self) -> list[str]:
        return sorted(self._chunks)

    def dossiers(self) -> list[str]:
        """Dossiers present in the index."""

        return sorted({chunk.id_dossier for chunk in self._chunks.values()})

    def entretiens(self, id_dossier: str) -> list[str]:
        """Interviews of one dossier present in the index."""

        return sorted({
            chunk.id_entretien
            for chunk in self._chunks.values()
            if chunk.id_dossier == id_dossier
        })

    def get_chunk(self, chunk_id: str) -> DocumentChunk:
        return self._chunks[chunk_id]

    def get_hash(self, chunk_id: str) -> str | None:
        return self._hashes.get(chunk_id)

    def get_vector(self, chunk_id: str) -> np.ndarray:
        return self._vectors[chunk_id]

    def _normalized(self, vector) -> np.ndarray:
        array = np.asarray(vector, dtype=np.float64)

        if array.ndim != 1 or array.shape[0] != self.dimension:
            raise ValueError(
                f"Vector of size {array.shape} does not match the index "
                f"dimension {self.dimension}."
            )

        if not np.isfinite(array).all():
            raise ValueError("The vector contains non-finite values.")

        norm = np.linalg.norm(array)

        if norm == 0:
            raise ValueError("The vector cannot be zero.")

        return (array / norm).astype(np.float32)

    def upsert(self, chunk: DocumentChunk, vector, content_hash: str) -> None:
        """Insert or replace a chunk and its vector."""

        if not isinstance(chunk, DocumentChunk):
            raise TypeError("chunk must be a DocumentChunk.")

        if not isinstance(content_hash, str) or not content_hash:
            raise ValueError("content_hash must be a non-empty string.")

        self._vectors[chunk.chunk_id] = self._normalized(vector)
        self._chunks[chunk.chunk_id] = chunk
        self._hashes[chunk.chunk_id] = content_hash
        self._cache = None

    def remove(self, chunk_ids: Iterable[str]) -> int:
        """Remove chunks; returns how many existed."""

        removed = 0

        for chunk_id in chunk_ids:
            if self._chunks.pop(chunk_id, None) is not None:
                del self._vectors[chunk_id]
                del self._hashes[chunk_id]
                removed += 1

        if removed:
            self._cache = None

        return removed

    # ------------------------------------------------------------------ search
    def _snapshot(self):
        if self._cache is None:
            ids = sorted(self._chunks)

            if ids:
                matrix = np.vstack([self._vectors[i] for i in ids])
            else:
                matrix = np.empty((0, self.dimension), dtype=np.float32)

            fields = {
                name: np.array(
                    [_filter_value(self._chunks[i], name) for i in ids], dtype=object
                )
                for name in FILTER_FIELDS
            }

            self._cache = (ids, matrix, fields)

        return self._cache

    def search(
        self,
        query_embedding,
        *,
        top_k: int,
        filters: Mapping[str, str] | None = None,
    ) -> list[VectorSearchHit]:
        """Return the ``top_k`` most similar chunks among those matching ``filters``."""

        if type(top_k) is not int or top_k <= 0:
            raise ValueError("top_k must be a positive integer.")

        query = self._normalized(query_embedding)
        ids, matrix, fields = self._snapshot()

        if not ids:
            return []

        mask = np.ones(len(ids), dtype=bool)

        for name, value in (filters or {}).items():
            if name not in fields:
                raise ValueError(
                    f"Unsupported filter {name!r}; expected one of {FILTER_FIELDS}."
                )

            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"Filter {name!r} must be a non-empty string.")

            mask &= fields[name] == value

        positions = np.flatnonzero(mask)

        if positions.size == 0:
            return []

        scores = np.clip(matrix[positions] @ query, 0.0, 1.0)
        order = np.argsort(-scores, kind="stable")[:top_k]  # stable => ties by chunk_id

        return [
            VectorSearchHit(
                chunk=self._chunks[ids[positions[i]]],
                similarity=float(scores[i]),
            )
            for i in order
        ]

    # ------------------------------------------------------------------ persistence
    def save(self, path: str | Path) -> None:
        """Write the index to ``path`` (a directory), replacing any previous one."""

        path = Path(path)
        ids, matrix, _ = self._snapshot()

        temporary = path.with_name(path.name + ".tmp")
        previous = path.with_name(path.name + ".old")

        if previous.exists() and not path.exists():
            previous.rename(path)  # interrupted swap: ".old" is the only copy left

        for leftover in (temporary, previous):
            if leftover.exists():
                shutil.rmtree(leftover)

        temporary.mkdir(parents=True)

        try:
            np.save(temporary / _VECTORS, matrix, allow_pickle=False)

            with (temporary / _CHUNKS).open("w", encoding="utf-8") as handle:
                for chunk_id in ids:
                    chunk = self._chunks[chunk_id]
                    record = {
                        "chunk_id": chunk.chunk_id,
                        "text": chunk.text,
                        "id_dossier": chunk.id_dossier,
                        "id_entretien": chunk.id_entretien,
                        "id_passage": chunk.id_passage,
                        "source_start": chunk.source_start,
                        "source_end": chunk.source_end,
                        "chunk_index": chunk.chunk_index,
                        "metadata": dict(chunk.metadata),
                        "content_hash": self._hashes[chunk_id],
                    }
                    handle.write(json.dumps(record, ensure_ascii=False) + "\n")

            manifest = {
                "version": STORE_VERSION,
                "model_name": self.model_name,
                "dimension": self.dimension,
                "count": len(ids),
                "updated_at": datetime.now(timezone.utc).isoformat(),
                "max_chars": self.max_chars,
            }

            (temporary / _MANIFEST).write_text(
                json.dumps(manifest, indent=2), encoding="utf-8"
            )

            if path.exists():
                path.rename(previous)

            temporary.rename(path)
            self.updated_at = manifest["updated_at"]

        except BaseException:
            if previous.exists() and not path.exists():
                previous.rename(path)
            shutil.rmtree(temporary, ignore_errors=True)
            raise

        if previous.exists():
            shutil.rmtree(previous, ignore_errors=True)

    @classmethod
    def exists(cls, path: str | Path) -> bool:
        return (Path(path) / _MANIFEST).is_file()

    @classmethod
    def read_manifest(cls, path: str | Path) -> dict:
        try:
            manifest = json.loads(
                (Path(path) / _MANIFEST).read_text(encoding="utf-8")
            )
        except (OSError, json.JSONDecodeError) as exc:
            raise VectorStoreError(f"Unreadable index manifest in {path}.") from exc

        if not isinstance(manifest, dict) or manifest.get("version") != STORE_VERSION:
            raise VectorStoreError(
                f"Unsupported index version in {path} (expected {STORE_VERSION})."
            )

        return manifest

    @classmethod
    def load(
        cls,
        path: str | Path,
        *,
        expected_model: str | None = None,
        expected_dimension: int | None = None,
    ) -> "NumpyVectorStore":
        """Load an index; refuse it if it was built with another model/dimension."""

        path = Path(path)
        manifest = cls.read_manifest(path)

        try:
            model_name = manifest["model_name"]
            dimension = manifest["dimension"]
            count = manifest["count"]
        except KeyError as exc:
            raise VectorStoreError(f"Incomplete manifest: missing {exc}.") from exc

        if expected_model is not None and model_name != expected_model:
            raise VectorStoreError(
                f"The index was built with model {model_name!r}, "
                f"not {expected_model!r}. Rebuild the index."
            )

        if expected_dimension is not None and dimension != expected_dimension:
            raise VectorStoreError(
                f"The index has dimension {dimension}, expected {expected_dimension}."
            )

        try:
            matrix = np.load(path / _VECTORS, allow_pickle=False)

            records = [
                json.loads(line)
                for line in (path / _CHUNKS).read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]

            if matrix.shape != (count, dimension) or len(records) != count:
                raise VectorStoreError("The index files are inconsistent.")

            store = cls(model_name, dimension)
            store.updated_at = manifest.get("updated_at")
            store.max_chars = manifest.get("max_chars")

            for row, record in zip(matrix, records):
                chunk = DocumentChunk(
                    chunk_id=record["chunk_id"],
                    text=record["text"],
                    id_dossier=record["id_dossier"],
                    id_entretien=record["id_entretien"],
                    id_passage=record["id_passage"],
                    source_start=record["source_start"],
                    source_end=record["source_end"],
                    chunk_index=record["chunk_index"],
                    metadata=record["metadata"],
                )

                if chunk.chunk_id in store:
                    raise VectorStoreError(f"Duplicate chunk id {chunk.chunk_id}.")

                store.upsert(chunk, row, record["content_hash"])

        except VectorStoreError:
            raise
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise VectorStoreError(f"Corrupted index in {path}: {exc}") from exc

        return store
