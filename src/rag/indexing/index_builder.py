"""G4 / Part 2 - Index builder and retriever wiring.

``build_index`` turns the ``DocumentChunk`` list produced by Part 1 into a persisted
``NumpyVectorStore``. It is:

* **idempotent**: running it twice on the same corpus embeds nothing the second time and
  never creates duplicates (``chunk_id`` is the key);
* **incremental**: a chunk is re-embedded only if its text-to-embed changed (SHA-256 of
  ``build_embedding_text``); chunk records (offsets, metadata) are always refreshed;
* **synchronizing**: chunks that disappeared from the corpus are removed. With
  ``id_dossier`` only that dossier is synchronized and the others are left untouched;
* **safe**: embeddings are computed BEFORE anything is written, so an embedding failure
  (e.g. Ollama down) leaves the existing index intact. An empty chunk list is refused, so a
  wrong input directory can never erase the index.

``check_index`` tells whether the index still matches the interviews, without embedding anything
(it feeds Sara's ``validate_index`` with the expected hashes, model and dimension).
``load_retriever`` connects the index to the existing ``AdaptiveRetriever``.
"""

from __future__ import annotations

import hashlib
import os
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.ingestion.config import PROJECT_ROOT
from src.rag.indexing.chunker import build_embedding_text
from src.rag.indexing.loader import G3_TIME_KEYS
from src.rag.indexing.vector_store import NumpyVectorStore, VectorStoreError
from src.rag.retrieval.index_validation import IndexValidationResult, validate_index
from src.rag.retrieval.ranking import RankingConfig
from src.rag.retrieval.retriever import AdaptiveRetriever, RetrieverConfig
from src.rag.schemas import DocumentChunk

# Override with the RAG_INDEX_DIR environment variable (same style as RAG_DB_URL).
DEFAULT_INDEX_DIR = Path(
    os.environ.get("RAG_INDEX_DIR", PROJECT_ROOT / "data" / "index" / "g4")
)


class IndexBuildError(RuntimeError):
    """Raised when the index cannot be built or synchronized."""


@dataclass(frozen=True, slots=True)
class IndexReport:
    index_dir: Path
    model_name: str
    dimension: int
    total_chunks: int  # chunks in the index after the build
    embedded: int  # vectors computed in this run
    reused: int  # vectors reused from the previous index
    removed: int  # chunks removed because they left the corpus
    started_from_scratch: bool

    def summary(self) -> str:
        return (
            f"model={self.model_name} dim={self.dimension} "
            f"index_chunks={self.total_chunks} embedded={self.embedded} "
            f"reused={self.reused} removed={self.removed} "
            f"from_scratch={self.started_from_scratch} dir={self.index_dir}"
        )


def content_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def expected_hashes(
    chunks: Sequence[DocumentChunk],
    text_fn: Callable[[DocumentChunk], str] = build_embedding_text,
) -> dict[str, str]:
    """``chunk_id -> hash`` that an up-to-date index must contain for ``chunks``."""

    return {chunk.chunk_id: content_hash(text_fn(chunk)) for chunk in chunks}


@dataclass(frozen=True, slots=True)
class IndexStatus:
    """Freshness of an index compared with the current interviews."""

    validation: IndexValidationResult  # text to embed, model, dimension
    outdated_records: tuple[str, ...]  # same text, but other offsets or metadata

    @property
    def is_current(self) -> bool:
        return self.validation.is_current and not self.outdated_records

    def summary(self) -> str:
        v = self.validation
        return (
            f"current={self.is_current} missing={len(v.missing_chunk_ids)} "
            f"extra={len(v.extra_chunk_ids)} changed={len(v.changed_chunk_ids)} "
            f"outdated_records={len(self.outdated_records)} "
            f"model_mismatch={v.model_mismatch} dimension_mismatch={v.dimension_mismatch}"
        )


def _record(chunk: DocumentChunk) -> tuple:
    """What must be identical in the index. G3 times are left out: they are optional
    and only exist when the chunks come from the G3 JSON files."""

    return (
        chunk.text, chunk.id_dossier, chunk.id_entretien, chunk.id_passage,
        chunk.source_start, chunk.source_end, chunk.chunk_index,
        {k: v for k, v in chunk.metadata.items() if k not in G3_TIME_KEYS},
    )


def check_index(
    store: NumpyVectorStore,
    chunks: Sequence[DocumentChunk],
    *,
    id_dossier: str | None = None,
    expected_model: str | None = None,
    expected_dimension: int | None = None,
) -> IndexStatus:
    """Compare the index with ``chunks`` (read-only, no embedding computed).

    With ``id_dossier``, ``chunks`` are those of that dossier and only it is compared.
    """

    hashes = expected_hashes(chunks)

    if id_dossier is not None:
        # The other dossiers are out of scope: expect them exactly as they are stored.
        for cid in store.chunk_ids():
            if store.get_chunk(cid).id_dossier != id_dossier:
                hashes.setdefault(cid, store.get_hash(cid))

    validation = validate_index(
        store,
        hashes,
        expected_model=expected_model,
        expected_dimension=expected_dimension,
    )
    changed = set(validation.changed_chunk_ids)

    return IndexStatus(
        validation=validation,
        outdated_records=tuple(sorted(
            c.chunk_id for c in chunks
            if c.chunk_id in store
            and c.chunk_id not in changed
            and _record(store.get_chunk(c.chunk_id)) != _record(c)
        )),
    )


def build_index(
    chunks: Sequence[DocumentChunk],
    embedding_service,
    index_dir: str | Path = DEFAULT_INDEX_DIR,
    *,
    id_dossier: str | None = None,
    rebuild: bool = False,
    text_fn: Callable[[DocumentChunk], str] = build_embedding_text,
    max_chars: int | None = None,
) -> IndexReport:
    """Create or synchronize the persisted index with ``chunks``.

    ``max_chars`` (the chunking option used) is only recorded in the index.
    """

    index_dir = Path(index_dir)
    model_name = getattr(embedding_service, "model_name", None)

    if not isinstance(model_name, str) or not model_name:
        raise TypeError("embedding_service must expose a model_name.")

    if not callable(getattr(embedding_service, "embed_documents", None)):
        raise TypeError("embedding_service must implement embed_documents().")

    chunks = list(chunks)

    if not chunks:
        raise IndexBuildError(
            "No chunks to index"
            + (f" for {id_dossier}" if id_dossier is not None else "")
            + ". The existing index was not modified."
        )

    ids = [chunk.chunk_id for chunk in chunks]
    if len(ids) != len(set(ids)):
        raise IndexBuildError("Duplicate chunk ids in the chunks to index.")

    if id_dossier is not None:
        foreign = {c.id_dossier for c in chunks if c.id_dossier != id_dossier}
        if foreign:
            raise IndexBuildError(
                f"Chunks of {sorted(foreign)} given while synchronizing {id_dossier}."
            )

    # ---- existing index
    store: NumpyVectorStore | None = None
    started_from_scratch = True

    if not rebuild and NumpyVectorStore.exists(index_dir):
        manifest = NumpyVectorStore.read_manifest(index_dir)

        if manifest.get("model_name") == model_name:
            store = NumpyVectorStore.load(index_dir, expected_model=model_name)
            started_from_scratch = False

        elif id_dossier is not None:
            raise IndexBuildError(
                f"The index was built with {manifest.get('model_name')!r}, not "
                f"{model_name!r}. Rebuild the whole index (without a dossier filter)."
            )
        # else: the model changed -> every vector is stale, start again.

    if (
        store is not None
        and id_dossier is not None
        and None not in (max_chars, store.max_chars)
        and max_chars != store.max_chars
    ):
        raise IndexBuildError(
            f"The index was built with max_chars={store.max_chars}, not {max_chars}. "
            "Use the same value or rebuild the whole index (without a dossier filter)."
        )

    if store is not None and id_dossier is None:
        scope = set(store.chunk_ids())
    elif store is not None:
        scope = {
            cid for cid in store.chunk_ids()
            if store.get_chunk(cid).id_dossier == id_dossier
        }
    else:
        scope = set()

    # ---- decide what to embed (nothing is written yet)
    texts = {chunk.chunk_id: text_fn(chunk) for chunk in chunks}
    hashes = {cid: content_hash(text) for cid, text in texts.items()}

    to_embed = [
        chunk for chunk in chunks
        if store is None
        or chunk.chunk_id not in store
        or store.get_hash(chunk.chunk_id) != hashes[chunk.chunk_id]
    ]

    new_vectors = None

    if to_embed:
        try:
            new_vectors = np.asarray(
                embedding_service.embed_documents([texts[c.chunk_id] for c in to_embed])
            )
        except Exception as exc:
            raise IndexBuildError(
                f"Embedding failed, the existing index was not modified: {exc}"
            ) from exc

        if new_vectors.ndim != 2 or new_vectors.shape[0] != len(to_embed):
            raise IndexBuildError("The embedding service returned an invalid matrix.")

    if store is None:
        store = NumpyVectorStore(model_name, int(new_vectors.shape[1]))

    elif new_vectors is not None and new_vectors.shape[1] != store.dimension:
        raise IndexBuildError(
            f"The model now returns dimension {new_vectors.shape[1]}, "
            f"the index has {store.dimension}. Rebuild the index."
        )

    # ---- apply
    removed = store.remove(scope - set(ids))
    embedded_ids = {c.chunk_id for c in to_embed}
    vector_by_id = (
        {c.chunk_id: new_vectors[i] for i, c in enumerate(to_embed)}
        if new_vectors is not None
        else {}
    )

    for chunk in chunks:
        vector = vector_by_id.get(chunk.chunk_id)

        if vector is None:
            vector = store.get_vector(chunk.chunk_id)  # reused; record is refreshed

        store.upsert(chunk, vector, hashes[chunk.chunk_id])

    store.max_chars = max_chars
    store.save(index_dir)

    return IndexReport(
        index_dir=index_dir,
        model_name=model_name,
        dimension=store.dimension,
        total_chunks=len(store),
        embedded=len(embedded_ids),
        reused=len(chunks) - len(embedded_ids),
        removed=removed,
        started_from_scratch=started_from_scratch,
    )


def load_retriever(
    embedding_service,
    index_dir: str | Path = DEFAULT_INDEX_DIR,
    *,
    config: RetrieverConfig | None = None,
    ranking_config: RankingConfig | None = None,
) -> AdaptiveRetriever:
    """Open the persisted index and plug it into the existing ``AdaptiveRetriever``.

    Raises ``VectorStoreError`` if the index is missing or was built with another model.
    """

    model_name = getattr(embedding_service, "model_name", None)

    if not isinstance(model_name, str) or not model_name:
        raise TypeError("embedding_service must expose a model_name.")

    if not NumpyVectorStore.exists(index_dir):
        raise VectorStoreError(
            f"No index in {index_dir}. Build it with scripts/build_index.py."
        )

    store = NumpyVectorStore.load(index_dir, expected_model=model_name)

    return AdaptiveRetriever(
        embedding_service,
        store,
        config=config,
        ranking_config=ranking_config,
    )
