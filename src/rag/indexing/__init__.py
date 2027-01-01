"""G4 (Ilham) - Indexing side of the RAG: from interviews to DocumentChunk objects.

Part 1 : loading, passage selection, chunking  -> list[DocumentChunk]
Part 2 : embeddings, vector store, index builder and freshness check
         (``embeddings``, ``vector_store``, ``index_builder``; import them directly)
"""

from src.rag.indexing.chunker import (
    ChunkingConfig,
    ChunkingError,
    build_embedding_text,
    chunk_interview,
    skip_reason,
)
from src.rag.indexing.loader import (
    ChunkingResult,
    LoadFailure,
    build_chunks,
    build_chunks_from_g3_json,
    load_interview_from_g3_json,
)

__all__ = [
    "ChunkingConfig",
    "ChunkingError",
    "ChunkingResult",
    "LoadFailure",
    "build_chunks",
    "build_chunks_from_g3_json",
    "build_embedding_text",
    "chunk_interview",
    "load_interview_from_g3_json",
    "skip_reason",
]
