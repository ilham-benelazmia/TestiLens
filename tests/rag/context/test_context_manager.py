
import pytest

from src.rag.context.context_manager import (
    ContextConfig,
    ContextError,
    ContextManager,
)
from src.rag.memory.memory_manager import (
    MemoryConfig,
    MemoryManager,
)
from src.rag.schemas import DocumentChunk, VectorSearchHit


def make_hit(
    text: str = "Example document content",
    similarity: float = 0.9,
    chunk_id: str = "chunk_001",
    id_dossier: str = "CASE_001",
    id_entretien: str = "interview_001",
    id_passage: str = "passage_001",
) -> VectorSearchHit:
    chunk = DocumentChunk(
        chunk_id=chunk_id,
        text=text,
        id_dossier=id_dossier,
        id_entretien=id_entretien,
        id_passage=id_passage,
        source_start=0,
        source_end=len(text),
        chunk_index=0,
        metadata={},
    )

    return VectorSearchHit(
        chunk=chunk,
        similarity=similarity,
    )


def make_manager(
    max_tokens: int = 4000,
    max_memory_items: int = 10,
    include_source_metadata: bool = True,
    token_counter=None,
) -> ContextManager:
    memory = MemoryManager(
        config=MemoryConfig(
            max_items_per_session=50,
            ttl_seconds=3600.0,
        )
    )

    config = ContextConfig(
        max_tokens=max_tokens,
        max_memory_items=max_memory_items,
        include_source_metadata=include_source_metadata,
    )

    return ContextManager(
        memory_manager=memory,
        config=config,
        token_counter=token_counter,
    )


def test_build_context_from_retrieved_hits():
    manager = make_manager()
    hit = make_hit()

    result = manager.build_context(
        "session_001",
        [hit],
    )

    assert not result.is_empty
    assert len(result.hits) == 1
    assert "Example document content" in result.text
    assert result.token_count > 0


def test_empty_retrieval_returns_empty_context():
    manager = make_manager()

    result = manager.build_context(
        "session_001",
        [],
    )

    assert result.is_empty
    assert result.text == ""
    assert result.hits == ()
    assert result.token_count == 0


def test_duplicate_chunks_are_removed():
    manager = make_manager()

    first = make_hit(
        chunk_id="chunk_001",
        similarity=0.8,
    )

    duplicate = make_hit(
        chunk_id="chunk_001",
        similarity=0.9,
    )

    result = manager.build_context(
        "session_001",
        [first, duplicate],
    )

    assert len(result.hits) == 1


def test_memory_is_reused_between_calls():
    manager = make_manager()

    first_hit = make_hit(
        text="Information from first retrieval",
        chunk_id="chunk_001",
    )

    manager.build_context(
        "session_001",
        [first_hit],
    )

    result = manager.build_context(
        "session_001",
        [],
    )

    assert len(result.hits) == 1
    assert "Information from first retrieval" in result.text


def test_sessions_are_isolated():
    manager = make_manager()

    hit = make_hit(
        text="Private session information",
    )

    manager.build_context(
        "session_001",
        [hit],
    )

    result = manager.build_context(
        "session_002",
        [],
    )

    assert result.is_empty
    assert result.text == ""


def test_token_budget_is_respected():
    manager = make_manager(
        max_tokens=10,
        token_counter=lambda text: len(text.split()),
        include_source_metadata=False,
    )

    hit = make_hit(
        text=(
            "one two three four five six seven "
            "eight nine ten eleven"
        ),
    )

    result = manager.build_context(
        "session_001",
        [hit],
    )

    assert result.token_count <= 10
    assert result.is_empty
    assert len(result.hits) == 0
    assert result.text == ""


def test_metadata_is_preserved():
    manager = make_manager(
        include_source_metadata=True,
    )

    hit = make_hit(
        id_dossier="CASE_042",
        id_entretien="interview_003",
        id_passage="passage_007",
    )

    result = manager.build_context(
        "session_001",
        [hit],
    )

    assert "CASE_042" in result.text
    assert "interview_003" in result.text
    assert "passage_007" in result.text


def test_retrieved_hit_has_priority_over_memory():
    manager = make_manager(
        max_memory_items=10,
    )

    old_hit = make_hit(
        text="Old remembered information",
        chunk_id="chunk_old",
    )

    manager.build_context(
        "session_001",
        [old_hit],
    )

    current_hit = make_hit(
        text="Current retrieved information",
        chunk_id="chunk_current",
    )

    result = manager.build_context(
        "session_001",
        [current_hit],
    )

    assert len(result.hits) >= 1
    assert result.hits[0].chunk.chunk_id == "chunk_current"


def test_invalid_session_id():
    manager = make_manager()

    with pytest.raises(ValueError):
        manager.build_context(
            "",
            [],
        )


def test_invalid_hit_type():
    manager = make_manager()

    with pytest.raises(TypeError):
        manager.build_context(
            "session_001",
            ["not a VectorSearchHit"],
        )


def test_invalid_token_counter_result():
    manager = make_manager(
        token_counter=lambda text: -1,
    )

    hit = make_hit()

    with pytest.raises(ContextError):
        manager.build_context(
            "session_001",
            [hit],
        )


def test_invalid_config():
    with pytest.raises(ValueError):
        ContextConfig(max_tokens=0)

    with pytest.raises(ValueError):
        ContextConfig(max_memory_items=-1)


def test_metadata_can_be_disabled():
    manager = make_manager(
        include_source_metadata=False,
    )

    hit = make_hit(
        id_dossier="CASE_099",
        text="Content without metadata",
    )

    result = manager.build_context(
        "session_001",
        [hit],
    )

    assert "Content without metadata" in result.text
    assert "CASE_099" not in result.text


def test_oversized_chunk_does_not_block_smaller_chunks():
    manager = make_manager(
        max_tokens=5,
        include_source_metadata=False,
        token_counter=lambda text: len(text.split()),
    )

    oversized = make_hit(
        text="one two three four five six seven eight",
        chunk_id="chunk_large",
    )

    small = make_hit(
        text="small chunk",
        chunk_id="chunk_small",
    )

    result = manager.build_context(
        "session_001",
        [oversized, small],
    )

    assert len(result.hits) == 1
    assert result.hits[0].chunk.chunk_id == "chunk_small"
    assert result.token_count <= 5
