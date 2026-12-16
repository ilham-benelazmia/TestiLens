
"""Unit tests for the TestiLens session memory manager."""

import pytest

from src.rag.schemas import DocumentChunk, VectorSearchHit
from src.rag.memory.memory_manager import (
    MemoryConfig,
    MemoryManager,
)


def make_hit(
    chunk_id="C1",
    score=0.90,
    dossier="CASE_001",
    interview="CASE_001/interview_001",
    passage="PASS_001",
    index=0,
):
    text = f"Fictional evidence fragment {chunk_id}."

    chunk = DocumentChunk(
        chunk_id=chunk_id,
        text=text,
        id_dossier=dossier,
        id_entretien=interview,
        id_passage=passage,
        source_start=0,
        source_end=len(text),
        chunk_index=index,
        metadata={"type_passage": "declaration"},
    )

    return VectorSearchHit(
        chunk=chunk,
        similarity=score,
    )


# ---------------------------------------------------------
# Basic memory operations
# ---------------------------------------------------------

def test_remember_and_get():
    manager = MemoryManager()
    hit = make_hit()

    manager.remember("session_1", [hit])

    results = manager.get("session_1")

    assert len(results) == 1
    assert results[0] == hit


def test_remember_returns_results_sorted_by_score():
    manager = MemoryManager()

    manager.remember(
        "session_1",
        [
            make_hit("C1", 0.70, passage="P1"),
            make_hit("C2", 0.95, passage="P2"),
        ],
    )

    results = manager.get("session_1")

    assert [hit.similarity for hit in results] == [
        0.95,
        0.70,
    ]


def test_empty_session_returns_empty_list():
    manager = MemoryManager()

    assert manager.get("unknown_session") == []


# ---------------------------------------------------------
# Duplicate management
# ---------------------------------------------------------

def test_duplicate_keeps_highest_similarity():
    manager = MemoryManager()

    manager.remember(
        "session_1",
        [make_hit("C1", 0.70)],
    )

    manager.remember(
        "session_1",
        [make_hit("C1", 0.95)],
    )

    results = manager.get("session_1")

    assert len(results) == 1
    assert results[0].similarity == 0.95


def test_same_chunk_id_in_different_sources_is_preserved():
    manager = MemoryManager()

    first = make_hit(
        "C1",
        0.90,
        dossier="CASE_001",
        interview="CASE_001/interview_001",
    )

    second = make_hit(
        "C1",
        0.85,
        dossier="CASE_002",
        interview="CASE_002/interview_001",
    )

    manager.remember("session_1", [first, second])

    results = manager.get("session_1")

    assert len(results) == 2


def test_memory_supports_generators():
    manager = MemoryManager()

    hits = (
        make_hit(
            f"C{i}",
            0.90 - i * 0.10,
            passage=f"P{i}",
        )
        for i in range(3)
    )

    results = manager.remember("session_1", hits)

    assert len(results) == 3


# ---------------------------------------------------------
# Session isolation
# ---------------------------------------------------------

def test_sessions_are_isolated():
    manager = MemoryManager()

    hit = make_hit()

    manager.remember("session_A", [hit])

    assert len(manager.get("session_A")) == 1
    assert manager.get("session_B") == []


def test_clearing_one_session_does_not_affect_another():
    manager = MemoryManager()

    manager.remember(
        "session_A",
        [make_hit("C1", 0.90)],
    )

    manager.remember(
        "session_B",
        [make_hit("C2", 0.85)],
    )

    manager.clear_session("session_A")

    assert manager.get("session_A") == []
    assert len(manager.get("session_B")) == 1


# ---------------------------------------------------------
# Metadata filtering
# ---------------------------------------------------------

def test_filter_memory_by_dossier():
    manager = MemoryManager()

    manager.remember(
        "session_1",
        [
            make_hit("C1", 0.95, dossier="CASE_001"),
            make_hit(
                "C2",
                0.90,
                dossier="CASE_002",
                interview="CASE_002/interview_001",
            ),
        ],
    )

    results = manager.get(
        "session_1",
        id_dossier="CASE_001",
    )

    assert len(results) == 1
    assert results[0].chunk.id_dossier == "CASE_001"


def test_filter_memory_by_interview():
    manager = MemoryManager()

    manager.remember(
        "session_1",
        [
            make_hit("C1", 0.95, passage="P1"),
            make_hit(
                "C2",
                0.90,
                interview="CASE_001/interview_002",
                passage="P2",
            ),
        ],
    )

    results = manager.get(
        "session_1",
        id_entretien="CASE_001/interview_001",
    )

    assert len(results) == 1
    assert results[0].chunk.id_entretien == (
        "CASE_001/interview_001"
    )


def test_limit_memory_results():
    manager = MemoryManager()

    manager.remember(
        "session_1",
        [
            make_hit("C1", 0.95, passage="P1"),
            make_hit("C2", 0.90, passage="P2"),
            make_hit("C3", 0.85, passage="P3"),
        ],
    )

    results = manager.get(
        "session_1",
        limit=2,
    )

    assert len(results) == 2


# ---------------------------------------------------------
# Memory capacity
# ---------------------------------------------------------

def test_maximum_session_capacity():
    manager = MemoryManager(
        MemoryConfig(max_items_per_session=2)
    )

    manager.remember(
        "session_1",
        [
            make_hit("C1", 0.90, passage="P1"),
            make_hit("C2", 0.85, passage="P2"),
            make_hit("C3", 0.80, passage="P3"),
        ],
    )

    assert manager.session_size("session_1") == 2


# ---------------------------------------------------------
# Time-to-live expiration
# ---------------------------------------------------------

def test_memory_expires_after_ttl():
    current_time = [100.0]

    manager = MemoryManager(
        MemoryConfig(ttl_seconds=10.0),
        clock=lambda: current_time[0],
    )

    manager.remember(
        "session_1",
        [make_hit()],
    )

    current_time[0] = 111.0

    assert manager.get("session_1") == []


def test_memory_access_refreshes_ttl():
    current_time = [0.0]

    manager = MemoryManager(
        MemoryConfig(ttl_seconds=10.0),
        clock=lambda: current_time[0],
    )

    manager.remember(
        "session_1",
        [make_hit()],
    )

    # First access refreshes expiration to t=18.
    current_time[0] = 8.0
    assert len(manager.get("session_1")) == 1

    # Second access refreshes expiration to t=25.
    current_time[0] = 15.0
    assert len(manager.get("session_1")) == 1

    # At t=26, more than 10 seconds have elapsed.
    current_time[0] = 26.0
    assert manager.get("session_1") == []


# ---------------------------------------------------------
# Clearing memory
# ---------------------------------------------------------

def test_clear_session():
    manager = MemoryManager()

    manager.remember(
        "session_1",
        [make_hit()],
    )

    assert manager.clear_session("session_1") is True
    assert manager.get("session_1") == []


def test_clear_unknown_session():
    manager = MemoryManager()

    assert manager.clear_session("unknown") is False


def test_clear_all_sessions():
    manager = MemoryManager()

    manager.remember(
        "session_A",
        [make_hit("C1")],
    )

    manager.remember(
        "session_B",
        [
            make_hit("C2", passage="P2"),
            make_hit("C3", passage="P3"),
        ],
    )

    removed = manager.clear_all()

    assert removed == 3
    assert manager.get("session_A") == []
    assert manager.get("session_B") == []


# ---------------------------------------------------------
# Input validation
# ---------------------------------------------------------

@pytest.mark.parametrize(
    "session_id",
    [None, "", "   "],
)
def test_rejects_invalid_session_id(session_id):
    manager = MemoryManager()

    with pytest.raises(ValueError):
        manager.get(session_id)


def test_rejects_invalid_memory_item():
    manager = MemoryManager()

    with pytest.raises(TypeError):
        manager.remember(
            "session_1",
            ["invalid"],
        )


@pytest.mark.parametrize(
    "limit",
    [0, -1, True],
)
def test_rejects_invalid_limit(limit):
    manager = MemoryManager()

    with pytest.raises(ValueError):
        manager.get(
            "session_1",
            limit=limit,
        )


@pytest.mark.parametrize(
    "capacity",
    [0, -1, True],
)
def test_rejects_invalid_capacity(capacity):
    with pytest.raises(ValueError):
        MemoryConfig(
            max_items_per_session=capacity
        )


@pytest.mark.parametrize(
    "ttl",
    [0, -1, float("nan"), float("inf"), True],
)
def test_rejects_invalid_ttl(ttl):
    with pytest.raises(ValueError):
        MemoryConfig(ttl_seconds=ttl)


def test_rejects_non_callable_clock():
    with pytest.raises(TypeError):
        MemoryManager(clock=123)
