
"""Unit tests for the TestiLens Adaptive Retriever."""

import pytest

from src.rag.schemas import (
    DocumentChunk,
    RetrievalRequest,
    VectorSearchHit,
)

from src.rag.retrieval.retriever import (
    AdaptiveRetriever,
    RetrievalError,
    RetrieverConfig,
)


# ---------------------------------------------------------
# Test data factory
# ---------------------------------------------------------

def make_hit(
    chunk_id,
    score,
    dossier="CASE_001",
    interview="CASE_001/interview_001",
    passage="PASS_001",
):
    text = f"Fictional source text for {chunk_id}."

    chunk = DocumentChunk(
        chunk_id=chunk_id,
        text=text,
        id_dossier=dossier,
        id_entretien=interview,
        id_passage=passage,
        source_start=0,
        source_end=len(text),
        chunk_index=0,
        metadata={},
    )

    return VectorSearchHit(
        chunk=chunk,
        similarity=score,
    )


# ---------------------------------------------------------
# Fake embedding service
# ---------------------------------------------------------

class FakeEmbeddingService:
    """Simulates the embedding service without a real model."""

    def __init__(self, embedding=None, error=None):
        self.embedding = (
            [0.1, 0.2, 0.3]
            if embedding is None
            else embedding
        )
        self.error = error
        self.queries = []

    def embed_query(self, text):
        self.queries.append(text)

        if self.error is not None:
            raise self.error

        return self.embedding


# ---------------------------------------------------------
# Fake vector store
# ---------------------------------------------------------

class FakeVectorStore:
    """Simulates vector database search."""

    def __init__(self, hits=None, error=None):
        self.hits = [] if hits is None else hits
        self.error = error
        self.calls = []

    def search(
        self,
        query_embedding,
        *,
        top_k,
        filters=None,
    ):
        self.calls.append({
            "query_embedding": query_embedding,
            "top_k": top_k,
            "filters": filters,
        })

        if self.error is not None:
            raise self.error

        return iter(self.hits[:top_k])


# ---------------------------------------------------------
# Retriever factory
# ---------------------------------------------------------

def make_retriever(
    hits=None,
    embedding=None,
    config=None,
):
    embedding_service = FakeEmbeddingService(
        embedding=embedding
    )

    vector_store = FakeVectorStore(
        hits=hits
    )

    retriever = AdaptiveRetriever(
        embedding_service,
        vector_store,
        config=config,
    )

    return retriever, embedding_service, vector_store


# ---------------------------------------------------------
# Successful retrieval tests
# ---------------------------------------------------------

def test_retriever_returns_ranked_results():
    hits = [
        make_hit("C1", 0.70, passage="PASS_001"),
        make_hit("C2", 0.95, passage="PASS_002"),
        make_hit("C3", 0.85, passage="PASS_003"),
    ]

    retriever, embedder, store = make_retriever(hits)

    request = RetrievalRequest(
        query="Que sait-on de Jean ?",
        id_dossier="CASE_001",
        top_k=2,
    )

    results = retriever.retrieve(request)

    assert len(results) == 2
    assert results[0].similarity == 0.95
    assert results[1].similarity == 0.85

    assert embedder.queries == [
        "Que sait-on de Jean ?"
    ]

    assert store.calls[0]["top_k"] == 6


def test_retriever_forwards_dossier_filter():
    retriever, _, store = make_retriever()

    request = RetrievalRequest(
        query="Jean",
        id_dossier="CASE_001",
    )

    retriever.retrieve(request)

    assert store.calls[0]["filters"] == {
        "id_dossier": "CASE_001"
    }


def test_retriever_forwards_interview_filter():
    retriever, _, store = make_retriever()

    request = RetrievalRequest(
        query="Jean",
        id_dossier="CASE_001",
        id_entretien="CASE_001/interview_001",
    )

    retriever.retrieve(request)

    assert store.calls[0]["filters"] == {
        "id_dossier": "CASE_001",
        "id_entretien": "CASE_001/interview_001",
    }


def test_retriever_forwards_both_filters():
    retriever, _, store = make_retriever()

    request = RetrievalRequest(
        query="Jean",
        id_dossier="CASE_001",
        id_entretien="CASE_001/interview_001",
    )

    retriever.retrieve(request)

    assert store.calls[0]["filters"] == {
        "id_dossier": "CASE_001",
        "id_entretien": "CASE_001/interview_001",
    }


def test_retriever_enforces_filters_locally():
    hits = [
        make_hit(
            "C1",
            0.95,
            dossier="CASE_001",
        ),
        make_hit(
            "C2",
            0.99,
            dossier="CASE_002",
            interview="CASE_002/interview_001",
        ),
    ]

    retriever, _, _ = make_retriever(hits)

    results = retriever.retrieve(
        RetrievalRequest(
            query="Jean",
            id_dossier="CASE_001",
        )
    )

    assert len(results) == 1
    assert results[0].chunk.id_dossier == "CASE_001"


def test_retriever_applies_similarity_threshold():
    hits = [
        make_hit("C1", 0.95, passage="PASS_001"),
        make_hit("C2", 0.40, passage="PASS_002"),
    ]

    retriever, _, _ = make_retriever(hits)

    results = retriever.retrieve(
        RetrievalRequest(
            query="Jean",
            id_dossier="CASE_001",
            min_similarity=0.70,
        )
    )

    assert len(results) == 1
    assert results[0].chunk.chunk_id == "C1"


def test_retriever_returns_empty_results():
    retriever, _, _ = make_retriever()

    results = retriever.retrieve(
        RetrievalRequest(
            query="Personne inconnue",
            id_dossier="CASE_001",
        )
    )

    assert results == []


# ---------------------------------------------------------
# Adaptive entity retrieval tests
# ---------------------------------------------------------

def test_retriever_uses_entity_search(monkeypatch):
    hits = [
        make_hit("C1", 0.95, passage="PASS_001"),
        make_hit("C2", 0.80, passage="PASS_002"),
    ]

    retriever, _, _ = make_retriever(hits)

    request = RetrievalRequest(
        query="Que sait-on de Jean ?",
        id_dossier="CASE_001",
        top_k=5,
    )

    calls = {}

    def fake_entity_search(
        semantic_hits,
        received_request,
        entities,
    ):
        calls["hits"] = semantic_hits
        calls["request"] = received_request
        calls["entities"] = entities
        return semantic_hits

    monkeypatch.setattr(
        "src.rag.retrieval.retriever.search_by_entities",
        fake_entity_search,
    )

    results = retriever.retrieve(
        request,
        entities=["Jean"],
    )

    assert calls["request"] == request
    assert calls["entities"] == ("Jean",)

    assert {
        hit.chunk.chunk_id for hit in calls["hits"]
    } == {"C1", "C2"}

    assert {
        hit.chunk.chunk_id for hit in results
    } == {"C1", "C2"}


# ---------------------------------------------------------
# Adaptive temporal retrieval tests
# ---------------------------------------------------------

def test_retriever_uses_temporal_search(monkeypatch):
    hits = [
        make_hit("C1", 0.95, passage="PASS_001"),
        make_hit("C2", 0.80, passage="PASS_002"),
    ]

    retriever, _, _ = make_retriever(hits)

    request = RetrievalRequest(
        query="Que s'est-il passé en janvier ?",
        id_dossier="CASE_001",
        top_k=5,
    )

    calls = {}

    def fake_temporal_search(
        semantic_hits,
        received_request,
        temporal_query,
    ):
        calls["hits"] = semantic_hits
        calls["request"] = received_request
        calls["temporal_query"] = temporal_query
        return semantic_hits

    monkeypatch.setattr(
        "src.rag.retrieval.retriever.search_by_time",
        fake_temporal_search,
    )

    results = retriever.retrieve(
        request,
        temporal_query="janvier 2025",
    )

    assert calls["request"] == request
    assert calls["temporal_query"] == "janvier 2025"

    assert {
        hit.chunk.chunk_id for hit in calls["hits"]
    } == {"C1", "C2"}

    assert {
        hit.chunk.chunk_id for hit in results
    } == {"C1", "C2"}


# ---------------------------------------------------------
# Adaptive graph retrieval tests
# ---------------------------------------------------------

def test_retriever_uses_graph_search(monkeypatch):
    hits = [
        make_hit("C1", 0.95, passage="PASS_001"),
        make_hit("C2", 0.80, passage="PASS_002"),
    ]

    retriever, _, _ = make_retriever(hits)

    request = RetrievalRequest(
        query="Quels événements sont liés ?",
        id_dossier="CASE_001",
        top_k=5,
    )

    graph_data = {
        "entities": ["Jean"],
        "relations": [],
    }

    calls = {}

    def fake_graph_search(
        semantic_hits,
        received_request,
        received_graph_data,
    ):
        calls["hits"] = semantic_hits
        calls["request"] = received_request
        calls["graph_data"] = received_graph_data
        return semantic_hits

    monkeypatch.setattr(
        "src.rag.retrieval.retriever.search_by_graph",
        fake_graph_search,
    )

    results = retriever.retrieve(
        request,
        graph_data=graph_data,
    )

    assert calls["request"] == request
    assert calls["graph_data"] == graph_data

    assert {
        hit.chunk.chunk_id for hit in calls["hits"]
    } == {"C1", "C2"}

    assert {
        hit.chunk.chunk_id for hit in results
    } == {"C1", "C2"}


# ---------------------------------------------------------
# Adaptive hybrid fusion tests
# ---------------------------------------------------------

def test_retriever_uses_hybrid_fusion(monkeypatch):
    hits = [
        make_hit("C1", 0.95, passage="PASS_001"),
        make_hit("C2", 0.80, passage="PASS_002"),
    ]

    retriever, _, _ = make_retriever(hits)

    request = RetrievalRequest(
        query="Informations sur Jean en janvier",
        id_dossier="CASE_001",
        top_k=5,
    )

    calls = {}

    def fake_entity_search(
        semantic_hits,
        received_request,
        entities,
    ):
        return semantic_hits

    def fake_fusion(
        received_request,
        *,
        semantic_hits,
        entity_hits,
        temporal_hits,
        graph_hits,
        rrf_k=60,
        weights=None,
    ):
        calls["request"] = received_request
        calls["semantic_hits"] = semantic_hits
        calls["entity_hits"] = entity_hits
        calls["temporal_hits"] = temporal_hits
        calls["graph_hits"] = graph_hits
        calls["rrf_k"] = rrf_k
        calls["weights"] = weights

        return semantic_hits

    monkeypatch.setattr(
        "src.rag.retrieval.retriever.search_by_entities",
        fake_entity_search,
    )

    monkeypatch.setattr(
        "src.rag.retrieval.retriever.fuse_results",
        fake_fusion,
    )

    results = retriever.retrieve(
        request,
        entities=["Jean"],
        rrf_k=40,
        weights={
            "semantic": 0.7,
            "entity": 0.3,
        },
    )

    assert calls["request"] == request
    assert calls["rrf_k"] == 40

    assert calls["weights"] == {
        "semantic": 0.7,
        "entity": 0.3,
    }

    assert calls["semantic_hits"]
    assert calls["entity_hits"] == calls["semantic_hits"]
    assert calls["temporal_hits"] == []
    assert calls["graph_hits"] == []

    assert {
        hit.chunk.chunk_id for hit in results
    } == {"C1", "C2"}


# ---------------------------------------------------------
# Embedding validation tests
# ---------------------------------------------------------

def test_retriever_rejects_empty_embedding():
    retriever, _, _ = make_retriever(
        embedding=[]
    )

    with pytest.raises(RetrievalError):
        retriever.retrieve(
            RetrievalRequest(
                query="Jean",
                id_dossier="CASE_001",
            )
        )


@pytest.mark.parametrize(
    "embedding",
    [
        [0.1, float("nan")],
        [0.1, float("inf")],
        [0.1, "invalid"],
        [True, 0.2],
    ],
)
def test_retriever_rejects_invalid_embedding(embedding):
    retriever, _, _ = make_retriever(
        embedding=embedding
    )

    with pytest.raises(RetrievalError):
        retriever.retrieve(
            RetrievalRequest(
                query="Jean",
                id_dossier="CASE_001",
            )
        )


def test_retriever_wraps_embedding_errors():
    embedding = FakeEmbeddingService(
        error=RuntimeError("Embedding unavailable")
    )

    store = FakeVectorStore()

    retriever = AdaptiveRetriever(
        embedding,
        store,
    )

    with pytest.raises(RetrievalError):
        retriever.retrieve(
            RetrievalRequest(
                query="Jean",
                id_dossier="CASE_001",
            )
        )


# ---------------------------------------------------------
# Vector store tests
# ---------------------------------------------------------

def test_retriever_wraps_vector_store_errors():
    embedding = FakeEmbeddingService()

    store = FakeVectorStore(
        error=RuntimeError(
            "Vector database unavailable"
        )
    )

    retriever = AdaptiveRetriever(
        embedding,
        store,
    )

    with pytest.raises(RetrievalError):
        retriever.retrieve(
            RetrievalRequest(
                query="Jean",
                id_dossier="CASE_001",
            )
        )


def test_retriever_rejects_invalid_vector_results():
    embedding = FakeEmbeddingService()

    store = FakeVectorStore(
        hits=["invalid"]
    )

    retriever = AdaptiveRetriever(
        embedding,
        store,
    )

    with pytest.raises(TypeError):
        retriever.retrieve(
            RetrievalRequest(
                query="Jean",
                id_dossier="CASE_001",
            )
        )


# ---------------------------------------------------------
# Candidate retrieval configuration tests
# ---------------------------------------------------------

def test_candidate_count_respects_maximum():
    hits = [
        make_hit(
            f"C{i}",
            0.90,
            passage=f"PASS_{i}",
        )
        for i in range(10)
    ]

    config = RetrieverConfig(
        candidate_multiplier=4,
        max_candidate_k=6,
    )

    retriever, _, store = make_retriever(
        hits,
        config=config,
    )

    results = retriever.retrieve(
        RetrievalRequest(
            query="Jean",
            id_dossier="CASE_001",
            top_k=2,
        )
    )

    assert store.calls[0]["top_k"] == 6
    assert len(results) == 2


def test_candidate_count_never_below_top_k():
    config = RetrieverConfig(
        candidate_multiplier=2,
        max_candidate_k=3,
    )

    retriever, _, store = make_retriever(
        config=config
    )

    retriever.retrieve(
        RetrievalRequest(
            query="Jean",
            id_dossier="CASE_001",
            top_k=5,
        )
    )

    assert store.calls[0]["top_k"] == 5


@pytest.mark.parametrize(
    "kwargs",
    [
        {"candidate_multiplier": 0},
        {"candidate_multiplier": -1},
        {"max_candidate_k": 0},
        {"max_candidate_k": -1},
        {"candidate_multiplier": True},
        {"max_candidate_k": True},
    ],
)
def test_invalid_retriever_config(kwargs):
    with pytest.raises(ValueError):
        RetrieverConfig(**kwargs)
