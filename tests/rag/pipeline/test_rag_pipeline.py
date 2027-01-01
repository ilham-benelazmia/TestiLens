
from src.rag.generation.response_generator import (
    ResponseGenerator,
)
import pytest

from dataclasses import replace

from src.rag.schemas import (
    DEFAULT_MIN_SIMILARITY,
    DocumentChunk,
    RetrievalRequest,
    VectorSearchHit,
)
from src.rag.memory.memory_manager import MemoryManager
from src.rag.context.context_manager import (
    ContextManager,
)
from src.rag.pipeline.rag_pipeline import (
    RAGPipeline,
    RAGPipelineError,
)


class FakeRetriever:
    """Mock retriever for isolated integration tests."""

    def __init__(self, results=None):
        self.results = results or []
        self.calls = []

    def retrieve(self, request):
        self.calls.append(request)
        return self.results


def make_hit(
    chunk_id="chunk_001",
    text="The suspect was seen near the building.",
    similarity=0.95,
):
    chunk = DocumentChunk(
        chunk_id=chunk_id,
        text=text,
        id_dossier="CASE_001",
        id_entretien="INTERVIEW_001",
        id_passage="PASSAGE_001",
        source_start=0,
        source_end=len(text),
    )

    return VectorSearchHit(
        chunk=chunk,
        similarity=similarity,
    )


def make_pipeline(results=None):
    retriever = FakeRetriever(results)

    memory = MemoryManager()

    context_manager = ContextManager(
        memory_manager=memory,
    )

    pipeline = RAGPipeline(
        retriever=retriever,
        context_manager=context_manager,
    )

    return pipeline, retriever, memory


def test_pipeline_retrieves_and_builds_context():

    hit = make_hit()

    pipeline, retriever, memory = make_pipeline([hit])

    request = RetrievalRequest(
        query="Where was the suspect seen?",
        id_dossier="CASE_001",
        top_k=5,
    )

    result = pipeline.run(
        session_id="session_001",
        request=request,
    )

    assert len(retriever.calls) == 1
    # Only the threshold differs: the pipeline applies its minimum.
    assert retriever.calls[0] == replace(
        request, min_similarity=DEFAULT_MIN_SIMILARITY
    )

    assert len(result.retrieved_hits) == 1
    assert hit in result.retrieved_hits

    assert "suspect" in result.context
    assert result.token_count > 0

    assert result.sources == (
        (
            "CASE_001",
            "INTERVIEW_001",
            "PASSAGE_001",
            "chunk_001",
        ),
    )

    assert memory.session_size("session_001") == 1


def test_pipeline_reuses_session_memory():

    hit = make_hit()

    pipeline, retriever, memory = make_pipeline([hit])

    first_request = RetrievalRequest(
        query="Where was the suspect seen?",
        id_dossier="CASE_001",
    )

    second_request = RetrievalRequest(
        query="Tell me more.",
        id_dossier="CASE_001",
    )

    first_result = pipeline.run(
        "session_001",
        first_request,
    )

    # The retriever now returns no new evidence.
    retriever.results = []

    second_result = pipeline.run(
        "session_001",
        second_request,
    )

    assert len(first_result.retrieved_hits) == 1

    assert len(second_result.retrieved_hits) == 0

    # Previous evidence is recovered from session memory.
    assert "suspect" in second_result.context

    assert len(second_result.context_result.hits) == 1

    assert memory.session_size("session_001") == 1


def test_pipeline_isolates_sessions():

    hit = make_hit()

    pipeline, retriever, memory = make_pipeline([hit])

    request = RetrievalRequest(
        query="Find the evidence.",
        id_dossier="CASE_001",
    )

    first = pipeline.run(
        "session_001",
        request,
    )

    retriever.results = []

    second = pipeline.run(
        "session_002",
        request,
    )

    assert not first.is_empty
    assert second.is_empty

    assert memory.session_size("session_001") == 1
    assert memory.session_size("session_002") == 0


def test_pipeline_handles_empty_retrieval():

    pipeline, _, _ = make_pipeline([])

    request = RetrievalRequest(
        query="Unknown information",
        id_dossier="CASE_001",
    )

    result = pipeline.run(
        "session_001",
        request,
    )

    assert result.is_empty
    assert result.context == ""
    assert result.retrieved_hits == ()
    assert result.token_count == 0
    assert result.sources == ()


def test_pipeline_rejects_empty_session():

    pipeline, _, _ = make_pipeline([])

    request = RetrievalRequest(
        query="Test query",
        id_dossier="CASE_001",
    )

    with pytest.raises(ValueError):
        pipeline.run("", request)


def test_pipeline_rejects_invalid_request():

    pipeline, _, _ = make_pipeline([])

    with pytest.raises(TypeError):
        pipeline.run(
            "session_001",
            "invalid request",
        )


def test_pipeline_wraps_retrieval_errors():

    class BrokenRetriever:

        def retrieve(self, request):
            raise RuntimeError("Database unavailable")

    pipeline = RAGPipeline(
        retriever=BrokenRetriever(),
        context_manager=ContextManager(
            MemoryManager()
        ),
    )

    request = RetrievalRequest(
        query="Test query",
        id_dossier="CASE_001",
    )

    with pytest.raises(
        RAGPipelineError,
        match="Adaptive retrieval failed",
    ):
        pipeline.run("session_001", request)


def test_pipeline_rejects_invalid_retriever_results():

    pipeline, retriever, _ = make_pipeline([])

    retriever.results = ["invalid hit"]

    request = RetrievalRequest(
        query="Test query",
        id_dossier="CASE_001",
    )

    with pytest.raises(
        RAGPipelineError,
        match="invalid search hit",
    ):
        pipeline.run("session_001", request)


class FakeLLM:
    """Fake LLM to test integration without Ollama."""

    def __init__(self):
        self.calls = []

    def generate(self, prompt, *, system_prompt=None):
        self.calls.append({
            "prompt": prompt,
            "system_prompt": system_prompt,
        })
        return "The suspect was seen near the building."


def test_pipeline_integrates_retrieval_context_and_generation():

    hit = make_hit()

    retriever = FakeRetriever([hit])
    memory = MemoryManager()

    context_manager = ContextManager(
        memory_manager=memory,
    )

    fake_llm = FakeLLM()

    response_generator = ResponseGenerator(
        llm_client=fake_llm,
    )

    pipeline = RAGPipeline(
        retriever=retriever,
        context_manager=context_manager,
        response_generator=response_generator,
    )

    request = RetrievalRequest(
        query="Where was the suspect seen?",
        id_dossier="CASE_001",
        top_k=5,
    )

    result = pipeline.run_and_generate(
        session_id="session_001",
        request=request,
    )

    assert len(retriever.calls) == 1

    assert len(result.retrieved_hits) == 1

    assert result.generated_response is not None

    assert result.answer == (
        "The suspect was seen near the building."
    )

    assert result.generated_response.is_abstained is False

    assert result.sources == result.generated_response.sources

    assert len(fake_llm.calls) == 1

    assert memory.session_size("session_001") == 1


def test_pipeline_does_not_call_llm_without_evidence():

    retriever = FakeRetriever([])

    memory = MemoryManager()

    context_manager = ContextManager(
        memory_manager=memory,
    )

    fake_llm = FakeLLM()

    response_generator = ResponseGenerator(
        llm_client=fake_llm,
    )

    pipeline = RAGPipeline(
        retriever=retriever,
        context_manager=context_manager,
        response_generator=response_generator,
    )

    request = RetrievalRequest(
        query="What happened?",
        id_dossier="CASE_001",
    )

    result = pipeline.run_and_generate(
        session_id="session_001",
        request=request,
    )

    assert result.is_empty

    assert result.generated_response is not None

    assert result.generated_response.is_abstained is True

    assert fake_llm.calls == []

    assert result.sources == ()


def test_pipeline_requires_generator_for_generation():

    pipeline, _, _ = make_pipeline([])

    request = RetrievalRequest(
        query="Test query",
        id_dossier="CASE_001",
    )

    with pytest.raises(
        RAGPipelineError,
        match="Response generation is not configured",
    ):
        pipeline.run_and_generate(
            session_id="session_001",
            request=request,
        )


# ---- similarity threshold


@pytest.mark.parametrize(
    "asked, pipeline_minimum, used",
    [
        (0.0, 0.45, 0.45),
        (0.3, 0.45, 0.45),
        (0.6, 0.45, 0.6),
        (0.0, 0.0, 0.0),
    ],
)
def test_pipeline_threshold_is_a_minimum(asked, pipeline_minimum, used):
    retriever = FakeRetriever([make_hit()])
    pipeline = RAGPipeline(
        retriever=retriever,
        context_manager=ContextManager(MemoryManager()),
        min_similarity=pipeline_minimum,
    )

    result = pipeline.run(
        "session_001",
        RetrievalRequest(
            query="Question?",
            id_dossier="CASE_001",
            min_similarity=asked,
        ),
    )

    assert retriever.calls[0].min_similarity == used
    assert result.request.min_similarity == used


@pytest.mark.parametrize("value", [-0.1, 1.1, True, "0.4", float("nan")])
def test_pipeline_rejects_an_invalid_threshold(value):
    with pytest.raises(ValueError, match="min_similarity"):
        RAGPipeline(
            retriever=FakeRetriever(),
            context_manager=ContextManager(MemoryManager()),
            min_similarity=value,
        )


def test_unrelated_question_does_not_use_the_session_memory():
    """A first good question must not open the door to an unrelated one."""

    retriever = FakeRetriever([make_hit()])
    fake_llm = FakeLLM()
    pipeline = RAGPipeline(
        retriever=retriever,
        context_manager=ContextManager(MemoryManager()),
        response_generator=ResponseGenerator(llm_client=fake_llm),
    )

    pipeline.run_and_generate(
        "session_001",
        RetrievalRequest(query="Where was the suspect?", id_dossier="CASE_001"),
    )
    assert len(fake_llm.calls) == 1

    retriever.results = []
    result = pipeline.run_and_generate(
        "session_001",
        RetrievalRequest(query="Capitale du Japon ?", id_dossier="CASE_001"),
    )

    assert len(fake_llm.calls) == 1
    assert result.generated_response.is_abstained is True
    assert result.answer == ResponseGenerator.INSUFFICIENT_CONTEXT_ANSWER
    assert result.sources == ()
