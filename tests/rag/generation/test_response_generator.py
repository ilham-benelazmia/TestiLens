
import pytest

from src.rag.context.context_manager import ContextResult
from src.rag.generation.response_generator import (
    ResponseGenerationError,
    ResponseGenerator,
)
from src.rag.schemas import DocumentChunk, VectorSearchHit


class FakeLLM:
    def __init__(self, answer="The answer is Paris."):
        self.answer = answer
        self.calls = []

    def generate(self, prompt, *, system_prompt=None):
        self.calls.append((prompt, system_prompt))
        return self.answer


def make_context():
    chunk = DocumentChunk(
        chunk_id="CHUNK_001",
        text="The interview took place in Paris.",
        id_dossier="CASE_001",
        id_entretien="INTERVIEW_001",
        id_passage="PASSAGE_001",
        source_start=0,
        source_end=35,
    )

    hit = VectorSearchHit(
        chunk=chunk,
        similarity=0.95,
    )

    return ContextResult(
        text="[Dossier: CASE_001]\nThe interview took place in Paris.",
        hits=(hit,),
        token_count=20,
    )


def test_generates_answer():
    llm = FakeLLM()
    generator = ResponseGenerator(llm_client=llm)

    result = generator.generate(
        "Where did the interview take place?",
        make_context(),
    )

    assert result.answer == "The answer is Paris."
    assert result.is_abstained is False
    assert result.context_token_count == 20
    assert len(llm.calls) == 1


def test_preserves_source_identifiers():
    result = ResponseGenerator(
        llm_client=FakeLLM()
    ).generate("Question?", make_context())

    assert result.sources == (
        ("CASE_001", "INTERVIEW_001", "PASSAGE_001", "CHUNK_001"),
    )


def test_empty_context_does_not_call_llm():
    llm = FakeLLM()
    generator = ResponseGenerator(llm_client=llm)

    context = ContextResult(
        text="",
        hits=(),
        token_count=0,
    )

    result = generator.generate("Question?", context)

    assert result.is_abstained is True
    assert result.sources == ()
    assert result.answer == generator.INSUFFICIENT_CONTEXT_ANSWER
    assert len(llm.calls) == 0


def test_llm_exception_is_wrapped():
    class BrokenLLM:
        def generate(self, prompt, *, system_prompt=None):
            raise RuntimeError("Connection failed")

    generator = ResponseGenerator(llm_client=BrokenLLM())

    with pytest.raises(
        ResponseGenerationError,
        match="Grounded response generation failed",
    ):
        generator.generate("Question?", make_context())


def test_empty_llm_answer_is_rejected():
    generator = ResponseGenerator(
        llm_client=FakeLLM(answer="   ")
    )

    with pytest.raises(ResponseGenerationError):
        generator.generate("Question?", make_context())


@pytest.mark.parametrize("query", ["", "   ", None])
def test_rejects_invalid_query(query):
    generator = ResponseGenerator(llm_client=FakeLLM())

    with pytest.raises(ValueError):
        generator.generate(query, make_context())


def test_rejects_invalid_context():
    generator = ResponseGenerator(llm_client=FakeLLM())

    with pytest.raises(TypeError):
        generator.generate("Question?", "invalid")
