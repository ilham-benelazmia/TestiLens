
import pytest

from src.rag.context.context_manager import ContextResult
from src.rag.generation.prompt_builder import (
    PromptBuilder,
    SYSTEM_PROMPT,
)
from src.rag.schemas import DocumentChunk, VectorSearchHit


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
        token_count=15,
    )


def test_build_prompt_contains_question_and_evidence():
    context = make_context()

    prompt = PromptBuilder().build(
        "Where did the interview take place?",
        context,
    )

    assert "Where did the interview take place?" in prompt
    assert "The interview took place in Paris." in prompt
    assert "RETRIEVED EVIDENCE" in prompt


def test_system_prompt_requires_grounded_answers():
    assert "Never invent facts" in SYSTEM_PROMPT
    assert "evidence" in SYSTEM_PROMPT.lower()


@pytest.mark.parametrize("query", ["", "   ", None])
def test_rejects_invalid_query(query):
    with pytest.raises(ValueError):
        PromptBuilder().build(query, make_context())


def test_rejects_invalid_context():
    with pytest.raises(TypeError):
        PromptBuilder().build("Test question", "invalid context")


def test_rejects_empty_context():
    empty_context = ContextResult(
        text="",
        hits=(),
        token_count=0,
    )

    with pytest.raises(ValueError):
        PromptBuilder().build("Test question", empty_context)
