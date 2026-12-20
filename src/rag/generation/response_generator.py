
"""
Grounded response generation for TestiLens.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from src.rag.context.context_manager import ContextResult
from src.rag.generation.llm_client import (
    LLMClientError,
    OllamaClient,
)
from src.rag.generation.prompt_builder import (
    SYSTEM_PROMPT,
    PromptBuilder,
)


class ResponseGenerationError(RuntimeError):
    """Raised when response generation fails."""


class LLMClientProtocol(Protocol):
    def generate(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
    ) -> str:
        ...


@dataclass(frozen=True, slots=True)
class GeneratedResponse:
    """Generated answer and its evidence traceability."""

    answer: str
    sources: tuple[tuple[str, str, str, str], ...]
    context_token_count: int
    is_abstained: bool

    @property
    def is_empty(self) -> bool:
        return not self.answer.strip()


class ResponseGenerator:
    """Generate evidence-grounded answers from RAG context."""

    INSUFFICIENT_CONTEXT_ANSWER = (
        "The available documents do not contain enough information "
        "to answer this question."
    )

    def __init__(
        self,
        llm_client: LLMClientProtocol | None = None,
        prompt_builder: PromptBuilder | None = None,
    ) -> None:

        self.llm_client = llm_client or OllamaClient()
        self.prompt_builder = prompt_builder or PromptBuilder()

        if not callable(getattr(self.llm_client, "generate", None)):
            raise TypeError("llm_client must implement generate().")

        if not callable(getattr(self.prompt_builder, "build", None)):
            raise TypeError("prompt_builder must implement build().")

    def generate(
        self,
        query: str,
        context: ContextResult,
    ) -> GeneratedResponse:

        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string.")

        if not isinstance(context, ContextResult):
            raise TypeError("context must be a ContextResult.")

        sources = context.sources

        # Never invoke the LLM without supporting evidence.
        if context.is_empty or not context.text.strip():
            return GeneratedResponse(
                answer=self.INSUFFICIENT_CONTEXT_ANSWER,
                sources=(),
                context_token_count=context.token_count,
                is_abstained=True,
            )

        try:
            prompt = self.prompt_builder.build(query, context)

            answer = self.llm_client.generate(
                prompt,
                system_prompt=SYSTEM_PROMPT,
            )

        except Exception as exc:
            raise ResponseGenerationError(
                "Grounded response generation failed."
            ) from exc

        if not isinstance(answer, str) or not answer.strip():
            raise ResponseGenerationError(
                "The LLM returned an empty or invalid answer."
            )

        return GeneratedResponse(
            answer=answer.strip(),
            sources=sources,
            context_token_count=context.token_count,
            is_abstained=False,
        )
