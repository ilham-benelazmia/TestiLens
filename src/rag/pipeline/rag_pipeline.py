
"""
G4/G5 - Complete RAG Pipeline for TestiLens.

Orchestrates adaptive retrieval, session memory, context construction
and optional grounded response generation.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Protocol

from src.rag.schemas import (
    DEFAULT_MIN_SIMILARITY,
    RetrievalRequest,
    VectorSearchHit,
)
from src.rag.context.context_manager import ContextResult
from src.rag.generation.response_generator import (
    GeneratedResponse,
    ResponseGenerator,
)


class RAGPipelineError(RuntimeError):
    """Raised when RAG pipeline orchestration fails."""


class RetrieverProtocol(Protocol):
    def retrieve(self, request: RetrievalRequest) -> list[VectorSearchHit]:
        ...


class ContextManagerProtocol(Protocol):
    def build_context(
        self,
        session_id: str,
        retrieved_hits,
    ) -> ContextResult:
        ...


@dataclass(frozen=True, slots=True)
class RAGPipelineResult:
    """Immutable result produced by the RAG pipeline."""

    request: RetrievalRequest
    retrieved_hits: tuple[VectorSearchHit, ...]
    context_result: ContextResult
    generated_response: GeneratedResponse | None = None

    @property
    def context(self) -> str:
        return self.context_result.text

    @property
    def sources(self):
        return self.context_result.sources

    @property
    def token_count(self) -> int:
        return self.context_result.token_count

    @property
    def is_empty(self) -> bool:
        return self.context_result.is_empty

    @property
    def answer(self) -> str | None:
        if self.generated_response is None:
            return None
        return self.generated_response.answer


class RAGPipeline:
    """
    Coordinates retrieval, memory, context and response generation.

    min_similarity is the lowest similarity accepted for any question, even when
    the request asks for less. A request can only be stricter.
    """

    def __init__(
        self,
        retriever: RetrieverProtocol,
        context_manager: ContextManagerProtocol,
        response_generator: ResponseGenerator | None = None,
        *,
        min_similarity: float = DEFAULT_MIN_SIMILARITY,
    ) -> None:

        if not callable(getattr(retriever, "retrieve", None)):
            raise TypeError("retriever must implement retrieve().")

        if not callable(getattr(context_manager, "build_context", None)):
            raise TypeError("context_manager must implement build_context().")

        if (
            response_generator is not None
            and not callable(getattr(response_generator, "generate", None))
        ):
            raise TypeError(
                "response_generator must implement generate()."
            )

        if (
            isinstance(min_similarity, bool)
            or not isinstance(min_similarity, (int, float))
            or not 0.0 <= min_similarity <= 1.0
        ):
            raise ValueError("min_similarity must be between 0 and 1.")

        self.min_similarity = min_similarity
        self.retriever = retriever
        self.context_manager = context_manager
        self.response_generator = response_generator

    @staticmethod
    def _validate_session_id(session_id: str) -> None:
        if not isinstance(session_id, str) or not session_id.strip():
            raise ValueError("session_id must be a non-empty string.")

    def run(
        self,
        session_id: str,
        request: RetrievalRequest,
    ) -> RAGPipelineResult:
        """
        Execute adaptive retrieval and build session-aware context.
        Does not invoke the LLM.
        """

        self._validate_session_id(session_id)

        if not isinstance(request, RetrievalRequest):
            raise TypeError("request must be a RetrievalRequest.")

        # Passages below the threshold are unrelated to the question.
        if request.min_similarity < self.min_similarity:
            request = replace(request, min_similarity=self.min_similarity)

        # 1. Adaptive retrieval
        try:
            raw_hits = self.retriever.retrieve(request)
        except Exception as exc:
            raise RAGPipelineError(
                "Adaptive retrieval failed."
            ) from exc

        # 2. Validate retrieval results
        if isinstance(raw_hits, (str, bytes)):
            raise RAGPipelineError(
                "Retriever returned an invalid search hit."
            )

        try:
            retrieved_hits = tuple(raw_hits)
        except TypeError as exc:
            raise RAGPipelineError(
                "Retriever returned an invalid search hit."
            ) from exc

        if not all(
            isinstance(hit, VectorSearchHit)
            for hit in retrieved_hits
        ):
            raise RAGPipelineError(
                "Retriever returned an invalid search hit."
            )

        # 3. Build context with session memory
        try:
            context_result = self.context_manager.build_context(
                session_id,
                retrieved_hits,
            )
        except Exception as exc:
            raise RAGPipelineError(
                "Context construction failed."
            ) from exc

        # 4. Validate context
        if not isinstance(context_result, ContextResult):
            raise RAGPipelineError(
                "Context manager returned an invalid context result."
            )

        return RAGPipelineResult(
            request=request,
            retrieved_hits=retrieved_hits,
            context_result=context_result,
        )

    def run_and_generate(
        self,
        session_id: str,
        request: RetrievalRequest,
    ) -> RAGPipelineResult:
        """
        Execute the complete RAG pipeline:
        retrieval -> memory/context -> prompt -> LLM -> answer.

        When no passage matches this question, the answer is an abstention and
        the LLM is not called, even if the session remembers earlier passages:
        those were found for another question.
        """

        if self.response_generator is None:
            raise RAGPipelineError(
                "Response generation is not configured."
            )

        # 1. Retrieve evidence and construct context
        pipeline_result = self.run(
            session_id=session_id,
            request=request,
        )

        if not pipeline_result.retrieved_hits:
            pipeline_result = replace(
                pipeline_result,
                context_result=ContextResult(text="", hits=(), token_count=0),
            )

        # The retriever may make a vague question more precise for the LLM.
        rephrase = getattr(self.retriever, "question_for_llm", None)
        question = rephrase(request) if callable(rephrase) else request.query

        # 2. Generate a grounded answer
        try:
            generated_response = self.response_generator.generate(
                query=question,
                context=pipeline_result.context_result,
            )
        except Exception as exc:
            raise RAGPipelineError(
                "Response generation failed."
            ) from exc

        if not isinstance(generated_response, GeneratedResponse):
            raise RAGPipelineError(
                "Response generator returned an invalid result."
            )

        # The retriever may know why nothing was found, e.g. two witnesses "Amira".
        explain = getattr(self.retriever, "no_answer_message", None)

        if not pipeline_result.retrieved_hits and callable(explain):
            message = explain(pipeline_result.request)
            if message:
                generated_response = replace(generated_response, answer=message)

        # 3. Return the complete result
        return replace(
            pipeline_result,
            generated_response=generated_response,
        )
