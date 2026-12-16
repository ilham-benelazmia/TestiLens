
"""
G4/G5 - Complete RAG Pipeline for TestiLens.

Orchestrates adaptive retrieval, session memory, context construction
and optional grounded response generation.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Protocol

from src.rag.schemas import RetrievalRequest, VectorSearchHit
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
    """Coordinates retrieval, memory, context and response generation."""

    def __init__(
        self,
        retriever: RetrieverProtocol,
        context_manager: ContextManagerProtocol,
        response_generator: ResponseGenerator | None = None,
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

        # 2. Generate a grounded answer
        try:
            generated_response = self.response_generator.generate(
                query=request.query,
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

        # 3. Return the complete result
        return replace(
            pipeline_result,
            generated_response=generated_response,
        )
