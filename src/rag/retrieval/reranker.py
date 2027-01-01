"""
G4 - Reranker for TestiLens.

Similarity compares the question and a passage from a distance. A reranker reads
them together and scores whether the passage answers the question, so it also
rejects questions that sound like the dossier but have no answer in it.

Model: bge-reranker-v2-m3 (multilingual), compressed ONNX version. It runs locally
on the processor, outside Ollama. Install it with scripts/download_reranker.py.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

from src.rag.schemas import RetrievalRequest, VectorSearchHit


DEFAULT_RERANKER_DIR = (
    Path(__file__).resolve().parents[3] / "data" / "models" / "bge-reranker-v2-m3"
)
MODEL_FILE = "model_int8.onnx"
TOKENIZER_FILE = "tokenizer.json"

# Lowest relevance a passage must reach. It looks low because the scale of this model
# is not a percentage. Measured with scripts/evaluate_threshold.py.
DEFAULT_MIN_RELEVANCE = 0.01


class RerankerError(RuntimeError):
    """Raised when the reranker cannot be loaded or used."""


class RerankerProtocol(Protocol):
    def score(self, question: str, passages: Sequence[str]) -> list[float]:
        """Return one relevance between 0 and 1 per passage."""
        ...


class RetrieverProtocol(Protocol):
    def retrieve(self, request: RetrievalRequest, **options) -> list[VectorSearchHit]:
        ...


@dataclass(frozen=True, slots=True)
class RerankedHit:
    hit: VectorSearchHit
    relevance: float


class OnnxReranker:
    """bge-reranker-v2-m3 through onnxruntime."""

    # Passages hold at most 800 characters; this only protects against odd input.
    MAX_TOKENS = 1024
    PAD_ID = 1

    def __init__(self, model_dir: str | Path = DEFAULT_RERANKER_DIR) -> None:
        model_dir = Path(model_dir)

        if not self.is_downloaded(model_dir):
            raise RerankerError(
                f"No reranker in {model_dir}. Run scripts/download_reranker.py."
            )

        try:
            import onnxruntime
            from tokenizers import Tokenizer, Truncation
        except ImportError as exc:
            raise RerankerError(
                'The reranker needs: pip install onnxruntime "tokenizers>=1.0"'
            ) from exc

        try:
            tokenizer = Tokenizer.from_file(str(model_dir / TOKENIZER_FILE))
            tokenizer.truncation = Truncation(max_length=self.MAX_TOKENS)
            self._tokenizer = tokenizer.compile()
            self._session = onnxruntime.InferenceSession(
                str(model_dir / MODEL_FILE), providers=["CPUExecutionProvider"]
            )
        except Exception as exc:
            raise RerankerError(f"The reranker could not be loaded: {exc}") from exc

    @staticmethod
    def is_downloaded(model_dir: str | Path = DEFAULT_RERANKER_DIR) -> bool:
        return all((Path(model_dir) / name).is_file() for name in (MODEL_FILE, TOKENIZER_FILE))

    def score(self, question: str, passages: Sequence[str]) -> list[float]:
        if not passages:
            return []

        encoded = self._tokenizer.encode_batch([(question, text) for text in passages])
        length = max(len(item.ids) for item in encoded)
        input_ids = np.full((len(encoded), length), self.PAD_ID, dtype=np.int64)
        attention_mask = np.zeros((len(encoded), length), dtype=np.int64)

        for row, item in enumerate(encoded):
            input_ids[row, :len(item.ids)] = item.ids
            attention_mask[row, :len(item.ids)] = 1

        logits = self._session.run(
            None, {"input_ids": input_ids, "attention_mask": attention_mask}
        )[0].reshape(-1)

        return [float(value) for value in 1.0 / (1.0 + np.exp(-logits))]


def passage_text(hit: VectorSearchHit) -> str:
    """An answer is only clear with the interview question it replies to."""

    question = hit.chunk.metadata.get("question")

    return f"{question} {hit.chunk.text}" if question else hit.chunk.text


class RerankingRetriever:
    """
    Wrap a retriever: keep only the passages that answer the question.

    The wrapped retriever still applies the dossier and interview filters. The
    similarity of each hit is unchanged; only the order and the selection change.
    """

    def __init__(
        self,
        retriever: RetrieverProtocol,
        reranker: RerankerProtocol,
        *,
        min_relevance: float = DEFAULT_MIN_RELEVANCE,
    ) -> None:
        if not callable(getattr(retriever, "retrieve", None)):
            raise TypeError("retriever must implement retrieve().")

        if not callable(getattr(reranker, "score", None)):
            raise TypeError("reranker must implement score().")

        if (
            isinstance(min_relevance, bool)
            or not isinstance(min_relevance, (int, float))
            or not 0.0 <= min_relevance <= 1.0
        ):
            raise ValueError("min_relevance must be between 0 and 1.")

        self.retriever = retriever
        self.reranker = reranker
        self.min_relevance = min_relevance

    def rerank(self, request: RetrievalRequest, **options) -> list[RerankedHit]:
        """
        Every candidate with its relevance, best first (nothing is removed).
        options go to the wrapped retriever, for example id_personne.
        """

        hits = list(self.retriever.retrieve(request, **options))
        scores = self.reranker.score(request.query, [passage_text(hit) for hit in hits])

        if len(scores) != len(hits):
            raise RerankerError("The reranker returned a wrong number of scores.")

        ranked = [RerankedHit(hit, score) for hit, score in zip(hits, scores)]

        return sorted(ranked, key=lambda item: -item.relevance)

    def retrieve(self, request: RetrievalRequest, **options) -> list[VectorSearchHit]:
        return [
            item.hit for item in self.rerank(request, **options)
            if item.relevance >= self.min_relevance
        ]
