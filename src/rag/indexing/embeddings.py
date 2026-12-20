"""G4 / Part 2 - Embedding services.

Both services expose the same interface:

    model_name                    identifies the model; stored with the index
    embed_documents(texts)        -> numpy array (n, dim), float32, L2-normalized
    embed_query(text)             -> tuple[float, ...], L2-normalized
                                     (this is what ``AdaptiveRetriever`` requires)

* ``OllamaEmbeddingService``  : real semantic embeddings through the local Ollama server
  (``/api/embed``), the same server and HTTP style already used by ``OllamaClient``.
  No third-party dependency. Default model: ``bge-m3`` (multilingual, good for French).
  Prepare it once with ``ollama pull bge-m3``.
* ``HashingEmbeddingService`` : deterministic, offline, lexical (hashed words + character
  trigrams). NOT semantic. Meant for tests and for running the whole chain without a model.

Documents and queries must always be embedded by the same model; the vector store
refuses an index built with a different model name or dimension.
"""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import numpy as np


class EmbeddingError(RuntimeError):
    """Raised when embeddings cannot be computed."""


def _validate_texts(texts: Sequence[str]) -> list[str]:
    if isinstance(texts, (str, bytes)):
        raise TypeError("texts must be a sequence of strings.")

    values = list(texts)

    for text in values:
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Every text must be a non-empty string.")

    return values


def _normalized_matrix(rows, expected_rows: int) -> np.ndarray:
    """Validate raw model output and return an L2-normalized float32 matrix."""

    try:
        matrix = np.asarray(rows, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise EmbeddingError("The embeddings must be numeric vectors.") from exc

    if matrix.ndim != 2 or matrix.shape[0] != expected_rows or matrix.shape[1] == 0:
        raise EmbeddingError(
            f"Expected {expected_rows} embeddings of equal non-zero size, "
            f"got an array of shape {matrix.shape}."
        )

    if not np.isfinite(matrix).all():
        raise EmbeddingError("The embeddings contain non-finite values.")

    norms = np.linalg.norm(matrix, axis=1, keepdims=True)

    if (norms == 0).any():
        raise EmbeddingError("The embeddings contain a zero vector.")

    return (matrix / norms).astype(np.float32)


class _EmbeddingServiceBase:
    """Shared public behaviour; subclasses implement ``_embed``."""

    model_name: str

    def _embed(self, texts: list[str]) -> list[list[float]]:  # pragma: no cover
        raise NotImplementedError

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        values = _validate_texts(texts)

        if not values:
            raise ValueError("texts cannot be empty.")

        return _normalized_matrix(self._embed(values), len(values))

    def embed_query(self, text: str) -> tuple[float, ...]:
        if not isinstance(text, str) or not text.strip():
            raise ValueError("text must be a non-empty string.")

        matrix = _normalized_matrix(self._embed([text]), 1)

        return tuple(float(value) for value in matrix[0])


# --------------------------------------------------------------------------- Ollama
@dataclass(frozen=True, slots=True)
class OllamaEmbeddingConfig:
    base_url: str = "http://localhost:11434"
    model: str = "bge-m3"
    timeout: int = 120
    batch_size: int = 16

    def __post_init__(self) -> None:
        if not isinstance(self.base_url, str) or not self.base_url.strip():
            raise ValueError("base_url must be a non-empty string.")

        if not isinstance(self.model, str) or not self.model.strip():
            raise ValueError("model must be a non-empty string.")

        if type(self.timeout) is not int or self.timeout <= 0:
            raise ValueError("timeout must be a positive integer.")

        if type(self.batch_size) is not int or self.batch_size <= 0:
            raise ValueError("batch_size must be a positive integer.")

    @property
    def embed_url(self) -> str:
        return f"{self.base_url.rstrip('/')}/api/embed"


class OllamaEmbeddingService(_EmbeddingServiceBase):
    """Semantic embeddings computed by a local Ollama model."""

    def __init__(self, config: OllamaEmbeddingConfig | None = None) -> None:
        self.config = config or OllamaEmbeddingConfig()

        if not isinstance(self.config, OllamaEmbeddingConfig):
            raise TypeError("config must be an OllamaEmbeddingConfig.")

        self.model_name = f"ollama:{self.config.model}"

    def _embed(self, texts: list[str]) -> list[list[float]]:
        results: list[list[float]] = []
        size = self.config.batch_size

        for start in range(0, len(texts), size):
            results.extend(self._request(texts[start:start + size]))

        return results

    def _request(self, batch: list[str]) -> list[list[float]]:
        payload = {"model": self.config.model, "input": batch}

        request = Request(
            self.config.embed_url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        try:
            with urlopen(request, timeout=self.config.timeout) as response:
                raw = response.read().decode("utf-8")

        except HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise EmbeddingError(
                f"Ollama returned HTTP {exc.code}: {detail} "
                f"(is the model '{self.config.model}' pulled?)"
            ) from exc

        except (URLError, TimeoutError, OSError) as exc:
            raise EmbeddingError(
                f"Could not connect to Ollama at {self.config.base_url}."
            ) from exc

        try:
            embeddings = json.loads(raw)["embeddings"]

        except (json.JSONDecodeError, KeyError, TypeError) as exc:
            raise EmbeddingError("Ollama returned an invalid response.") from exc

        if not isinstance(embeddings, list) or len(embeddings) != len(batch):
            raise EmbeddingError(
                "Ollama returned a different number of embeddings than inputs."
            )

        return embeddings


# --------------------------------------------------------------------------- offline
_STOPWORDS = frozenset(
    "le la les un une des du de et ou en au aux ce cet cette ces il elle ils elles "
    "je tu nous vous on ne pas que qui se sa son ses sur dans par pour avec est suis "
    "ete ai mon ma mes y".split()
)


def _strip_accents(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text.lower())
    return "".join(c for c in decomposed if not unicodedata.combining(c))


class HashingEmbeddingService(_EmbeddingServiceBase):
    """Deterministic lexical embeddings (feature hashing). Not semantic."""

    def __init__(self, dimension: int = 512) -> None:
        if type(dimension) is not int or dimension < 8:
            raise ValueError("dimension must be an integer >= 8.")

        self.dimension = dimension
        self.model_name = f"hashing:{dimension}"

    @staticmethod
    def _features(text: str):
        for word in re.findall(r"[a-z0-9]+", _strip_accents(text)):
            if word in _STOPWORDS or (len(word) == 1 and not word.isdigit()):
                continue

            yield word, 1.0

            if len(word) >= 4:
                padded = f"#{word}#"
                for i in range(len(padded) - 2):
                    yield "~" + padded[i:i + 3], 0.3

    def _embed(self, texts: list[str]) -> list[list[float]]:
        rows = []

        for text in texts:
            vector = np.zeros(self.dimension, dtype=np.float64)

            for feature, weight in self._features(text):
                digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
                number = int.from_bytes(digest, "big")
                sign = 1.0 if (number >> 63) & 1 else -1.0
                vector[number % self.dimension] += sign * weight

            if not vector.any():
                raise EmbeddingError(
                    "The text has no usable words for the hashing embedder."
                )

            rows.append(vector.tolist())

        return rows


def create_embedding_service(kind: str = "ollama", model: str | None = None):
    """Factory used by the scripts: ``ollama`` (default) or ``hashing``."""

    if kind == "ollama":
        config = OllamaEmbeddingConfig(model=model) if model else OllamaEmbeddingConfig()
        return OllamaEmbeddingService(config)

    if kind == "hashing":
        return HashingEmbeddingService()

    raise ValueError(f"Unknown embedder: {kind!r} (expected 'ollama' or 'hashing').")
