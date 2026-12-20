"""Part 2 - embedding services."""

from __future__ import annotations

import io
import json
from unittest.mock import MagicMock, patch
from urllib.error import HTTPError, URLError

import numpy as np
import pytest

from src.rag.indexing.embeddings import (
    EmbeddingError,
    HashingEmbeddingService,
    OllamaEmbeddingConfig,
    OllamaEmbeddingService,
    create_embedding_service,
)


# ------------------------------------------------------------------ hashing (offline)
def test_hashing_is_deterministic_and_normalized():
    a = HashingEmbeddingService().embed_documents(["un badge magnétique bleu"])
    b = HashingEmbeddingService().embed_documents(["un badge magnétique bleu"])

    assert a.shape == (1, 512) and a.dtype == np.float32
    assert np.array_equal(a, b)
    assert np.linalg.norm(a[0]) == pytest.approx(1.0, abs=1e-5)


def test_hashing_query_and_document_vectors_are_identical():
    service = HashingEmbeddingService()
    text = "le registre indique une sortie à 21 h 32"

    assert np.allclose(service.embed_query(text), service.embed_documents([text])[0])


def test_hashing_related_texts_are_closer_than_unrelated_ones():
    service = HashingEmbeddingService()
    query = service.embed_query("badge magnétique bleu")
    docs = service.embed_documents(
        [
            "J'ai remarqué un badge magnétique bleu.",
            "Le coffre a été ouvert avec un code valide.",
        ]
    )

    scores = docs @ np.asarray(query)
    assert scores[0] > scores[1]


def test_hashing_ignores_accents_and_case():
    service = HashingEmbeddingService()

    assert np.allclose(
        service.embed_query("Magnétique"), service.embed_query("MAGNETIQUE")
    )


@pytest.mark.parametrize("bad", ["", "   ", None, 3])
def test_invalid_query_is_rejected(bad):
    with pytest.raises(ValueError):
        HashingEmbeddingService().embed_query(bad)


def test_text_without_usable_words_is_rejected():
    with pytest.raises(EmbeddingError):
        HashingEmbeddingService().embed_query("? ! ...")


def test_embed_documents_validation():
    service = HashingEmbeddingService()

    with pytest.raises(ValueError):
        service.embed_documents([])
    with pytest.raises(TypeError):
        service.embed_documents("a single string")
    with pytest.raises(ValueError):
        service.embed_documents(["ok", "  "])


@pytest.mark.parametrize("dimension", [0, 4, -1, True, 64.0])
def test_invalid_hashing_dimension(dimension):
    with pytest.raises(ValueError):
        HashingEmbeddingService(dimension)


# ------------------------------------------------------------------ Ollama (mocked HTTP)
def fake_urlopen(dimension=3):
    """Return an urlopen replacement answering with one vector per input text."""
    calls = []

    def _urlopen(request, timeout=None):
        payload = json.loads(request.data.decode("utf-8"))
        calls.append((request, payload, timeout))
        vectors = [[float(i + 1)] + [0.5] * (dimension - 1) for i, _ in enumerate(payload["input"])]
        response = MagicMock()
        response.read.return_value = json.dumps({"embeddings": vectors}).encode("utf-8")
        context = MagicMock()
        context.__enter__.return_value = response
        return context

    return _urlopen, calls


def test_ollama_request_format_and_normalized_output():
    urlopen, calls = fake_urlopen(dimension=4)

    with patch("src.rag.indexing.embeddings.urlopen", urlopen):
        service = OllamaEmbeddingService()
        matrix = service.embed_documents(["premier", "second"])

    request, payload, timeout = calls[0]
    assert request.full_url == "http://localhost:11434/api/embed"
    assert payload == {"model": "bge-m3", "input": ["premier", "second"]}
    assert timeout == 120
    assert service.model_name == "ollama:bge-m3"
    assert matrix.shape == (2, 4)
    assert np.allclose(np.linalg.norm(matrix, axis=1), 1.0, atol=1e-5)


def test_ollama_batches_requests():
    urlopen, calls = fake_urlopen()
    config = OllamaEmbeddingConfig(batch_size=2, model="other-model")

    with patch("src.rag.indexing.embeddings.urlopen", urlopen):
        matrix = OllamaEmbeddingService(config).embed_documents([f"texte {i}" for i in range(5)])

    assert [len(payload["input"]) for _, payload, _ in calls] == [2, 2, 1]
    assert matrix.shape[0] == 5
    assert all(payload["model"] == "other-model" for _, payload, _ in calls)


def test_ollama_query_returns_tuple_of_floats():
    urlopen, _ = fake_urlopen()

    with patch("src.rag.indexing.embeddings.urlopen", urlopen):
        vector = OllamaEmbeddingService().embed_query("question")

    assert isinstance(vector, tuple) and len(vector) == 3
    assert all(isinstance(value, float) for value in vector)


def test_ollama_connection_error_is_wrapped():
    with patch("src.rag.indexing.embeddings.urlopen", side_effect=URLError("refused")):
        with pytest.raises(EmbeddingError, match="Could not connect"):
            OllamaEmbeddingService().embed_query("question")


def test_ollama_http_error_mentions_the_model():
    error = HTTPError("http://x", 404, "nf", {}, io.BytesIO(b'{"error":"model not found"}'))

    with patch("src.rag.indexing.embeddings.urlopen", side_effect=error):
        with pytest.raises(EmbeddingError, match="pulled"):
            OllamaEmbeddingService().embed_query("question")


@pytest.mark.parametrize(
    "body",
    [
        b"not json",
        json.dumps({"other": 1}).encode(),
        json.dumps({"embeddings": [[1.0, 2.0], [1.0, 2.0]]}).encode(),  # 2 vectors for 1 input
        json.dumps({"embeddings": [[0.0, 0.0]]}).encode(),  # zero vector
        json.dumps({"embeddings": [["a", "b"]]}).encode(),  # not numeric
        json.dumps({"embeddings": [[]]}).encode(),  # empty vector
    ],
)
def test_ollama_invalid_responses_are_rejected(body):
    response = MagicMock()
    response.read.return_value = body
    context = MagicMock()
    context.__enter__.return_value = response

    with patch("src.rag.indexing.embeddings.urlopen", return_value=context):
        with pytest.raises(EmbeddingError):
            OllamaEmbeddingService().embed_query("question")


@pytest.mark.parametrize(
    "kwargs",
    [{"model": " "}, {"base_url": ""}, {"timeout": 0}, {"batch_size": 0}, {"batch_size": True}],
)
def test_invalid_ollama_config(kwargs):
    with pytest.raises(ValueError):
        OllamaEmbeddingConfig(**kwargs)


def test_factory():
    assert isinstance(create_embedding_service("hashing"), HashingEmbeddingService)
    assert create_embedding_service("ollama", "nomic-embed-text").model_name == "ollama:nomic-embed-text"

    with pytest.raises(ValueError):
        create_embedding_service("openai")
