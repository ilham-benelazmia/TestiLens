"""Default threshold: scripts/ask.py and scripts/evaluate_threshold.py (no Ollama needed)."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from src.rag.indexing.index_builder import build_index
from src.rag.retrieval.reranker import (
    DEFAULT_MIN_RELEVANCE,
    OnnxReranker,
    RerankerError,
    RerankingRetriever,
)
from src.rag.schemas import (
    DEFAULT_MIN_SIMILARITY,
    DocumentChunk,
    RetrievalRequest,
    VectorSearchHit,
)

ROOT = Path(__file__).resolve().parents[2]


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def make_chunk(text="Le registre mentionne une sortie.", number=1, **metadata):
    return DocumentChunk(
        chunk_id=f"CASE_001/interview_001#0{number}:chunk:0",
        text=text,
        id_dossier="CASE_001",
        id_entretien="CASE_001/interview_001",
        id_passage=f"CASE_001/interview_001#0{number}",
        source_start=0,
        source_end=len(text),
        metadata=metadata,
    )


class FakeBgeM3:
    """The question has a similarity of 0.42 with the only passage."""

    model_name = "ollama:bge-m3"

    def embed_documents(self, texts):
        return np.array([[1.0, 0.0]] * len(texts), dtype=np.float32)

    def embed_query(self, text):
        return (0.42, float(np.sqrt(1 - 0.42**2)))


@pytest.fixture
def ask(monkeypatch, tmp_path):
    script = load_script("ask")
    build_index([make_chunk()], FakeBgeM3(), tmp_path)
    monkeypatch.setattr(script, "create_embedding_service", lambda *_: FakeBgeM3())
    monkeypatch.setattr(script, "freshness_warning", lambda *_: None)

    # The reranker is not installed, whatever this computer has.
    def no_reranker():
        raise RerankerError("Run scripts/download_reranker.py.")

    monkeypatch.setattr(script, "OnnxReranker", no_reranker)

    # Any call to the LLM fails: Ollama is not used in these tests.
    def no_llm(*_, **__):
        raise AssertionError("the LLM was called")

    monkeypatch.setattr("src.rag.generation.llm_client.OllamaClient.generate", no_llm)

    def run(*extra):
        return script.main(
            ["Capitale du Japon ?", "--dossier", "CASE_001", "--index-dir", str(tmp_path), *extra]
        )

    run.script = script
    return run


def test_ask_uses_the_default_threshold_and_does_not_call_the_llm(ask, capsys):
    assert ask("--generate") == 0

    out = capsys.readouterr().out
    assert f"similarity >= {DEFAULT_MIN_SIMILARITY:g}" in out
    assert "NOTE: reranker not used" in out
    assert "no passage answers the question" in out
    assert "Les documents disponibles ne contiennent pas assez" in out


def test_ask_threshold_can_be_lowered(ask, capsys):
    assert ask("--min-similarity", "0.4") == 0
    assert "0.420  CASE_001/interview_001#01" in capsys.readouterr().out


def test_evaluation_counts():
    script = load_script("evaluate_threshold")

    class Retriever:
        def retrieve(self, request):
            similarity = {"a": 0.6, "b": 0.3, "c": 0.5}[request.query]
            return [VectorSearchHit(make_chunk(), similarity)]

    rows = [
        {"question": "a", "categorie": "liee", "passage_attendu": "REGISTRE"},
        {"question": "a", "categorie": "liee", "passage_attendu": "badge"},
        {"question": "b", "categorie": "hors_sujet"},
        {"question": "c", "categorie": "absente"},
    ]
    score = script.similarity_scores(Retriever())
    results = script.measure(score, [{"id_dossier": "CASE_001", **r} for r in rows])

    # The second question finds a passage, but not the right one.
    assert script.counts(results, 0.45) == {
        "liee": (1, 2), "hors_sujet": (0, 1), "absente": (1, 1),
    }


def test_question_file_is_consistent_with_the_index():
    questions = json.loads(
        (ROOT / "data/evaluation/questions_seuil_g4.json").read_text(encoding="utf-8")
    )
    index = ROOT / "data/index/g4/chunks.jsonl"

    if not index.is_file():
        pytest.skip("no index")

    with index.open(encoding="utf-8") as lines:
        chunks = [json.loads(line) for line in lines]

    for row in questions:
        texts = [c["text"].lower() for c in chunks if c["id_dossier"] == row["id_dossier"]]
        assert texts, row
        assert ("passage_attendu" in row) == (row["categorie"] == "liee")
        if row["categorie"] == "liee":
            assert any(row["passage_attendu"].lower() in t for t in texts), row

    cases = {part: {q["id_dossier"] for q in questions if q["partie"] == part}
             for part in ("calibration", "validation", "test")}
    assert len(set.union(*cases.values())) == sum(map(len, cases.values()))


# ---- reranker


class FakeReranker:
    def __init__(self, scores):
        self.scores = scores
        self.calls = []

    def score(self, question, passages):
        self.calls.append((question, list(passages)))
        return self.scores[:len(passages)]


class FakeRetriever:
    def __init__(self, hits):
        self.hits = hits

    def retrieve(self, request):
        return self.hits


REQUEST = RetrievalRequest(query="Question ?", id_dossier="CASE_001")


def test_reranker_filters_and_sorts_without_changing_the_similarity():
    hits = [VectorSearchHit(make_chunk(number=n), s) for n, s in ((1, 0.6), (2, 0.5), (3, 0.4))]
    search = RerankingRetriever(
        FakeRetriever(hits), FakeReranker([0.002, DEFAULT_MIN_RELEVANCE, 0.9])
    )

    assert search.retrieve(REQUEST) == [hits[2], hits[1]]
    assert [item.hit for item in search.rerank(REQUEST)] == [hits[2], hits[1], hits[0]]


def test_reranker_reads_the_interview_question_with_the_answer():
    reranker = FakeReranker([0.9, 0.9])
    hits = [
        VectorSearchHit(make_chunk("Je suis voisin.", 1, question="Quel est votre lien ?"), 0.5),
        VectorSearchHit(make_chunk("Une déclaration.", 2), 0.5),
    ]
    RerankingRetriever(FakeRetriever(hits), reranker).retrieve(REQUEST)

    assert reranker.calls == [
        ("Question ?", ["Quel est votre lien ? Je suis voisin.", "Une déclaration."])
    ]


def test_reranker_rejects_a_wrong_number_of_scores_and_invalid_settings():
    hits = [VectorSearchHit(make_chunk(), 0.5)]

    with pytest.raises(RerankerError):
        RerankingRetriever(FakeRetriever(hits), FakeReranker([])).retrieve(REQUEST)

    with pytest.raises(ValueError):
        RerankingRetriever(FakeRetriever(hits), FakeReranker([]), min_relevance=2)


def test_missing_reranker_is_explained(tmp_path):
    with pytest.raises(RerankerError, match="download_reranker"):
        OnnxReranker(tmp_path)


def test_ask_uses_the_reranker_when_it_is_installed(ask, monkeypatch, capsys):
    monkeypatch.setattr(ask.script, "OnnxReranker", lambda: FakeReranker([0.8]))

    assert ask() == 0
    out = capsys.readouterr().out
    # 0.42 is below the similarity threshold: the reranker decides alone.
    assert "RETRIEVED (reranker" in out and "0.420  CASE_001/interview_001#01" in out

    assert ask("--no-reranker") == 0
    assert "no passage answers the question" in capsys.readouterr().out


def test_real_reranker_if_installed():
    pytest.importorskip("onnxruntime")
    pytest.importorskip("tokenizers")

    if not OnnxReranker.is_downloaded():
        pytest.skip("reranker not downloaded")

    passage = "Le sifflet a été retrouvé sous le banc 4."
    related, unrelated = (
        OnnxReranker().score(question, [passage, "Autre texte bien plus long. " * 5])[0]
        for question in ("Où a-t-on retrouvé le sifflet ?", "Qui a peint la Joconde ?")
    )

    assert related > 0.5 and unrelated < DEFAULT_MIN_RELEVANCE
