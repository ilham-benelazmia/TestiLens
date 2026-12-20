"""Part 1 + Part 2 together, on a real in-memory G2 database:

database -> chunks -> embeddings -> persisted index -> AdaptiveRetriever -> RAGPipeline
and the two command-line scripts."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from src.ingestion.text_utils import normalize_ws
from src.nlp.data_loader.interview_loader import load_interview
from src.rag.context.context_manager import ContextManager
from src.rag.indexing.embeddings import HashingEmbeddingService
from src.rag.indexing.index_builder import build_index, load_retriever
from src.rag.indexing.loader import build_chunks
from src.rag.memory.memory_manager import MemoryManager
from src.rag.pipeline.rag_pipeline import RAGPipeline
from src.rag.generation.response_generator import ResponseGenerator
from src.rag.schemas import RetrievalRequest

from .conftest import add_dossier, add_interview, make_interview
from .test_loader import export_like_g3

SCRIPTS = Path(__file__).resolve().parents[3] / "scripts"


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture()
def corpus_db(Session):
    """Two dossiers with different testimonies but identical boilerplate answers."""
    add_dossier(Session, "CASE_900")
    add_dossier(Session, "CASE_901")
    add_interview(Session, make_interview(
        declaration=["J'ai remarqué un badge magnétique bleu près de la porte."]))
    add_interview(Session, make_interview(
        case="CASE_901", declaration=["Une enveloppe rouge a été posée sur le comptoir."]))
    return Session


@pytest.fixture()
def index_dir(corpus_db, tmp_path):
    with corpus_db() as session:
        result = build_chunks(session)

    assert result.ok
    build_index(result.chunks, HashingEmbeddingService(), tmp_path / "idx")
    return tmp_path / "idx"


def test_retrieval_finds_the_right_testimony_with_traceable_offsets(corpus_db, index_dir):
    retriever = load_retriever(HashingEmbeddingService(), index_dir)

    hits = retriever.retrieve(
        RetrievalRequest(query="badge bleu", top_k=3, id_dossier="CASE_900")
    )

    assert hits[0].chunk.id_passage == "CASE_900/interview_001#01"
    assert {h.chunk.id_dossier for h in hits} == {"CASE_900"}

    with corpus_db() as session:
        transcript = load_interview(session, "CASE_900", "CASE_900/interview_001").transcription_originale

    for hit in hits:
        chunk = hit.chunk
        assert normalize_ws(transcript[chunk.source_start:chunk.source_end]) == chunk.text


def test_without_filter_the_best_dossier_wins(index_dir):
    retriever = load_retriever(HashingEmbeddingService(), index_dir)

    hits = retriever.retrieve(RetrievalRequest(query="enveloppe rouge comptoir", top_k=1))

    assert hits[0].chunk.id_dossier == "CASE_901"


def test_full_pipeline_with_context_memory_and_generation(index_dir):
    class FakeLLM:
        def __init__(self):
            self.prompts = []

        def generate(self, prompt, *, system_prompt=None):
            self.prompts.append(prompt)
            return "Un badge magnétique bleu a été remarqué."

    llm = FakeLLM()
    pipeline = RAGPipeline(
        retriever=load_retriever(HashingEmbeddingService(), index_dir),
        context_manager=ContextManager(MemoryManager()),
        response_generator=ResponseGenerator(llm_client=llm),
    )

    result = pipeline.run_and_generate(
        "session_1", RetrievalRequest(query="badge bleu", top_k=3, id_dossier="CASE_900")
    )

    assert result.answer == "Un badge magnétique bleu a été remarqué."
    assert ("CASE_900", "CASE_900/interview_001", "CASE_900/interview_001#01",
            "CASE_900/interview_001#01:chunk:0") in result.sources
    assert "enveloppe rouge" not in llm.prompts[0]  # nothing from CASE_901 reaches the LLM
    assert "badge magnétique bleu" in llm.prompts[0]


def test_ask_script(index_dir, capsys):
    ask = load_script("ask")

    code = ask.main([
        "badge bleu", "--dossier", "CASE_900", "--embedder", "hashing",
        "--index-dir", str(index_dir), "--top-k", "2",
    ])
    out = capsys.readouterr().out

    assert code == 0
    assert "CASE_900/interview_001#01" in out and "CASE_901" not in out


def test_ask_script_without_index(tmp_path, capsys):
    ask = load_script("ask")

    code = ask.main(["badge", "--embedder", "hashing", "--index-dir", str(tmp_path / "none")])

    assert code == 1 and "No index" in capsys.readouterr().out


def test_ask_script_refuses_an_index_built_with_another_model(index_dir, capsys):
    ask = load_script("ask")

    # the index was built with hashing:512; the Ollama embedder has another model name
    code = ask.main(["badge", "--embedder", "ollama", "--index-dir", str(index_dir)])

    assert code == 1 and "Rebuild" in capsys.readouterr().out


def test_build_index_script_from_g3_json_is_idempotent(corpus_db, tmp_path, capsys):
    export_like_g3(corpus_db, tmp_path / "g3")
    script = load_script("build_index")
    args = ["--g3-json", str(tmp_path / "g3"), "--embedder", "hashing",
            "--index-dir", str(tmp_path / "idx")]

    assert script.main(args) == 0
    first = capsys.readouterr().out
    assert "embedded=6" in first and "index_chunks=6" in first

    assert script.main(args) == 0
    second = capsys.readouterr().out
    assert "embedded=0" in second and "reused=6" in second and "index_chunks=6" in second


def test_build_index_script_dossier_option(corpus_db, tmp_path, capsys):
    export_like_g3(corpus_db, tmp_path / "g3")
    script = load_script("build_index")
    base = ["--g3-json", str(tmp_path / "g3"), "--embedder", "hashing",
            "--index-dir", str(tmp_path / "idx")]

    assert script.main(base) == 0
    capsys.readouterr()
    assert script.main(base + ["--dossier", "CASE_900"]) == 0

    assert "index_chunks=6" in capsys.readouterr().out  # CASE_901 chunks still there


def test_build_index_script_aborts_on_broken_input_and_writes_nothing(corpus_db, tmp_path, capsys):
    export_like_g3(corpus_db, tmp_path / "g3")
    (tmp_path / "g3" / "CASE_900" / "interview_099.json").write_text("{bad", encoding="utf-8")
    script = load_script("build_index")

    code = script.main(["--g3-json", str(tmp_path / "g3"), "--embedder", "hashing",
                        "--index-dir", str(tmp_path / "idx")])

    assert code == 1
    assert "Aborted" in capsys.readouterr().out
    assert not (tmp_path / "idx").exists()


def test_build_index_script_reports_embedding_failure(corpus_db, tmp_path, capsys, monkeypatch):
    from urllib.error import URLError

    def refuse(*args, **kwargs):
        raise URLError("connection refused")

    monkeypatch.setattr("src.rag.indexing.embeddings.urlopen", refuse)
    export_like_g3(corpus_db, tmp_path / "g3")
    script = load_script("build_index")

    # simulated Ollama outage: the failure must be a clean error and write nothing
    code = script.main(["--g3-json", str(tmp_path / "g3"), "--embedder", "ollama",
                        "--index-dir", str(tmp_path / "idx")])

    assert code == 1 and "ERROR" in capsys.readouterr().out
    assert not (tmp_path / "idx").exists()
