"""Part 1 + Part 2 together, on a real in-memory G2 database:

database -> chunks -> embeddings -> persisted index -> AdaptiveRetriever -> RAGPipeline
and the two command-line scripts."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

from src.ingestion.db import init_db, make_engine, make_session_factory
from src.ingestion.text_utils import normalize_ws
from src.nlp.data_loader.interview_loader import load_interview
from src.rag.context.context_manager import ContextManager
from src.rag.indexing.embeddings import HashingEmbeddingService
from src.rag.indexing.index_builder import build_index, load_retriever
from src.rag.indexing.loader import build_chunks, build_chunks_from_g3_json
from src.rag.indexing.vector_store import NumpyVectorStore
from src.rag.memory.memory_manager import MemoryManager
from src.rag.pipeline.rag_pipeline import RAGPipeline
from src.rag.generation.response_generator import ResponseGenerator
from src.rag.retrieval.temporal_search import search_by_time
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


def test_each_dossier_only_sees_its_own_testimony(index_dir):
    """The dossier is mandatory (G4.1): the best match never comes from another dossier."""
    retriever = load_retriever(HashingEmbeddingService(), index_dir)
    query = "enveloppe rouge comptoir"

    own = retriever.retrieve(RetrievalRequest(query=query, top_k=1, id_dossier="CASE_901"))
    other = retriever.retrieve(RetrievalRequest(query=query, top_k=10, id_dossier="CASE_900"))

    assert "enveloppe rouge" in own[0].chunk.text
    assert other and {h.chunk.id_dossier for h in other} == {"CASE_900"}

    with pytest.raises(TypeError):
        RetrievalRequest(query=query, top_k=1)


def test_every_indexed_chunk_keeps_its_source_metadata(corpus_db, index_dir):
    store = NumpyVectorStore.load(index_dir)

    with corpus_db() as session:
        expected = {c.chunk_id: c for c in build_chunks(session).chunks}

    assert {cid: store.get_chunk(cid) for cid in store.chunk_ids()} == expected
    for chunk in expected.values():
        assert chunk.metadata["id_personne"].startswith(chunk.id_dossier + "/")
        assert chunk.metadata["personne"] == "Awa Test"
        assert chunk.metadata["role"] and chunk.metadata["numero_session"] == 1


def test_g3_times_in_the_index_are_found_by_the_temporal_search(corpus_db, tmp_path):
    export_like_g3(corpus_db, tmp_path / "g3")
    path = tmp_path / "g3" / "CASE_900" / "interview_001.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    passage = payload["source"]["passages"][0]
    payload["entites"] = [{
        "type_entite": "TIME", "valeur_normalisee": "21:18", "statut_normalisation": "normalized",
        "approximative": False, "id_passage": passage["id_passage"], "debut_original": passage["debut"],
    }]
    path.write_text(json.dumps(payload), encoding="utf-8")
    build_index(build_chunks_from_g3_json(tmp_path / "g3").chunks,
                HashingEmbeddingService(), tmp_path / "idx")

    request = RetrievalRequest(query="badge", id_dossier="CASE_900")
    hits = load_retriever(HashingEmbeddingService(), tmp_path / "idx").retrieve(request)

    assert [h.chunk.id_passage for h in search_by_time(hits, request, "21:18")] == [passage["id_passage"]]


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

    code = ask.main(["badge", "--dossier", "CASE_900", "--embedder", "hashing", "--index-dir", str(tmp_path / "none")])

    assert code == 1 and "No index" in capsys.readouterr().out


def test_ask_script_refuses_an_index_built_with_another_model(index_dir, capsys):
    ask = load_script("ask")

    # the index was built with hashing:512; the Ollama embedder has another model name
    code = ask.main(["badge", "--dossier", "CASE_900", "--embedder", "ollama", "--index-dir", str(index_dir)])

    assert code == 1 and "Rebuild" in capsys.readouterr().out


def ask_args(index_dir, *extra):
    return ["badge bleu", "--embedder", "hashing", "--index-dir", str(index_dir), *extra]


def test_ask_script_requires_a_dossier(index_dir, capsys):
    with pytest.raises(SystemExit) as stop:
        load_script("ask").main(ask_args(index_dir))

    assert stop.value.code == 2 and "--dossier" in capsys.readouterr().err


def test_ask_script_checks_the_answer_unless_no_check(index_dir, capsys, monkeypatch):
    """The LLM invents a time: refused twice, the exact words are shown instead."""

    from src.rag.generation.llm_client import OllamaClient

    invented = '{"affirmations": [{"phrase": 1, "texte": "Un badge a été vu à 3 h 33."}]}'
    calls = []
    ask = load_script("ask")

    def generate(self, prompt, **options):
        calls.append(options)
        return invented

    monkeypatch.setattr(OllamaClient, "generate", generate)
    args = ask_args(index_dir, "--dossier", "CASE_900", "--generate")

    assert ask.main(args) == 0
    answer = capsys.readouterr().out.split("ANSWER:")[1]
    assert "3 h 33" not in answer and len(calls) == 2

    assert ask.main([*args, "--no-check"]) == 0
    assert "3 h 33" in capsys.readouterr().out.split("ANSWER:")[1]


def test_ask_script_explains_an_unknown_dossier_or_interview(index_dir, capsys):
    ask = load_script("ask")

    assert ask.main(ask_args(index_dir, "--dossier", "CASE_404")) == 1
    assert "CASE_404 is not in the index" in capsys.readouterr().out

    assert ask.main(ask_args(index_dir, "--dossier", "CASE_900", "--entretien", "interview_009")) == 1
    assert "Available: CASE_900/interview_001" in capsys.readouterr().out

    # the short interview id is completed with the dossier
    assert ask.main(ask_args(index_dir, "--dossier", "CASE_900", "--entretien", "interview_001")) == 0


def use_file_database(monkeypatch, tmp_path, script):
    """Give a script its own database with one interview of CASE_900."""
    engine = make_engine(f"sqlite:///{(tmp_path / 'app.sqlite').as_posix()}")
    init_db(engine)
    database = make_session_factory(engine)
    add_dossier(database, "CASE_900")
    add_interview(database, make_interview())
    monkeypatch.setattr(script, "DB_PATH", tmp_path / "app.sqlite")
    monkeypatch.setattr(script, "make_engine", lambda: engine)
    return database


def test_ask_script_warns_when_the_index_is_out_of_date(tmp_path, monkeypatch, capsys):
    ask = load_script("ask")
    database = use_file_database(monkeypatch, tmp_path, ask)
    with database() as session:
        build_index(build_chunks(session).chunks, HashingEmbeddingService(), tmp_path / "idx")

    assert ask.main(ask_args(tmp_path / "idx", "--dossier", "CASE_900")) == 0
    assert "WARNING" not in capsys.readouterr().out

    add_interview(database, make_interview(code="interview_002", nom="Autre Témoin"))

    assert ask.main(ask_args(tmp_path / "idx", "--dossier", "CASE_900")) == 0
    assert "changed since the index was built" in capsys.readouterr().out


def test_build_index_check_reports_freshness_and_writes_nothing(tmp_path, monkeypatch, capsys):
    script = load_script("build_index")
    database = use_file_database(monkeypatch, tmp_path, script)
    args = ["--embedder", "hashing", "--index-dir", str(tmp_path / "idx")]

    assert script.main(args + ["--check"]) == 1  # no index yet
    assert not (tmp_path / "idx").exists()
    assert script.main(args) == 0
    assert script.main(args + ["--check"]) == 0
    assert "up to date" in capsys.readouterr().out

    add_interview(database, make_interview(code="interview_002", nom="Autre Témoin"))
    before = (tmp_path / "idx" / "manifest.json").read_bytes()

    assert script.main(args + ["--check"]) == 1
    assert "missing=3" in capsys.readouterr().out
    assert (tmp_path / "idx" / "manifest.json").read_bytes() == before


def test_build_index_script_refuses_an_unknown_dossier(tmp_path, monkeypatch, capsys):
    script = load_script("build_index")
    use_file_database(monkeypatch, tmp_path, script)

    assert script.main(["--embedder", "hashing", "--index-dir", str(tmp_path / "idx"),
                        "--dossier", "CASE_404"]) == 1
    assert "CASE_404 is not in the database" in capsys.readouterr().out


def test_build_index_script_with_an_empty_g3_folder_keeps_the_index(corpus_db, tmp_path, capsys):
    export_like_g3(corpus_db, tmp_path / "g3")
    (tmp_path / "empty").mkdir()
    script = load_script("build_index")
    args = ["--embedder", "hashing", "--index-dir", str(tmp_path / "idx"), "--g3-json"]

    assert script.main(args + [str(tmp_path / "g3")]) == 0
    assert script.main(args + [str(tmp_path / "empty")]) == 1
    assert "not modified" in capsys.readouterr().out
    assert len(NumpyVectorStore.load(tmp_path / "idx")) == 6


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
