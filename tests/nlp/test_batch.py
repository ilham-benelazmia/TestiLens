"""G3 batch: every stored interview -> one validated JSON, failures reported, DB untouched.

``run_pipeline`` is replaced by a small stand-in that reuses the real G3 loader and
preprocessing (the spaCy extraction is not needed to test the batch logic); the real
``export_interview_json`` (normalization + traceability validation) is used."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from sqlalchemy import func, select

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.ingestion import repository as repo
from src.ingestion.db import init_db, make_engine, make_session_factory
from src.ingestion.interview_parser import parse_interview
from src.ingestion.models import AuditIngestion, Dossier, Entretien, PassageSource, Personne
from src.ingestion.scenario_parser import parse_scenario
from src.ingestion.segmenter import segment_interview
from src.nlp.batch import (
    ExportVerificationError,
    expected_output_path,
    list_interviews,
    run_batch,
    verify_export,
)
from src.nlp.data_loader.interview_loader import load_interview
from src.nlp.export.json_exporter import export_interview_json
from src.nlp.preprocessing.text_preprocessor import preprocess_interview

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "run_g3_batch.py"

SCENARIO = """CASE_900 — Affaire de test
Disparitions | Dossier fictif | Version contrôlée
1. Présentation
Cette affaire est entièrement fictive. Le dossier concerne une disparition à Hôtel des Arcades, situé rue des Forges, le 03 mars 2025.
La personne au centre du dossier est Jean Dupont.
"""


def interview_text(case="CASE_900", code="interview_001", nom="Awa Test"):
    declaration = ["Le 03 mars 2025, j'étais au Hall. À 07", "h 42, j'ai constaté un fait. Je ne peux pas dire qui."]
    return f"""{case} — Entretien {code}
{nom} | voisin de palier | Déclaration fictive
Identification
Nom — {nom}
Rôle — voisin de palier
Affaire — {case} — Affaire de test
Déclaration
{chr(10).join(declaration)}
Questions et réponses
Quel est votre lien avec cette affaire ? — Je suis voisin de palier.
Qu'avez-vous constaté personnellement ? — {" ".join(declaration)}
Quelle information ne pouvez-vous pas confirmer ? — la porte était ouverte Je ne dispose pas d'un élément indépendant.
Périmètre de connaissance
Observation directe de la séquence initiale;
aucune identification certaine.
Le témoin distingue ce qu'il a constaté des informations d'un registre.
Fin de l'entretien
Déclaration fictive rédigée pour le corpus.
"""


def seed(Session, items):
    """items: list of (case, code, nom)."""
    cases = sorted({case for case, _, _ in items})
    for case in cases:
        with Session() as s, s.begin():
            repo.store_scenario(s, parse_scenario(SCENARIO.replace("CASE_900", case)),
                                sha256=f"sc-{case}", chemin_fichier=f"{case}/scenario.pdf")
    for case, code, nom in items:
        parsed = parse_interview(interview_text(case, code, nom))
        with Session() as s, s.begin():
            repo.store_interview(s, parsed, segment_interview(parsed), sha256=f"sha-{case}-{code}",
                                 chemin_fichier=f"{case}/{code}.pdf")


@pytest.fixture()
def Session():
    engine = make_engine("sqlite:///:memory:")
    init_db(engine)
    yield make_session_factory(engine)
    engine.dispose()


@pytest.fixture()
def corpus(Session):
    seed(Session, [("CASE_900", "interview_001", "Awa Test"),
                   ("CASE_900", "interview_002", "Autre Témoin"),
                   ("CASE_901", "interview_001", "Awa Test")])
    return Session


class Pipeline:
    """Stand-in for src.nlp.main.run_pipeline: real loader + preprocessing, one real entity."""

    def __init__(self, fail_on=()):
        self.calls = []
        self.fail_on = set(fail_on)

    def __call__(self, session, id_dossier, id_entretien, nlp=None):
        self.calls.append((id_entretien, nlp))
        if id_entretien in self.fail_on:
            raise RuntimeError("simulated NLP failure")
        processed = preprocess_interview(load_interview(session, id_dossier, id_entretien))
        passage = processed.passages[0]
        start = passage.texte.index("03 mars 2025")
        end = start + len("03 mars 2025")
        o_start, o_end = passage.span_original(start, end)
        entity = SimpleNamespace(
            id_entite=f"{passage.source.id_passage}:entity:{start}-{end}:date", texte="03 mars 2025",
            type_entite="DATE", debut=start, fin=end, debut_original=o_start, fin_original=o_end,
            id_passage=passage.source.id_passage)
        return SimpleNamespace(pretraitement=processed, entites=(entity,), evenements=(), relations=())


def row_counts(Session):
    with Session() as s:
        return {m.__name__: s.scalar(select(func.count()).select_from(m))
                for m in (Dossier, Personne, Entretien, PassageSource, AuditIngestion)}


def batch(Session, tmp_path, pipeline=None, export=export_interview_json, **kwargs):
    return run_batch(Session, nlp="NLP-MODEL", run_pipeline_fn=pipeline or Pipeline(),
                     export_fn=export, output_dir=tmp_path / "out", **kwargs)


# ------------------------------------------------------------------ success path
def test_every_interview_is_exported_with_the_expected_layout(corpus, tmp_path):
    report = batch(corpus, tmp_path)

    assert report.ok and report.total == 3
    assert [e.id_entretien for e in report.exported] == [
        "CASE_900/interview_001", "CASE_900/interview_002", "CASE_901/interview_001"]
    assert sorted(p.relative_to(tmp_path / "out").as_posix() for p in (tmp_path / "out").rglob("*.json")) == [
        "CASE_900/interview_001.json", "CASE_900/interview_002.json", "CASE_901/interview_001.json"]

    payload = json.loads((tmp_path / "out/CASE_900/interview_001.json").read_text(encoding="utf-8"))
    assert payload["groupe"] == "G3" and payload["validation"]["statut"] == "valide"
    assert payload["entites"][0]["valeur_normalisee"] == "2025-03-03"
    assert len(payload["source"]["passages"]) == 7
    assert report.exported[0].entities == 1


def test_the_nlp_model_is_passed_to_every_pipeline_call(corpus, tmp_path):
    pipeline = Pipeline()
    batch(corpus, tmp_path, pipeline)

    assert len(pipeline.calls) == 3 and {nlp for _, nlp in pipeline.calls} == {"NLP-MODEL"}


def test_the_database_is_never_modified(corpus, tmp_path):
    before = row_counts(corpus)
    batch(corpus, tmp_path)

    assert row_counts(corpus) == before


def test_exports_are_readable_by_the_g4_indexing_loader(corpus, tmp_path):
    from src.rag.indexing import build_chunks, build_chunks_from_g3_json

    batch(corpus, tmp_path)

    with corpus() as session:
        from_db = build_chunks(session)
    from_json = build_chunks_from_g3_json(tmp_path / "out")

    assert from_json.ok and len(from_json.chunks) == len(from_db.chunks) == 9
    assert [(c.chunk_id, c.text, c.source_start, c.source_end) for c in from_json.chunks] == [
        (c.chunk_id, c.text, c.source_start, c.source_end) for c in from_db.chunks]


# ------------------------------------------------------------------ selection
def test_dossier_filter_limit_and_listing(corpus, tmp_path):
    with corpus() as session:
        assert list_interviews(session, "CASE_901") == [("CASE_901", "CASE_901/interview_001")]
        with pytest.raises(repo.DossierInconnu):
            list_interviews(session, "CASE_404")

    assert batch(corpus, tmp_path, id_dossier="CASE_900").total == 2
    assert batch(corpus, tmp_path / "x", limit=1).total == 1

    for bad in (0, -1, True):
        with pytest.raises(ValueError):
            batch(corpus, tmp_path, limit=bad)


def test_empty_database(Session, tmp_path):
    report = batch(Session, tmp_path)

    assert report.total == 0 and report.ok


def test_progress_callback(corpus, tmp_path):
    events = []
    batch(corpus, tmp_path, on_progress=lambda *args: events.append(args))

    assert events == [(1, 3, "CASE_900/interview_001", "ok"),
                      (2, 3, "CASE_900/interview_002", "ok"),
                      (3, 3, "CASE_901/interview_001", "ok")]


# ------------------------------------------------------------------ failures
def test_a_pipeline_failure_does_not_stop_the_batch(corpus, tmp_path):
    report = batch(corpus, tmp_path, Pipeline(fail_on={"CASE_900/interview_002"}))

    assert not report.ok and len(report.exported) == 2
    failure = report.failures[0]
    assert (failure.id_entretien, failure.stage, failure.error_type) == (
        "CASE_900/interview_002", "pipeline", "RuntimeError")
    assert not (tmp_path / "out/CASE_900/interview_002.json").exists()


def test_an_export_failure_is_reported(corpus, tmp_path):
    def broken_export(*args, **kwargs):
        raise ValueError("traceability error")

    report = batch(corpus, tmp_path, export=broken_export)

    assert len(report.failures) == 3 and {f.stage for f in report.failures} == {"export"}


def test_an_invalid_export_is_detected_and_deleted(corpus, tmp_path):
    def bad_export(processed, entities, events, relations, output_dir):
        path = expected_output_path(output_dir, processed.source.id_dossier, processed.source.id_entretien)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"id_dossier": "CASE_900"}), encoding="utf-8")
        return path

    report = batch(corpus, tmp_path, export=bad_export, id_dossier="CASE_901")

    assert [f.stage for f in report.failures] == ["verify"]
    assert not (tmp_path / "out/CASE_901/interview_001.json").exists()


def test_real_traceability_validation_blocks_a_bad_entity(corpus, tmp_path):
    class BadEntityPipeline(Pipeline):
        def __call__(self, *args, **kwargs):
            result = super().__call__(*args, **kwargs)
            bad = SimpleNamespace(**{**vars(result.entites[0]), "texte": "WRONG TEXT"})
            return SimpleNamespace(pretraitement=result.pretraitement, entites=(bad,), evenements=(), relations=())

    report = batch(corpus, tmp_path, BadEntityPipeline())

    assert not report.ok and {f.stage for f in report.failures} == {"export"}
    assert not list((tmp_path / "out").rglob("*.json"))


# ------------------------------------------------------------------ resume
def test_skip_existing_resumes_without_recomputing(corpus, tmp_path):
    batch(corpus, tmp_path)

    pipeline = Pipeline()
    report = batch(corpus, tmp_path, pipeline, skip_existing=True)

    assert len(report.skipped) == 3 and not report.exported and pipeline.calls == []


def test_skip_existing_regenerates_an_invalid_file(corpus, tmp_path):
    batch(corpus, tmp_path)
    (tmp_path / "out/CASE_900/interview_002.json").write_text("{corrupted", encoding="utf-8")

    pipeline = Pipeline()
    report = batch(corpus, tmp_path, pipeline, skip_existing=True)

    assert [c[0] for c in pipeline.calls] == ["CASE_900/interview_002"]
    assert len(report.skipped) == 2 and len(report.exported) == 1
    verify_export(tmp_path / "out/CASE_900/interview_002.json", "CASE_900", "CASE_900/interview_002")


def test_without_skip_existing_files_are_overwritten(corpus, tmp_path):
    batch(corpus, tmp_path)

    assert len(batch(corpus, tmp_path).exported) == 3


# ------------------------------------------------------------------ verify_export
def test_verify_export_rejects_bad_files(corpus, tmp_path):
    batch(corpus, tmp_path)
    path = tmp_path / "out/CASE_900/interview_001.json"
    good = json.loads(path.read_text(encoding="utf-8"))

    def write(**changes):
        data = {**good, **changes}
        path.write_text(json.dumps(data), encoding="utf-8")

    verify_export(path, "CASE_900", "CASE_900/interview_001")

    with pytest.raises(ExportVerificationError):
        verify_export(path, "CASE_900", "CASE_900/interview_002")  # wrong interview
    write(validation={"statut": "invalide", "nombre_erreurs": 2})
    with pytest.raises(ExportVerificationError):
        verify_export(path, "CASE_900", "CASE_900/interview_001")
    write(entites="not a list")
    with pytest.raises(ExportVerificationError):
        verify_export(path, "CASE_900", "CASE_900/interview_001")
    path.write_text("[]", encoding="utf-8")
    with pytest.raises(ExportVerificationError):
        verify_export(path, "CASE_900", "CASE_900/interview_001")
    with pytest.raises(ExportVerificationError):
        verify_export(tmp_path / "missing.json", "CASE_900", "CASE_900/interview_001")


def test_report_serialization(corpus, tmp_path):
    report = batch(corpus, tmp_path, Pipeline(fail_on={"CASE_901/interview_001"}))
    data = json.loads(json.dumps(report.to_dict()))

    assert data["total"] == 3 and len(data["exported"]) == 2
    assert data["failures"][0]["stage"] == "pipeline"
    assert "exported=2" in report.summary() and "failed=1" in report.summary()


# ------------------------------------------------------------------ CLI wiring
def load_script():
    spec = importlib.util.spec_from_file_location("run_g3_batch", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture()
def cli(tmp_path, monkeypatch):
    """The CLI on a real SQLite file, with the heavy G3 modules replaced by stand-ins."""
    db_file = tmp_path / "app.sqlite"
    url = f"sqlite:///{db_file.as_posix()}"
    engine = make_engine(url)
    init_db(engine)
    Session = make_session_factory(engine)
    seed(Session, [("CASE_900", "interview_001", "Awa Test"), ("CASE_900", "interview_002", "Autre")])
    engine.dispose()

    script = load_script()
    monkeypatch.setattr(script, "DB_PATH", db_file)
    monkeypatch.setattr(script, "make_engine", lambda: make_engine(url))

    loaded = []
    ner = SimpleNamespace(NLPModelError=type("NLPModelError", (RuntimeError,), {}),
                          load_french_model=lambda *a: loaded.append(a) or "NLP-MODEL")
    main_module = SimpleNamespace(run_pipeline=Pipeline(fail_on={"CASE_900/interview_002"}))
    monkeypatch.setitem(sys.modules, "src.nlp.extraction.ner_extractor", ner)
    monkeypatch.setitem(sys.modules, "src.nlp.main", main_module)

    return SimpleNamespace(script=script, loaded=loaded, ner=ner, db_file=db_file)


def test_cli_runs_the_batch_and_writes_the_report(cli, tmp_path, capsys):
    out = tmp_path / "out"

    code = cli.script.main(["--output-dir", str(out)])
    text = capsys.readouterr().out

    assert code == 1  # one interview failed on purpose
    assert len(cli.loaded) == 1  # the French model is loaded exactly once
    assert "[1/2] CASE_900/interview_001 OK" in text
    assert "FAILED CASE_900/interview_002 [pipeline] RuntimeError: simulated NLP failure" in text
    report = json.loads((out / "_batch_report.json").read_text(encoding="utf-8"))
    assert report["total"] == 2 and len(report["exported"]) == 1 and len(report["failures"]) == 1
    assert (out / "CASE_900/interview_001.json").is_file()


def test_cli_success_returns_zero_and_unknown_dossier_is_an_error(cli, tmp_path, capsys):
    out = tmp_path / "out"

    assert cli.script.main(["--output-dir", str(out), "--dossier", "CASE_900", "--limit", "1"]) == 0
    assert "exported=1" in capsys.readouterr().out
    assert cli.script.main(["--output-dir", str(out), "--dossier", "CASE_404"]) == 1
    assert "Dossier inconnu" in capsys.readouterr().out


def test_cli_missing_database_is_reported_and_no_file_is_created(cli, tmp_path, monkeypatch, capsys):
    missing = tmp_path / "nowhere" / "app.sqlite"
    monkeypatch.setattr(cli.script, "DB_PATH", missing)

    assert cli.script.main(["--output-dir", str(tmp_path / "out")]) == 1
    assert "Database not found" in capsys.readouterr().out
    assert not missing.exists()


def test_cli_missing_spacy_model(cli, tmp_path, capsys):
    def no_model(*args):
        raise cli.ner.NLPModelError("model missing")

    cli.ner.load_french_model = no_model

    assert cli.script.main(["--output-dir", str(tmp_path / "out")]) == 1
    assert "model missing" in capsys.readouterr().out
