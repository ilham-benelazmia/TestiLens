"""Part 1 - loading from the G2 database and from G3 JSON exports."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from sqlalchemy import update

from src.ingestion import repository as repo
from src.ingestion.models import PassageSource
from src.nlp.data_loader.interview_loader import InterviewDataError, load_interview
from src.rag.indexing import (
    ChunkingConfig,
    build_chunks,
    build_chunks_from_g3_json,
    load_interview_from_g3_json,
)

from .conftest import add_dossier, add_interview, make_interview


# ------------------------------------------------------------------ database source
def test_build_chunks_whole_corpus(seeded):
    with seeded() as session:
        result = build_chunks(session)

    assert result.ok
    assert result.interviews == 2
    assert result.passages_seen == 14
    assert result.passages_indexed == 6
    assert dict(result.skipped) == {"type_not_indexed": 6, "duplicate": 2}
    assert len(result.chunks) == 6
    assert len({c.chunk_id for c in result.chunks}) == 6


def test_dossier_isolation(seeded):
    with seeded() as session:
        only_900 = build_chunks(session, "CASE_900")
        everything = build_chunks(session)

    assert {c.id_dossier for c in only_900.chunks} == {"CASE_900"}
    assert {c.id_dossier for c in everything.chunks} == {"CASE_900", "CASE_901"}

    # identical text in two dossiers never produces the same chunk id
    texts_900 = {c.text for c in only_900.chunks}
    clones = [c for c in everything.chunks if c.id_dossier == "CASE_901" and c.text in texts_900]
    assert clones
    assert not {c.chunk_id for c in clones} & {c.chunk_id for c in only_900.chunks}


def test_unknown_dossier_is_refused(seeded):
    with seeded() as session, pytest.raises(repo.DossierInconnu):
        build_chunks(session, "CASE_404")


def test_empty_database_gives_empty_result(Session):
    with Session() as session:
        result = build_chunks(session)

    assert result.ok and result.chunks == [] and result.interviews == 0


def test_a_broken_interview_is_reported_without_stopping_the_run(Session):
    add_dossier(Session, "CASE_900")
    add_interview(Session, make_interview(code="interview_001"))
    add_interview(Session, make_interview(code="interview_002", nom="Autre Témoin"))

    # corrupt the offsets of one passage of interview_002
    with Session() as session, session.begin():
        session.execute(
            update(PassageSource)
            .where(PassageSource.id_passage == "CASE_900/interview_002#01")
            .values(debut=1)
        )

    with Session() as session:
        result = build_chunks(session)

    assert not result.ok
    assert [f.source for f in result.errors] == ["CASE_900/interview_002"]
    assert result.interviews == 1
    # the healthy interview is fully indexed, the broken one adds nothing
    assert {c.id_entretien for c in result.chunks} == {"CASE_900/interview_001"}


def test_summary_mentions_counts(seeded):
    with seeded() as session:
        text = build_chunks(session).summary()

    assert "chunks=6" in text and "errors=0" in text


# ------------------------------------------------------------------ G3 JSON source
def export_like_g3(Session, directory):
    """Write the same file structure as src/nlp/export/json_exporter.build_g3_payload
    (entities / events / relations left empty: they are ignored by Part 1)."""
    with Session() as session:
        for dossier in repo.list_dossiers(session):
            for entretien in repo.list_entretiens(session, dossier.id_dossier):
                data = load_interview(session, dossier.id_dossier, entretien.id_entretien)
                payload = {
                    "schema_version": "1.0",
                    "groupe": "G3",
                    "id_dossier": data.id_dossier,
                    "id_entretien": data.id_entretien,
                    "metadonnees": {
                        "dossier": data.dossier,
                        "entretien": data.entretien,
                        "personne": data.personne,
                    },
                    "source": {
                        "transcription_originale": data.transcription_originale,
                        "passages": [vars(p) for p in data.passages],
                    },
                    "entites": [],
                    "evenements": [],
                    "relations": [],
                }
                target = directory / data.id_dossier
                target.mkdir(parents=True, exist_ok=True)
                code = data.id_entretien.split("/")[1]
                (target / f"{code}.json").write_text(
                    json.dumps(payload, ensure_ascii=False, default=str), encoding="utf-8"
                )


def signature(chunks):
    return [(c.chunk_id, c.text, c.source_start, c.source_end, dict(c.metadata)) for c in chunks]


def test_json_source_gives_the_same_chunks_as_the_database_source(seeded, tmp_path):
    export_like_g3(seeded, tmp_path)

    with seeded() as session:
        from_db = build_chunks(session)
    from_json = build_chunks_from_g3_json(tmp_path)

    assert from_json.ok
    assert signature(from_json.chunks) == signature(from_db.chunks)
    assert from_json.summary() == from_db.summary()


def test_json_dates_and_times_are_added_to_the_right_chunk(seeded, tmp_path):
    export_like_g3(seeded, tmp_path)
    path = tmp_path / "CASE_900" / "interview_001.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    start = payload["source"]["passages"][0]["debut"]
    passage = "CASE_900/interview_001#01"

    def entity(kind, value, status="normalized", **extra):
        return {"type_entite": kind, "valeur_normalisee": value, "statut_normalisation": status,
                "id_passage": passage, "debut_original": start + 1, **extra}

    payload["entites"] = [
        entity("DATE", "2025-03-03"),
        entity("TIME", "07:42", approximative=False),
        entity("TIME", "20:00", approximative=True),
        entity("TIME", None, status="unresolved"),
        entity("LOCATION", "hall"),
    ]
    path.write_text(json.dumps(payload), encoding="utf-8")

    result = build_chunks_from_g3_json(tmp_path)
    chunks = {c.id_passage: c.metadata for c in result.chunks}

    assert result.ok
    assert chunks[passage]["date_citee"] == ["2025-03-03"]
    assert chunks[passage]["heure"] == ["07:42", "20:00"]
    assert chunks[passage]["heure_approximative"] == ["20:00"]  # never shown as exact
    assert all("heure" not in m for p, m in chunks.items() if p != passage)


def test_json_missing_directory(tmp_path):
    result = build_chunks_from_g3_json(tmp_path / "nope")
    assert not result.ok and result.chunks == []


def test_json_malformed_file_is_reported_and_others_still_load(seeded, tmp_path):
    export_like_g3(seeded, tmp_path)
    (tmp_path / "CASE_900" / "interview_099.json").write_text("{not json", encoding="utf-8")

    result = build_chunks_from_g3_json(tmp_path)

    assert [Path(f.source).name for f in result.errors] == ["interview_099.json"]
    assert len(result.chunks) == 6


def test_json_missing_field(seeded, tmp_path):
    export_like_g3(seeded, tmp_path)
    path = tmp_path / "CASE_900" / "interview_001.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    del payload["source"]["passages"]
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(InterviewDataError):
        load_interview_from_g3_json(path)


def test_json_bad_offsets(seeded, tmp_path):
    export_like_g3(seeded, tmp_path)
    path = tmp_path / "CASE_900" / "interview_001.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["source"]["passages"][0]["debut"] = 10**6
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(InterviewDataError):
        load_interview_from_g3_json(path)


def test_json_text_not_matching_offsets(seeded, tmp_path):
    export_like_g3(seeded, tmp_path)
    path = tmp_path / "CASE_900" / "interview_001.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["source"]["passages"][0]["debut"] += 3
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(InterviewDataError):
        load_interview_from_g3_json(path)


def test_json_passage_from_another_dossier_is_refused(seeded, tmp_path):
    export_like_g3(seeded, tmp_path)
    path = tmp_path / "CASE_900" / "interview_001.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["source"]["passages"][0]["id_dossier"] = "CASE_901"
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(InterviewDataError):
        load_interview_from_g3_json(path)


def test_json_file_not_found(tmp_path):
    with pytest.raises(InterviewDataError):
        load_interview_from_g3_json(tmp_path / "missing.json")
