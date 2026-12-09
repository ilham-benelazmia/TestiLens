from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.ingestion import repository as repo
from src.ingestion.db import init_db, make_engine, make_session_factory
from src.ingestion.interview_parser import parse_interview
from src.ingestion.scenario_parser import parse_scenario
from src.ingestion.segmenter import segment_interview
from src.ingestion.text_utils import normalize_ws
from src.nlp.data_loader.interview_loader import load_interview
from src.nlp.main import run_pipeline
from src.nlp.preprocessing.text_preprocessor import preprocess_interview

INTERVIEW = """CASE_900 — Entretien interview_001
Awa Test | voisin de palier | Déclaration fictive
Identification
Nom — Awa Test
Rôle — voisin de palier
Affaire — CASE_900 — Affaire de test
Déclaration
Le 03 mars 2025, j'étais au Hall. À 07
h 42, j'ai constaté un fait. Je ne peux pas dire qui.
Questions et réponses
Quel est votre lien avec cette affaire ? — Je suis voisin de palier.
Qu'avez-vous constaté personnellement ? — Le 03 mars 2025, j'étais au Hall. À 07 h 42, j'ai constaté un
fait. Je ne peux pas dire qui.
Quelle information ne pouvez-vous pas confirmer ? — La porte était ouverte.
Périmètre de connaissance
Observation directe de la séquence initiale;
aucune identification certaine.
Fin de l'entretien
Déclaration fictive rédigée pour le corpus.
"""

SCENARIO = """CASE_900 — Affaire de test
Disparitions | Dossier fictif | Version contrôlée
1. Présentation
Cette affaire est entièrement fictive. Le dossier concerne une disparition à Hôtel des Arcades, situé rue des Forges, le 03 mars 2025.
La personne au centre du dossier est Jean Dupont.
"""


@pytest.fixture()
def Session():
    engine = make_engine("sqlite:///:memory:")
    init_db(engine)
    yield make_session_factory(engine)
    engine.dispose()


def _seed(Session) -> None:
    for case_id in ("CASE_900", "CASE_901"):
        scenario_text = SCENARIO.replace("CASE_900", case_id)
        with Session() as session, session.begin():
            repo.store_scenario(
                session,
                parse_scenario(scenario_text),
                sha256=f"scenario-{case_id}",
                chemin_fichier=f"{case_id}/scenario.pdf",
            )

    parsed = parse_interview(INTERVIEW)
    with Session() as session, session.begin():
        repo.store_interview(
            session,
            parsed,
            segment_interview(parsed),
            sha256="interview-case-900",
            chemin_fichier="CASE_900/interview_001.pdf",
        )


def test_export_interview_includes_metadata_original_and_all_passages(Session):
    _seed(Session)

    with Session() as session:
        exported = repo.export_interview(session, "CASE_900", "CASE_900/interview_001")

    assert exported["dossier"]["id_dossier"] == "CASE_900"
    assert exported["dossier"]["site"] == "Hôtel des Arcades"
    assert exported["personne"]["nom"] == "Awa Test"
    assert exported["personne"]["role"] == "voisin de palier"
    assert exported["entretien"]["id_entretien"] == "CASE_900/interview_001"
    assert exported["entretien"]["date_entretien"] is None
    assert exported["entretien"]["transcription_originale"] == INTERVIEW
    assert len(exported["passages"]) == 7


def test_export_preserves_passage_types_offsets_references_and_duplicates(Session):
    _seed(Session)

    with Session() as session:
        exported = repo.export_interview(session, "CASE_900", "CASE_900/interview_001")

    passages = exported["passages"]
    assert [passage["type_passage"] for passage in passages] == [
        "declaration", "question", "reponse", "question", "reponse", "question", "reponse",
    ]
    assert [passage["ordre"] for passage in passages] == list(range(1, 8))
    for passage in passages:
        assert passage["id_entretien"] == "CASE_900/interview_001"
        assert passage["id_dossier"] == "CASE_900"
        assert passage["id_passage"] == f"CASE_900/interview_001#{passage['ordre']:02d}"
        assert normalize_ws(
            INTERVIEW[passage["debut"]:passage["fin"]]
        ) == passage["texte"]

    assert passages[2]["id_passage_question"] == passages[1]["id_passage"]
    assert passages[4]["doublon_de"] == passages[0]["id_passage"]
    assert passages[2]["doublon_de"] is None


def test_export_rejects_missing_interview_and_wrong_dossier(Session):
    _seed(Session)

    with Session() as session:
        with pytest.raises(repo.RepositoryError):
            repo.export_interview(session, "CASE_900", "CASE_900/missing")
        with pytest.raises(repo.AccesRefuse):
            repo.export_interview(session, "CASE_901", "CASE_900/interview_001")


def test_loader_preserves_original_text_and_g2_source_references(Session):
    _seed(Session)

    with Session() as session:
        loaded = load_interview(session, "CASE_900", "CASE_900/interview_001")

    assert loaded.transcription_originale == INTERVIEW
    assert len(loaded.passages) == 7
    assert loaded.passages[0].id_passage == "CASE_900/interview_001#01"
    assert loaded.passages[0].type_passage == "declaration"
    assert loaded.passages[4].doublon_de == loaded.passages[0].id_passage
    assert loaded.passages[4].id_passage_question == loaded.passages[3].id_passage
    assert "07\nh 42" in loaded.transcription_originale[
        loaded.passages[0].debut:loaded.passages[0].fin
    ]


def test_preprocessing_keeps_original_and_source_passages_unchanged(Session):
    _seed(Session)

    with Session() as session:
        loaded = load_interview(session, "CASE_900", "CASE_900/interview_001")
    processed = preprocess_interview(loaded)

    assert processed.transcription_originale == INTERVIEW
    assert "\n" in processed.transcription_originale
    assert "\n" not in processed.texte_travail
    assert processed.source is loaded
    assert len(processed.passages) == len(loaded.passages)
    declaration = processed.passages[0]
    assert declaration.source is loaded.passages[0]
    assert "07 h 42" in declaration.texte
    assert len(declaration.phrases) == 3
    assert all(
        declaration.texte[phrase.debut:phrase.fin] == phrase.texte
        for phrase in declaration.phrases
    )
    assert processed.passages[4].source.doublon_de == loaded.passages[0].id_passage


def test_pipeline_runs_all_four_steps_for_one_interview(Session):
    _seed(Session)

    with Session() as session:
        result = run_pipeline(session, "CASE_900", "CASE_900/interview_001")

    source_ids = {passage.id_passage for passage in result.entretien.passages}
    question_ids = {
        passage.id_passage
        for passage in result.entretien.passages
        if passage.type_passage == "question"
    }
    assert result.entretien.transcription_originale == INTERVIEW
    assert len(result.pretraitement.passages) == 7
    assert result.entites
    assert result.evenements
    assert all(entity.id_passage in source_ids for entity in result.entites)
    assert all(event.id_passage in source_ids for event in result.evenements)
    assert all(event.id_passage not in question_ids for event in result.evenements)
    source_by_id = {
        passage.source.id_passage: passage for passage in result.pretraitement.passages
    }
    for entity in result.entites:
        source = source_by_id[entity.id_passage]
        assert source.source.debut <= entity.debut_original < entity.fin_original <= source.source.fin
        assert source.texte[entity.debut:entity.fin] == entity.texte
        assert normalize_ws(
            INTERVIEW[entity.debut_original:entity.fin_original]
        ) == entity.texte
    for event in result.evenements:
        source = source_by_id[event.id_passage]
        assert source.source.debut <= event.debut_original < event.fin_original <= source.source.fin
        assert source.texte[event.debut:event.fin] == event.predicat
        assert INTERVIEW[event.debut_original:event.fin_original] == event.predicat

    duplicate_id = "CASE_900/interview_001#05"
    assert all(entity.id_passage != duplicate_id for entity in result.entites)
    assert all(event.id_passage != duplicate_id for event in result.evenements)
