"""Tests des etapes 1 a 4 (lecture, analyse, decoupage, stockage).

Les tests unitaires utilisent un texte d'entretien synthetique (meme structure que les PDF).
Le test d'integration tourne sur le vrai corpus s'il est present dans data/raw/ (sinon il est ignore).
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
from sqlalchemy import select

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.ingestion import repository as repo
from src.ingestion.config import DATASET_DIR, INPUT_SUBDIR
from src.ingestion.db import init_db, make_engine, make_session_factory
from src.ingestion.interview_parser import InterviewParseError, parse_interview
from src.ingestion.models import Entretien, AuditIngestion
from src.ingestion.pdf_reader import PdfReadError, read_pdf
from src.ingestion.scenario_parser import parse_scenario
from src.ingestion.segmenter import segment_interview, verify_offsets
from src.ingestion.text_utils import normalize_ws

# Meme mise en forme que la sortie de pdfplumber (pas de lignes vides, retours a la ligne au milieu des phrases).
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
Quelle information ne pouvez-vous pas confirmer ? — la porte était ouverte Je ne dispose pas d'un
élément indépendant.
Périmètre de connaissance
Observation directe de la séquence initiale;
aucune identification certaine.
Le témoin distingue ce qu'il a constaté des informations d'un registre.
Fin de l'entretien
Déclaration fictive rédigée pour le corpus.
"""

SCENARIO = """CASE_900 — Affaire de test
Disparitions | Dossier fictif | Version contrôlée
1. Présentation
Cette affaire est entièrement fictive. Le dossier concerne une disparition à Hôtel des
Arcades, situé rue des Forges, le 03 mars 2025.
La personne au centre du dossier est Jean Dupont. Le point de départ est un signalement.
"""


@pytest.fixture()
def Session():
    engine = make_engine("sqlite:///:memory:")
    init_db(engine)
    return make_session_factory(engine)


def _load(Session, interview=INTERVIEW, scenario=SCENARIO, sha="a1"):
    with Session() as s, s.begin():
        repo.store_scenario(s, parse_scenario(scenario), sha256="s-" + sha, chemin_fichier="x/scenario.pdf")
    return _store(Session, interview, sha)


def _store(Session, text, sha):
    parsed = parse_interview(text)
    with Session() as s, s.begin():
        repo.store_interview(s, parsed, segment_interview(parsed), sha256=sha, chemin_fichier="x/i.pdf")
    return parsed


# ------------------------------------------------------------------ etape 2
def test_parse_interview_fields_and_exact_spans():
    p = parse_interview(INTERVIEW)
    assert (p.id_dossier, p.code_entretien, p.nom, p.role) == ("CASE_900", "interview_001", "Awa Test", "voisin de palier")
    assert p.perimetre_connaissance == "Observation directe de la séquence initiale; aucune identification certaine."
    assert len(p.qas) == 3
    # les positions pointent bien dans l'original, y compris sur plusieurs lignes
    assert "07\nh 42" in p.declaration.slice(INTERVIEW)
    assert p.qas[0].question.slice(INTERVIEW) == "Quel est votre lien avec cette affaire ?"
    assert p.qas[1].answer.slice(INTERVIEW).endswith("dire qui.")


def test_parse_interview_rejects_bad_structure():
    with pytest.raises(InterviewParseError):
        parse_interview(INTERVIEW.replace("Questions et réponses\n", ""))
    with pytest.raises(InterviewParseError):
        parse_interview(INTERVIEW.replace("Affaire — CASE_900", "Affaire — CASE_901"))


def test_parse_scenario_metadata():
    s = parse_scenario(SCENARIO)
    assert (s.id_dossier, s.titre, s.categorie) == ("CASE_900", "Affaire de test", "Disparitions")
    assert (s.site, s.voie, s.incident) == ("Hôtel des Arcades", "rue des Forges", None)
    assert (s.date_faits_texte, str(s.date_faits), s.personne_centrale) == ("03 mars 2025", "2025-03-03", None)


# ------------------------------------------------------------------ etape 3
def test_segmenter_passages_offsets_and_duplicate_flag():
    p = parse_interview(INTERVIEW)
    d = segment_interview(p)
    verify_offsets(p, d)
    assert [x.type_passage for x in d] == ["declaration", "question", "reponse"] * 1 + ["question", "reponse", "question", "reponse"]
    assert "07 h 42" in d[0].texte  # le retour a la ligne est joint dans `texte`...
    assert "07\nh 42" in INTERVIEW[d[0].debut : d[0].fin]  # ...mais l'original reste intact
    assert d[4].doublon_de_ordre == 1 and d[4].question_ordre == 4  # reponse = copie de la declaration
    assert d[2].doublon_de_ordre is None


# ------------------------------------------------------------------ etape 1
def test_read_pdf_errors(tmp_path):
    (tmp_path / "a.txt").write_text("x")
    (tmp_path / "empty.pdf").write_bytes(b"")
    (tmp_path / "fake.pdf").write_bytes(b"not a pdf")
    for name in ("missing.pdf", "a.txt", "empty.pdf", "fake.pdf"):
        with pytest.raises(PdfReadError):
            read_pdf(tmp_path / name)


# ------------------------------------------------------------------ etape 4
def test_store_and_read_back(Session):
    _load(Session)
    with Session() as s:
        e = repo.get_entretien(s, "CASE_900", "CASE_900/interview_001")
        assert e.transcription_originale == INTERVIEW  # RG05 : octet pour octet
        ps = repo.list_passages(s, "CASE_900", e.id_entretien)
        assert len(ps) == 7
        for p in ps:  # integrite des positions en base
            assert normalize_ws(e.transcription_originale[p.debut : p.fin]) == p.texte
        assert ps[4].doublon_de == "CASE_900/interview_001#01"
        assert ps[4].id_passage_question == "CASE_900/interview_001#04"
        assert repo.get_dossier(s, "CASE_900").documents[0].indexable is False


def test_rg02_interview_needs_existing_dossier(Session):
    with pytest.raises(repo.DossierInconnu):
        _store(Session, INTERVIEW, "z")


def test_duplicate_and_conflicting_ids(Session):
    _load(Session)
    with pytest.raises(repo.DoublonError):
        _store(Session, INTERVIEW, "a1")
    with pytest.raises(repo.ConflitIdentifiant):
        _store(Session, INTERVIEW.replace("j'étais au Hall", "j'étais au Parc"), "b2")


def test_rg05_original_is_immutable(Session):
    _load(Session)
    with Session() as s:
        e = s.get(Entretien, "CASE_900/interview_001")
        e.transcription_originale = "modifie"
        with pytest.raises(ValueError):
            s.flush()


def test_rg06_isolation_between_dossiers(Session):
    _load(Session)
    other = INTERVIEW.replace("CASE_900", "CASE_901").replace("Affaire de test", "Autre")
    with Session() as s, s.begin():
        repo.store_scenario(s, parse_scenario(SCENARIO.replace("CASE_900", "CASE_901").replace("Affaire de test", "Autre")),
                            sha256="s-other", chemin_fichier="y/scenario.pdf")
    _store(Session, other, "c3")
    with Session() as s:
        assert {p.id_dossier for p in repo.list_passages(s, "CASE_900")} == {"CASE_900"}
        with pytest.raises(repo.AccesRefuse):
            repo.get_entretien(s, "CASE_901", "CASE_900/interview_001")
        # meme nom, deux dossiers => deux personnes distinctes
        assert [p.id_personne for p in repo.list_personnes(s, "CASE_900")] == ["CASE_900/P1"]
        assert [p.id_personne for p in repo.list_personnes(s, "CASE_901")] == ["CASE_901/P1"]


def test_second_interview_of_same_person_gets_session_2(Session):
    _load(Session)
    _store(Session, INTERVIEW.replace("interview_001", "interview_002").replace("fait.", "fait!"), "d4")
    with Session() as s:
        assert len(repo.list_personnes(s, "CASE_900")) == 1  # RG04
        sessions = sorted(e.numero_session for e in repo.list_entretiens(s, "CASE_900"))
        assert sessions == [1, 2]
        assert all(e.date_entretien is None for e in repo.list_entretiens(s, "CASE_900"))  # date non decidee


def test_failed_transaction_leaves_db_unchanged(Session):
    _load(Session)
    parsed = parse_interview(INTERVIEW.replace("interview_001", "interview_005"))
    with pytest.raises(RuntimeError):
        with Session() as s, s.begin():
            repo.store_interview(s, parsed, segment_interview(parsed), sha256="e5", chemin_fichier="x")
            raise RuntimeError("panne simulee")
    with Session() as s:
        assert [e.id_entretien for e in repo.list_entretiens(s, "CASE_900")] == ["CASE_900/interview_001"]


# ------------------------------------------------------------------ corpus reel (ignore si absent)
CORPUS = DATASET_DIR / INPUT_SUBDIR


@pytest.mark.skipif(not CORPUS.is_dir(), reason="corpus absent de data/raw/")
def test_full_corpus_loads_60_cases_215_interviews(Session):
    for case in sorted(p for p in CORPUS.iterdir() if p.is_dir()):
        pdf = read_pdf(case / "scenario.pdf")
        with Session() as s, s.begin():
            repo.store_scenario(s, parse_scenario(pdf.text), sha256=pdf.sha256, chemin_fichier=str(case / "scenario.pdf"))
        for f in sorted(case.glob("interview_*.pdf")):
            pdf = read_pdf(f)
            parsed = parse_interview(pdf.text)
            with Session() as s, s.begin():
                repo.store_interview(s, parsed, segment_interview(parsed), sha256=pdf.sha256, chemin_fichier=str(f))
    with Session() as s:
        c = repo.counts(s)
        assert (c["dossiers"], c["documents_scenario"], c["entretiens"], c["passages"]) == (60, 60, 215, 1505)
        for e in s.scalars(select(Entretien)):
            assert len(e.passages) == 7


# ------------------------------------------------------------------ etapes 5 a 8
from src.ingestion.ingest_service import ingest_interview, ingest_scenario
from src.ingestion.models import AuditIngestion


def test_ingest_service_rejects_unreadable(tmp_path, Session):
    empty = tmp_path / "empty.pdf"
    empty.write_bytes(b"")
    with Session() as s:
        result = ingest_interview(s, empty)
        assert not result.ok
        assert result.erreur == "PdfReadError"


def test_ingest_scenario_duplicate_is_rejected(Session):
    scenario = DATASET_DIR / INPUT_SUBDIR / "CASE_001" / "scenario.pdf"
    with Session() as s:
        first = ingest_scenario(s, scenario)
        assert first.ok
    with Session() as s:
        duplicate = ingest_scenario(s, scenario)
        assert not duplicate.ok
        assert duplicate.erreur == "DoublonError"


def test_ingest_interview_rg02_without_existing_dossier(Session):
    interview = DATASET_DIR / INPUT_SUBDIR / "CASE_001" / "interview_001.pdf"
    with Session() as s:
        result = ingest_interview(s, interview)
        assert not result.ok
        assert result.erreur == "DossierInconnu"


def test_g2_audit_contains_only_ids_status_and_hash(Session):
    scenario = DATASET_DIR / INPUT_SUBDIR / "CASE_001" / "scenario.pdf"
    with Session() as s:
        ingest_scenario(s, scenario)
        rows = list(s.scalars(select(AuditIngestion)))
        assert rows
        assert all(r.id_dossier == "CASE_001" for r in rows)
        assert all(r.sha256 for r in rows)
        assert not hasattr(rows[0], "nom")
        assert not hasattr(rows[0], "texte")
