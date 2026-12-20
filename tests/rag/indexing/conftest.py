"""Fixtures for the indexing tests: a real in-memory G2 database seeded with
synthetic interviews that have the exact PDF-text structure of the corpus."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from src.ingestion import repository as repo
from src.ingestion.db import init_db, make_engine, make_session_factory
from src.ingestion.interview_parser import parse_interview
from src.ingestion.scenario_parser import parse_scenario
from src.ingestion.segmenter import segment_interview

SCENARIO = """CASE_900 — Affaire de test
Disparitions | Dossier fictif | Version contrôlée
1. Présentation
Cette affaire est entièrement fictive. Le dossier concerne une disparition à Hôtel des Arcades, situé rue des Forges, le 03 mars 2025.
La personne au centre du dossier est Jean Dupont.
"""

# Declaration lines (a sentence is deliberately cut by a line break: "À 07\nh 42").
DECLARATION = [
    "Le 03 mars 2025, j'étais au Hall. À 07",
    "h 42, j'ai constaté un fait. Je ne peux pas dire qui.",
    "J'ai ensuite remarqué un badge magnétique bleu. Je ne peux pas affirmer qui l'a placé là.",
]


def make_interview(
    case="CASE_900",
    code="interview_001",
    nom="Awa Test",
    declaration=DECLARATION,
) -> str:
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


@pytest.fixture()
def Session():
    engine = make_engine("sqlite:///:memory:")
    init_db(engine)
    yield make_session_factory(engine)
    engine.dispose()


def add_dossier(Session, case: str) -> None:
    with Session() as session, session.begin():
        repo.store_scenario(
            session,
            parse_scenario(SCENARIO.replace("CASE_900", case)),
            sha256=f"scenario-{case}",
            chemin_fichier=f"{case}/scenario.pdf",
        )


def add_interview(Session, text: str) -> str:
    parsed = parse_interview(text)
    with Session() as session, session.begin():
        entretien = repo.store_interview(
            session,
            parsed,
            segment_interview(parsed),
            sha256=f"sha-{parsed.id_dossier}-{parsed.code_entretien}",
            chemin_fichier=f"{parsed.id_dossier}/{parsed.code_entretien}.pdf",
        )
        return entretien.id_entretien


@pytest.fixture()
def seeded(Session):
    """CASE_900 with one interview; CASE_901 with the same text (isolation checks)."""
    add_dossier(Session, "CASE_900")
    add_dossier(Session, "CASE_901")
    add_interview(Session, make_interview())
    add_interview(Session, make_interview(case="CASE_901"))
    return Session
