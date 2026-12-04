"""Chemins et parametres du module d'ingestion (G2).

Les valeurs par defaut peuvent etre remplacees par des variables d'environnement :
    RAG_DATASET_DIR : dossier INVESTIGATION_DATASET
    RAG_DB_URL      : URL SQLAlchemy de la base (par defaut SQLite local)
"""
from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATASET_DIR = Path(
    os.environ.get("RAG_DATASET_DIR", PROJECT_ROOT / "data" / "raw" / "INVESTIGATION_DATASET")
)

# Le chargeur ne lit QUE ce sous-dossier (les PDF).
# 00_REFERENCE_JSON est la verite terrain (G10) : il n'est jamais lu par l'ingestion.
INPUT_SUBDIR = "01_SCENARIOS_ET_ENTRETIENS"

DB_PATH = PROJECT_ROOT / "data" / "db" / "app.sqlite"
DB_URL = os.environ.get("RAG_DB_URL", f"sqlite:///{DB_PATH.as_posix()}")

MAX_PDF_SIZE_BYTES = 5 * 1024 * 1024  # 5 Mo : largement suffisant pour une transcription
