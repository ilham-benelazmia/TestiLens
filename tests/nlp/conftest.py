from __future__ import annotations

from datetime import datetime, timezone

import pytest

from src.nlp.data_loader.interview_loader import InterviewData, SourcePassage
from src.nlp.preprocessing.text_preprocessor import preprocess_interview


@pytest.fixture
def processed_interview_factory():
    def create(texts: list[str]):
        case_id = "CASE_TEST"
        interview_id = f"{case_id}/interview_001"
        original = "\n".join(texts)
        passages = []
        cursor = 0
        for order, text in enumerate(texts, start=1):
            passage_id = f"{interview_id}#{order:02d}"
            passages.append(
                SourcePassage(
                    id_passage=passage_id,
                    id_entretien=interview_id,
                    id_dossier=case_id,
                    ordre=order,
                    section="declaration",
                    type_passage="declaration",
                    texte=text,
                    debut=cursor,
                    fin=cursor + len(text),
                    id_passage_question=None,
                    doublon_de=None,
                )
            )
            cursor += len(text) + 1

        now = datetime.now(timezone.utc)
        interview = InterviewData(
            id_dossier=case_id,
            id_entretien=interview_id,
            dossier={
                "id_dossier": case_id,
                "titre": "Dossier de test",
                "categorie": None,
                "date_faits_texte": None,
                "date_faits": None,
                "site": None,
                "voie": None,
                "incident": None,
                "personne_centrale": None,
                "fictif": True,
                "cree_le": now,
            },
            entretien={
                "id_entretien": interview_id,
                "id_dossier": case_id,
                "id_personne": f"{case_id}/P1",
                "code_entretien": "interview_001",
                "numero_session": 1,
                "date_entretien": None,
                "date_entretien_source": None,
                "ingere_le": now,
                "transcription_originale": original,
                "chemin_fichier": "synthetic/interview.pdf",
                "sha256": "synthetic",
            },
            personne={
                "id_personne": f"{case_id}/P1",
                "id_dossier": case_id,
                "nom": "Témoin fictif",
                "role": "témoin",
                "perimetre_connaissance": None,
            },
            transcription_originale=original,
            passages=tuple(passages),
        )
        return preprocess_interview(interview)

    return create
