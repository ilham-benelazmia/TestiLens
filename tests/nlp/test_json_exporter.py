
import json
from types import SimpleNamespace

import pytest

from src.nlp.export.json_exporter import (
    build_g3_payload,
    export_interview_json,
)


def make_processed():
    transcript = "Jean arrive."

    source_passage = SimpleNamespace(
        id_passage="PASS_001",
        id_entretien="CASE_001/interview_001",
        id_dossier="CASE_001",
        ordre=1,
        section="Déclaration",
        type_passage="narratif",
        texte=transcript,
        debut=0,
        fin=len(transcript),
        id_passage_question=None,
        doublon_de=None,
    )

    passage = SimpleNamespace(
        source=source_passage,
        texte=transcript,
        span_original=lambda debut, fin: (debut, fin),
    )

    source = SimpleNamespace(
        id_dossier="CASE_001",
        id_entretien="CASE_001/interview_001",
        dossier={},
        entretien={},
        personne={},
    )

    return SimpleNamespace(
        source=source,
        transcription_originale=transcript,
        passages=[passage],
    )


def test_build_g3_payload():
    processed = make_processed()

    payload = build_g3_payload(
        processed,
        [],
        [],
        [],
    )

    assert payload["schema_version"] == "1.0"
    assert payload["groupe"] == "G3"
    assert payload["id_dossier"] == "CASE_001"
    assert payload["id_entretien"] == "CASE_001/interview_001"

    assert payload["entites"] == []
    assert payload["evenements"] == []
    assert payload["relations"] == []

    assert payload["validation"]["statut"] == "valide"
    assert payload["validation"]["traceabilite_verifiee"] is True


def test_export_interview_json(tmp_path):
    processed = make_processed()

    output_path = export_interview_json(
        processed,
        [],
        [],
        [],
        output_dir=tmp_path,
    )

    assert output_path.exists()
    assert output_path.name == "CASE_001/interview_001.json"
    assert output_path.parent.name == "CASE_001"

    with output_path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    assert data["id_dossier"] == "CASE_001"
    assert data["source"]["transcription_originale"] == "Jean arrive."


def test_export_rejects_invalid_traceability(tmp_path):
    processed = make_processed()

    invalid_entity = SimpleNamespace(
        id_entite="ENT_001",
        texte="Jean",
        type_entite="PERSON",
        debut=0,
        fin=100,
        debut_original=0,
        fin_original=100,
        id_passage="PASS_001",
    )

    with pytest.raises(ValueError):
        export_interview_json(
            processed,
            [invalid_entity],
            [],
            [],
            output_dir=tmp_path,
        )

