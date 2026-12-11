
from types import SimpleNamespace

import pytest

from src.nlp.validation.traceability_validator import (
    validate_traceability,
    TraceabilityError,
)


def make_processed():
    transcript = "Jean arrive."

    source_passage = SimpleNamespace(
        id_passage="PASS_001",
        debut=0,
        fin=len(transcript),
    )

    passage = SimpleNamespace(
        source=source_passage,
        texte=transcript,
        span_original=lambda debut, fin: (debut, fin),
    )

    return SimpleNamespace(
        transcription_originale=transcript,
        passages=[passage],
    )


def make_entity():
    return SimpleNamespace(
        id_entite="ENT_001",
        texte="Jean",
        type_entite="PERSON",
        debut=0,
        fin=4,
        debut_original=0,
        fin_original=4,
        id_passage="PASS_001",
    )


def make_event():
    return SimpleNamespace(
        id_evenement="EVT_001",
        id_passage="PASS_001",
        predicat="arrive",
        debut=5,
        fin=11,
        debut_original=5,
        fin_original=11,
        doublon_de=None,
    )


def make_relation():
    return SimpleNamespace(
        id_relation="REL_001",
        id_evenement="EVT_001",
        type_relation="PARTICIPANT_IN",
        id_entite="ENT_001",
        valeur_cible="Jean",
        type_cible="PERSON",
        id_passage="PASS_001",
        debut_original=0,
        fin_original=4,
    )


def test_valid_traceability():
    processed = make_processed()

    errors = validate_traceability(
        processed,
        [make_entity()],
        [make_event()],
        [make_relation()],
    )

    assert errors == []


def test_invalid_entity_offsets():
    processed = make_processed()
    entity = make_entity()

    entity.fin = 100

    errors = validate_traceability(
        processed,
        [entity],
        [],
        [],
    )

    assert any("offsets locaux invalides" in error for error in errors)


def test_unknown_event_passage():
    processed = make_processed()
    event = make_event()

    event.id_passage = "PASS_UNKNOWN"

    errors = validate_traceability(
        processed,
        [],
        [event],
        [],
    )

    assert any("passage introuvable" in error for error in errors)


def test_unknown_relation_event():
    processed = make_processed()
    relation = make_relation()

    relation.id_evenement = "EVT_UNKNOWN"

    errors = validate_traceability(
        processed,
        [make_entity()],
        [make_event()],
        [relation],
    )

    assert any("événement inconnu" in error for error in errors)


def test_raise_on_error():
    processed = make_processed()
    entity = make_entity()

    entity.fin = 100

    with pytest.raises(TraceabilityError):
        validate_traceability(
            processed,
            [entity],
            [],
            [],
            raise_on_error=True,
        )

