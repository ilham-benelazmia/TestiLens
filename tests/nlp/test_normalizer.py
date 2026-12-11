
from types import SimpleNamespace

from src.nlp.normalization.normalizer import (
    normalize_name,
    normalize_date,
    normalize_time,
    normalize_entities,
    normalize_events,
    normalize_relations,
    normalize_g3_data,
)


def test_normalize_name():
    assert normalize_name("  JEAN   Dupont ") == "jean dupont"


def test_normalize_date_with_month_name():
    result = normalize_date("12 octobre 2025")

    assert result["valeur_normalisee"] == "2025-10-12"
    assert result["statut_normalisation"] == "normalized"


def test_normalize_numeric_date():
    result = normalize_date("03/03/2025")

    assert result["valeur_normalisee"] == "2025-03-03"
    assert result["statut_normalisation"] == "normalized"


def test_normalize_ambiguous_date():
    result = normalize_date("12/10")

    assert result["valeur_normalisee"] is None
    assert result["statut_normalisation"] == "ambiguous"


def test_normalize_invalid_date():
    result = normalize_date("32/13/2025")

    assert result["valeur_normalisee"] is None
    assert result["statut_normalisation"] == "invalid"


def test_normalize_time():
    result = normalize_time("14h30")

    assert result["valeur_normalisee"] == "14:30"
    assert result["statut_normalisation"] == "normalized"


def test_normalize_invalid_time():
    result = normalize_time("25h70")

    assert result["valeur_normalisee"] is None
    assert result["statut_normalisation"] == "invalid"


def test_normalize_entities():
    entity = SimpleNamespace(
        id_entite="ENT_001",
        texte="12 octobre 2025",
        type_entite="DATE",
        debut=0,
        fin=15,
        debut_original=0,
        fin_original=15,
        id_passage="PASS_001",
    )

    results = normalize_entities([entity])

    assert len(results) == 1
    assert results[0]["id_entite"] == "ENT_001"
    assert results[0]["valeur_normalisee"] == "2025-10-12"


def test_normalize_events():
    event = SimpleNamespace(
        id_evenement="EVT_001",
        id_passage="PASS_001",
        doublon_de=None,
        action="arriver",
        predicat="arrive",
        participants=["Jean"],
        lieux_cites=["Paris"],
        dates_citees=["12 octobre 2025"],
        heures_citees=["14h30"],
        phrase="Jean arrive à Paris.",
        debut=5,
        fin=11,
        debut_original=5,
        fin_original=11,
    )

    results = normalize_events([event])

    assert results[0]["id_evenement"] == "EVT_001"
    assert results[0]["participants"][0]["valeur_normalisee"] == "jean"
    assert results[0]["dates_citees"][0]["valeur_normalisee"] == "2025-10-12"
    assert results[0]["heures_citees"][0]["valeur_normalisee"] == "14:30"


def test_normalize_relations():
    relation = SimpleNamespace(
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

    results = normalize_relations([relation])

    assert results[0]["id_relation"] == "REL_001"
    assert results[0]["valeur_cible"] == "Jean"


def test_normalize_g3_data():
    result = normalize_g3_data([], [], [])

    assert result == {
        "entites": [],
        "evenements": [],
        "relations": [],
    }

