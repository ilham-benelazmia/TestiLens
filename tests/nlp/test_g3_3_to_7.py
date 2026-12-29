from __future__ import annotations

import pytest

from src.nlp.data_loader.interview_loader import InterviewData, SourcePassage
from src.nlp.extraction.ner_extractor import extract_entities, load_french_model
from src.nlp.normalization.normalizer import normalize_date, normalize_g3_data, normalize_time
from src.nlp.preprocessing.text_preprocessor import preprocess_interview


@pytest.fixture(scope="module")
def nlp():
    return load_french_model()


def _extract(nlp, text: str, type_passage: str = "declaration"):
    p = SourcePassage(
        id_passage="TEST/G3#01",
        id_entretien="TEST/G3",
        id_dossier="TEST",
        ordre=1,
        section=type_passage,
        type_passage=type_passage,
        texte=text,
        debut=0,
        fin=len(text),
        id_passage_question=None,
        doublon_de=None,
    )
    iv = InterviewData(
        id_dossier="TEST",
        id_entretien="TEST/G3",
        transcription_originale=text,
        passages=(p,),
        dossier={},
        entretien={},
        personne={},
    )
    proc = preprocess_interview(iv)
    ents = extract_entities(proc, nlp)
    norm = normalize_g3_data(ents, (), ())
    return ents, norm["entites"]


def test_g3_3_reponse_entities(nlp):
    _, norm_ents = _extract(
        nlp,
        "J'ai vu Karim à Paris le 03 mars 2025 à 14 h 30.",
        type_passage="reponse",
    )
    types = {e["type_entite"] for e in norm_ents}
    assert {"PERSON", "LOCATION", "DATE", "TIME"} <= types


def test_g3_3_reponse_empty(nlp):
    ents, _ = _extract(nlp, "Je ne sais pas.", type_passage="reponse")
    assert ents == []


@pytest.mark.parametrize(
    ("text", "expected_time"),
    [
        ("Il est arrivé à minuit.", "00:00"),
        ("Il est parti à midi.", "12:00"),
        ("Il est arrivé à vingt heures trente.", "20:30"),
        ("Il est parti à neuf heures quinze.", "09:15"),
        ("Il est parti à dix-huit heures.", "18:00"),
        ("Je suis revenu vers 20 h.", "20:00"),
        ("Il est arrivé à 16 h 51.", "16:51"),
    ],
)
def test_g3_4_times(nlp, text, expected_time):
    _, norm_ents = _extract(nlp, text)
    times = [e for e in norm_ents if e["type_entite"] == "TIME"]
    assert len(times) == 1
    assert times[0]["valeur_normalisee"] == expected_time


def test_g3_5_relative_dates_detected(nlp):
    for text in [
        "Je l'ai vu mardi dernier.",
        "Nous avons parlé la veille au soir.",
        "Il est revenu le lendemain.",
        "C'était la semaine précédente.",
    ]:
        _, norm_ents = _extract(nlp, text)
        dates = [e for e in norm_ents if e["type_entite"] == "DATE"]
        assert len(dates) == 1
        assert dates[0]["statut_normalisation"] in {"relative", "unresolved"}
        assert dates[0]["valeur_normalisee"] is None


def test_g3_5_relative_dates_with_reference():
    assert normalize_date("hier", reference_date="2025-03-01")["valeur_normalisee"] == "2025-02-28"
    assert normalize_date("le lendemain", reference_date="2025-12-31")["valeur_normalisee"] == "2026-01-01"
    assert normalize_date("la veille au soir", reference_date="2025-03-10")["valeur_normalisee"] == "2025-03-09"
    assert normalize_date("mardi dernier", reference_date="2025-03-10")["valeur_normalisee"] == "2025-03-04"
    assert normalize_date("la semaine précédente", reference_date="2025-03-10")["valeur_normalisee"] == "2025-03-03"


@pytest.mark.parametrize(
    ("text", "expected_loc"),
    [
        ("Elle est sortie du bar.", "bar"),
        ("Je travaille dans un bar.", "bar"),
        ("Il était au supermarché.", "supermarché"),
        ("Elle est entrée dans la boulangerie.", "boulangerie"),
        ("La voiture était dans le parking.", "parking"),
        ("Il était dans la cuisine.", "cuisine"),
        ("Elle était au café.", "café"),
    ],
)
def test_g3_7_common_locations(nlp, text, expected_loc):
    ents, _ = _extract(nlp, text)
    locs = [e.texte for e in ents if e.type_entite == "LOCATION"]
    assert expected_loc in locs


def test_g3_7_negative_verb_barrer(nlp):
    ents, _ = _extract(nlp, "Il a barré la porte.")
    assert [e for e in ents if e.type_entite == "LOCATION"] == []


@pytest.mark.parametrize(
    ("text", "expected_entity", "expected_type"),
    [
        ("Je suis voisin de palier à Entrepôt des Orangers.", "Entrepôt des Orangers", "LOCATION"),
        ("Il était au Domaine des Cyprès.", "Domaine des Cyprès", "LOCATION"),
        ("Karim Idrissi est arrivé.", "Karim Idrissi", "PERSON"),
        ("Nadia El Mansouri était présente.", "Nadia El Mansouri", "PERSON"),
        ("Omar Naciri était présent.", "Omar Naciri", "PERSON"),
        ("Yasmine Berrada a répondu.", "Yasmine Berrada", "PERSON"),
    ],
)
def test_person_location_disambiguation_entrepot_domaine(nlp, text, expected_entity, expected_type):
    ents, _ = _extract(nlp, text)
    matched = [e for e in ents if e.texte == expected_entity]
    assert len(matched) == 1
    assert matched[0].type_entite == expected_type
