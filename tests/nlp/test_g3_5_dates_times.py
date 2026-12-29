from src.nlp.extraction.ner_extractor import extract_entities, load_french_model
from src.nlp.extraction.event_extractor import extract_events
from src.nlp.normalization.normalizer import normalize_time, normalize_date
from src.nlp.preprocessing.text_preprocessor import preprocess_interview
from src.nlp.data_loader.interview_loader import InterviewData, SourcePassage
from datetime import datetime, timezone

NLP = load_french_model()


def make_processed(text):
    case_id = "CASE_TEST"
    interview_id = f"{case_id}/interview_001"
    now = datetime.now(timezone.utc)
    passage = SourcePassage(
        id_passage=f"{interview_id}#01",
        id_entretien=interview_id,
        id_dossier=case_id,
        ordre=1,
        section="declaration",
        type_passage="declaration",
        texte=text,
        debut=0,
        fin=len(text),
        id_passage_question=None,
        doublon_de=None,
    )
    interview = InterviewData(
        id_dossier=case_id,
        id_entretien=interview_id,
        dossier={
            "id_dossier": case_id,
            "titre": "T",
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
            "transcription_originale": text,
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
        transcription_originale=text,
        passages=(passage,),
    )
    return preprocess_interview(interview)


def run_pipeline(text):
    processed = make_processed(text)
    entities = extract_entities(processed, NLP)
    events = extract_events(processed, entities, NLP)
    return entities, events


# G3.5 A - heures
def test_g35_time_8_heures_du_soir():
    r = normalize_time("8 heures du soir")
    assert r["valeur_normalisee"] == "20:00"
    assert r["approximative"] is False


def test_g35_time_8_h_du_matin():
    r = normalize_time("8 h du matin")
    assert r["valeur_normalisee"] == "08:00"
    assert r["approximative"] is False


def test_g35_time_8_h_du_soir():
    r = normalize_time("8 h du soir")
    assert r["valeur_normalisee"] == "20:00"
    assert r["approximative"] is False


def test_g35_time_20_h():
    r = normalize_time("20 h")
    assert r["valeur_normalisee"] == "20:00"
    assert r["approximative"] is False


def test_g35_time_vers_20_h_approx():
    r = normalize_time("vers 20 h")
    assert r["valeur_normalisee"] == "20:00"
    assert r["approximative"] is True


def test_g35_time_20_h_30():
    r = normalize_time("20 h 30")
    assert r["valeur_normalisee"] == "20:30"
    assert r["approximative"] is False


def test_g35_time_7_h_45_unresolved():
    r = normalize_time("7 h 45")
    assert r["valeur_normalisee"] is None
    assert r["statut_normalisation"] == "unresolved"


def test_g35_entity_preserves_du_matin():
    entities, events = run_pipeline("Il est parti à 8 h du matin.")
    times = [e for e in entities if e.type_entite == "TIME"]
    assert len(times) == 1
    assert times[0].texte == "8 h du matin"


# G3.5 B - dates
def test_g35_date_decembre_2023():
    r = normalize_date("décembre 2023")
    assert r["valeur_normalisee"] == "2023-12"
    assert r["statut_normalisation"] == "partial"


def test_g35_date_janvier_2024():
    r = normalize_date("janvier 2024")
    assert r["valeur_normalisee"] == "2024-01"
    assert r["statut_normalisation"] == "partial"


def test_g35_date_entity_decembre_2023():
    entities, events = run_pipeline("L'événement a eu lieu en décembre 2023.")
    dates = [e for e in entities if e.type_entite == "DATE"]
    assert len(dates) == 1
    assert dates[0].texte == "décembre 2023"


def test_g35_date_3_mars_2025():
    r = normalize_date("le 3 mars 2025")
    assert r["valeur_normalisee"] == "2025-03-03"


# G3.5 C - lieux
def test_g35_location_quitter_gare():
    entities, events = run_pipeline("Il a quitté la gare.")
    locs = [e for e in entities if e.type_entite == "LOCATION"]
    assert ("gare", "LOCATION") in [(e.texte, e.type_entite) for e in entities]


def test_g35_location_quitter_maison():
    entities, events = run_pipeline("Elle a quitté la maison.")
    assert ("maison", "LOCATION") in [(e.texte, e.type_entite) for e in entities]


def test_g35_location_arriver_gare():
    entities, events = run_pipeline("Il est arrivé à la gare.")
    assert ("gare", "LOCATION") in [(e.texte, e.type_entite) for e in entities]


def test_g35_location_partie_restaurant():
    entities, events = run_pipeline("Elle est partie du restaurant.")
    assert ("restaurant", "LOCATION") in [(e.texte, e.type_entite) for e in entities]


def test_g35_no_location_for_object():
    entities, events = run_pipeline("Elle a pris son téléphone.")
    locs = [e for e in entities if e.type_entite == "LOCATION"]
    assert locs == []
