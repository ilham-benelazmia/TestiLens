from src.nlp.extraction.ner_extractor import extract_entities, load_french_model
from src.nlp.extraction.event_extractor import extract_events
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


def times_cited(events):
    return [(ev.predicat, list(ev.heures_citees)) for ev in events]


def dates_cited(events):
    return [(ev.predicat, list(ev.dates_citees)) for ev in events]


def test_g36_vers_20h_attached_first_event():
    _, events = run_pipeline(
        "Vers 20 h, j'ai quitté la gare et j'ai vu Karim Benali."
    )
    assert len(events) == 2
    assert times_cited(events) == [("quitté", ["Vers 20 h"]), ("vu", [])]


def test_g36_a_20h_attached_first_event():
    _, events = run_pipeline(
        "À 20 h, je suis sorti de la maison et je suis allé au restaurant."
    )
    assert len(events) == 2
    assert times_cited(events) == [("sorti", ["20 h"]), ("allé", [])]


def test_g36_date_attached_first_event():
    _, events = run_pipeline(
        "Le 3 mars 2025, Ahmed est arrivé à Rabat et a rencontré Mohamed."
    )
    assert len(events) == 2
    assert dates_cited(events) == [("arrivé", ["3 mars 2025"]), ("rencontré", [])]


def test_g36_hier_soir_attached_first_event():
    _, events = run_pipeline(
        "Hier soir, je suis parti du travail et j'ai rejoint Sara."
    )
    assert len(events) == 2
    assert dates_cited(events) == [("parti", ["Hier"]), ("rejoint", [])]


def test_g36_18h30_attached_first_event():
    _, events = run_pipeline(
        "À 18 h 30, elle a quitté le bureau puis elle est rentrée chez elle."
    )
    assert len(events) == 2
    assert times_cited(events) == [("quitté", ["18 h 30"]), ("rentrée", [])]
