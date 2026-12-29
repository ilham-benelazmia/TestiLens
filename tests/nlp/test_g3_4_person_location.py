from src.nlp.extraction.ner_extractor import extract_entities, load_french_model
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


def entity_texts(processed):
    return {(e.texte, e.type_entite) for e in extract_entities(processed, NLP)}


def test_g34_first_name_person_not_location():
    entities = entity_texts(make_processed("Fatima travaille à Casablanca."))
    assert ("Fatima", "PERSON") in entities
    assert ("Casablanca", "LOCATION") in entities


def test_g34_full_name_person():
    entities = entity_texts(
        make_processed("Karim Benali est arrivé à la gare.")
    )
    assert ("Karim Benali", "PERSON") in entities


def test_g34_single_first_name_person():
    entities = entity_texts(make_processed("Mohamed est parti de la maison."))
    assert ("Mohamed", "PERSON") in entities


def test_g34_two_persons_and_location():
    entities = entity_texts(
        make_processed("Ahmed a rencontré Sara à Rabat.")
    )
    assert ("Ahmed", "PERSON") in entities
    assert ("Sara", "PERSON") in entities
    assert ("Rabat", "LOCATION") in entities


def test_g34_location_not_person_city():
    entities = entity_texts(make_processed("Rabat est une ville du Maroc."))
    assert ("Rabat", "LOCATION") in entities
    assert ("Maroc", "LOCATION") in entities
    assert ("Rabat", "PERSON") not in entities


def test_g34_multiple_persons_before_location():
    entities = entity_texts(
        make_processed("Fatima a rencontré Karim devant le restaurant.")
    )
    assert ("Fatima", "PERSON") in entities
    assert ("Karim", "PERSON") in entities
    assert ("restaurant", "LOCATION") in entities
