
from types import SimpleNamespace

from src.nlp.extraction.relation_extractor import extract_relations


def make_entity(entity_id, text, entity_type, id_passage="PASS_001"):
    return SimpleNamespace(
        id_entite=entity_id,
        texte=text,
        type_entite=entity_type,
        debut_original=0,
        fin_original=len(text),
        id_passage=id_passage,
    )


def make_event():
    return SimpleNamespace(
        id_evenement="EVT_001",
        id_passage="PASS_001",
        participants=["Jean"],
        lieux_cites=["Paris"],
        dates_citees=["12 octobre 2025"],
        heures_citees=["14h"],
    )


def test_extract_relations_links_entities_to_event():
    entities = [
        make_entity("ENT_001", "Jean", "PERSON"),
        make_entity("ENT_002", "Paris", "LOCATION"),
        make_entity("ENT_003", "12 octobre 2025", "DATE"),
        make_entity("ENT_004", "14h", "TIME"),
    ]

    events = [make_event()]

    relations = extract_relations(entities, events)

    assert len(relations) == 4

    assert relations[0].id_evenement == "EVT_001"
    assert relations[0].id_entite == "ENT_001"
    assert relations[0].type_relation == "PARTICIPANT_IN"

    assert relations[1].id_entite == "ENT_002"
    assert relations[1].type_relation == "OCCURS_AT"

    assert relations[2].id_entite == "ENT_003"
    assert relations[2].type_relation == "OCCURS_ON"

    assert relations[3].id_entite == "ENT_004"
    assert relations[3].type_relation == "OCCURS_AT_TIME"


def test_extract_relations_keeps_unresolved_target():
    events = [make_event()]

    relations = extract_relations([], events)

    assert len(relations) == 4

    for relation in relations:
        assert relation.id_entite is None
        assert relation.valeur_cible
        assert relation.id_passage == "PASS_001"


def test_extract_relations_rejects_entity_from_another_passage():
    entities = [
        make_entity("ENT_001", "Jean", "PERSON", id_passage="PASS_002"),
    ]
    events = [make_event()]

    relations = extract_relations(entities, events)

    participant_relations = [
        relation
        for relation in relations
        if relation.type_relation == "PARTICIPANT_IN"
    ]
    assert len(participant_relations) == 1
    assert participant_relations[0].id_entite is None


def test_extract_relations_rejects_entity_without_passage():
    entity = SimpleNamespace(
        id_entite="ENT_001",
        texte="Jean",
        type_entite="PERSON",
        debut_original=0,
        fin_original=4,
    )
    events = [make_event()]

    relations = extract_relations([entity], events)

    participant_relations = [
        relation
        for relation in relations
        if relation.type_relation == "PARTICIPANT_IN"
    ]
    assert len(participant_relations) == 1
    assert participant_relations[0].id_entite is None


def test_extract_relations_links_entity_present_in_same_passage():
    entities = [
        make_entity("ENT_001", "Jean", "PERSON", id_passage="PASS_001"),
    ]
    events = [make_event()]

    relations = extract_relations(entities, events)

    participant_relations = [
        relation
        for relation in relations
        if relation.type_relation == "PARTICIPANT_IN"
    ]
    assert len(participant_relations) == 1
    assert participant_relations[0].id_entite == "ENT_001"

