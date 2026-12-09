
from __future__ import annotations

from dataclasses import replace

from src.nlp.extraction.event_extractor import extract_events
from src.nlp.extraction.ner_extractor import extract_entities, load_french_model


def test_events_include_predicate_participants_and_explicit_context(
    processed_interview_factory,
):
    processed = processed_interview_factory(
        ["Ahmed a rencontré Sara devant la banque à Paris le 12 octobre 2025 à 20h."]
    )
    nlp = load_french_model()
    entities = extract_entities(processed, nlp)

    events = extract_events(processed, entities, nlp)

    assert len(events) == 1
    event = events[0]
    assert event.action == "rencontrer"
    assert event.predicat
    assert set(event.participants) == {"Ahmed", "Sara"}
    assert set(event.lieux_cites) == {"banque", "Paris"}
    assert event.dates_citees == ("12 octobre 2025",)
    assert event.heures_citees == ("20h",)
    assert event.id_passage == processed.passages[0].source.id_passage
    assert event.doublon_de is None
    assert processed.passages[0].texte[event.debut:event.fin] == event.predicat
    assert processed.transcription_originale[
        event.debut_original:event.fin_original
    ] == event.predicat


def test_events_do_not_invent_date_or_location_mentions(processed_interview_factory):
    processed = processed_interview_factory(["Ahmed a dormi."])
    nlp = load_french_model()
    entities = extract_entities(processed, nlp)

    events = extract_events(processed, entities, nlp)

    assert len(events) == 1
    assert events[0].dates_citees == ()
    assert events[0].heures_citees == ()
    assert events[0].lieux_cites == ()


def test_events_keep_coordinated_participants(processed_interview_factory):
    processed = processed_interview_factory(
        ["Ahmed et Sara ont rencontré Jean."]
    )
    nlp = load_french_model()
    entities = extract_entities(processed, nlp)

    events = extract_events(processed, entities, nlp)

    assert len(events) == 1
    assert set(events[0].participants) == {"Ahmed", "Sara", "Jean"}


def test_events_skip_questions_and_duplicate_passages(processed_interview_factory):
    processed = processed_interview_factory(
        ["Ahmed a dormi.", "Ahmed a parlé.", "Ahmed a dormi."]
    )
    passages = processed.passages
    question = replace(
        passages[0],
        source=replace(passages[0].source, type_passage="question"),
    )
    duplicate = replace(
        passages[1],
        source=replace(
            passages[1].source,
            doublon_de=passages[0].source.id_passage,
        ),
    )
    processed = replace(processed, passages=(question, duplicate, passages[2]))
    nlp = load_french_model()
    entities = extract_entities(processed, nlp)

    events = extract_events(processed, entities, nlp)

    assert len(events) == 1
    event = events[0]
    assert event.id_passage == passages[2].source.id_passage
    assert event.id_evenement.endswith(f":{event.debut}-{event.fin}")
    assert processed.passages[2].texte[event.debut:event.fin] == event.predicat
    assert processed.transcription_originale[
        event.debut_original:event.fin_original
    ] == event.predicat


def test_events_build_compound_predicates_with_exact_offsets(
    processed_interview_factory,
):
    texts = [
        "Il avait accès au registre.",
        "Il avait eu accès au dossier.",
        "Le rendez-vous aura lieu demain.",
        "Le rendez-vous a eu lieu hier.",
        "Le dossier est conforme.",
        "Le dossier n'est pas conforme.",
        "Il n'avait pas accès au dossier.",
        "Le rendez-vous n'aura pas lieu demain.",
    ]
    processed = processed_interview_factory(texts)
    nlp = load_french_model()
    entities = extract_entities(processed, nlp)

    events = extract_events(processed, entities, nlp)

    expected = {
        "CASE_TEST/interview_001#01": "avait accès",
        "CASE_TEST/interview_001#02": "avait eu accès",
        "CASE_TEST/interview_001#03": "aura lieu",
        "CASE_TEST/interview_001#04": "a eu lieu",
        "CASE_TEST/interview_001#05": "est conforme",
        "CASE_TEST/interview_001#06": "n'est pas conforme",
        "CASE_TEST/interview_001#07": "avait pas accès",
        "CASE_TEST/interview_001#08": "aura pas lieu",
    }
    for passage_id, predicate in expected.items():
        matching = [event for event in events if event.id_passage == passage_id]
        assert [event.predicat for event in matching] == [predicate]
        event = matching[0]
        passage = next(
            p for p in processed.passages
            if p.source.id_passage == passage_id
        )
        assert passage.texte[event.debut:event.fin] == predicate
        if passage_id.endswith(("#01", "#02")):
            assert "Il" in event.participants
        assert passage.span_original(event.debut, event.fin) == (
            event.debut_original,
            event.fin_original,
        )
        assert processed.transcription_originale[
            event.debut_original:event.fin_original
        ] == predicate


def test_venir_de_partir_keeps_only_the_embedded_action(processed_interview_factory):
    processed = processed_interview_factory(["Il vient de partir."])
    nlp = load_french_model()
    entities = extract_entities(processed, nlp)

    events = extract_events(processed, entities, nlp)

    assert [event.predicat for event in events] == ["partir"]


def test_venir_with_purpose_infinitive_keeps_both_predicates(
    processed_interview_factory,
):
    processed = processed_interview_factory(["Il vient parler avec nous."])
    nlp = load_french_model()
    entities = extract_entities(processed, nlp)

    events = extract_events(processed, entities, nlp)

    assert [event.predicat for event in events] == ["vient", "parler"]


def test_coordinated_events_keep_the_shared_subject(
    processed_interview_factory,
):
    processed = processed_interview_factory(
        ["Ahmed a rencontré Sara puis a appelé Lina."]
    )
    nlp = load_french_model()
    entities = extract_entities(processed, nlp)

    events = extract_events(processed, entities, nlp)

    assert [event.predicat for event in events] == ["rencontré", "appelé"]
    assert set(events[0].participants) == {"Ahmed", "Sara"}
    assert set(events[1].participants) == {"Ahmed", "Lina"}


def test_subordinate_participants_stay_with_their_own_event(
    processed_interview_factory,
):
    processed = processed_interview_factory(
        ["Ahmed a rencontré Sara parce que Lina a appelé."]
    )
    nlp = load_french_model()
    entities = extract_entities(processed, nlp)

    events = extract_events(processed, entities, nlp)

    assert [event.predicat for event in events] == ["rencontré", "appelé"]
    assert set(events[0].participants) == {"Ahmed", "Sara"}
    assert set(events[1].participants) == {"Lina"}


def test_negation_and_modality_keep_the_current_event_representation(
    processed_interview_factory,
):
    processed = processed_interview_factory(
        ["Il n'est pas parti.", "Il peut partir.", "Il ne voit pas Sara."]
    )
    nlp = load_french_model()
    entities = extract_entities(processed, nlp)

    events = extract_events(processed, entities, nlp)
    by_passage = {
        passage.source.id_passage: [
            event.predicat
            for event in events
            if event.id_passage == passage.source.id_passage
        ]
        for passage in processed.passages
    }

    assert by_passage["CASE_TEST/interview_001#01"] == ["parti"]
    assert by_passage["CASE_TEST/interview_001#02"] == ["partir"]
    assert by_passage["CASE_TEST/interview_001#03"] == ["voit"]

    negated_event = next(
        event
        for event in events
        if event.id_passage == "CASE_TEST/interview_001#01"
    )
    assert negated_event.action == "partir"
    assert processed.passages[0].texte[
        negated_event.debut:negated_event.fin
    ] == negated_event.predicat
    assert processed.transcription_originale[
        negated_event.debut_original:negated_event.fin_original
    ] == negated_event.predicat


def test_predicate_relevance_uses_clause_structure_not_verb_blacklist(
    processed_interview_factory,
):
    texts = [
        "Mon intervention concerne les traces conservées à Paris.",
        "L'intervention a commencé à midi.",
        "La scène que je viens de décrire est mentionnée.",
        "La personne qui vient de sortir a parlé.",
        "Je suis voisin de palier à Paris.",
        "Je suis technicien d'alarme.",
        "Je suis chauffeur.",
    ]
    processed = processed_interview_factory(texts)
    nlp = load_french_model()
    entities = extract_entities(processed, nlp)

    events = extract_events(processed, entities, nlp)
    by_passage = {}
    for passage in processed.passages:
        by_passage[passage.source.id_passage] = [
            event.predicat
            for event in events
            if event.id_passage == passage.source.id_passage
        ]

    # Its root-verb syntax is not enough to distinguish this from an event.
    assert "concerne" not in by_passage["CASE_TEST/interview_001#01"]
    assert "commencé" in by_passage["CASE_TEST/interview_001#02"]
    assert not any(
        "viens" in predicate or "décrire" in predicate
        for predicate in by_passage["CASE_TEST/interview_001#03"]
    )
    assert "sortir" in by_passage["CASE_TEST/interview_001#04"]
    assert "viens" not in by_passage["CASE_TEST/interview_001#04"]
    for passage_id in (
        "CASE_TEST/interview_001#06",
        "CASE_TEST/interview_001#07",
    ):
        assert by_passage[passage_id] == []


def test_gold_predicates_keep_lexical_boundaries_and_participial_events(
    processed_interview_factory,
):
    texts = [
        "À 19 h 12, j'ai personnellement constaté un fait.",
        "Je n'ai pas vu Lina.",
        "Mon rôle m'a donné accès à la zone.",
        "Je connaissais Mehdi Idrissi.",
        "Mon intervention concerne les traces conservées à Théâtre du Rivage.",
        "Le plan affiché dans le bâtiment est conforme.",
        "Je ne dispose pas d'un élément indépendant permettant de lever cette réserve.",
        "Nous avons parlé d'un rendez-vous prévu le lendemain.",
        "La dernière activité informatique a été attribuée à la victime.",
    ]
    processed = processed_interview_factory(texts)
    nlp = load_french_model()
    entities = extract_entities(processed, nlp)

    events = extract_events(processed, entities, nlp)
    by_passage = {
        passage.source.id_passage: [
            event for event in events
            if event.id_passage == passage.source.id_passage
        ]
        for passage in processed.passages
    }

    expected = {
        "CASE_TEST/interview_001#01": ["constaté"],
        "CASE_TEST/interview_001#02": ["vu"],
        "CASE_TEST/interview_001#03": ["donné"],
        "CASE_TEST/interview_001#04": ["connaissais"],
        "CASE_TEST/interview_001#05": ["conservées"],
        "CASE_TEST/interview_001#06": ["affiché", "est conforme"],
        "CASE_TEST/interview_001#07": ["dispose", "permettant", "lever"],
        "CASE_TEST/interview_001#08": ["parlé", "prévu"],
        "CASE_TEST/interview_001#09": ["attribuée"],
    }
    for passage_id, predicates in expected.items():
        assert [event.predicat for event in by_passage[passage_id]] == predicates
        passage = next(
            p for p in processed.passages
            if p.source.id_passage == passage_id
        )
        for event in by_passage[passage_id]:
            assert passage.texte[event.debut:event.fin] == event.predicat
            assert passage.span_original(event.debut, event.fin) == (
                event.debut_original,
                event.fin_original,
            )

    assert "accès" not in by_passage["CASE_TEST/interview_001#03"][0].participants
    assert "indépendant" not in [
        event.predicat
        for event in by_passage["CASE_TEST/interview_001#07"]
    ]


def test_access_is_not_a_participant_and_explicit_locations_are_assigned(
    processed_interview_factory,
):
    texts = [
        "Mon rôle m'a donné accès à la zone.",
        "Cette information provient du registre auquel j'avais accès.",
        "Le rendez-vous a eu lieu à proximité de Domaine des Cyprès.",
        "La réunion a eu lieu côté rue du Belvédère.",
        "Le rendez-vous a eu lieu près du Belvédère.",
    ]
    processed = processed_interview_factory(texts)
    nlp = load_french_model()
    entities = extract_entities(processed, nlp)

    events = extract_events(processed, entities, nlp)
    by_passage = {
        passage.source.id_passage: [
            event for event in events
            if event.id_passage == passage.source.id_passage
        ]
        for passage in processed.passages
    }

    give_access = by_passage["CASE_TEST/interview_001#01"]
    have_access = by_passage["CASE_TEST/interview_001#02"]
    assert [event.predicat for event in give_access] == ["donné"]
    assert [event.predicat for event in have_access] == ["provient", "avais accès"]
    assert all(
        participant not in {"accès", "l'accès", "un accès", "le accès"}
        for event in give_access + have_access
        for participant in event.participants
    )

    expected_locations = {
        "CASE_TEST/interview_001#03": "Domaine des Cyprès",
        "CASE_TEST/interview_001#04": "Belvédère",
        "CASE_TEST/interview_001#05": "Belvédère",
    }
    for passage_id, location in expected_locations.items():
        matches = [
            event for event in by_passage[passage_id]
            if event.predicat == "a eu lieu"
        ]
        assert len(matches) == 1
        assert matches[0].lieux_cites == (location,)


def test_context_mentions_are_assigned_to_their_syntactic_event(
    processed_interview_factory,
):
    processed = processed_interview_factory(
        [
            "Ahmed a rencontré Sara à Paris le 12 octobre 2025 à 20h puis a appelé Lina à Lyon le 13 octobre 2025 à 21h."
        ]
    )
    nlp = load_french_model()
    entities = extract_entities(processed, nlp)

    events = extract_events(processed, entities, nlp)

    by_predicate = {event.predicat: event for event in events}
    assert set(by_predicate) == {"rencontré", "appelé"}
    first = by_predicate["rencontré"]
    second = by_predicate["appelé"]
    assert first.lieux_cites == ("Paris",)
    assert first.dates_citees == ("12 octobre 2025",)
    assert first.heures_citees == ("20h",)
    assert second.lieux_cites == ("Lyon",)
    assert second.dates_citees == ("13 octobre 2025",)
    assert second.heures_citees == ("21h",)
    assert all(
        event.id_passage == processed.passages[0].source.id_passage
        for event in events
    )


def test_preposed_context_is_not_assigned_across_coordinated_events(
    processed_interview_factory,
):
    processed = processed_interview_factory(
        ["À Paris, Ahmed a rencontré Sara puis a appelé Lina."]
    )
    nlp = load_french_model()
    entities = extract_entities(processed, nlp)

    events = extract_events(processed, entities, nlp)

    assert any(
        entity.texte == "Paris" and entity.type_entite == "LOCATION"
        for entity in entities
    )
    assert len(events) == 2
    assert all(event.lieux_cites == () for event in events)


def test_venir_de_location_is_not_filtered_aspectual(
    processed_interview_factory,
):
    processed = processed_interview_factory(["Il vient de Paris."])
    nlp = load_french_model()
    entities = extract_entities(processed, nlp)

    events = extract_events(processed, entities, nlp)

    assert any(
        entity.texte == "Paris" and entity.type_entite == "LOCATION"
        for entity in entities
    )
    assert [event.predicat for event in events] == ["vient"]


def test_ordinary_place_object_is_not_part_of_compound_predicate(
    processed_interview_factory,
):
    processed = processed_interview_factory(
        ["Il visite le lieu.", "Il a un lieu de repos."]
    )
    nlp = load_french_model()
    entities = extract_entities(processed, nlp)

    events = extract_events(processed, entities, nlp)

    by_passage = {
        passage.source.id_passage: [
            event.predicat
            for event in events
            if event.id_passage == passage.source.id_passage
        ]
        for passage in processed.passages
    }
    assert by_passage["CASE_TEST/interview_001#01"] == ["visite"]
    assert by_passage["CASE_TEST/interview_001#02"] == ["a"]


def test_audit_predicate_regressions_and_contextual_controls(
    processed_interview_factory,
):
    texts = [
        "La dernière activité informatique attribuée à la victime date de 19 h 47.",
        "Le document que j'ai consulté indique : l'inventaire photographique de la veille montre cinq écrins.",
        "Cette vérification ne permet pas, à elle seule, d'identifier la personne responsable ni de reconstituer toute la séquence.",
        "Mon rôle m'a donné accès à la zone ou au document que je viens de décrire, pas à l'ensemble des faits.",
        "Je peux situer cet événement parce que j'ai consulté l'horloge de service juste après. Je ne peux pas affirmer qui l'a placé là.",
        "Mon intervention concerne les traces conservées à Théâtre du Rivage.",
        "Je suis chauffeur à Domaine des Cyprès.",
        "Je suis ancien associé à Résidence Alizé.",
        "Je suis interrogé par l'enquêteur.",
        "J'ai ensuite remarqué un badge magnétique bleu.",
        "Je n'ai pas assisté à la scène décrite dans le dossier.",
        "La copie annotée porte une date antérieure aux travaux.",
        "La personne vient de sortir.",
        "Il vient de Paris.",
        "Le juge a associé les deux dossiers.",
        "Le témoin a décrit la scène et l'enquêtrice a annoté la copie.",
        "Les dégâts concernent trois appartements.",
        "Le chauffeur a conduit le véhicule.",
        "Le badge bleu a glissé.",
        "Les travaux ont précédé le signalement.",
        "La date de prise de vue est inconnue.",
        "Je porte une montre.",
        "L'identification du document est incertaine.",
    ]
    processed = processed_interview_factory(texts)
    nlp = load_french_model()
    entities = extract_entities(processed, nlp)

    events = extract_events(processed, entities, nlp)
    by_passage = {
        passage.source.id_passage: [
            event.predicat
            for event in events
            if event.id_passage == passage.source.id_passage
        ]
        for passage in processed.passages
    }

    assert "date" in by_passage["CASE_TEST/interview_001#01"]
    assert "montre" in by_passage["CASE_TEST/interview_001#02"]
    assert "identifier" in by_passage["CASE_TEST/interview_001#03"]
    assert "reconstituer" in by_passage["CASE_TEST/interview_001#03"]

    assert "donné" in by_passage["CASE_TEST/interview_001#04"]
    assert "viens" not in by_passage["CASE_TEST/interview_001#04"]
    assert not any(
        predicate == "peux"
        for predicate in by_passage["CASE_TEST/interview_001#05"]
    )
    assert {"situer", "consulté", "affirmer", "placé"}.issubset(
        by_passage["CASE_TEST/interview_001#05"]
    )
    assert "concerne" not in by_passage["CASE_TEST/interview_001#06"]
    assert "conservées" in by_passage["CASE_TEST/interview_001#06"]
    assert "chauffeur" not in by_passage["CASE_TEST/interview_001#07"]
    assert "associé" not in by_passage["CASE_TEST/interview_001#08"]
    assert "interrogé" in by_passage["CASE_TEST/interview_001#09"]
    assert "remarqué" in by_passage["CASE_TEST/interview_001#10"]
    assert "bleu" not in by_passage["CASE_TEST/interview_001#10"]
    assert "assisté" in by_passage["CASE_TEST/interview_001#11"]
    assert "décrite" not in by_passage["CASE_TEST/interview_001#11"]
    assert by_passage["CASE_TEST/interview_001#12"] == ["porte"]

    assert "sortir" in by_passage["CASE_TEST/interview_001#13"]
    assert "viens" not in by_passage["CASE_TEST/interview_001#13"]
    assert by_passage["CASE_TEST/interview_001#14"] == ["vient"]
    assert "associé" in by_passage["CASE_TEST/interview_001#15"]
    assert {"décrit", "annoté"}.issubset(
        by_passage["CASE_TEST/interview_001#16"]
    )
    assert "concernent" in by_passage["CASE_TEST/interview_001#17"]
    assert "conduit" in by_passage["CASE_TEST/interview_001#18"]
    assert "glissé" in by_passage["CASE_TEST/interview_001#19"]
    assert "précédé" in by_passage["CASE_TEST/interview_001#20"]
    assert "date" not in by_passage["CASE_TEST/interview_001#21"]
    assert by_passage["CASE_TEST/interview_001#22"] == ["porte"]
    assert "identifier" not in by_passage["CASE_TEST/interview_001#23"]

    for event in events:
        passage = next(
            p for p in processed.passages
            if p.source.id_passage == event.id_passage
        )
        assert passage.texte[event.debut:event.fin] == event.predicat
        assert passage.span_original(event.debut, event.fin) == (
            event.debut_original,
            event.fin_original,
        )
        assert processed.transcription_originale[
            event.debut_original:event.fin_original
        ] == event.predicat
