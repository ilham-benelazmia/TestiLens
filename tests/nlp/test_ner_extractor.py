
from __future__ import annotations

from dataclasses import replace

import pytest
import spacy

from src.ingestion.text_utils import normalize_ws
from src.nlp.extraction.ner_extractor import (
    _select_non_overlapping,
    extract_entities,
)
from src.nlp.preprocessing.text_preprocessor import preprocess_interview


def _processed_from_original(
    processed_interview_factory, original: str, prefix: str | None = None
):
    normalized = normalize_ws(original)
    texts = [normalized] if prefix is None else [prefix, normalized]
    base = processed_interview_factory(texts)
    original_transcript = (
        original if prefix is None else f"{prefix}\n{original}"
    )

    if prefix is None:
        source_passages = (
            replace(
                base.source.passages[0],
                texte=normalized,
                debut=0,
                fin=len(original),
            ),
        )
    else:
        target_start = len(prefix) + 1
        source_passages = (
            replace(
                base.source.passages[0],
                texte=prefix,
                debut=0,
                fin=len(prefix),
            ),
            replace(
                base.source.passages[1],
                texte=normalized,
                debut=target_start,
                fin=target_start + len(original),
            ),
        )

    interview = replace(
        base.source,
        entretien={
            **base.source.entretien,
            "transcription_originale": original_transcript,
        },
        transcription_originale=original_transcript,
        passages=source_passages,
    )

    return preprocess_interview(interview)


def test_ner_extracts_people_locations_dates_times_and_passage_sources(
    processed_interview_factory,
):
    processed = processed_interview_factory(
        ["Ahmed a rencontré Sara devant la banque à Paris le 12 octobre 2025 à 20h."]
    )

    nlp = spacy.blank("fr")
    ruler = nlp.add_pipe("entity_ruler", config={"overwrite_ents": True})

    ruler.add_patterns(
        [
            {"label": "PER", "pattern": [{"LOWER": "ahmed"}]},
            {"label": "PERSON", "pattern": [{"LOWER": "sara"}]},
            {"label": "LOC", "pattern": [{"LOWER": "paris"}]},
            {
                "label": "DATE",
                "pattern": [
                    {"LOWER": "12"},
                    {"LOWER": "octobre"},
                    {"LOWER": "2025"},
                    {"LOWER": "à"},
                    {"LOWER": "20h"},
                ],
            },
        ]
    )

    assert [
        (span.text, span.label_)
        for span in nlp(processed.passages[0].texte).ents
    ] == [
        ("Ahmed", "PER"),
        ("Sara", "PERSON"),
        ("Paris", "LOC"),
        ("12 octobre 2025 à 20h", "DATE"),
    ]

    entities = extract_entities(processed, nlp)

    assert {(entity.texte, entity.type_entite) for entity in entities} == {
        ("Ahmed", "PERSON"),
        ("Sara", "PERSON"),
        ("banque", "LOCATION"),
        ("Paris", "LOCATION"),
        ("12 octobre 2025", "DATE"),
        ("20h", "TIME"),
    }

    passage = processed.passages[0]

    assert all(
        entity.id_passage == passage.source.id_passage
        for entity in entities
    )

    assert all(
        passage.texte[entity.debut:entity.fin] == entity.texte
        for entity in entities
    )

    assert all(
        processed.transcription_originale[
            entity.debut_original:entity.fin_original
        ] == entity.texte
        for entity in entities
    )

    assert all(entity.id_entite for entity in entities)


def test_ner_does_not_add_org_as_a_supported_category(
    processed_interview_factory,
):
    processed = processed_interview_factory(["Paris"])
    nlp = spacy.blank("fr")
    ruler = nlp.add_pipe("entity_ruler")
    ruler.add_patterns(
        [{"label": "ORG", "pattern": [{"LOWER": "paris"}]}]
    )

    assert [(span.text, span.label_) for span in nlp("Paris").ents] == [
        ("Paris", "ORG")
    ]

    entities = extract_entities(processed, nlp)

    assert entities == []


def test_ner_includes_declarations_questions_and_answers_without_duplicates(
    processed_interview_factory,
):
    processed = processed_interview_factory(
        ["Alice parle.", "Bruno arrive.", "Chloé part.", "David revient."]
    )

    passages = [
        replace(
            passage,
            source=replace(passage.source, type_passage=passage_type),
        )
        for passage, passage_type in zip(
            processed.passages,
            ("declaration", "question", "reponse", "reponse"),
        )
    ]

    passages[3] = replace(
        passages[3],
        source=replace(
            passages[3].source,
            doublon_de=passages[0].source.id_passage,
        ),
    )

    processed = replace(processed, passages=tuple(passages))

    nlp = spacy.blank("fr")
    ruler = nlp.add_pipe("entity_ruler")

    ruler.add_patterns(
        [
            {"label": "PERSON", "pattern": [{"LOWER": name.lower()}]}
            for name in ("Alice", "Bruno", "Chloé", "David")
        ]
    )

    entities = extract_entities(processed, nlp)

    assert [
        (entity.texte, entity.id_passage)
        for entity in entities
    ] == [
        ("Alice", passages[0].source.id_passage),
        ("Bruno", passages[1].source.id_passage),
        ("Chloé", passages[2].source.id_passage),
    ]


@pytest.mark.parametrize(
    ("spacy_label", "text", "expected_type"),
    [
        ("PERSON", "Ahmed", "PERSON"),
        ("PER", "Sara", "PERSON"),
        ("LOC", "Paris", "LOCATION"),
        ("GPE", "Paris", "LOCATION"),
        ("FAC", "Hôtel des Arcades", "LOCATION"),
        ("LOCATION", "Paris", "LOCATION"),
        ("DATE", "demain", "DATE"),
        ("TIME", "midi", "TIME"),
    ],
)
def test_spacy_labels_map_to_the_four_supported_categories(
    processed_interview_factory, spacy_label, text, expected_type
):
    processed = processed_interview_factory([text])
    nlp = spacy.blank("fr")
    ruler = nlp.add_pipe("entity_ruler")

    ruler.add_patterns(
        [
            {
                "label": spacy_label,
                "pattern": [
                    {"LOWER": token.lower()}
                    for token in text.split()
                ],
            }
        ]
    )

    assert [(span.text, span.label_) for span in nlp(text).ents] == [
        (text, spacy_label)
    ]

    entities = extract_entities(processed, nlp)

    assert [
        (entity.texte, entity.type_entite)
        for entity in entities
    ] == [(text, expected_type)]


@pytest.mark.parametrize(
    ("text", "expected_dates"),
    [
        (
            "Le 03/04/2025 et le 31-12-2024.",
            ["03/04/2025", "31-12-2024"],
        ),
        (
            "Le 3 février 2025; le 3 fevrier.",
            ["3 février 2025", "3 fevrier"],
        ),
        (
            "Date partielle 3 mars; forme ambiguë 03/04.",
            ["3 mars", "03/04"],
        ),
        (
            "X03/04/2025Y; puis (03/04/2025).",
            ["03/04/2025"],
        ),
    ],
)
def test_date_regex_characterizes_supported_forms_and_boundaries(
    processed_interview_factory, text, expected_dates
):
    processed = processed_interview_factory([text])

    entities = extract_entities(processed, spacy.blank("fr"))

    assert [
        entity.texte
        for entity in entities
        if entity.type_entite == "DATE"
    ] == expected_dates


def test_date_validation_rejects_impossible_dates_but_keeps_valid_partials(
    processed_interview_factory,
):
    processed = processed_interview_factory(
        [
            "32 mars 2025; 31/04/2025; 99/99/2025; 31 février 2025.",
            "29 février 2024; 29 février 2025; 29 février.",
            "29 février 1900; 29 février 2000; 29/02/2024; 29/02/2025.",
        ]
    )

    entities = extract_entities(processed, spacy.blank("fr"))

    assert [
        (entity.id_passage, entity.texte)
        for entity in entities
        if entity.type_entite == "DATE"
    ] == [
        ("CASE_TEST/interview_001#02", "29 février 2024"),
        ("CASE_TEST/interview_001#02", "29 février"),
        ("CASE_TEST/interview_001#03", "29 février 2000"),
        ("CASE_TEST/interview_001#03", "29/02/2024"),
    ]


def test_iso_date_does_not_produce_an_accidental_partial_date(
    processed_interview_factory,
):
    processed = processed_interview_factory(["Date ISO : 2025-03-04."])

    entities = extract_entities(processed, spacy.blank("fr"))

    assert entities == []


@pytest.mark.parametrize(
    ("text", "expected_time"),
    [
        ("Départ à 7h.", "7h"),
        ("Départ à 07h42.", "07h42"),
        ("Départ à 07 h 42.", "07 h 42"),
        ("Départ à 20:30.", "20:30"),
        ("Départ à 7 heure.", "7 heure"),
        ("Départ à 8 heures 30.", "8 heures 30"),
    ],
)
def test_time_regex_characterizes_supported_forms(
    processed_interview_factory, text, expected_time
):
    processed = processed_interview_factory([text])

    entities = extract_entities(processed, spacy.blank("fr"))

    assert [
        entity.texte
        for entity in entities
        if entity.type_entite == "TIME"
    ] == [expected_time]


def test_invalid_times_do_not_produce_truncated_entities(
    processed_interview_factory,
):
    processed = processed_interview_factory(
        [
            "24h; 25:00; 07h60; 7:60.",
            "07 h 60; 7h 60; 20 heures 99.",
        ]
    )

    entities = extract_entities(processed, spacy.blank("fr"))

    assert [
        entity
        for entity in entities
        if entity.type_entite == "TIME"
    ] == []


def test_identical_spacy_and_regex_date_spans_are_returned_once(
    processed_interview_factory,
):
    processed = processed_interview_factory(["Le 3 mars 2025."])
    nlp = spacy.blank("fr")
    ruler = nlp.add_pipe("entity_ruler")

    ruler.add_patterns(
        [
            {
                "label": "DATE",
                "pattern": [
                    {"LOWER": "3"},
                    {"LOWER": "mars"},
                    {"LOWER": "2025"},
                ],
            }
        ]
    )

    assert [
        (span.text, span.label_)
        for span in nlp(processed.passages[0].texte).ents
    ] == [("3 mars 2025", "DATE")]

    entities = extract_entities(processed, nlp)

    assert [
        (entity.texte, entity.type_entite)
        for entity in entities
    ] == [("3 mars 2025", "DATE")]


def test_exact_valid_time_regex_wins_over_conflicting_spacy_date_label(
    processed_interview_factory,
):
    processed = processed_interview_factory(["À 20h."])
    nlp = spacy.blank("fr")
    ruler = nlp.add_pipe("entity_ruler")

    ruler.add_patterns(
        [{"label": "DATE", "pattern": [{"LOWER": "20h"}]}]
    )

    assert [(span.text, span.label_) for span in nlp("À 20h.").ents] == [
        ("20h", "DATE")
    ]

    entities = extract_entities(processed, nlp)

    assert [
        (entity.texte, entity.type_entite)
        for entity in entities
    ] == [("20h", "TIME")]


def test_nested_location_regex_does_not_shorten_a_complete_spacy_span(
    processed_interview_factory,
):
    processed = processed_interview_factory(["À la banque de Paris."])
    nlp = spacy.blank("fr")
    ruler = nlp.add_pipe("entity_ruler")

    ruler.add_patterns(
        [
            {
                "label": "LOCATION",
                "pattern": [
                    {"LOWER": "la"},
                    {"LOWER": "banque"},
                    {"LOWER": "de"},
                    {"LOWER": "paris"},
                ],
            }
        ]
    )

    assert [
        (span.text, span.label_)
        for span in nlp(processed.passages[0].texte).ents
    ] == [("la banque de Paris", "LOCATION")]

    entities = extract_entities(processed, nlp)

    assert [
        (entity.texte, entity.type_entite)
        for entity in entities
    ] == [("la banque de Paris", "LOCATION")]


def test_precise_date_and_time_rules_replace_a_wide_spacy_date_span(
    processed_interview_factory,
):
    processed = processed_interview_factory(["12 octobre 2025 à 20h."])
    nlp = spacy.blank("fr")
    ruler = nlp.add_pipe("entity_ruler")

    ruler.add_patterns(
        [
            {
                "label": "DATE",
                "pattern": [
                    {"LOWER": "12"},
                    {"LOWER": "octobre"},
                    {"LOWER": "2025"},
                    {"LOWER": "à"},
                    {"LOWER": "20h"},
                ],
            }
        ]
    )

    assert [
        (span.text, span.label_)
        for span in nlp(processed.passages[0].texte).ents
    ] == [("12 octobre 2025 à 20h", "DATE")]

    entities = extract_entities(processed, nlp)

    assert [
        (entity.texte, entity.type_entite)
        for entity in entities
    ] == [
        ("12 octobre 2025", "DATE"),
        ("20h", "TIME"),
    ]


def test_complete_same_category_regex_span_expands_a_partial_spacy_span(
    processed_interview_factory,
):
    processed = processed_interview_factory(["Le 3 mars 2025."])
    nlp = spacy.blank("fr")
    ruler = nlp.add_pipe("entity_ruler")

    ruler.add_patterns(
        [
            {
                "label": "DATE",
                "pattern": [{"LOWER": "3"}, {"LOWER": "mars"}],
            }
        ]
    )

    assert [
        (span.text, span.label_)
        for span in nlp(processed.passages[0].texte).ents
    ] == [("3 mars", "DATE")]

    entities = extract_entities(processed, nlp)

    assert [
        (entity.texte, entity.type_entite)
        for entity in entities
    ] == [("3 mars 2025", "DATE")]


def test_overlap_selection_is_deterministic_for_reversed_candidate_order():
    candidates = [
        (0, 10, "DATE"),
        (0, 4, "DATE"),
        (11, 15, "TIME"),
        (0, 10, "DATE"),
    ]

    expected = [(0, 10, "DATE"), (11, 15, "TIME")]

    assert _select_non_overlapping(candidates) == expected
    assert _select_non_overlapping(list(reversed(candidates))) == expected


@pytest.mark.parametrize(
    ("original", "expected_text", "expected_type"),
    [
        ("Le  03/04/2025.", "03/04/2025", "DATE"),
        ("Le 3  février 2025.", "3 février 2025", "DATE"),
        ("À 07\t h\t42.", "07 h 42", "TIME"),
        ("Le 3\r\nfévrier 2025.", "3 février 2025", "DATE"),
        ("🕰️ Le 3 février 2025, café fermé.", "3 février 2025", "DATE"),
        ("Cafe\u0301 : 03/04/2025.", "03/04/2025", "DATE"),
    ],
)
def test_entity_offsets_map_normalized_text_to_original_source(
    processed_interview_factory, original, expected_text, expected_type
):
    processed = _processed_from_original(processed_interview_factory, original)
    entities = extract_entities(processed, spacy.blank("fr"))

    matches = [
        entity
        for entity in entities
        if entity.texte == expected_text
        and entity.type_entite == expected_type
    ]

    assert len(matches) == 1

    entity = matches[0]
    passage = processed.passages[0]

    assert passage.texte[entity.debut:entity.fin] == entity.texte

    assert passage.span_original(entity.debut, entity.fin) == (
        entity.debut_original,
        entity.fin_original,
    )

    assert normalize_ws(
        processed.transcription_originale[
            entity.debut_original:entity.fin_original
        ]
    ) == entity.texte

    assert passage.source.debut <= entity.debut_original
    assert entity.fin_original <= passage.source.fin


def test_entity_original_offsets_include_nonzero_passage_start(
    processed_interview_factory,
):
    original = "Le 3\r\nfévrier 2025."
    prefix = "Préambule sans date."

    processed = _processed_from_original(
        processed_interview_factory,
        original,
        prefix=prefix,
    )

    entities = extract_entities(processed, spacy.blank("fr"))

    assert len(entities) == 1

    entity = entities[0]
    passage = processed.passages[1]

    assert passage.source.debut == len(prefix) + 1
    assert entity.texte == "3 février 2025"
    assert passage.texte[entity.debut:entity.fin] == entity.texte
    assert entity.debut_original >= passage.source.debut
    assert entity.fin_original <= passage.source.fin

    assert normalize_ws(
        processed.transcription_originale[
            entity.debut_original:entity.fin_original
        ]
    ) == entity.texte


@pytest.mark.parametrize(
    "text, expected",
    [
        ("Je suis arrivé au musée des Beaux-Arts.", "musée des Beaux-Arts"),
        (
            "Nous étions devant la bibliothèque municipale.",
            "bibliothèque municipale",
        ),
        (
            "Il est entré dans la clinique Saint-Augustin.",
            "clinique Saint-Augustin",
        ),
        ("Elle attendait près du stade municipal.", "stade municipal"),
    ],
)
def test_ner_extracts_unseen_establishment_names(
    processed_interview_factory, text, expected
):
    processed = processed_interview_factory([text])
    entities = extract_entities(processed, spacy.load("fr_core_news_sm"))

    assert any(
        entity.texte == expected and entity.type_entite == "LOCATION"
        for entity in entities
    )


def _set_passage_type(processed, passage_type: str, *, duplicate_of=None):
    passage = processed.passages[0]
    source = replace(
        passage.source,
        type_passage=passage_type,
        doublon_de=duplicate_of,
    )
    return replace(
        processed,
        passages=(replace(passage, source=source),),
    )


def _model_with_forced_location(*names: str):
    nlp = spacy.load("fr_core_news_sm")
    ruler = nlp.add_pipe("entity_ruler", config={"overwrite_ents": True})
    ruler.add_patterns(
        [
            {
                "label": "LOCATION",
                "pattern": [{"LOWER": token.casefold()} for token in name.split()],
            }
            for name in names
        ]
    )
    return nlp


def test_ner_uses_syntax_to_correct_person_location_confusion_in_answer(
    processed_interview_factory,
):
    text = "Je n'ai pas vu Leïla El Mansouri au moment précis des faits."
    processed = _set_passage_type(
        processed_interview_factory([text]), "reponse"
    )
    nlp = _model_with_forced_location("Leïla El Mansouri", "Je")

    entities = extract_entities(processed, nlp)

    people = [entity for entity in entities if entity.type_entite == "PERSON"]
    assert [(entity.texte, entity.id_passage) for entity in people] == [
        ("Leïla El Mansouri", processed.passages[0].source.id_passage)
    ]
    assert all(entity.texte != "Je" for entity in entities)
    person = people[0]
    assert processed.passages[0].texte[person.debut:person.fin] == person.texte
    assert processed.transcription_originale[
        person.debut_original:person.fin_original
    ] == person.texte


def test_ner_preserves_explicit_hotel_and_street_locations_near_person(
    processed_interview_factory,
):
    text = (
        "Je n'ai pas vu Leïla El Mansouri près de l'Hôtel des Arcades, "
        "rue des Forges."
    )
    processed = processed_interview_factory([text])
    nlp = _model_with_forced_location("Leïla El Mansouri")

    entities = extract_entities(processed, nlp)

    assert ("Leïla El Mansouri", "PERSON") in {
        (entity.texte, entity.type_entite) for entity in entities
    }
    assert ("Hôtel des Arcades", "LOCATION") in {
        (entity.texte, entity.type_entite) for entity in entities
    }
    assert ("rue des Forges", "LOCATION") in {
        (entity.texte, entity.type_entite) for entity in entities
    }


def test_ner_extracts_person_location_date_and_time_from_answer(
    processed_interview_factory,
):
    text = (
        "Je connais Leïla El Mansouri au Café du Port le 12 octobre 2025 "
        "à 20 h 30."
    )
    processed = _set_passage_type(
        processed_interview_factory([text]), "reponse"
    )
    nlp = _model_with_forced_location("Leïla El Mansouri", "Je")

    entities = extract_entities(processed, nlp)
    by_type = {(entity.texte, entity.type_entite) for entity in entities}

    assert ("Leïla El Mansouri", "PERSON") in by_type
    assert ("Café du Port", "LOCATION") in by_type
    assert ("12 octobre 2025", "DATE") in by_type
    assert ("20 h 30", "TIME") in by_type
    assert all(entity.id_passage == processed.passages[0].source.id_passage for entity in entities)


def test_ner_keeps_partial_duplicate_answer_and_skips_exact_duplicate(
    processed_interview_factory,
):
    texts = [
        "Je connais Leïla El Mansouri.",
        "Je connais Leïla El Mansouri.",
        "Je confirme que je connais Leïla El Mansouri.",
    ]
    processed = processed_interview_factory(texts)
    passages = list(processed.passages)
    passages[0] = replace(
        passages[0],
        source=replace(passages[0].source, type_passage="declaration"),
    )
    passages[1] = replace(
        passages[1],
        source=replace(
            passages[1].source,
            type_passage="reponse",
            doublon_de=passages[0].source.id_passage,
        ),
    )
    passages[2] = replace(
        passages[2],
        source=replace(passages[2].source, type_passage="reponse"),
    )
    processed = replace(processed, passages=tuple(passages))
    nlp = _model_with_forced_location("Leïla El Mansouri")

    entities = extract_entities(processed, nlp)
    people = [entity for entity in entities if entity.type_entite == "PERSON"]

    assert [entity.id_passage for entity in people] == [
        passages[0].source.id_passage,
        passages[2].source.id_passage,
    ]
    assert len({entity.id_entite for entity in people}) == 2
    assert all(entity.texte == "Leïla El Mansouri" for entity in people)


def test_ner_does_not_emit_personal_pronouns_as_person_entities(
    processed_interview_factory,
):
    text = "Je te vois, elle nous appelle et ils arrivent."
    processed = processed_interview_factory([text])
    nlp = spacy.load("fr_core_news_sm")
    ruler = nlp.add_pipe("entity_ruler", config={"overwrite_ents": True})
    ruler.add_patterns(
        [
            {"label": "PERSON", "pattern": [{"LOWER": word}]}
            for word in ("je", "tu", "elle", "nous", "ils", "vous")
        ]
    )

    entities = extract_entities(processed, nlp)

    assert not any(
        entity.type_entite == "PERSON"
        and entity.texte.casefold() in {"je", "tu", "elle", "nous", "ils", "vous"}
        for entity in entities
    )



def test_ner_recovers_person_after_human_selecting_verb(
    processed_interview_factory,
):
    text = "Je connaissais Nadia El Mansouri dans le cadre de mes fonctions."
    processed = processed_interview_factory([text])
    nlp = _model_with_forced_location("Nadia El Mansouri")

    entities = extract_entities(processed, nlp)

    assert ("Nadia El Mansouri", "PERSON") in {
        (entity.texte, entity.type_entite) for entity in entities
    }



def test_ner_recovers_name_when_spacy_tags_first_token_as_noun(
    processed_interview_factory,
):
    text = "Je connaissais Jade El Mansouri dans le cadre de mes fonctions."
    processed = processed_interview_factory([text])
    nlp = _model_with_forced_location("Jade El Mansouri")

    entities = extract_entities(processed, nlp)

    assert ("Jade El Mansouri", "PERSON") in {
        (entity.texte, entity.type_entite) for entity in entities
    }



def test_ner_expands_partial_jade_candidate_to_full_person_name(
    processed_interview_factory,
):
    text = (
        "Je n'ai pas vu Jade El Mansouri près de l'Hôtel des Arcades, "
        "rue des Forges."
    )
    processed = _set_passage_type(
        processed_interview_factory([text]), "reponse"
    )
    nlp = _model_with_forced_location("Jade")

    entities = extract_entities(processed, nlp)
    by_type = {(entity.texte, entity.type_entite) for entity in entities}

    assert ("Jade El Mansouri", "PERSON") in by_type
    assert ("Jade", "PERSON") not in by_type
    assert ("Hôtel des Arcades", "LOCATION") in by_type
    assert ("rue des Forges", "LOCATION") in by_type
    person = next(
        entity for entity in entities
        if entity.texte == "Jade El Mansouri"
    )
    assert processed.passages[0].texte[person.debut:person.fin] == person.texte
    assert processed.transcription_originale[
        person.debut_original:person.fin_original
    ] == person.texte
    assert person.id_passage == processed.passages[0].source.id_passage


def test_ner_keeps_multiple_people_and_following_location_separate(
    processed_interview_factory,
):
    text = (
        "Jade El Mansouri a appelé Leïla El Mansouri près de "
        "l'Hôtel des Arcades."
    )
    processed = processed_interview_factory([text])
    nlp = _model_with_forced_location(
        "Jade El Mansouri", "Leïla El Mansouri"
    )

    entities = extract_entities(processed, nlp)
    by_type = {(entity.texte, entity.type_entite) for entity in entities}

    assert ("Jade El Mansouri", "PERSON") in by_type
    assert ("Leïla El Mansouri", "PERSON") in by_type
    assert ("Hôtel des Arcades", "LOCATION") in by_type


def test_ner_does_not_expand_a_first_name_without_a_compound_source(
    processed_interview_factory,
):
    processed = processed_interview_factory(["Jade est arrivée."])
    nlp = spacy.blank("fr")
    ruler = nlp.add_pipe("entity_ruler")
    ruler.add_patterns(
        [{"label": "PERSON", "pattern": [{"LOWER": "jade"}]}]
    )

    entities = extract_entities(processed, nlp)

    assert [(entity.texte, entity.type_entite) for entity in entities] == [
        ("Jade", "PERSON")
    ]


def test_ner_filters_personal_pronouns_even_when_model_calls_them_locations(
    processed_interview_factory,
):
    text = "Je te vois, elle nous appelle et ils arrivent."
    processed = processed_interview_factory([text])
    nlp = spacy.blank("fr")
    ruler = nlp.add_pipe("entity_ruler")
    ruler.add_patterns(
        [
            {"label": label, "pattern": [{"LOWER": word}]}
            for word, label in (
                ("je", "PERSON"),
                ("tu", "LOCATION"),
                ("elle", "PERSON"),
                ("nous", "LOCATION"),
                ("ils", "PERSON"),
            )
        ]
    )

    entities = extract_entities(processed, nlp)

    assert entities == []
