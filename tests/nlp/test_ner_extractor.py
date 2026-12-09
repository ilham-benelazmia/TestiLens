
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


def test_ner_includes_declarations_and_questions_but_excludes_all_answers(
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
