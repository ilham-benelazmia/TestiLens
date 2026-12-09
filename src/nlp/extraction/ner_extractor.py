
"""Extraction des entités nommées par spaCy et règles de date/heure."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date

import spacy
from spacy.language import Language

from src.nlp.preprocessing.text_preprocessor import ProcessedInterview


DEFAULT_MODEL = "fr_core_news_sm"

_LABEL_MAP = {
    "PERSON": "PERSON",
    "PER": "PERSON",
    "LOC": "LOCATION",
    "GPE": "LOCATION",
    "FAC": "LOCATION",
    "LOCATION": "LOCATION",
    "DATE": "DATE",
    "TIME": "TIME",
}

_MONTH = (
    "janvier|février|fevrier|mars|avril|mai|juin|juillet|août|aout|"
    "septembre|octobre|novembre|décembre|decembre"
)

_MONTH_NUMBER = {
    "janvier": 1,
    "février": 2,
    "fevrier": 2,
    "mars": 3,
    "avril": 4,
    "mai": 5,
    "juin": 6,
    "juillet": 7,
    "août": 8,
    "aout": 8,
    "septembre": 9,
    "octobre": 10,
    "novembre": 11,
    "décembre": 12,
    "decembre": 12,
}

_DATE_RE = re.compile(
    rf"(?<!\d{{4}}-)(?<!\w)(?:"
    rf"(?P<text_day>\d{{1,2}})\s+(?P<text_month>{_MONTH})"
    rf"(?:\s+(?P<text_year>\d{{4}}))?|"
    r"(?P<numeric_first>\d{1,2})[/-](?P<numeric_second>\d{1,2})"
    r"(?:[/-](?P<numeric_year>\d{2,4}))?)(?!\w)",
    re.IGNORECASE,
)

_TIME_RE = re.compile(
    r"\b(?P<hour>(?:[01]?\d|2[0-3]))\s*(?:"
    r"h(?P<h_minute>\s*\d{1,2})?|"
    r":\s*(?P<colon_minute>\d{1,2})|"
    r"heures?(?P<word_minute>\s+\d{1,2})?"
    r")(?!\s+\d)\b",
    re.IGNORECASE,
)

# Détection complémentaire des lieux.
# Les types d'établissements sont génériques.
_LOCATION_TYPE = (
    r"(?:"
    r"banque|gare|hall|hôpital|hopital|hôtel|hotel|maison|parc|"
    r"pont|restaurant|rue|place|église|eglise|école|ecole|aéroport|"
    r"aeroport|station|commissariat|musée|musee|bibliothèque|bibliotheque|"
    r"clinique|stade|université|universite|collège|college|"
    r"lycée|lycee|mosquée|mosquee|pharmacie"
    r")"
)

_LOCATION_COMPLEMENT = (
    r"(?:"
    r"\s+(?:municipal(?:e|es|aux)?|national(?:e|es|aux)?|"
    r"régional(?:e|es|aux)?|regional(?:e|es|aux)?|"
    r"central(?:e|es|aux)?|principal(?:e|es|aux)?)"
    r"|"
    r"\s+(?:des?\s+)?(?-i:[A-ZÀ-ÖØ-Þ][\wÀ-ÿ’'-]*)"
    r"(?:\s+(?-i:[A-ZÀ-ÖØ-Þ][\wÀ-ÿ’'-]*))*"
    r")"
)

_LOCATION_RE = re.compile(
    r"\b(?:à|au|aux|dans|devant|près\s+(?:de|du|des|de\s+la|de\s+l[’'])|vers|sur)\s+"
    r"(?:(?:le|la|les|un|une|du|des)\s+|l[’'])?"
    r"(?P<place_with_complement>"
    + _LOCATION_TYPE
    + _LOCATION_COMPLEMENT
    + r"|"
    + _LOCATION_TYPE
    + r")",
    re.IGNORECASE,
)


class NLPModelError(RuntimeError):
    """Le modèle spaCy demandé n'est pas installé ou ne peut pas être chargé."""


@dataclass(frozen=True)
class Entity:
    id_entite: str
    texte: str
    type_entite: str
    debut: int
    fin: int
    debut_original: int
    fin_original: int
    id_passage: str


def load_french_model(model_name: str = DEFAULT_MODEL) -> Language:
    """Charge explicitement le modèle français."""
    try:
        return spacy.load(model_name)
    except OSError as exc:
        raise NLPModelError(
            f"Modèle spaCy {model_name!r} indisponible. "
            "Installez-le avec : python -m spacy download fr_core_news_sm"
        ) from exc


def extract_entities(
    processed: ProcessedInterview,
    nlp: Language,
) -> list[Entity]:
    """Extrait PERSON/LOCATION/DATE/TIME avec positions locales et originales."""

    entities: list[Entity] = []

    for passage in processed.passages:
        if passage.source.type_passage not in {"declaration", "question"}:
            continue

        model_candidates: list[tuple[int, int, str]] = []

        doc = nlp(passage.texte)

        for span in doc.ents:
            label = _LABEL_MAP.get(span.label_.upper())
            if label:
                model_candidates.append(
                    (span.start_char, span.end_char, label)
                )

        rule_candidates = [
            (match.start(), match.end(), "DATE")
            for match in _DATE_RE.finditer(passage.texte)
            if _date_match_is_calendar_possible(match)
        ]

        rule_candidates.extend(
            (match.start(), match.end(), "TIME")
            for match in _TIME_RE.finditer(passage.texte)
            if _time_match_is_valid(match)
        )

        # Détection complémentaire des lieux.
        for match in _LOCATION_RE.finditer(passage.texte):
            start = match.start("place_with_complement")
            end = match.end("place_with_complement")

            rule_candidates.append((start, end, "LOCATION"))

        preserved_model_candidates = (
            _model_candidates_without_rule_conflicts(
                model_candidates,
                rule_candidates,
            )
        )

        candidates = list(preserved_model_candidates)

        candidates.extend(
            rule
            for rule in rule_candidates
            if not any(
                _is_location_rule_subspan(candidate, rule)
                for candidate in preserved_model_candidates
            )
        )

        for start, end, label in _select_non_overlapping(candidates):
            detected_text = passage.texte[start:end]

            original_start, original_end = passage.span_original(
                start,
                end,
            )

            entities.append(
                Entity(
                    id_entite=(
                        f"{passage.source.id_passage}:entity:"
                        f"{start}-{end}:{label.lower()}"
                    ),
                    texte=detected_text,
                    type_entite=label,
                    debut=start,
                    fin=end,
                    debut_original=original_start,
                    fin_original=original_end,
                    id_passage=passage.source.id_passage,
                )
            )

    return entities


def _date_match_is_calendar_possible(match: re.Match[str]) -> bool:
    if match.group("text_day") is not None:
        day = int(match.group("text_day"))
        month = _MONTH_NUMBER[match.group("text_month").casefold()]

        return _calendar_date_is_possible(
            day,
            month,
            match.group("text_year"),
        )

    first = int(match.group("numeric_first"))
    second = int(match.group("numeric_second"))
    year = match.group("numeric_year")

    return any(
        _calendar_date_is_possible(day, month, year)
        for day, month in ((first, second), (second, first))
    )


def _calendar_date_is_possible(
    day: int,
    month: int,
    year_text: str | None,
) -> bool:
    if year_text is None:
        years = (2000,)
    elif len(year_text) == 4:
        years = (int(year_text),)
    else:
        suffix = int(year_text)
        year_step = 10 ** len(year_text)
        first_year = suffix or year_step
        years = range(first_year, 10_000, year_step)

    for year in years:
        try:
            date(year, month, day)
        except ValueError:
            continue

        return True

    return False


def _time_match_is_valid(match: re.Match[str]) -> bool:
    if not 0 <= int(match.group("hour")) <= 23:
        return False

    minute_text = (
        match.group("h_minute")
        or match.group("colon_minute")
        or match.group("word_minute")
    )

    if minute_text is None:
        return True

    minute_match = re.search(r"\d+", minute_text)

    if minute_match is None:
        return False

    minute = int(minute_match.group())

    return 0 <= minute <= 59


def _model_candidates_without_rule_conflicts(
    model_candidates: list[tuple[int, int, str]],
    rule_candidates: list[tuple[int, int, str]],
) -> list[tuple[int, int, str]]:
    return [
        candidate
        for candidate in model_candidates
        if not any(
            _overlaps(candidate, rule)
            and not _is_location_rule_subspan(candidate, rule)
            for rule in rule_candidates
        )
    ]


def _is_location_rule_subspan(
    model_candidate: tuple[int, int, str],
    rule_candidate: tuple[int, int, str],
) -> bool:
    model_start, model_end, model_label = model_candidate
    rule_start, rule_end, rule_label = rule_candidate

    return (
        model_label == "LOCATION"
        and rule_label == "LOCATION"
        and model_start <= rule_start
        and rule_end <= model_end
        and (model_start, model_end) != (rule_start, rule_end)
    )


def _overlaps(
    first: tuple[int, int, str],
    second: tuple[int, int, str],
) -> bool:
    return first[0] < second[1] and second[0] < first[1]


def _select_non_overlapping(
    candidates: list[tuple[int, int, str]],
) -> list[tuple[int, int, str]]:
    unique = set(candidates)

    ordered = sorted(
        unique,
        key=lambda item: (
            item[0],
            -(item[1] - item[0]),
            item[2],
        ),
    )

    selected: list[tuple[int, int, str]] = []
    previous_end = -1

    for candidate in ordered:
        start, end, _ = candidate

        if start >= previous_end:
            selected.append(candidate)
            previous_end = end

    return selected
