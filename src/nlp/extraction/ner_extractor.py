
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
    "PERSON": "PERSON", "PER": "PERSON",
    "LOC": "LOCATION", "GPE": "LOCATION", "FAC": "LOCATION",
    "LOCATION": "LOCATION", "DATE": "DATE", "TIME": "TIME",
}

_MONTH = (
    "janvier|février|fevrier|mars|avril|mai|juin|juillet|août|aout|"
    "septembre|octobre|novembre|décembre|decembre"
)

_MONTH_NUMBER = {
    "janvier": 1, "février": 2, "fevrier": 2, "mars": 3, "avril": 4,
    "mai": 5, "juin": 6, "juillet": 7, "août": 8, "aout": 8,
    "septembre": 9, "octobre": 10, "novembre": 11,
    "décembre": 12, "decembre": 12,
}

_DATE_RE = re.compile(
rf"(?<!\d{{4}}-)(?<!\w)(?:"
rf"(?P<text_day>\d{{1,2}})\s+(?P<text_month>{_MONTH})"
rf"(?:\s+(?P<text_year>\d{{4}}))?|"
rf"(?P<text_month2>{_MONTH})\s+(?P<text_year2>\d{{4}})|"
r"(?P<numeric_first>\d{1,2})[/-](?P<numeric_second>\d{1,2})"
r"(?:[/-](?P<numeric_year>\d{2,4}))?)(?!\w)",
    re.IGNORECASE,
)
_RELATIVE_DATE_RE = re.compile(
    r"\b(?:avant-hier|hier|aujourd['’]hui|demain|le\s+lendemain|"
    r"la\s+veille(?:\s+au\s+soir)?|"
    r"(?:lundi|mardi|mercredi|jeudi|vendredi|samedi|dimanche)\s+(?:dernier|prochain)|"
    r"la\s+semaine\s+(?:dernière|derniere|précédente|precedente|prochaine)|"
    r"le\s+mois\s+(?:dernier|précédent|precedent|prochain))\b",
    re.IGNORECASE,
)

_HOUR_WORD_PATTERN = (
    r"(?:zéro|zero|un|une|deux|trois|quatre|cinq|six|sept|huit|neuf|dix|"
    r"onze|douze|treize|quatorze|quinze|seize|dix-sept|dix-huit|dix-neuf|"
    r"vingt|vingt-et-un|vingt\s+et\s+un|vingt-deux|vingt-trois)"
)
# Les formes longues précèdent les formes courtes (« vingt-cinq » avant « vingt »).
_MINUTE_WORD_PATTERN = (
    r"(?:vingt-cinq|trente-cinq|quarante-cinq|cinquante-cinq|"
    r"cinq|dix|quinze|vingt|trente|quarante|cinquante|quart|demie)"
)
_TIME_RE = re.compile(
    rf"(?<!\w)(?:(?P<approx>vers|environ|aux\s+alentours\s+de)(?:\s+à)?\s+)?"
    rf"(?:(?P<lexical>midi|minuit)|"
    rf"(?P<word_hour>{_HOUR_WORD_PATTERN})\s+heures?"
    rf"(?:\s+(?P<word_minute_lex>{_MINUTE_WORD_PATTERN}))?"
    rf"(?:\s+du\s+(?P<word_period>soir|matin))?|"
    rf"(?P<hour>(?:[01]?\d|2[0-3]))\s*(?:"
    rf"h(?P<h_minute>\s*\d{{1,2}})?|"
    rf":\s*(?P<colon_minute>\d{{1,2}})|"
    rf"heures?(?P<word_minute>\s+\d{{1,2}})?"
    rf")"
    rf"(?:\s+du\s+(?P<num_period>soir|matin))?"
    rf"(?!\s+\d))(?!\w)",
    re.IGNORECASE,
)


_LOCATION_TYPE = (
    r"(?:banque|gare|hall|hôpital|hopital|hôtel|hotel|maison|parc|"
    r"pont|restaurant|café|cafe|rue|place|église|eglise|école|ecole|"
    r"aéroport|aeroport|station|commissariat|musée|musee|bibliothèque|"
    r"bibliotheque|clinique|stade|université|universite|collège|college|"
    r"lycée|lycee|mosquée|mosquee|pharmacie|bar|supermarché|supermarche|"
    r"boulangerie|parking|cuisine|magasin|centre|résidence|residence|"
    r"atelier|entrepôt|entrepot|domaine)s?\b"
)
_DEPARTURE_LOCATION_RE = re.compile(
    r"\b(?:quitt(?:é|er|e(?:s)?)|parti(?:e(?:s)?|r|s)?|sorti(?:e(?:s)?|r|s)?)\s+"
    r"(?:de\s+|du\s+|des\s+|de\s+la\s+|de\s+l['’])?"
    r"(?:le\s+|la\s+|les\s+|un\s+|une\s+)?"
    r"(?P<place>" + _LOCATION_TYPE + r")",
    re.IGNORECASE,
)
# (?-i:...) impose une vraie majuscule malgré re.IGNORECASE.
_LOCATION_COMPLEMENT = (
    r"(?:\s+(?:municipal(?:e|es)?|municipaux|national(?:e|es)?|nationaux|"
    r"régional(?:e|es)?|régionaux|regional(?:e|es)?|regionaux|"
    r"central(?:e|es)?|centraux|principal(?:e|es)?|principaux)\b)*"
    r"(?:\s+(?:de\s+la\s+|de\s+l[’']|d[’']|du\s+|des\s+|de\s+|la\s+|le\s+|les\s+)?"
    r"(?-i:[A-ZÀ-ÖØ-Þ])[\wÀ-ÿ’'-]*)*"
)
_LOCATION_RE = re.compile(
    r"\b(?:à|au|aux|dans|de|du|des|devant|près\s+(?:de|du|des|de\s+la|de\s+l[’'])|vers|sur)\s+"
    r"(?:(?:le|la|les|un|une|du|des)\s+|l[’'])?"
    r"(?P<place_with_complement>"
    + _LOCATION_TYPE + _LOCATION_COMPLEMENT + r"|" + _LOCATION_TYPE + r")",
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


_LOCATION_INDICATORS = {
    "centre", "résidence", "residence", "atelier", "hôtel", "hotel",
    "restaurant", "hôpital", "hopital", "clinique", "école", "ecole",
    "université", "universite", "magasin", "supermarché", "supermarche",
    "boulangerie", "pharmacie", "parking", "cuisine", "bar", "gare",
    "station", "maison", "parc", "entrepôt", "entrepot", "domaine",
}
_PERSONAL_PRONOUNS = {
    "je", "j", "tu", "il", "elle", "on", "nous", "vous", "ils", "elles",
    "me", "m", "te", "t", "se", "s", "le", "la", "les", "lui", "leur",
    "moi", "toi", "soi", "eux", "y", "en",
}
_PERSON_SELECTING_VERBS = {
    "accuser", "accompagner", "appeler", "contacter", "interroger",
    "connaître", "connaitre", "inviter", "rejoindre", "rencontrer",
    "saluer", "voir", "entendre", "suivre", "chercher", "attendre",
}
_PERSON_CONTEXT_WORDS = {
    "personne", "homme", "femme", "témoin", "temoin", "voisin",
    "voisine", "collègue", "collegue", "ami", "amie", "monsieur", "madame",
}


def _disambiguate_entity_label(text: str, label: str) -> str:
    """Ne requalifie pas une personne sur la seule base du premier mot."""
    if label not in {"PERSON", "ORG"}:
        return label
    words = [word.casefold().strip(".,;:!?«»()[]{}") for word in text.split()]
    if not words:
        return label
    # Un nom de lieu explicite commence par un type de lieu suivi d'un nom.
    # Cette règle est volontairement limitée à des expressions de lieu.
    if words[0] in _LOCATION_INDICATORS and len(words) >= 2:
        return "LOCATION"
    return label


def _is_personal_pronoun(text: str) -> bool:
    normalized = text.casefold().strip(" \t\r\n.,;:!?«»\"'’")
    return normalized in _PERSONAL_PRONOUNS


def _is_person_reference(span) -> bool:
    """Reconnaît une personne dans un contexte syntaxique humain."""
    if span is None or len(span) == 0:
        return False
    if not all(token.pos_ in {"PROPN", "NOUN"} for token in span):
        return False

    words = [token.text.casefold() for token in span]
    # Un indicateur de lieu n'invalide pas à lui seul une personne :
    # il faut que le span soit réellement une expression de lieu.
    if words and words[0] in _LOCATION_INDICATORS:
        return False
    if any(token.text.casefold() in _PERSONAL_PRONOUNS for token in span):
        return False

    # Un nom propre à plusieurs mots est vraisemblablement une personne.
    if len(span) >= 2 and all(token.pos_ == "PROPN" for token in span):
        return True

    for token in span:
        head = token.head
        lemma = head.lemma_.casefold()
        if token.dep_ in {"obj", "iobj"} and lemma in _PERSON_SELECTING_VERBS:
            return True
        if token.dep_ in {"nsubj", "nsubj:pass"} and (len(span) >= 2 or token.pos_ == "PROPN"):
            return True

    if len(span) >= 2 and span.start > 0:
        previous = span.doc[span.start - 1]
        if previous.pos_ in {"VERB", "AUX"} and previous.lemma_.casefold() in _PERSON_SELECTING_VERBS:
            return True

    # Contexte lexical proche : « la personne appelée Jade El Mansouri ».
    left = span.doc[max(0, span.start - 4):span.start]
    if any(token.text.casefold() in _PERSON_CONTEXT_WORDS for token in left):
        return True
    return False


def extract_entities(processed: ProcessedInterview, nlp: Language) -> list[Entity]:
    """Extrait PERSON/LOCATION/DATE/TIME avec positions locales et originales."""

    entities: list[Entity] = []

    for passage in processed.passages:
        if passage.source.type_passage not in {"declaration", "question", "reponse"}:
            continue
        if passage.source.doublon_de is not None:
            continue

        model_candidates: list[tuple[int, int, str]] = []

        doc = nlp(passage.texte)

        for span in doc.ents:
            label = _LABEL_MAP.get(span.label_.upper())
            if not label or _is_personal_pronoun(span.text):
                continue
            if label == "LOCATION" and _is_person_reference(span):
                label = "PERSON"
            else:
                label = _disambiguate_entity_label(span.text, label)
            model_candidates.append((span.start_char, span.end_char, label))

        rule_candidates: list[tuple[int, int, str]] = [
            (m.start(), m.end(), "DATE")
            for m in _DATE_RE.finditer(passage.texte)
            if _date_match_is_calendar_possible(m)
        ]
        rule_candidates.extend(
            (m.start(), m.end(), "DATE")
            for m in _RELATIVE_DATE_RE.finditer(passage.texte)
        )
        rule_candidates.extend(
            (m.start(), m.end(), "TIME")
            for m in _TIME_RE.finditer(passage.texte)
            if _time_match_is_valid(m)
        )


        for match in _LOCATION_RE.finditer(passage.texte):
            start = match.start("place_with_complement")
            end = match.end("place_with_complement")

            rule_candidates.append((start, end, "LOCATION"))

        for match in _DEPARTURE_LOCATION_RE.finditer(passage.texte):
            start = match.start("place")
            end = match.end("place")

            rule_candidates.append((start, end, "LOCATION"))

        preserved = _model_candidates_without_rule_conflicts(model_candidates, rule_candidates)
        candidates = list(preserved)
        candidates.extend(
            rule for rule in rule_candidates
            if not any(_is_location_rule_subspan(candidate, rule) for candidate in preserved)
        )
        candidates = _merge_location_candidates(passage.texte, candidates)
        candidates.extend(_fallback_person_candidates(doc, candidates))

        for start, end, label in _select_non_overlapping(candidates):
            detected_text = passage.texte[start:end]
            original_start, original_end = passage.span_original(start, end)
            entities.append(Entity(
                id_entite=f"{passage.source.id_passage}:entity:{start}-{end}:{label.lower()}",
                texte=detected_text,
                type_entite=label,
                debut=start,
                fin=end,
                debut_original=original_start,
                fin_original=original_end,
                id_passage=passage.source.id_passage,
            ))

    return entities


def _merge_location_candidates(text: str, candidates: list[tuple[int, int, str]]) -> list[tuple[int, int, str]]:
    merged: list[tuple[int, int, str]] = []
    for start, end, label in sorted(candidates):
        if (
            merged and label == "LOCATION" and merged[-1][2] == "LOCATION"
            and _is_location_continuation(text, merged[-1][1], start)
        ):
            merged[-1] = (merged[-1][0], max(merged[-1][1], end), label)
        else:
            merged.append((start, end, label))
    return merged


def _is_location_continuation(text: str, previous_end: int, next_start: int) -> bool:
    gap = text[previous_end:next_start].strip().lower()
    if not gap:
        return True
    return bool(re.fullmatch(r"(?:(?:d['’]|du|des|de|le|la|les|l['’]|et|&)\s*)+", gap))


def _fallback_person_candidates(doc, candidates: list[tuple[int, int, str]]) -> list[tuple[int, int, str]]:
    """Récupère les noms composés manqués, uniquement dans un contexte de personne."""
    text = doc.text
    words = list(re.finditer(r"\b[A-ZÀ-Ý][A-Za-zÀ-ÿ’'-]*\b", text))
    if len(words) < 2:
        return []

    connectors = {"el", "de", "del", "le", "la", "du", "des"}
    results: list[tuple[int, int, str]] = []

    # Construit les groupes de noms : « Jade El Mansouri »,
    # « Jean de la Fontaine », « Leïla El Mansouri ».
    i = 0
    while i < len(words) - 1:
        start_i = i
        j = i + 1
        connector_count = 0
        while j < len(words):
            between = text[words[j - 1].end():words[j].start()]
            current = words[j].group(0)
            if between and not re.fullmatch(r"\s+", between):
                break
            if current.casefold() in connectors:
                connector_count += 1
                j += 1
                continue
            # Le mot suivant peut être un autre élément capitalisé du nom.
            if connector_count or (j == i + 1 and current[:1].isupper()):
                j += 1
                connector_count = 0
                continue
            break

        end_index = j - 1
        if end_index > start_i:
            start = words[start_i].start()
            end = words[end_index].end()
            span = doc.char_span(start, end)
            if span is not None and _is_person_reference(span):
                results.append((start, end, "PERSON"))
        i = max(i + 1, j)

    # Ne remplace pas une entité existante par un groupe qui la chevauche :
    # le candidat complet est conservé seulement s'il englobe le candidat.
    return [
        candidate for candidate in results
        if not any(
            _overlaps(candidate, existing)
            and not (candidate[0] <= existing[0] and existing[1] <= candidate[1])
            for existing in candidates
        )
    ]


def _date_match_is_calendar_possible(match: re.Match[str]) -> bool:
    if match.group("text_day") is not None:
        day = int(match.group("text_day"))
        month = _MONTH_NUMBER[match.group("text_month").casefold()]
        return _calendar_date_is_possible(day, month, match.group("text_year"))
    if match.group("text_month2") is not None:
        month = _MONTH_NUMBER[match.group("text_month2").casefold()]
        return 1 <= month <= 12
    if match.group("text_month") is not None:
        # Mois + annee (ex. "decembre 2023") : periode calendaires, pas de jour.
        month = _MONTH_NUMBER[match.group("text_month").casefold()]
        return 1 <= month <= 12
    first = int(match.group("numeric_first"))
    second = int(match.group("numeric_second"))
    year = match.group("numeric_year")

    return any(
        _calendar_date_is_possible(day, month, year)
        for day, month in ((first, second), (second, first))
    )


def _calendar_date_is_possible(day: int, month: int, year_text: str | None) -> bool:
    if year_text is None:
        years = (2000,)
    elif len(year_text) == 4:
        years = (int(year_text),)
    else:
        suffix = int(year_text)
        step = 10 ** len(year_text)
        first_year = suffix or step
        years = range(first_year, 10000, step)
    for year in years:
        try:
            date(year, month, day)
        except ValueError:
            continue

        return True
    
    return False


def _time_match_is_valid(match: re.Match[str]) -> bool:
    if match.group("lexical") or match.group("word_hour"):
        return True
    hour_text = match.group("hour")
    if hour_text is None or not 0 <= int(hour_text) <= 23:
        return False
    minute_text = match.group("h_minute") or match.group("colon_minute") or match.group("word_minute")
    if minute_text is None:
        return True
    
    minute_match = re.search(r"\d+", minute_text)

    if minute_match is None:
        return False
    return 0 <= int(minute_match.group()) <= 59


def _model_candidates_without_rule_conflicts(
    model_candidates: list[tuple[int, int, str]],
    rule_candidates: list[tuple[int, int, str]],
) -> list[tuple[int, int, str]]:
    return [
        candidate for candidate in model_candidates
        if not any(
            _overlaps(candidate, rule) and not _is_location_rule_subspan(candidate, rule)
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
        model_label == "LOCATION" and rule_label == "LOCATION"
        and model_start <= rule_start and rule_end <= model_end
        and (model_start, model_end) != (rule_start, rule_end)
    )


def _overlaps(first: tuple[int, int, str], second: tuple[int, int, str]) -> bool:
    return first[0] < second[1] and second[0] < first[1]


def _select_non_overlapping(candidates: list[tuple[int, int, str]]) -> list[tuple[int, int, str]]:
    unique = set(candidates)
    ordered = sorted(unique, key=lambda item: (item[0], -(item[1] - item[0]), item[2]))
    selected: list[tuple[int, int, str]] = []
    previous_end = -1

    for candidate in ordered:
        start, end, _ = candidate

        if start >= previous_end:
            selected.append(candidate)
            previous_end = end

    return selected
