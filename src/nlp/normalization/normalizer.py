"""Normalisation prudente des entités, événements et relations."""
from __future__ import annotations

import re
import unicodedata

from datetime import date, timedelta


MONTHS = {
    "janvier": 1,
    "fevrier": 2,
    "mars": 3,
    "avril": 4,
    "mai": 5,
    "juin": 6,
    "juillet": 7,
    "aout": 8,
    "septembre": 9,
    "octobre": 10,
    "novembre": 11,
    "decembre": 12,
}


def normalize_name(value: str) -> str:
    """Produit une clé de comparaison sans modifier la valeur originale."""
    value = unicodedata.normalize("NFKC", value)
    return " ".join(value.casefold().split())


def _remove_accents(value: str) -> str:
    return "".join(
        character
        for character in unicodedata.normalize("NFD", value)
        if unicodedata.category(character) != "Mn"
    )


def normalize_date(value: str, reference_date: str | None = None) -> dict:
    """
    Normalise une date uniquement lorsque son interprétation est certaine.

    Exemples:
      12 octobre 2025 -> 2025-10-12
      03 mars 2025 -> 2025-03-03
      03/03/2025 -> 2025-03-03
      12/10 -> None (ambiguïté possible)
    """
    original = value.strip()
    normalized = None
    status = "unresolved"

    text = _remove_accents(original.casefold())

    # Enleve un article determinant en tete pour faciliter l'analyse.
    text = re.sub(r"^(?:le |la |l’|l')(\S)", r"\1", text)

    relative_terms = {
        "hier", "avant-hier", "la veille", "la veille au soir",
        "le lendemain", "le jour suivant", "le jour precedent",
        "mardi dernier", "lundi dernier",
    }
    # generic "X dernier"
    if not reference_date and (text in relative_terms or text.endswith(" dernier")):
        return {
            "valeur_originale": original,
            "valeur_normalisee": None,
            "statut_normalisation": "relative",
        }

    rel_text = _remove_accents(original.casefold())
    rel_patterns = (
        "avant-hier", "hier", "aujourd'hui", "aujourd’hui", "demain",
        "le lendemain", "la veille", "la veille au soir",
        "la semaine derniere", "la semaine precedente", "la semaine prochaine",
        "le mois dernier", "le mois precedent", "le mois prochain",
    )
    is_weekday_rel = re.fullmatch(
        r"(lundi|mardi|mercredi|jeudi|vendredi|samedi|dimanche)\s+(dernier|prochain)",
        rel_text,
    )
    if rel_text in rel_patterns or is_weekday_rel:
        if not reference_date:
            return {"valeur_originale": original, "valeur_normalisee": None, "statut_normalisation": "unresolved"}
        try:
            ref = date.fromisoformat(reference_date)
        except ValueError:
            return {"valeur_originale": original, "valeur_normalisee": None, "statut_normalisation": "unresolved"}
        if rel_text in {"aujourd'hui", "aujourd’hui"}:
            resolved = ref
        elif rel_text in {"hier", "la veille", "la veille au soir"}:
            resolved = ref - timedelta(days=1)
        elif rel_text == "avant-hier":
            resolved = ref - timedelta(days=2)
        elif rel_text in {"demain", "le lendemain"}:
            resolved = ref + timedelta(days=1)
        elif rel_text in {"la semaine derniere", "la semaine precedente"}:
            resolved = ref - timedelta(days=7)
        elif rel_text == "la semaine prochaine":
            resolved = ref + timedelta(days=7)
        elif rel_text in {"le mois dernier", "le mois precedent"}:
            month = ref.month - 1 or 12
            year = ref.year - (1 if ref.month == 1 else 0)
            day = min(ref.day, 28)
            resolved = date(year, month, day)
        elif rel_text == "le mois prochain":
            month = (ref.month % 12) + 1
            year = ref.year + (1 if ref.month == 12 else 0)
            day = min(ref.day, 28)
            resolved = date(year, month, day)
        elif is_weekday_rel:
            weekdays = {"lundi": 0, "mardi": 1, "mercredi": 2, "jeudi": 3, "vendredi": 4, "samedi": 5, "dimanche": 6}
            target_wd = weekdays[is_weekday_rel.group(1)]
            direction = is_weekday_rel.group(2)
            if direction == "dernier":
                delta = (ref.weekday() - target_wd) % 7 or 7
                resolved = ref - timedelta(days=delta)
            else:
                delta = (target_wd - ref.weekday()) % 7 or 7
                resolved = ref + timedelta(days=delta)
        return {"valeur_originale": original, "valeur_normalisee": resolved.isoformat(), "statut_normalisation": "normalized"}

    month_year_match = re.fullmatch(r"([a-z]+)\s+(\d{4})", text)
    if month_year_match:
        month = MONTHS.get(month_year_match.group(1))
        if month is not None:
            try:
                year = int(month_year_match.group(2))
                return {
                    "valeur_originale": original,
                    "valeur_normalisee": f"{year:04d}-{month:02d}",
                    "statut_normalisation": "partial",
                }
            except ValueError:
                return {
                    "valeur_originale": original,
                    "valeur_normalisee": None,
                    "statut_normalisation": "invalid",
                }
        return {
            "valeur_originale": original,
            "valeur_normalisee": None,
            "statut_normalisation": "invalid",
        }

    month_year_match = re.fullmatch(r"([a-z]+)\s+(\d{4})", text)
    if month_year_match:
        month = MONTHS.get(month_year_match.group(1))
        if month is not None:
            try:
                year = int(month_year_match.group(2))
                return {
                    "valeur_originale": original,
                    "valeur_normalisee": f"{year:04d}-{month:02d}",
                    "statut_normalisation": "partial",
                }
            except ValueError:
                return {
                    "valeur_originale": original,
                    "valeur_normalisee": None,
                    "statut_normalisation": "invalid",
                }
        return {
            "valeur_originale": original,
            "valeur_normalisee": None,
            "statut_normalisation": "invalid",
        }

    textual = re.fullmatch(
        r"(\d{1,2})\s+([a-z]+)(?:\s+(\d{4}))?",
        text,
    )
    
    if textual:
        day = int(textual.group(1))
        month = MONTHS.get(textual.group(2))
        year_text = textual.group(3)

        if month is not None and year_text is not None:
            try:
                normalized = date(
                    int(year_text), month, day
                ).isoformat()
                status = "normalized"
            except ValueError:
                status = "invalid"

        elif month is not None:
            if 1 <= day <= 31:
                normalized = f"--{month:02d}-{day:02d}"
                status = "partial"

    else:
        numeric = re.fullmatch(
            r"(\d{1,2})[/-](\d{1,2})[/-](\d{4})",
            text,
        )

        if numeric:
            first = int(numeric.group(1))
            second = int(numeric.group(2))
            year = int(numeric.group(3))

            # Convention retenue : JJ/MM/AAAA.
            # Une date ambiguë sans convention ne doit pas être inventée.
            try:
                normalized = date(year, second, first).isoformat()
                status = "normalized"
            except ValueError:
                status = "invalid"

        elif re.fullmatch(r"\d{1,2}[/-]\d{1,2}", text):
            status = "ambiguous"

    return {
        "valeur_originale": original,
        "valeur_normalisee": normalized,
        "statut_normalisation": status,
    }


_HOUR_WORDS = {
    "un": 1, "une": 1, "deux": 2, "trois": 3, "quatre": 4,
    "cinq": 5, "six": 6, "sept": 7, "huit": 8, "neuf": 9,
    "dix": 10, "onze": 11, "douze": 12, "treize": 13,
    "quatorze": 14, "quinze": 15, "seize": 16, "dix-sept": 17,
    "dix-huit": 18, "dix-neuf": 19, "vingt": 20,
}

_MINUTE_WORDS = {
    "cinq": 5, "dix": 10, "quinze": 15, "vingt": 20,
    "trente": 30, "quarante": 40, "quarante-cinq": 45,
    "cinquante": 50,
}


def normalize_time(value: str) -> dict:
    """Normalise une heure explicite sans inventer une période ambiguë."""
    original = value.strip()
    text = _remove_accents(original.casefold())

    approx_match = re.match(
        r"^(vers|environ|aux alentours de)(?:\s+a)?\s+(.+)$",
        text,
        flags=re.IGNORECASE,
    )
    is_approx = approx_match is not None
    if approx_match:
        text = approx_match.group(2).strip()
    else:
        context_match = re.match(r"^a\s+(.+)$", text, flags=re.IGNORECASE)
        if context_match:
            text = context_match.group(1).strip()

    def result(normalized, status):
        return {
            "valeur_originale": original,
            "valeur_normalisee": normalized,
            "statut_normalisation": status,
            "approximative": is_approx,
        }

    if text == "minuit":
        return result("00:00", "normalized")

    if text == "midi":
        return result("12:00", "normalized")

    # Formats numériques : 20 h, 20 h 30, 8 heures du soir...
    match = re.fullmatch(
        r"(\d{1,2})\s*(?:"
        r"h(?:\s*(\d{1,2}))?"
        r"|:(\d{1,2})"
        r"|heures?(?:\s+(\d{1,2}))?"
        r")(?:\s+du\s+(soir|matin))?",
        text,
        flags=re.IGNORECASE,
    )

    if match:
        hour = int(match.group(1))

        # Seuls les groupes 2, 3 et 4 représentent les minutes.
        minute_text = (
            match.group(2)
            or match.group(3)
            or match.group(4)
        )
        minute = int(minute_text) if minute_text is not None else 0
        period = match.group(5)

        if not 0 <= minute <= 59:
            return result(None, "invalid")

        if period:
            if not 1 <= hour <= 12:
                return result(None, "invalid")

            if period == "soir" and hour < 12:
                hour += 12
            elif period == "matin" and hour == 12:
                hour = 0

        elif 1 <= hour <= 12:
            hour_str = match.group(1)
            if not (len(hour_str) == 2 and hour_str.startswith("0")):
                return result(None, "unresolved")

        elif not 0 <= hour <= 23:
            return result(None, "invalid")

        return result(f"{hour:02d}:{minute:02d}", "normalized")

    # Formats en lettres : huit heures, huit heures trente...
    match = re.fullmatch(
        r"([a-z-]+)\s+heures?"
        r"(?:\s+([a-z-]+))?"
        r"(?:\s+du\s+(soir|matin))?",
        text,
    )

    if match:
        hour = _HOUR_WORDS.get(match.group(1))
        minute = 0

        if hour is None:
            return result(None, "unresolved")

        if match.group(2):
            minute = _MINUTE_WORDS.get(match.group(2))

            if minute is None:
                try:
                    minute = int(match.group(2))
                except ValueError:
                    return result(None, "unresolved")

        if not 0 <= minute <= 59:
            return result(None, "invalid")

        period = match.group(3)

        if period:
            if not 1 <= hour <= 12:
                return result(None, "invalid")

            if period == "soir" and hour < 12:
                hour += 12
            elif period == "matin" and hour == 12:
                hour = 0

        elif 1 <= hour <= 12 and minute == 0:
            return result(None, "unresolved")

        return result(f"{hour:02d}:{minute:02d}", "normalized")

    return result(None, "unresolved")


def normalize_entities(entities: list) -> list[dict]:
    """Normalise les entités tout en conservant leurs références sources."""
    results = []

    for entity in entities:
        if entity.type_entite == "DATE":
            value = normalize_date(entity.texte)
        elif entity.type_entite == "TIME":
            value = normalize_time(entity.texte)
        else:
            value = {
                "valeur_originale": entity.texte,
                "valeur_normalisee": normalize_name(entity.texte),
                "statut_normalisation": "normalized",
            }

        results.append({
            "id_entite": entity.id_entite,
            "texte": entity.texte,
            "type_entite": entity.type_entite,
            **value,
            "debut": entity.debut,
            "fin": entity.fin,
            "debut_original": entity.debut_original,
            "fin_original": entity.fin_original,
            "id_passage": entity.id_passage,
        })

    return results


def normalize_events(events: list) -> list[dict]:
    """Structure les événements sans perdre leurs mentions originales."""
    results = []

    for event in events:
        results.append({
            "id_evenement": event.id_evenement,
            "id_passage": event.id_passage,
            "doublon_de": event.doublon_de,
            "action": event.action,
            "predicat": event.predicat,
            "participants": [
                {
                    "valeur_originale": participant,
                    "valeur_normalisee": normalize_name(participant),
                }
                for participant in event.participants
            ],
            "lieux_cites": list(event.lieux_cites),
            "dates_citees": [
                normalize_date(value)
                for value in event.dates_citees
            ],
            "heures_citees": [
                normalize_time(value)
                for value in event.heures_citees
            ],
            "phrase": event.phrase,
            "debut": event.debut,
            "fin": event.fin,
            "debut_original": event.debut_original,
            "fin_original": event.fin_original,
        })

    return results


def normalize_relations(relations: list) -> list[dict]:
    """Convertit les relations en dictionnaires JSON."""
    return [
        {
            "id_relation": relation.id_relation,
            "id_evenement": relation.id_evenement,
            "type_relation": relation.type_relation,
            "id_entite": relation.id_entite,
            "valeur_cible": relation.valeur_cible,
            "type_cible": relation.type_cible,
            "id_passage": relation.id_passage,
            "debut_original": relation.debut_original,
            "fin_original": relation.fin_original,
        }
        for relation in relations
    ]


def normalize_g3_data(entities, events, relations) -> dict:
    """Point d'entrée de la normalisation G3."""
    return {
        "entites": normalize_entities(entities),
        "evenements": normalize_events(events),
        "relations": normalize_relations(relations),
    }

