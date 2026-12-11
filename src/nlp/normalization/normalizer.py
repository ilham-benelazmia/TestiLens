"""Normalisation prudente des entités, événements et relations."""
from __future__ import annotations

import re
import unicodedata

from datetime import date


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


def normalize_date(value: str) -> dict:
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


def normalize_time(value: str) -> dict:
    """Convertit une heure explicite vers HH:MM."""
    original = value.strip()

    match = re.fullmatch(
        r"(\d{1,2})\s*(?:h(?:\s*(\d{1,2}))?|:(\d{1,2})|heures?(?:\s+(\d{1,2}))?)",
        original,
        flags=re.IGNORECASE,
    )

    if not match:
        return {
            "valeur_originale": original,
            "valeur_normalisee": None,
            "statut_normalisation": "unresolved",
        }

    hour = int(match.group(1))
    minute_text = next(
        (group for group in match.groups()[1:] if group is not None),
        "0",
    )
    minute = int(minute_text)

    if not (0 <= hour <= 23 and 0 <= minute <= 59):
        return {
            "valeur_originale": original,
            "valeur_normalisee": None,
            "statut_normalisation": "invalid",
        }

    return {
        "valeur_originale": original,
        "valeur_normalisee": f"{hour:02d}:{minute:02d}",
        "statut_normalisation": "normalized",
    }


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

