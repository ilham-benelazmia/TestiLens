

"""Extraction des relations entre entités et événements."""
from __future__ import annotations

from dataclasses import dataclass

from src.nlp.extraction.event_extractor import Event, _HUMAN_NOUNS, _PERSON_PRONOUNS
from src.nlp.extraction.ner_extractor import Entity


@dataclass(frozen=True)
class Relation:
    id_relation: str
    id_evenement: str
    type_relation: str
    id_entite: str | None
    valeur_cible: str
    type_cible: str
    id_passage: str
    debut_original: int | None
    fin_original: int | None


def _normalize_key(value: str) -> str:
    """Normalise une chaîne uniquement pour comparer les mentions."""
    return " ".join(value.casefold().split())


def _is_human_mention(name: str) -> bool:
    """Ne garde qu'une mention humaine non résolue : pronom, nom humain ou nom propre."""
    words = [word for word in name.split() if word]
    if not words:
        return False
    stripped = [word.casefold().strip(".,;:!?«»\"'’") for word in words]
    if any(word in _PERSON_PRONOUNS for word in stripped):
        return True
    if any(word in _HUMAN_NOUNS for word in stripped):
        return True
    if all(word[0].isupper() and word.isalpha() for word in words):
        return True
    return False


def _find_entity(
    value: str,
    expected_type: str,
    entities: list[Entity],
    id_passage: str | None = None,
) -> Entity | None:
    """Recherche une entité correspondant exactement à une mention."""
    key = _normalize_key(value)

    for entity in entities:
        if (
            entity.type_entite == expected_type
            and _normalize_key(entity.texte) == key
            and (
                id_passage is None
                or getattr(entity, "id_passage", None) == id_passage
            )
        ):
            return entity

    return None


def _find_entity_any_type(
    value: str,
    entities: list[Entity],
    id_passage: str,
) -> Entity | None:
    """Recherche une entité de n'importe quel type dans le même passage."""
    key = _normalize_key(value)

    for entity in entities:
        if (
            _normalize_key(entity.texte) == key
            and getattr(entity, "id_passage", None) == id_passage
        ):
            return entity

    return None


def extract_relations(
    entities: list[Entity],
    events: list[Event],
) -> list[Relation]:
    """
    Extrait les relations explicitement justifiées par les événements.

    Une relation non résolue vers une entité conserve sa mention textuelle
    et reçoit id_entite=None. Aucune entité n'est inventée.
    """
    relations: list[Relation] = []
    seen: set[tuple] = set()

    for event in events:
        targets = []

        # Participants : ne pas classer une entité connue non humaine
        # comme participant. Une mention non résolue n'est conservée
        # que si elle désigne un humain (pronom ou nom humain).
        for name in event.participants:
            entity = _find_entity_any_type(
                name,
                entities,
                event.id_passage,
            )

            if entity is not None:
                if entity.type_entite != "PERSON":
                    continue
                targets.append((name, entity.type_entite, "PARTICIPANT_IN"))
                continue

            if not _is_human_mention(name):
                continue

            targets.append((name, "PERSON", "PARTICIPANT_IN"))

        # Lieux cités dans l'événement.
        targets.extend(
            (name, "LOCATION", "OCCURS_AT")
            for name in event.lieux_cites
        )

        # Dates citées dans l'événement.
        targets.extend(
            (name, "DATE", "OCCURS_ON")
            for name in event.dates_citees
        )

        # Heures citées dans l'événement.
        targets.extend(
            (name, "TIME", "OCCURS_AT_TIME")
            for name in event.heures_citees
        )

        for value, entity_type, relation_type in targets:
            entity = _find_entity(
                value,
                entity_type,
                entities,
                event.id_passage,
            )

            key = (
                event.id_evenement,
                relation_type,
                entity.id_entite if entity else None,
                _normalize_key(value),
            )

            if key in seen:
                continue

            seen.add(key)

            relations.append(
                Relation(
                    id_relation=(
                        f"{event.id_evenement}:relation:{len(relations) + 1}"
                    ),
                    id_evenement=event.id_evenement,
                    type_relation=relation_type,
                    id_entite=entity.id_entite if entity else None,
                    valeur_cible=value,
                    type_cible=entity_type,
                    id_passage=event.id_passage,
                    debut_original=(
                        entity.debut_original if entity else None
                    ),
                    fin_original=(
                        entity.fin_original if entity else None
                    ),
                )
            )

    return relations
