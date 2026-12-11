
"""Validation de la cohérence et de la traçabilité des données G3."""
from __future__ import annotations

from src.ingestion.text_utils import normalize_ws


class TraceabilityError(ValueError):
    """Signale une erreur de cohérence ou de traçabilité G3."""


def validate_traceability(
    processed,
    entities: list,
    events: list,
    relations: list,
    *,
    raise_on_error: bool = False,
) -> list[str]:
    """
    Vérifie les références, les offsets et les correspondances
    avec la transcription originale.

    Retourne la liste des erreurs détectées.
    Si raise_on_error=True, lève TraceabilityError en cas d'erreur.
    """
    errors: list[str] = []

    transcript = processed.transcription_originale

    passages = {
        passage.source.id_passage: passage
        for passage in processed.passages
    }

    source_ids = set(passages)

    entity_ids = [entity.id_entite for entity in entities]
    event_ids = [event.id_evenement for event in events]
    relation_ids = [relation.id_relation for relation in relations]

    entity_id_set = set(entity_ids)
    event_id_set = set(event_ids)

    if len(entity_ids) != len(entity_id_set):
        errors.append("Des identifiants d'entités sont dupliqués.")

    if len(event_ids) != len(event_id_set):
        errors.append("Des identifiants d'événements sont dupliqués.")

    if len(relation_ids) != len(set(relation_ids)):
        errors.append("Des identifiants de relations sont dupliqués.")

    # 1. Vérification des entités.
    for entity in entities:
        passage = passages.get(entity.id_passage)

        if passage is None:
            errors.append(
                f"Entité {entity.id_entite}: passage source introuvable."
            )
            continue

        if not (
            0 <= entity.debut < entity.fin <= len(passage.texte)
        ):
            errors.append(
                f"Entité {entity.id_entite}: offsets locaux invalides."
            )
            continue

        if passage.texte[entity.debut:entity.fin] != entity.texte:
            errors.append(
                f"Entité {entity.id_entite}: texte local non conforme."
            )

        if not (
            passage.source.debut
            <= entity.debut_original
            < entity.fin_original
            <= passage.source.fin
        ):
            errors.append(
                f"Entité {entity.id_entite}: offsets originaux invalides."
            )
            continue

        original_text = transcript[
            entity.debut_original:entity.fin_original
        ]

        if normalize_ws(original_text) != entity.texte:
            errors.append(
                f"Entité {entity.id_entite}: "
                "le texte ne correspond pas à la transcription originale."
            )

        expected_offsets = passage.span_original(
            entity.debut,
            entity.fin,
        )

        if expected_offsets != (
            entity.debut_original,
            entity.fin_original,
        ):
            errors.append(
                f"Entité {entity.id_entite}: "
                "correspondance des offsets incorrecte."
            )

    # 2. Vérification des événements.
    for event in events:
        passage = passages.get(event.id_passage)

        if passage is None:
            errors.append(
                f"Événement {event.id_evenement}: passage introuvable."
            )
            continue

        if not (
            0 <= event.debut < event.fin <= len(passage.texte)
        ):
            errors.append(
                f"Événement {event.id_evenement}: offsets locaux invalides."
            )
            continue

        if passage.texte[event.debut:event.fin] != event.predicat:
            errors.append(
                f"Événement {event.id_evenement}: prédicat local incorrect."
            )

        if not (
            passage.source.debut
            <= event.debut_original
            < event.fin_original
            <= passage.source.fin
        ):
            errors.append(
                f"Événement {event.id_evenement}: offsets originaux invalides."
            )
            continue

        original_text = transcript[
            event.debut_original:event.fin_original
        ]

        if normalize_ws(original_text) != event.predicat:
            errors.append(
                f"Événement {event.id_evenement}: "
                "prédicat non conforme à la source originale."
            )

        expected_offsets = passage.span_original(
            event.debut,
            event.fin,
        )

        if expected_offsets != (
            event.debut_original,
            event.fin_original,
        ):
            errors.append(
                f"Événement {event.id_evenement}: "
                "correspondance des offsets incorrecte."
            )

        if (
            event.doublon_de is not None
            and event.doublon_de not in source_ids
        ):
            errors.append(
                f"Événement {event.id_evenement}: "
                "référence de doublon inconnue."
            )

    # 3. Vérification des relations.
    for relation in relations:
        if relation.id_evenement not in event_id_set:
            errors.append(
                f"Relation {relation.id_relation}: événement inconnu."
            )

        if relation.id_passage not in source_ids:
            errors.append(
                f"Relation {relation.id_relation}: passage inconnu."
            )

        if relation.id_entite is not None:
            if relation.id_entite not in entity_id_set:
                errors.append(
                    f"Relation {relation.id_relation}: entité inconnue."
                )

            elif (
                relation.debut_original is None
                or relation.fin_original is None
            ):
                errors.append(
                    f"Relation {relation.id_relation}: "
                    "offsets de l'entité associée absents."
                )

            else:
                entity = next(
                    item
                    for item in entities
                    if item.id_entite == relation.id_entite
                )

                if (
                    relation.debut_original != entity.debut_original
                    or relation.fin_original != entity.fin_original
                ):
                    errors.append(
                        f"Relation {relation.id_relation}: "
                        "offsets différents de ceux de l'entité."
                    )

        if relation.id_evenement in event_id_set:
            event = next(
                item
                for item in events
                if item.id_evenement == relation.id_evenement
            )

            if relation.id_passage != event.id_passage:
                errors.append(
                    f"Relation {relation.id_relation}: "
                    "passage différent de celui de l'événement."
                )

        if not relation.valeur_cible.strip():
            errors.append(
                f"Relation {relation.id_relation}: cible vide."
            )

    if errors and raise_on_error:
        raise TraceabilityError(
            "Validation G3 échouée :\n- " + "\n- ".join(errors)
        )

    return errors

