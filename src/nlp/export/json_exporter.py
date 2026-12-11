
"""Export des résultats  dans un fichier JSON par entretien."""
from __future__ import annotations

import json

from dataclasses import asdict, is_dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Mapping

from src.nlp.normalization.normalizer import normalize_g3_data
from src.nlp.validation.traceability_validator import (
    validate_traceability,
)


DEFAULT_OUTPUT_DIR = Path("data/processed/g3_nlp")


def _to_jsonable(value):
    """Convertit les objets Python en valeurs compatibles JSON."""
    if value is None or isinstance(value, (str, int, float, bool)):
        return value

    if isinstance(value, (datetime, date)):
        return value.isoformat()

    if is_dataclass(value):
        return _to_jsonable(asdict(value))

    if isinstance(value, Mapping):
        return {
            str(key): _to_jsonable(item)
            for key, item in value.items()
        }

    if isinstance(value, (list, tuple)):
        return [_to_jsonable(item) for item in value]

    # Compatibilité avec les objets ORM SQLAlchemy.
    table = getattr(value, "__table__", None)

    if table is not None:
        return {
            column.name: _to_jsonable(
                getattr(value, column.name)
            )
            for column in table.columns
        }

    raise TypeError(
        f"Type non sérialisable en JSON : {type(value).__name__}"
    )


def _safe_filename(value: str) -> str:
    """Évite d'utiliser des séparateurs de chemins dans un nom de fichier."""
    filename = Path(value).name

    if filename in {"", ".", ".."}:
        raise ValueError("Identifiant d'entretien invalide.")

    return filename


def build_g3_payload(
    processed,
    entities: list,
    events: list,
    relations: list,
) -> dict:
    """Construit le document JSON complet d'un entretien."""

    errors = validate_traceability(
        processed,
        entities,
        events,
        relations,
    )

    if errors:
        raise ValueError(
            "Impossible d'exporter les données :\n- "
            + "\n- ".join(errors)
        )

    normalized = normalize_g3_data(
        entities,
        events,
        relations,
    )

    source = processed.source

    passages = [
        {
            "id_passage": passage.source.id_passage,
            "id_entretien": passage.source.id_entretien,
            "id_dossier": passage.source.id_dossier,
            "ordre": passage.source.ordre,
            "section": passage.source.section,
            "type_passage": passage.source.type_passage,
            "texte": passage.source.texte,
            "debut": passage.source.debut,
            "fin": passage.source.fin,
            "id_passage_question": (
                passage.source.id_passage_question
            ),
            "doublon_de": passage.source.doublon_de,
        }
        for passage in processed.passages
    ]

    return {
        "schema_version": "1.0",
        "groupe": "G3",
        "id_dossier": source.id_dossier,
        "id_entretien": source.id_entretien,
        "metadonnees": {
            "dossier": _to_jsonable(source.dossier),
            "entretien": _to_jsonable(source.entretien),
            "personne": _to_jsonable(source.personne),
        },
        "source": {
            "transcription_originale": (
                processed.transcription_originale
            ),
            "passages": passages,
        },
        "entites": normalized["entites"],
        "evenements": normalized["evenements"],
        "relations": normalized["relations"],
        "validation": {
            "statut": "valide",
            "nombre_erreurs": 0,
            "traceabilite_verifiee": True,
        },
    }


def export_interview_json(
    processed,
    entities: list,
    events: list,
    relations: list,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
) -> Path:
    """
    Valide et exporte un entretien dans :
    output_dir / id_dossier / id_entretien.json
    """
    payload = build_g3_payload(
        processed,
        entities,
        events,
        relations,
    )

    dossier_dir = Path(output_dir) / _safe_filename(
        processed.source.id_dossier
    )

    filename = _safe_filename(
        processed.source.id_entretien
    ) + ".json"

    dossier_dir.mkdir(parents=True, exist_ok=True)

    output_path = dossier_dir / filename
    temporary_path = output_path.with_suffix(".json.tmp")

    try:
        with temporary_path.open(
            "w",
            encoding="utf-8",
        ) as json_file:
            json.dump(
                payload,
                json_file,
                ensure_ascii=False,
                indent=2,
            )
            json_file.write("\n")

        temporary_path.replace(output_path)

    except Exception:
        temporary_path.unlink(missing_ok=True)
        raise

    return output_path

