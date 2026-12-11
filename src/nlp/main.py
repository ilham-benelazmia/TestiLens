"""Orchestration des étapes G3 1 à 4 pour un entretien."""
from __future__ import annotations

import argparse
from dataclasses import dataclass

from spacy.language import Language
from sqlalchemy.orm import Session

from src.ingestion.db import make_engine, make_session_factory
from src.nlp.data_loader.interview_loader import InterviewData, load_interview
from src.nlp.extraction.event_extractor import Event, extract_events
from src.nlp.extraction.ner_extractor import Entity, extract_entities, load_french_model
from src.nlp.preprocessing.text_preprocessor import (
    ProcessedInterview,
    preprocess_interview,
)

from src.nlp.extraction.relation_extractor import (
    Relation,
    extract_relations,
)
from src.nlp.normalization.normalizer import normalize_g3_data
from src.nlp.validation.traceability_validator import (
    validate_traceability,
)
from src.nlp.export.json_exporter import export_interview_json


@dataclass(frozen=True)
class PipelineResult:
    entretien: InterviewData
    pretraitement: ProcessedInterview
    entites: tuple[Entity, ...]
    evenements: tuple[Event, ...]
    relations: tuple[Relation, ...]



def run_pipeline(
    session: Session,
    id_dossier: str,
    id_entretien: str,
    nlp: Language | None = None,
) -> PipelineResult:
    """Exécute le chargement G2, le prétraitement, le NER,
    l'extraction des événements et des relations, puis valide la traçabilité.
    """

    # 1. Chargement de l'entretien
    interview = load_interview(session, id_dossier, id_entretien)

    # 2. Prétraitement du texte
    processed = preprocess_interview(interview)

    # 3. Chargement du modèle français
    language = nlp if nlp is not None else load_french_model()

    # 4. Extraction des entités nommées
    entities = extract_entities(processed, language)

    # 5. Extraction des événements
    events = extract_events(processed, entities, language)

    # 6. Extraction des relations
    relations = extract_relations(entities, events)

    # 7. Validation de la traçabilité
    validate_traceability(
        processed,
        entities,
        events,
        relations,
        raise_on_error=True,
    )

    # 8. Retour des résultats du pipeline
    return PipelineResult(
        entretien=interview,
        pretraitement=processed,
        entites=tuple(entities),
        evenements=tuple(events),
        relations=tuple(relations),
    )



def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Exécute les étapes 1 à 4 du pipeline NLP G3 sur un entretien."
    )
    parser.add_argument("--id-dossier", required=True, help="Identifiant du dossier, ex. CASE_001")
    parser.add_argument(
        "--id-entretien",
        required=True,
        help="Identifiant composé, ex. CASE_001/interview_001",
    )
    args = parser.parse_args(argv)

    engine = make_engine()
    session_factory = make_session_factory(engine)
    try:
        with session_factory() as session:
            result = run_pipeline(session, args.id_dossier, args.id_entretien)
    finally:
        engine.dispose()
        
    output_path = export_interview_json(
    result.pretraitement,
    list(result.entites),
    list(result.evenements),
    list(result.relations),
)

    print(f"JSON exporté : {output_path}")
    print(f"Nombre de relations : {len(result.relations)}") 

    print(
        f"{result.entretien.id_entretien} : "
        f"{len(result.entretien.passages)} passages, "
        f"{len(result.entites)} entités, "
        f"{len(result.evenements)} événements"
    )
    
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
