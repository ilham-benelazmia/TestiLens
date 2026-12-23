"""Test d'intégration G5 — chaîne complète sur un fichier G3 réel.

Chaîne testée :
    validate_g3_file → NodeBuilder.build_from_g3 → TemporalManager → ProvenanceBuilder

Vérifications :
- validation du fichier G3 ;
- construction des six types de nœuds ;
- conservation des données temporelles ;
- construction des provenances ;
- cohérence des identifiants entre les modules ;
- absence de perte des justifications ;
- compatibilité des objets produits avec les schémas G5.

Utilise CASE_001/interview_001 (fichier G3 réel, documenté dans le contrat §9).
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.graph.node_builder import G5Nodes, NodeBuilder
from src.graph.provenance_builder import (
    ProvenanceBuilder,
    ProvenanceBuilderError,
    ProvenanceResult,
)
from src.graph.schemas import (
    Dossier,
    Entretien,
    Evenement,
    Lieu,
    Passage,
    Personne,
    Provenance,
    Relation,
    SourceType,
)
from src.graph.temporal_manager import TemporalManager
from src.graph.validator import (
    GraphValidationError,
    validate_g3_file,
    validate_provenance,
    validate_relation,
)

G3_DIR = Path(__file__).resolve().parents[2] / "data" / "processed" / "g3_nlp"


def _load_g3(case: str, interview: str) -> dict:
    path = G3_DIR / case / f"{interview}.json"
    with path.open(encoding="utf-8") as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# Fixture : fichier G3 réel CASE_001/interview_001
# ---------------------------------------------------------------------------

@pytest.fixture()
def g3_001_001() -> dict:
    return _load_g3("CASE_001", "interview_001")


# ---------------------------------------------------------------------------
# Test d'intégration : chaîne complète
# ---------------------------------------------------------------------------

def test_chaine_complete_g5_sur_g3_reel(g3_001_001: dict) -> None:
    """Chaîne complète sur CASE_001/interview_001 : validation, nœuds,
    temporalités, provenances, cohérence des IDs, compatibilité schémas."""

    # ------------------------------------------------------------------
    # 1. Validation du fichier G3 (validate_g3_file)
    # ------------------------------------------------------------------
    validated = validate_g3_file(g3_001_001)

    assert len(validated["dossiers"]) == 1
    assert len(validated["entretiens"]) == 1
    assert len(validated["passages"]) == 7
    assert len(validated["evenements"]) == 15
    assert validated["dossiers"][0].id_dossier == "CASE_001"
    assert validated["entretiens"][0].id_entretien == "CASE_001/interview_001"

    # ------------------------------------------------------------------
    # 2. Construction des six types de nœuds (NodeBuilder.build_from_g3)
    # ------------------------------------------------------------------
    builder = NodeBuilder()
    nodes = builder.build_from_g3(g3_001_001)

    assert isinstance(nodes, G5Nodes)
    assert len(nodes.dossiers) == 1
    assert len(nodes.entretiens) == 1
    assert len(nodes.passages) == 7
    assert len(nodes.evenements) == 15
    assert len(nodes.personnes) == 2  # déclarant + personne centrale
    assert len(nodes.lieux) == 2  # site + voie

    # Vérifier les types de chaque nœud
    assert all(isinstance(d, Dossier) for d in nodes.dossiers)
    assert all(isinstance(e, Entretien) for e in nodes.entretiens)
    assert all(isinstance(p, Passage) for p in nodes.passages)
    assert all(isinstance(e, Evenement) for e in nodes.evenements)
    assert all(isinstance(p, Personne) for p in nodes.personnes)
    assert all(isinstance(l, Lieu) for l in nodes.lieux)

    # ------------------------------------------------------------------
    # 3. Conservation des données temporelles (TemporalManager)
    # ------------------------------------------------------------------
    temporal = TemporalManager()

    # Date de faits du dossier
    date_faits = temporal.structurer_date_faits(
        g3_001_001["metadonnees"]["dossier"]
    )
    assert date_faits.valeur_normalisee == "2025-03-03"
    assert date_faits.statut_temporel == "complete"

    # Date d'entretien : toujours nulle dans G3
    date_entretien = temporal.structurer_date_entretien(
        g3_001_001["metadonnees"]["entretien"]
    )
    assert date_entretien is None

    # Événement avec date (event:19-24, "être")
    ev_etre = next(
        e for e in nodes.evenements
        if e.id_evenement == "CASE_001/interview_001#01:event:19-24"
    )
    assert ev_etre.nb_dates_citees == 1
    assert ev_etre.date_evenement is not None
    assert ev_etre.date_evenement.valeur_normalisee == "2025-03-03"

    # Événement avec heure (event:154-157, "voir")
    ev_voir = next(
        e for e in nodes.evenements
        if e.id_evenement == "CASE_001/interview_001#01:event:154-157"
    )
    assert ev_voir.nb_heures_citees == 1
    assert ev_voir.heure_evenement is not None
    assert ev_voir.heure_evenement.valeur_normalisee == "21:18"

    # ------------------------------------------------------------------
    # 4. Construction des provenances (ProvenanceBuilder)
    # ------------------------------------------------------------------
    provenance_builder = ProvenanceBuilder(
        dossiers=nodes.dossiers,
        entretiens=nodes.entretiens,
        passages=nodes.passages,
        evenements=nodes.evenements,
        relations_g3=g3_001_001.get("relations", []),
        entites_g3=g3_001_001.get("entites", []),
    )

    # Construire une provenance pour l'événement "être" de passage #01
    spec = {
        "id_dossier": "CASE_001",
        "id_entretien": "CASE_001/interview_001",
        "id_passage": "CASE_001/interview_001#01",
        "debut_original": 230,
        "fin_original": 235,
        "debut_passage": 19,
        "fin_passage": 24,
        "id_evenement_g3": "CASE_001/interview_001#01:event:19-24",
        "id_relation_g3": "CASE_001/interview_001#01:event:19-24:relation:3",
        "id_entite_g3": "CASE_001/interview_001#01:entity:3-15:date",
        "source_type": "extraction_g3",
    }

    provenance = provenance_builder.construire_provenance(**spec)

    assert isinstance(provenance, Provenance)
    assert provenance.id_dossier == "CASE_001"
    assert provenance.id_passage == "CASE_001/interview_001#01"
    assert provenance.debut_passage == 19
    assert provenance.fin_passage == 24
    assert provenance.id_evenement_g3 == spec["id_evenement_g3"]
    assert provenance.id_relation_g3 == spec["id_relation_g3"]
    assert provenance.id_entite_g3 == spec["id_entite_g3"]
    assert provenance.source_type == "extraction_g3"

    # ------------------------------------------------------------------
    # 5. Cohérence des identifiants entre les modules
    # ------------------------------------------------------------------
    # L'id_passage de la provenance correspond à un passage réel
    passage_ids = {p.id_passage for p in nodes.passages}
    assert provenance.id_passage in passage_ids

    # L'id_evenement_g3 correspond à un événement réel
    evenement_ids = {e.id_evenement for e in nodes.evenements}
    assert provenance.id_evenement_g3 in evenement_ids

    # L'id_dossier et id_entretien sont cohérents
    assert provenance.id_dossier == nodes.dossiers[0].id_dossier
    assert provenance.id_entretien == nodes.entretiens[0].id_entretien

    # ------------------------------------------------------------------
    # 6. Absence de perte des justifications (plusieurs justifications)
    # ------------------------------------------------------------------
    resultat = provenance_builder.construire_resultat(
        id_relation_g5="CASE_001/interview_001:CITE_EVENEMENT:integration_test",
        type_relation="CITE_EVENEMENT",
        depart="CASE_001/interview_001#01",
        arrivee="CASE_001/interview_001#01:event:19-24",
        specs=[spec],
    )

    assert isinstance(resultat, ProvenanceResult)
    assert len(resultat.justifications) == 1
    assert resultat.justifications[0].id_passage == spec["id_passage"]

    # Plusieurs spécifications → plusieurs justifications conservées
    spec_03 = {
        "id_dossier": "CASE_001",
        "id_entretien": "CASE_001/interview_001",
        "id_passage": "CASE_001/interview_001#03",
        "debut_original": 666,
        "fin_original": 672,
        "debut_passage": 18,
        "fin_passage": 24,
        "id_evenement_g3": "CASE_001/interview_001#03:event:18-24",
        "id_relation_g3": None,
        "id_entite_g3": None,
        "source_type": "extraction_g3",
    }

    resultat_multi = provenance_builder.construire_resultat(
        id_relation_g5="CASE_001/interview_001:CITE_EVENEMENT:multi",
        type_relation="CITE_EVENEMENT",
        depart="CASE_001/interview_001#01",
        arrivee="CASE_001/interview_001#01:event:19-24",
        specs=[spec, spec_03],
    )

    assert len(resultat_multi.justifications) == 2
    ids_passage = {j.id_passage for j in resultat_multi.justifications}
    assert ids_passage == {"CASE_001/interview_001#01", "CASE_001/interview_001#03"}

    # ------------------------------------------------------------------
    # 7. Compatibilité des objets produits avec les schémas G5
    # ------------------------------------------------------------------
    # Provenance sérialisée passe la validation Pydantic
    dump = provenance.model_dump()
    validate_provenance(dump)

    # Relation G5 construite depuis une provenance passe la validation
    relation = Relation(
        id_relation_g5="CASE_001/interview_001:CITE_EVENEMENT:CASE_001/interview_001#01:event:19-24",
        type="CITE_EVENEMENT",
        depart=provenance.id_passage,
        arrivee=provenance.id_evenement_g3 or "",
        id_dossier=provenance.id_dossier,
        id_entretien=provenance.id_entretien,
        source_type=provenance.source_type,
        id_passage=provenance.id_passage,
        debut_original=provenance.debut_original,
        fin_original=provenance.fin_original,
        id_evenement_g3=provenance.id_evenement_g3,
        id_relation_g3=provenance.id_relation_g3,
        id_entite_g3=provenance.id_entite_g3,
        statut_qualite_evenement="pertinent",
        polarite="affirmative",
        polarite_scope="phrase_entiere",
        methode_polarite="regle_lexicale_v1",
    )
    validate_relation(relation.model_dump())

    # SourceType est une valeur autorisée
    assert provenance.source_type in SourceType.__args__  # type: ignore[attr-defined]


def test_chaine_complete_rejet_g3_invalide() -> None:
    """Un fichier G3 invalide est rejeté avant toute construction de nœuds."""
    with pytest.raises(GraphValidationError):
        validate_g3_file({"schema_version": "2.0"})


def test_chaine_complete_passage_doublon_exclu(g3_001_001: dict) -> None:
    """Les passages doublons (#05) ne produisent pas de justification métier."""
    builder = NodeBuilder()
    nodes = builder.build_from_g3(g3_001_001)

    doublons = [p for p in nodes.passages if p.est_doublon]
    assert len(doublons) == 1
    assert doublons[0].id_passage == "CASE_001/interview_001#05"

    provenance_builder = ProvenanceBuilder(
        dossiers=nodes.dossiers,
        entretiens=nodes.entretiens,
        passages=nodes.passages,
        evenements=nodes.evenements,
    )

    spec_doublon = {
        "id_dossier": "CASE_001",
        "id_entretien": "CASE_001/interview_001",
        "id_passage": "CASE_001/interview_001#05",
        "debut_original": 839,
        "fin_original": 1210,
        "debut_passage": None,
        "fin_passage": None,
        "id_evenement_g3": None,
        "id_relation_g3": None,
        "id_entite_g3": None,
        "source_type": "extraction_g3",
    }

    with pytest.raises(ProvenanceBuilderError):
        provenance_builder.construire_provenance(**spec_doublon)
