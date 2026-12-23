"""Tests unitaires du constructeur de provenances G5 (étape 5, Rania).

Utilise les JSON G3 réels de data/processed/g3_nlp/ comme source principale.
Couvre : construction valide, conservation des identifiants G3 et des offsets,
rejet des références inexistantes, détection des incohérences
dossier/entretien/passage, gestion des offsets invalides, plusieurs
justifications par relation, absence d'écrasement, exclusion des passages
doublons (#05), ordre déterministe, reproductibilité, sérialisation et
compatibilité avec les modèles G5 existants.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.graph.provenance_builder import (
    ProvenanceBuilder,
    ProvenanceBuilderError,
    ProvenanceResult,
)
from src.graph.schemas import Provenance, Relation, SourceType
from src.graph.validator import validate_g3_file, validate_provenance, validate_relation

G3_DIR = Path(__file__).resolve().parents[2] / "data" / "processed" / "g3_nlp"


# ---------------------------------------------------------------------------
# Fixtures : JSON G3 réels et objets G5 validés
# ---------------------------------------------------------------------------

def _load_g3(case: str, interview: str) -> dict:
    path = G3_DIR / case / f"{interview}.json"
    with path.open(encoding="utf-8") as f:
        return json.load(f)


@pytest.fixture()
def g3_001_001() -> dict:
    return _load_g3("CASE_001", "interview_001")


@pytest.fixture()
def g3_002_002() -> dict:
    return _load_g3("CASE_002", "interview_002")


@pytest.fixture()
def valide_001_001(g3_001_001: dict) -> dict:
    return validate_g3_file(g3_001_001)


@pytest.fixture()
def valide_002_002(g3_002_002: dict) -> dict:
    return validate_g3_file(g3_002_002)


@pytest.fixture()
def contexte_001(valide_001_001: dict) -> dict:
    return {
        "dossiers": list(valide_001_001["dossiers"]),
        "entretiens": list(valide_001_001["entretiens"]),
        "passages": list(valide_001_001["passages"]),
        "evenements": list(valide_001_001["evenements"]),
    }


@pytest.fixture()
def contexte_multi(
    valide_001_001: dict, valide_002_002: dict
) -> dict:
    return {
        "dossiers": list(valide_001_001["dossiers"])
        + list(valide_002_002["dossiers"]),
        "entretiens": list(valide_001_001["entretiens"])
        + list(valide_002_002["entretiens"]),
        "passages": list(valide_001_001["passages"])
        + list(valide_002_002["passages"]),
        "evenements": list(valide_001_001["evenements"])
        + list(valide_002_002["evenements"]),
    }


@pytest.fixture()
def builder_001(contexte_001: dict) -> ProvenanceBuilder:
    return ProvenanceBuilder(**contexte_001)


@pytest.fixture()
def builder_multi(contexte_multi: dict) -> ProvenanceBuilder:
    return ProvenanceBuilder(**contexte_multi)


@pytest.fixture()
def evenement_002(valide_002_002: dict) -> str:
    return valide_002_002["evenements"][0].id_evenement


# ---------------------------------------------------------------------------
# Index G3 bruts extraits des JSON G3 réels (relations[] et entites[])
# ---------------------------------------------------------------------------

@pytest.fixture()
def relations_g3_001_001(g3_001_001: dict) -> list[dict]:
    return list(g3_001_001.get("relations", []))


@pytest.fixture()
def entites_g3_001_001(g3_001_001: dict) -> list[dict]:
    return list(g3_001_001.get("entites", []))


@pytest.fixture()
def contexte_001_avec_g3(
    contexte_001: dict,
    relations_g3_001_001: list[dict],
    entites_g3_001_001: list[dict],
) -> dict:
    return {
        **contexte_001,
        "relations_g3": relations_g3_001_001,
        "entites_g3": entites_g3_001_001,
    }


@pytest.fixture()
def builder_001_avec_g3(contexte_001_avec_g3: dict) -> ProvenanceBuilder:
    return ProvenanceBuilder(**contexte_001_avec_g3)


@pytest.fixture()
def contexte_sans_evenements(valide_001_001: dict) -> dict:
    """Contexte sans index d'événements : vérification G3 impossible."""
    return {
        "dossiers": list(valide_001_001["dossiers"]),
        "entretiens": list(valide_001_001["entretiens"]),
        "passages": list(valide_001_001["passages"]),
    }


@pytest.fixture()
def builder_sans_evenements(contexte_sans_evenements: dict) -> ProvenanceBuilder:
    return ProvenanceBuilder(**contexte_sans_evenements)


# ---------------------------------------------------------------------------
# Spécifications de provenance réutilisables (données G3 réelles de CASE_001)
# ---------------------------------------------------------------------------

def spec_001_001_01() -> dict:
    """Passage #01, événement 'être' (CASE_001/interview_001#01)."""
    return {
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


def spec_001_001_03() -> dict:
    """Passage #03, événement 'palier' (CASE_001/interview_001#03)."""
    return {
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


# ---------------------------------------------------------------------------
# 1. Construction d'une provenance valide
# ---------------------------------------------------------------------------

def test_construire_provenance_valide(builder_001: ProvenanceBuilder) -> None:
    provenance = builder_001.construire_provenance(**spec_001_001_01())

    assert isinstance(provenance, Provenance)
    assert provenance.id_dossier == "CASE_001"
    assert provenance.id_entretien == "CASE_001/interview_001"
    assert provenance.id_passage == "CASE_001/interview_001#01"
    assert provenance.debut_original == 230
    assert provenance.fin_original == 235
    assert provenance.debut_passage == 19
    assert provenance.fin_passage == 24
    assert provenance.source_type == "extraction_g3"


# ---------------------------------------------------------------------------
# 2. Conservation des identifiants G3
# ---------------------------------------------------------------------------

def test_conservation_identifiants_g3(builder_001: ProvenanceBuilder) -> None:
    provenance = builder_001.construire_provenance(**spec_001_001_01())

    assert provenance.id_evenement_g3 == "CASE_001/interview_001#01:event:19-24"
    assert provenance.id_relation_g3 == "CASE_001/interview_001#01:event:19-24:relation:3"
    assert provenance.id_entite_g3 == "CASE_001/interview_001#01:entity:3-15:date"


# ---------------------------------------------------------------------------
# 3. Conservation des offsets
# ---------------------------------------------------------------------------

def test_conservation_offsets(builder_001: ProvenanceBuilder) -> None:
    provenance = builder_001.construire_provenance(**spec_001_001_01())

    assert provenance.debut_original == 230
    assert provenance.fin_original == 235
    assert provenance.debut_passage == 19
    assert provenance.fin_passage == 24


# ---------------------------------------------------------------------------
# 4. Rejet des références inexistantes
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "spec_modifie",
    [
        {"id_dossier": "CASE_999"},
        {"id_entretien": "CASE_001/interview_999"},
        {"id_passage": "CASE_001/interview_001#99"},
        {"id_evenement_g3": "CASE_001/interview_001#01:event:99-99"},
    ],
)
def test_rejet_references_inexistantes(
    builder_001: ProvenanceBuilder, spec_modifie: dict
) -> None:
    spec = dict(spec_001_001_01())
    spec.update(spec_modifie)

    with pytest.raises(ProvenanceBuilderError):
        builder_001.construire_provenance(**spec)


# ---------------------------------------------------------------------------
# 4b. Vérification des références G3 relation et entité (index facultatifs)
# ---------------------------------------------------------------------------

def test_reference_g3_relation_inexistante(
    builder_001_avec_g3: ProvenanceBuilder,
) -> None:
    spec = dict(spec_001_001_01())
    spec["id_relation_g3"] = "CASE_001/interview_001#01:event:19-24:relation:99"

    with pytest.raises(ProvenanceBuilderError):
        builder_001_avec_g3.construire_provenance(**spec)


def test_reference_g3_entite_inexistante(
    builder_001_avec_g3: ProvenanceBuilder,
) -> None:
    spec = dict(spec_001_001_01())
    spec["id_entite_g3"] = "CASE_001/interview_001#01:entity:99-99:date"

    with pytest.raises(ProvenanceBuilderError):
        builder_001_avec_g3.construire_provenance(**spec)


def test_reference_g3_relation_mauvaise_association(
    builder_001_avec_g3: ProvenanceBuilder,
) -> None:
    # relation:4 est liee a l'evenement ...:event:99-107, pas a ...:event:19-24
    spec = dict(spec_001_001_01())
    spec["id_relation_g3"] = (
        "CASE_001/interview_001#01:event:99-107:relation:4"
    )

    with pytest.raises(ProvenanceBuilderError):
        builder_001_avec_g3.construire_provenance(**spec)


def test_reference_g3_entite_mauvaise_association(
    builder_001_avec_g3: ProvenanceBuilder,
) -> None:
    # entity:27-44:location (Hôtel des Arcades) est liee au passage #01, ok ;
    # on utilise une entite d'un autre passage pour forcer l'incoherence.
    # Toutes les entites de CASE_001 sont sur #01, on prend donc une entite
    # dont le passage ne correspond pas en changeant id_passage de la spec.
    spec = dict(spec_001_001_01())
    spec["id_passage"] = "CASE_001/interview_001#03"
    spec["id_entite_g3"] = "CASE_001/interview_001#01:entity:3-15:date"

    with pytest.raises(ProvenanceBuilderError):
        builder_001_avec_g3.construire_provenance(**spec)


def test_reference_g3_sans_index_non_verifiee(
    builder_001: ProvenanceBuilder,
) -> None:
    # builder_001 n'a pas d'index relations_g3 / entites_g3 : les references
    # G3 ne sont pas verifiees (le builder ne prétend pas les verifier).
    spec = dict(spec_001_001_01())
    spec["id_relation_g3"] = "relation_inexistante"
    spec["id_entite_g3"] = "entite_inexistante"

    provenance = builder_001.construire_provenance(**spec)
    assert provenance.id_relation_g3 == "relation_inexistante"
    assert provenance.id_entite_g3 == "entite_inexistante"


# ---------------------------------------------------------------------------
# 5. Détection des incohérences dossier/entretien/passage
# ---------------------------------------------------------------------------

def test_incoherence_entretien_passage(builder_multi: ProvenanceBuilder) -> None:
    spec = dict(spec_001_001_01())
    spec["id_entretien"] = "CASE_001/interview_002"

    with pytest.raises(ProvenanceBuilderError):
        builder_multi.construire_provenance(**spec)


def test_incoherence_dossier_passage(builder_multi: ProvenanceBuilder) -> None:
    spec = dict(spec_001_001_01())
    spec["id_dossier"] = "CASE_002"

    with pytest.raises(ProvenanceBuilderError):
        builder_multi.construire_provenance(**spec)


def test_incoherence_evenement_passage(
    builder_multi: ProvenanceBuilder, evenement_002: str
) -> None:
    spec = dict(spec_001_001_01())
    spec["id_evenement_g3"] = evenement_002

    with pytest.raises(ProvenanceBuilderError):
        builder_multi.construire_provenance(**spec)


def test_evenement_g3_mauvaise_association_passage(
    builder_001_avec_g3: ProvenanceBuilder,
) -> None:
    # evenement de passage #03 utilise avec passage #01 : incoherence
    spec = dict(spec_001_001_01())
    spec["id_evenement_g3"] = "CASE_001/interview_001#03:event:18-24"

    with pytest.raises(ProvenanceBuilderError):
        builder_001_avec_g3.construire_provenance(**spec)


# ---------------------------------------------------------------------------
# 6. Gestion des offsets invalides
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "spec_modifie",
    [
        {"debut_original": 235, "fin_original": 230},
        {"debut_original": -1, "fin_original": 10},
        {"debut_original": 10, "fin_original": -1},
        {"debut_passage": 24, "fin_passage": 19},
        {"debut_passage": -1, "fin_passage": 24},
    ],
)
def test_offsets_invalides(
    builder_001: ProvenanceBuilder, spec_modifie: dict
) -> None:
    spec = dict(spec_001_001_01())
    spec.update(spec_modifie)

    with pytest.raises(ProvenanceBuilderError):
        builder_001.construire_provenance(**spec)


# ---------------------------------------------------------------------------
# 6b. Offsets de passage incomplets (l'un sans l'autre)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "spec_modifie",
    [
        {"debut_passage": 19, "fin_passage": None},
        {"debut_passage": None, "fin_passage": 24},
    ],
)
def test_offsets_passage_incomplets(
    builder_001: ProvenanceBuilder, spec_modifie: dict
) -> None:
    spec = dict(spec_001_001_01())
    spec.update(spec_modifie)

    with pytest.raises(ProvenanceBuilderError):
        builder_001.construire_provenance(**spec)


# ---------------------------------------------------------------------------
# 7. Conservation de plusieurs justifications pour une même relation
# ---------------------------------------------------------------------------

def test_plusieurs_justifications_meme_relation(builder_001: ProvenanceBuilder) -> None:
    resultat = builder_001.construire_resultat(
        id_relation_g5="CASE_001/interview_001:CITE_EVENEMENT:exemple",
        type_relation="CITE_EVENEMENT",
        depart="CASE_001/interview_001#01",
        arrivee="CASE_001/interview_001#01:event:19-24",
        specs=[spec_001_001_01(), spec_001_001_03()],
    )

    assert isinstance(resultat, ProvenanceResult)
    assert len(resultat.justifications) == 2
    ids_passage = {j.id_passage for j in resultat.justifications}
    assert ids_passage == {
        "CASE_001/interview_001#01",
        "CASE_001/interview_001#03",
    }


# ---------------------------------------------------------------------------
# 8. Absence d'écrasement des justifications
# ---------------------------------------------------------------------------

def test_pas_decrasement_des_justifications(
    builder_001: ProvenanceBuilder,
) -> None:
    resultat = builder_001.construire_resultat(
        id_relation_g5="CASE_001/interview_001:exemple",
        type_relation="CITE_EVENEMENT",
        specs=[spec_001_001_01(), spec_001_001_03()],
    )

    assert len(resultat.justifications) == 2
    assert resultat.justifications[0].id_passage == "CASE_001/interview_001#01"
    assert resultat.justifications[1].id_passage == "CASE_001/interview_001#03"

    # Deux spécifications identiques produisent deux justifications distinctes
    # (pas de déduction, pas d'écrasement silencieux).
    resultat_double = builder_001.construire_resultat(
        id_relation_g5="CASE_001/interview_001:double",
        type_relation="CITE_EVENEMENT",
        specs=[spec_001_001_01(), spec_001_001_01()],
    )
    attendu = builder_001.construire_provenance(**spec_001_001_01())
    assert len(resultat_double.justifications) == 2
    assert all(j == attendu for j in resultat_double.justifications)


# ---------------------------------------------------------------------------
# 8b. Evenement non verifiable faute de contexte
# ---------------------------------------------------------------------------

def test_evenement_non_verifiable_faute_contexte(
    builder_sans_evenements: ProvenanceBuilder,
) -> None:
    # Aucun index d'evenements transmis : le builder ne prétend pas verifier
    # id_evenement_g3 et ne leve donc pas d'erreur d'existence.
    spec = dict(spec_001_001_01())

    provenance = builder_sans_evenements.construire_provenance(**spec)

    assert provenance.id_evenement_g3 == spec["id_evenement_g3"]
    assert provenance.id_passage == spec["id_passage"]


# ---------------------------------------------------------------------------
# 8c. Absence de melange entre deux relations G5 distinctes
# ---------------------------------------------------------------------------

def test_absence_melange_deux_relations_g5(builder_001: ProvenanceBuilder) -> None:
    resultat_a = builder_001.construire_resultat(
        id_relation_g5="CASE_001/interview_001:CITE_EVENEMENT:relation_a",
        type_relation="CITE_EVENEMENT",
        specs=[spec_001_001_01()],
    )
    resultat_b = builder_001.construire_resultat(
        id_relation_g5="CASE_001/interview_001:CITE_EVENEMENT:relation_b",
        type_relation="CITE_EVENEMENT",
        specs=[spec_001_001_03()],
    )

    assert resultat_a.id_relation_g5 != resultat_b.id_relation_g5
    assert {j.id_passage for j in resultat_a.justifications} == {
        "CASE_001/interview_001#01"
    }
    assert {j.id_passage for j in resultat_b.justifications} == {
        "CASE_001/interview_001#03"
    }


# ---------------------------------------------------------------------------
# 8d. Conservation de toutes les justifications (sans ecrasement)
# ---------------------------------------------------------------------------

def test_conservation_toutes_justifications(builder_001: ProvenanceBuilder) -> None:
    resultat = builder_001.construire_resultat(
        id_relation_g5="CASE_001/interview_001:CITE_EVENEMENT:multiple",
        type_relation="CITE_EVENEMENT",
        specs=[spec_001_001_01(), spec_001_001_01(), spec_001_001_03()],
    )

    assert len(resultat.justifications) == 3
    ids = [j.id_passage for j in resultat.justifications]
    assert ids.count("CASE_001/interview_001#01") == 2
    assert ids.count("CASE_001/interview_001#03") == 1


# ---------------------------------------------------------------------------
# 9. Exclusion des justifications métier issues des passages doublons (#05)
# ---------------------------------------------------------------------------

def test_exclusion_passage_doublon(builder_001: ProvenanceBuilder) -> None:
    spec = dict(spec_001_001_01())
    spec["id_passage"] = "CASE_001/interview_001#05"
    spec["debut_original"] = 839
    spec["fin_original"] = 1210
    spec["debut_passage"] = None
    spec["fin_passage"] = None
    spec["id_evenement_g3"] = None
    spec["id_relation_g3"] = None
    spec["id_entite_g3"] = None

    with pytest.raises(ProvenanceBuilderError):
        builder_001.construire_provenance(**spec)


# ---------------------------------------------------------------------------
# 10. Ordre déterministe des résultats
# ---------------------------------------------------------------------------

def test_ordre_deterministe(builder_001: ProvenanceBuilder) -> None:
    specs_inverse = [spec_001_001_03(), spec_001_001_01()]
    specs_direct = [spec_001_001_01(), spec_001_001_03()]

    resultat_inverse = builder_001.construire_resultat(
        id_relation_g5="r", type_relation="CITE_EVENEMENT", specs=specs_inverse
    )
    resultat_direct = builder_001.construire_resultat(
        id_relation_g5="r", type_relation="CITE_EVENEMENT", specs=specs_direct
    )

    ids_inverse = [j.id_passage for j in resultat_inverse.justifications]
    ids_direct = [j.id_passage for j in resultat_direct.justifications]

    assert ids_inverse == ids_direct
    assert ids_inverse == sorted(ids_inverse)


# ---------------------------------------------------------------------------
# 11. Reproductibilité de la construction
# ---------------------------------------------------------------------------

def test_reproductibilite(builder_001: ProvenanceBuilder) -> None:
    premiere = builder_001.construire_provenance(**spec_001_001_01())
    seconde = builder_001.construire_provenance(**spec_001_001_01())

    assert premiere.model_dump() == seconde.model_dump()
    assert premiere == seconde

    resultat_a = builder_001.construire_resultat(
        id_relation_g5="r",
        type_relation="CITE_EVENEMENT",
        specs=[spec_001_001_01(), spec_001_001_03()],
    )
    resultat_b = builder_001.construire_resultat(
        id_relation_g5="r",
        type_relation="CITE_EVENEMENT",
        specs=[spec_001_001_01(), spec_001_001_03()],
    )
    assert resultat_a.model_dump() == resultat_b.model_dump()


# ---------------------------------------------------------------------------
# 12. Sérialisation des résultats
# ---------------------------------------------------------------------------

def test_serialisation_provenance(builder_001: ProvenanceBuilder) -> None:
    provenance = builder_001.construire_provenance(**spec_001_001_01())

    dump = provenance.model_dump()
    assert dump["id_dossier"] == "CASE_001"
    assert dump["source_type"] == "extraction_g3"

    repars = json.loads(provenance.model_dump_json())
    assert repars == dump

    # Le validateur Pydantic existant accepte la sortie sérialisée.
    validee = validate_provenance(dump)
    assert validee == provenance


def test_serialisation_resultat(builder_001: ProvenanceBuilder) -> None:
    resultat = builder_001.construire_resultat(
        id_relation_g5="CASE_001/interview_001:CITE_EVENEMENT:exemple",
        type_relation="CITE_EVENEMENT",
        depart="CASE_001/interview_001#01",
        arrivee="CASE_001/interview_001#01:event:19-24",
        specs=[spec_001_001_01()],
    )

    dump = resultat.model_dump()
    assert dump["id_relation_g5"] == "CASE_001/interview_001:CITE_EVENEMENT:exemple"
    assert dump["type_relation"] == "CITE_EVENEMENT"
    assert dump["depart"] == "CASE_001/interview_001#01"
    assert dump["arrivee"] == "CASE_001/interview_001#01:event:19-24"
    assert len(dump["justifications"]) == 1
    assert dump["justifications"][0]["id_passage"] == "CASE_001/interview_001#01"


# ---------------------------------------------------------------------------
# 13. Compatibilité avec les modèles G5 existants
# ---------------------------------------------------------------------------

def test_compatibilite_modele_provenance(builder_001: ProvenanceBuilder) -> None:
    provenance = builder_001.construire_provenance(**spec_001_001_01())
    assert isinstance(provenance, Provenance)
    assert provenance.source_type in SourceType.__args__  # type: ignore[attr-defined]

    validate_provenance(provenance.model_dump())


def test_compatibilite_avec_relation_g5(builder_001: ProvenanceBuilder) -> None:
    provenance = builder_001.construire_provenance(**spec_001_001_01())

    relation = Relation(
        id_relation_g5="CASE_001/interview_001:CITE_EVENEMENT:CASE_001/interview_001#01:event:19-24",
        type="CITE_EVENEMENT",
        depart="CASE_001/interview_001#01",
        arrivee="CASE_001/interview_001#01:event:19-24",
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
    assert relation.id_passage == provenance.id_passage
    assert relation.debut_original == provenance.debut_original
    assert relation.source_type == provenance.source_type


def test_source_type_invalide_rejete(builder_001: ProvenanceBuilder) -> None:
    spec = dict(spec_001_001_01())
    spec["source_type"] = "type_invente"  # type: ignore[arg-type]

    with pytest.raises(ProvenanceBuilderError):
        builder_001.construire_provenance(**spec)
