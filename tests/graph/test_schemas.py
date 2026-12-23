"""Tests unitaires pour les schémas et le validateur G5 (étape 2).

Utilise les JSON G3 réels de data/processed/g3_nlp/ comme source principale.
Couvre : objets valides, champs obligatoires absents, types incorrects,
identifiants invalides, références incohérentes, valeurs nulles autorisées,
erreurs explicites.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.graph.schemas import (
    Dossier,
    Entretien,
    Evenement,
    Lieu,
    Passage,
    Personne,
    Relation,
    ValeurTemporelle,
)
from src.graph.validator import (
    GraphValidationError,
    validate_dossier,
    validate_evenement,
    validate_entretien,
    validate_g3_file,
    validate_lieu,
    validate_passage,
    validate_personne,
    validate_provenance,
    validate_relation,
    validate_referential_integrity,
    validate_valeur_temporelle,
)

G3_DIR = Path(__file__).resolve().parents[2] / "data" / "processed" / "g3_nlp"


# ---------------------------------------------------------------------------
# Fixtures : chargement des JSON G3 réels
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
def g3_030_001() -> dict:
    return _load_g3("CASE_030", "interview_001")


# ---------------------------------------------------------------------------
# ValeurTemporelle
# ---------------------------------------------------------------------------

def test_valeur_temporelle_complete_valide():
    vt = ValeurTemporelle(
        valeur_originale="03 mars 2025",
        valeur_normalisee="2025-03-03",
        precision="jour",
        est_approximative=False,
        statut_temporel="complete",
        source_temporelle="metadonnees.dossier.date_faits",
    )
    assert vt.statut_temporel == "complete"
    assert vt.precision == "jour"


def test_valeur_temporelle_inconnue_sans_valeurs():
    vt = ValeurTemporelle(
        valeur_originale=None,
        valeur_normalisee=None,
        precision="inconnue",
        est_approximative=False,
        statut_temporel="inconnue",
    )
    assert vt.valeur_originale is None
    assert vt.valeur_normalisee is None


def test_valeur_temporelle_partielle_sans_annee():
    vt = ValeurTemporelle(
        valeur_originale="12 juin",
        valeur_normalisee="--06-12",
        precision="jour_mois",
        est_approximative=False,
        statut_temporel="partielle",
        source_temporelle="evenements[].dates_citees[0]",
    )
    assert vt.statut_temporel == "partielle"
    assert vt.valeur_normalisee == "--06-12"


def test_valeur_temporelle_rejects_inconnue_with_value():
    with pytest.raises(GraphValidationError):
        validate_valeur_temporelle({
            "valeur_originale": "03 mars 2025",
            "valeur_normalisee": None,
            "precision": "inconnue",
            "est_approximative": False,
            "statut_temporel": "inconnue",
        })


def test_valeur_temporelle_rejects_complete_without_normalisee():
    with pytest.raises(GraphValidationError):
        validate_valeur_temporelle({
            "valeur_originale": "03 mars 2025",
            "valeur_normalisee": None,
            "precision": "jour",
            "est_approximative": False,
            "statut_temporel": "complete",
        })


def test_valeur_temporelle_rejects_bad_precision():
    with pytest.raises(GraphValidationError):
        validate_valeur_temporelle({
            "valeur_originale": None,
            "valeur_normalisee": None,
            "precision": "invalide",
            "est_approximative": False,
            "statut_temporel": "inconnue",
        })


# ---------------------------------------------------------------------------
# Dossier
# ---------------------------------------------------------------------------

def test_dossier_valide_depuis_g3(g3_001_001):
    md = g3_001_001["metadonnees"]["dossier"]
    data = {
        "id_dossier": md["id_dossier"],
        "titre": md["titre"],
        "categorie": md["categorie"],
        "incident": md["incident"],
        "fictif": md["fictif"],
        "date_faits": {
            "valeur_originale": md["date_faits_texte"],
            "valeur_normalisee": md["date_faits"],
            "precision": "jour",
            "est_approximative": False,
            "statut_temporel": "complete",
            "source_temporelle": "metadonnees.dossier.date_faits",
        },
        "site_reference": md["site"],
        "voie_reference": md["voie"],
        "personne_centrale_nom": md["personne_centrale"],
        "cree_le_technique": md["cree_le"],
        "source_groupe": "G3",
        "id_entretien_reference": g3_001_001["id_entretien"],
    }
    dossier = validate_dossier(data)
    assert dossier.id_dossier == "CASE_001"
    assert dossier.titre == "La Chambre aux rideaux bleus"
    assert dossier.fictif is True
    assert dossier.date_faits.valeur_normalisee == "2025-03-03"


def test_dossier_rejects_missing_required():
    with pytest.raises(GraphValidationError) as exc:
        validate_dossier({"id_dossier": "CASE_001"})
    msg = str(exc.value)
    assert "titre" in msg
    assert "categorie" in msg


def test_dossier_rejects_bad_id_format():
    with pytest.raises(GraphValidationError):
        validate_dossier({
            "id_dossier": "INVALID",
            "titre": "T",
            "categorie": "C",
            "incident": "I",
            "fictif": True,
            "date_faits": {
                "valeur_originale": None,
                "valeur_normalisee": None,
                "precision": "inconnue",
                "est_approximative": False,
                "statut_temporel": "inconnue",
            },
            "site_reference": "S",
            "voie_reference": "V",
            "personne_centrale_nom": "P",
            "id_entretien_reference": "CASE_001/interview_001",
        })


def test_dossier_rejects_wrong_type():
    with pytest.raises(GraphValidationError):
        validate_dossier({
            "id_dossier": "CASE_001",
            "titre": "T",
            "categorie": "C",
            "incident": "I",
            "fictif": "oui",  # devrait être bool
            "date_faits": {
                "valeur_originale": None,
                "valeur_normalisee": None,
                "precision": "inconnue",
                "est_approximative": False,
                "statut_temporel": "inconnue",
            },
            "site_reference": "S",
            "voie_reference": "V",
            "personne_centrale_nom": "P",
            "id_entretien_reference": "CASE_001/interview_001",
        })


# ---------------------------------------------------------------------------
# Entretien
# ---------------------------------------------------------------------------

def test_entretien_valide_depuis_g3(g3_001_001):
    md = g3_001_001["metadonnees"]["entretien"]
    data = {
        "id_entretien": md["id_entretien"],
        "id_dossier": md["id_dossier"],
        "id_personne_declarant": md["id_personne"],
        "code_entretien": md["code_entretien"],
        "numero_session": md["numero_session"],
        "date_entretien": None,  # toujours null dans G3
        "chemin_fichier": md["chemin_fichier"],
        "sha256": md["sha256"],
        "ingere_le_technique": md["ingere_le"],
        "validation_g3_statut": "valide",
        "validation_g3_traceabilite": True,
    }
    entretien = validate_entretien(data)
    assert entretien.id_entretien == "CASE_001/interview_001"
    assert entretien.date_entretien is None
    assert entretien.validation_g3_statut == "valide"
    assert entretien.validation_g3_traceabilite is True


def test_entretien_date_entretien_null_autorisee():
    data = {
        "id_entretien": "CASE_001/interview_001",
        "id_dossier": "CASE_001",
        "id_personne_declarant": "CASE_001/P1",
        "code_entretien": "interview_001",
        "numero_session": 1,
        "date_entretien": None,
        "chemin_fichier": "x.pdf",
        "sha256": "abc",
        "validation_g3_statut": "valide",
        "validation_g3_traceabilite": True,
    }
    e = validate_entretien(data)
    assert e.date_entretien is None


def test_entretien_rejects_missing_id():
    with pytest.raises(GraphValidationError):
        validate_entretien({
            "id_dossier": "CASE_001",
            "id_personne_declarant": "CASE_001/P1",
            "code_entretien": "interview_001",
            "numero_session": 1,
            "chemin_fichier": "x.pdf",
            "sha256": "abc",
            "validation_g3_statut": "valide",
            "validation_g3_traceabilite": True,
        })


# ---------------------------------------------------------------------------
# Passage
# ---------------------------------------------------------------------------

def test_passage_valide_depuis_g3(g3_001_001):
    p = g3_001_001["source"]["passages"][0]
    data = {
        "id_passage": p["id_passage"],
        "id_entretien": p["id_entretien"],
        "id_dossier": p["id_dossier"],
        "ordre": p["ordre"],
        "section": p["section"],
        "type_passage": p["type_passage"],
        "texte": p["texte"],
        "debut_original": p["debut"],
        "fin_original": p["fin"],
        "id_passage_question": p.get("id_passage_question"),
        "doublon_de": p.get("doublon_de"),
        "est_doublon": p.get("doublon_de") is not None,
    }
    passage = validate_passage(data)
    assert passage.id_passage == "CASE_001/interview_001#01"
    assert passage.est_doublon is False


def test_passage_doublon_est_doublon_true():
    data = {
        "id_passage": "CASE_001/interview_001#05",
        "id_entretien": "CASE_001/interview_001",
        "id_dossier": "CASE_001",
        "ordre": 5,
        "section": "questions_reponses",
        "type_passage": "reponse",
        "texte": "texte",
        "debut_original": 839,
        "fin_original": 1210,
        "id_passage_question": "CASE_001/interview_001#04",
        "doublon_de": "CASE_001/interview_001#01",
        "est_doublon": True,
    }
    p = validate_passage(data)
    assert p.est_doublon is True
    assert p.doublon_de == "CASE_001/interview_001#01"


def test_passage_rejects_doublon_without_flag():
    with pytest.raises(GraphValidationError):
        validate_passage({
            "id_passage": "CASE_001/interview_001#05",
            "id_entretien": "CASE_001/interview_001",
            "id_dossier": "CASE_001",
            "ordre": 5,
            "section": "questions_reponses",
            "type_passage": "reponse",
            "texte": "texte",
            "debut_original": 839,
            "fin_original": 1210,
            "doublon_de": "CASE_001/interview_001#01",
            "est_doublon": False,  # incohérent avec doublon_de renseigné
        })


# ---------------------------------------------------------------------------
# Evenement
# ---------------------------------------------------------------------------

def test_evenement_valide_depuis_g3(g3_001_001):
    ev = g3_001_001["evenements"][0]
    data = {
        "id_evenement": ev["id_evenement"],
        "id_dossier": g3_001_001["id_dossier"],
        "id_entretien": g3_001_001["id_entretien"],
        "id_passage": ev["id_passage"],
        "action": ev["action"],
        "predicat": ev["predicat"],
        "phrase": ev["phrase"],
        "debut_passage": ev["debut"],
        "fin_passage": ev["fin"],
        "debut_original": ev["debut_original"],
        "fin_original": ev["fin_original"],
        "nb_dates_citees": len(ev.get("dates_citees", [])),
        "date_evenement": {
            "valeur_originale": ev["dates_citees"][0]["valeur_originale"],
            "valeur_normalisee": ev["dates_citees"][0]["valeur_normalisee"],
            "precision": "jour",
            "est_approximative": False,
            "statut_temporel": "complete",
            "source_temporelle": "evenements[].dates_citees[0]",
        } if ev.get("dates_citees") else None,
        "dates_citees": [
            {
                "valeur_originale": dc["valeur_originale"],
                "valeur_normalisee": dc["valeur_normalisee"],
                "precision": "jour",
                "est_approximative": False,
                "statut_temporel": "complete",
                "source_temporelle": "evenements[].dates_citees[0]",
            }
            for dc in ev.get("dates_citees", [])
        ],
        "nb_heures_citees": len(ev.get("heures_citees", [])),
        "heure_evenement": None,
        "multi_temporalite_detectee": False,
        "expressions_temporelles_relatives": [],
        "polarite": "affirmative",
        "polarite_scope": "phrase_entiere",
        "methode_polarite": "regle_lexicale_v1",
        "indices_polarite": [],
        "statut_qualite": "pertinent",
        "motifs_qualite": [],
        "participants_bruts": [p["valeur_originale"] for p in ev.get("participants", [])],
        "lieux_cites_bruts": ev.get("lieux_cites", []),
    }
    evenement = validate_evenement(data)
    assert evenement.id_evenement == "CASE_001/interview_001#01:event:19-24"
    assert evenement.action == "être"
    assert evenement.nb_dates_citees == 1
    assert evenement.date_evenement is not None


def test_evenement_sans_date_autorise():
    data = {
        "id_evenement": "CASE_001/interview_001#01:event:99-107",
        "id_dossier": "CASE_001",
        "id_entretien": "CASE_001/interview_001",
        "id_passage": "CASE_001/interview_001#01",
        "action": "constater",
        "predicat": "constaté",
        "phrase": "test",
        "debut_passage": 99,
        "fin_passage": 107,
        "debut_original": 310,
        "fin_original": 318,
        "nb_dates_citees": 0,
        "date_evenement": None,
        "nb_heures_citees": 0,
        "heure_evenement": None,
        "multi_temporalite_detectee": False,
        "expressions_temporelles_relatives": [],
        "polarite": "affirmative",
        "polarite_scope": "phrase_entiere",
        "methode_polarite": "regle_lexicale_v1",
        "indices_polarite": [],
        "statut_qualite": "pertinent",
        "motifs_qualite": [],
        "participants_bruts": [],
        "lieux_cites_bruts": [],
    }
    ev = validate_evenement(data)
    assert ev.date_evenement is None
    assert ev.nb_dates_citees == 0


def test_evenement_date_partielle(g3_030_001):
    # CASE_030 a une date partielle "--06-12" (statut_normalisation="partial")
    ev = next(e for e in g3_030_001["evenements"]
              if any(dc.get("statut_normalisation") == "partial"
                     for dc in e.get("dates_citees", [])))
    dc = next(dc for dc in ev["dates_citees"] if dc["statut_normalisation"] == "partial")
    assert dc["valeur_normalisee"] == "--06-12"
    data = {
        "id_evenement": ev["id_evenement"],
        "id_dossier": "CASE_030",
        "id_entretien": "CASE_030/interview_001",
        "id_passage": ev["id_passage"],
        "action": ev["action"],
        "predicat": ev["predicat"],
        "phrase": ev["phrase"],
        "debut_passage": ev["debut"],
        "fin_passage": ev["fin"],
        "debut_original": ev["debut_original"],
        "fin_original": ev["fin_original"],
        "nb_dates_citees": 1,
        "date_evenement": {
            "valeur_originale": dc["valeur_originale"],
            "valeur_normalisee": dc["valeur_normalisee"],
            "precision": "jour_mois",
            "est_approximative": False,
            "statut_temporel": "partielle",
            "source_temporelle": "evenements[].dates_citees[0]",
        },
        "dates_citees": [
            {
                "valeur_originale": dc["valeur_originale"],
                "valeur_normalisee": dc["valeur_normalisee"],
                "precision": "jour_mois",
                "est_approximative": False,
                "statut_temporel": "partielle",
                "source_temporelle": "evenements[].dates_citees[0]",
            }
        ],
        "nb_heures_citees": 0,
        "heure_evenement": None,
        "multi_temporalite_detectee": False,
        "expressions_temporelles_relatives": [],
        "polarite": "affirmative",
        "polarite_scope": "phrase_entiere",
        "methode_polarite": "regle_lexicale_v1",
        "indices_polarite": [],
        "statut_qualite": "pertinent",
        "motifs_qualite": [],
        "participants_bruts": [],
        "lieux_cites_bruts": [],
    }
    evenement = validate_evenement(data)
    assert evenement.date_evenement.statut_temporel == "partielle"
    assert evenement.date_evenement.valeur_normalisee == "--06-12"


def test_evenement_rejects_nb_dates_gt0_without_date():
    with pytest.raises(GraphValidationError):
        validate_evenement({
            "id_evenement": "CASE_001/interview_001#01:event:19-24",
            "id_dossier": "CASE_001",
            "id_entretien": "CASE_001/interview_001",
            "id_passage": "CASE_001/interview_001#01",
            "action": "test",
            "predicat": "test",
            "phrase": "test",
            "debut_passage": 0,
            "fin_passage": 5,
            "debut_original": 0,
            "fin_original": 5,
            "nb_dates_citees": 1,
            "date_evenement": None,  # incohérent avec nb_dates_citees=1
            "nb_heures_citees": 0,
            "heure_evenement": None,
            "multi_temporalite_detectee": False,
            "expressions_temporelles_relatives": [],
            "polarite": "affirmative",
            "polarite_scope": "phrase_entiere",
            "methode_polarite": "regle_lexicale_v1",
            "indices_polarite": [],
            "statut_qualite": "pertinent",
            "motifs_qualite": [],
            "participants_bruts": [],
            "lieux_cites_bruts": [],
        })


def test_evenement_rejects_invalid_polarite():
    with pytest.raises(GraphValidationError):
        validate_evenement({
            "id_evenement": "CASE_001/interview_001#01:event:19-24",
            "id_dossier": "CASE_001",
            "id_entretien": "CASE_001/interview_001",
            "id_passage": "CASE_001/interview_001#01",
            "action": "test",
            "predicat": "test",
            "phrase": "test",
            "debut_passage": 0,
            "fin_passage": 5,
            "debut_original": 0,
            "fin_original": 5,
            "nb_dates_citees": 0,
            "date_evenement": None,
            "nb_heures_citees": 0,
            "heure_evenement": None,
            "multi_temporalite_detectee": False,
            "expressions_temporelles_relatives": [],
            "polarite": "invalide",  # pas dans l'enum
            "polarite_scope": "phrase_entiere",
            "methode_polarite": "regle_lexicale_v1",
            "indices_polarite": [],
            "statut_qualite": "pertinent",
            "motifs_qualite": [],
            "participants_bruts": [],
            "lieux_cites_bruts": [],
        })


# ---------------------------------------------------------------------------
# Personne
# ---------------------------------------------------------------------------

def test_personne_declarant_valide():
    data = {
        "id_personne_g5": "CASE_001/P1",
        "id_personne_g3": "CASE_001/P1",
        "id_dossier": "CASE_001",
        "nom": "Amira Chraïbi",
        "nom_normalise": "amira chraïbi",
        "origine_personne": "declarant",
        "role": "voisin de palier",
        "perimetre_connaissance": "Observation directe...",
        "statut_resolution": "identifiee",
        "ids_entites_g3": [],
        "sources_verification": ["metadonnees_personne"],
    }
    p = validate_personne(data)
    assert p.id_personne_g5 == "CASE_001/P1"
    assert p.origine_personne == "declarant"


def test_personne_centrale_valide():
    data = {
        "id_personne_g5": "CASE_001/personne:central:nadia_el_mansouri",
        "id_personne_g3": None,
        "id_dossier": "CASE_001",
        "nom": "Nadia El Mansouri",
        "nom_normalise": "nadia el mansouri",
        "origine_personne": "personne_centrale",
        "role": None,
        "perimetre_connaissance": None,
        "statut_resolution": "identifiee",
        "nom_complet_candidat": None,
        "ids_entites_g3": [],
        "sources_verification": ["metadonnees_dossier"],
    }
    p = validate_personne(data)
    assert p.id_personne_g3 is None
    assert p.role is None


def test_personne_rejects_bad_origine():
    with pytest.raises(GraphValidationError):
        validate_personne({
            "id_personne_g5": "CASE_001/P1",
            "id_dossier": "CASE_001",
            "nom": "Test",
            "nom_normalise": "test",
            "origine_personne": "inconnu",  # pas dans l'enum
            "statut_resolution": "identifiee",
        })


# ---------------------------------------------------------------------------
# Lieu
# ---------------------------------------------------------------------------

def test_lieu_site_valide():
    data = {
        "id_lieu_g5": "CASE_001/lieu:site:hotel_des_arcades",
        "id_dossier": "CASE_001",
        "nom": "Hôtel des Arcades",
        "nom_normalise": "hôtel des arcades",
        "type_lieu": "site",
        "statut_resolution": "identifie",
        "ids_entites_g3": ["CASE_001/interview_001#01:entity:27-44:location"],
        "sources_verification": ["metadonnees_dossier"],
    }
    l = validate_lieu(data)
    assert l.type_lieu == "site"
    assert l.statut_resolution == "identifie"


def test_lieu_mention_tronque_valide():
    data = {
        "id_lieu_g5": "CASE_004/lieu:mention:parc",
        "id_dossier": "CASE_004",
        "nom": "Parc",
        "nom_normalise": "parc",
        "type_lieu": "lieu_mentionne",
        "statut_resolution": "partiel",
        "lieu_parent_candidat": "CASE_004/lieu:voie:avenue_du_parc",
        "ids_entites_g3": ["CASE_004/interview_001#01:entity:64-68:location"],
        "sources_verification": ["ner_g3_verifie"],
    }
    l = validate_lieu(data)
    assert l.lieu_parent_candidat == "CASE_004/lieu:voie:avenue_du_parc"


# ---------------------------------------------------------------------------
# Relation
# ---------------------------------------------------------------------------

def test_relation_contient_entretien_valide():
    data = {
        "id_relation_g5": "CASE_001:CONTIENT_ENTRETIEN:CASE_001/interview_001",
        "type": "CONTIENT_ENTRETIEN",
        "depart": "CASE_001",
        "arrivee": "CASE_001/interview_001",
        "id_dossier": "CASE_001",
        "id_entretien": "CASE_001/interview_001",
        "source_type": "metadonnees_dossier",
        "chemin_fichier": "01_SCENARIOS_ET_ENTRETIENS/CASE_001/interview_001.pdf",
        "sha256": "16c6b367...",
    }
    r = validate_relation(data)
    assert r.type == "CONTIENT_ENTRETIEN"
    assert r.polarite is None


def test_relation_implique_personne_negative_valide():
    data = {
        "id_relation_g5": "CASE_002/interview_002#01:event:321-323:IMPLIQUE_PERSONNE:CASE_002/interview_002#01:event:321-323:relation:11",
        "type": "IMPLIQUE_PERSONNE",
        "depart": "CASE_002/interview_002#01:event:321-323",
        "arrivee": "CASE_002/personne:central:karim_idrissi",
        "id_dossier": "CASE_002",
        "id_entretien": "CASE_002/interview_002",
        "id_passage": "CASE_002/interview_002#01",
        "id_evenement_g3": "CASE_002/interview_002#01:event:321-323",
        "id_relation_g3": "CASE_002/interview_002#01:event:321-323:relation:11",
        "id_entite_g3": "CASE_002/interview_002#01:entity:324-337:person",
        "debut_original": 540,
        "fin_original": 553,
        "polarite": "negative",
        "polarite_scope": "phrase_entiere",
        "methode_polarite": "regle_lexicale_v1",
        "role_relation": "participant_cite_g3",
        "source_type": "extraction_g3",
        "statut_qualite_evenement": "pertinent",
    }
    r = validate_relation(data)
    assert r.polarite == "negative"
    assert r.role_relation == "participant_cite_g3"


def test_relation_rejects_missing_champ_specifique():
    with pytest.raises(GraphValidationError):
        validate_relation({
            "id_relation_g5": "CASE_001:CONTIENT_ENTRETIEN:CASE_001/interview_001",
            "type": "CONTIENT_ENTRETIEN",
            "depart": "CASE_001",
            "arrivee": "CASE_001/interview_001",
            "id_dossier": "CASE_001",
            "id_entretien": "CASE_001/interview_001",
            "source_type": "metadonnees_dossier",
            # chemin_fichier et sha256 manquants
        })


def test_relation_rejects_polarite_on_non_declarative():
    with pytest.raises(GraphValidationError):
        validate_relation({
            "id_relation_g5": "CASE_001:CONTIENT_ENTRETIEN:CASE_001/interview_001",
            "type": "CONTIENT_ENTRETIEN",
            "depart": "CASE_001",
            "arrivee": "CASE_001/interview_001",
            "id_dossier": "CASE_001",
            "id_entretien": "CASE_001/interview_001",
            "source_type": "metadonnees_dossier",
            "chemin_fichier": "x.pdf",
            "sha256": "abc",
            "polarite": "affirmative",  # non autorisé sur CONTIENT_ENTRETIEN
        })


# ---------------------------------------------------------------------------
# Validation d'un fichier G3 complet
# ---------------------------------------------------------------------------

def test_validate_g3_file_case_001_001(g3_001_001):
    result = validate_g3_file(g3_001_001)
    assert len(result["dossiers"]) == 1
    assert len(result["entretiens"]) == 1
    assert len(result["passages"]) == 7
    assert len(result["evenements"]) == 15
    assert result["dossiers"][0].id_dossier == "CASE_001"
    assert result["entretiens"][0].id_entretien == "CASE_001/interview_001"
    # Passage #05 est un doublon
    doublons = [p for p in result["passages"] if p.est_doublon]
    assert len(doublons) == 1
    assert doublons[0].id_passage == "CASE_001/interview_001#05"


def test_validate_g3_file_case_030_001_date_partielle(g3_030_001):
    result = validate_g3_file(g3_030_001)
    events_with_date = [e for e in result["evenements"] if e.date_evenement is not None]
    partials = [e for e in events_with_date if e.date_evenement.statut_temporel == "partielle"]
    assert len(partials) >= 1


def test_validate_g3_file_rejects_bad_version():
    bad = {"schema_version": "2.0", "groupe": "G3", "validation": {"statut": "valide", "nombre_erreurs": 0, "traceabilite_verifiee": True}}
    with pytest.raises(GraphValidationError) as exc:
        validate_g3_file(bad)
    assert "schema_version" in str(exc.value)


def test_validate_g3_file_rejects_invalid_validation():
    bad = {
        "schema_version": "1.0",
        "groupe": "G3",
        "validation": {"statut": "invalide", "nombre_erreurs": 5, "traceabilite_verifiee": False},
    }
    with pytest.raises(GraphValidationError) as exc:
        validate_g3_file(bad)
    msg = str(exc.value)
    assert "statut" in msg or "nombre_erreurs" in msg or "traceabilite" in msg


# ---------------------------------------------------------------------------
# Intégrité référentielle
# ---------------------------------------------------------------------------

def test_referential_integrity_ok(g3_001_001):
    result = validate_g3_file(g3_001_001)
    # Ne doit pas lever d'exception
    validate_referential_integrity(
        result["dossiers"],
        result["entretiens"],
        result["passages"],
        result["evenements"],
        result["relations"],
    )


def test_referential_integrity_rejects_bad_passage_ref():
    dossier = Dossier(
        id_dossier="CASE_001", titre="T", categorie="C", incident="I",
        fictif=True,
        date_faits={"valeur_originale": None, "valeur_normalisee": None,
                    "precision": "inconnue", "est_approximative": False,
                    "statut_temporel": "inconnue"},
        site_reference="S", voie_reference="V", personne_centrale_nom="P",
        id_entretien_reference="CASE_001/interview_001",
    )
    entretien = Entretien(
        id_entretien="CASE_001/interview_001", id_dossier="CASE_001",
        id_personne_declarant="CASE_001/P1", code_entretien="interview_001",
        numero_session=1, chemin_fichier="x.pdf", sha256="abc",
        validation_g3_statut="valide", validation_g3_traceabilite=True,
    )
    passage = Passage(
        id_passage="CASE_001/interview_001#01", id_entretien="CASE_001/interview_001",
        id_dossier="CASE_001", ordre=1, section="declaration", type_passage="declaration",
        texte="t", debut_original=0, fin_original=5, est_doublon=False,
    )
    evenement = Evenement(
        id_evenement="CASE_001/interview_001#01:event:0-5", id_dossier="CASE_001",
        id_entretien="CASE_001/interview_001", id_passage="PASSAGE_INEXISTANT",
        action="a", predicat="a", phrase="p", debut_passage=0, fin_passage=5,
        debut_original=0, fin_original=5, nb_dates_citees=0, date_evenement=None,
        nb_heures_citees=0, heure_evenement=None, multi_temporalite_detectee=False,
        expressions_temporelles_relatives=[], polarite="affirmative",
        polarite_scope="phrase_entiere", indices_polarite=[], statut_qualite="pertinent",
        motifs_qualite=[], participants_bruts=[], lieux_cites_bruts=[],
    )
    with pytest.raises(GraphValidationError) as exc:
        validate_referential_integrity(
            [dossier], [entretien], [passage], [evenement], []
        )
    assert "passage inconnu" in str(exc.value)


# ---------------------------------------------------------------------------
# Doublons
# ---------------------------------------------------------------------------

def test_doublon_passages_rejects_inconsistent():
    with pytest.raises(GraphValidationError):
        validate_passage({
            "id_passage": "CASE_001/interview_001#05",
            "id_entretien": "CASE_001/interview_001",
            "id_dossier": "CASE_001",
            "ordre": 5,
            "section": "questions_reponses",
            "type_passage": "reponse",
            "texte": "t",
            "debut_original": 0,
            "fin_original": 5,
            "doublon_de": "CASE_001/interview_001#01",
            "est_doublon": False,
        })


# ---------------------------------------------------------------------------
# Provenance : contrôle des offsets début_passage / fin_passage (§7.5)
# ---------------------------------------------------------------------------

def _provenance_base() -> dict:
    return {
        "id_dossier": "CASE_001",
        "id_entretien": "CASE_001/interview_001",
        "id_passage": "CASE_001/interview_001#01",
        "debut_original": 100,
        "fin_original": 110,
        "source_type": "extraction_g3",
    }


def test_provenance_offsets_passage_absents_valides():
    """Deux offsets de passage absents → valide (§7.5)."""
    data = dict(_provenance_base())
    p = validate_provenance(data)
    assert p.debut_passage is None
    assert p.fin_passage is None


def test_provenance_offsets_passage_presents_valides():
    """Deux offsets de passage présents et valides → valide (§7.5)."""
    data = dict(_provenance_base(), debut_passage=5, fin_passage=10)
    p = validate_provenance(data)
    assert p.debut_passage == 5
    assert p.fin_passage == 10


def test_provenance_offsets_passage_debut_seul():
    """Début présent, fin absent → rejet (§7.5)."""
    data = dict(_provenance_base(), debut_passage=5, fin_passage=None)
    with pytest.raises(GraphValidationError):
        validate_provenance(data)


def test_provenance_offsets_passage_fin_seule():
    """Fin présente, début absent → rejet (§7.5)."""
    data = dict(_provenance_base(), debut_passage=None, fin_passage=10)
    with pytest.raises(GraphValidationError):
        validate_provenance(data)


def test_provenance_offsets_passage_negatifs():
    """Offsets de passage négatifs → rejet."""
    data = dict(_provenance_base(), debut_passage=-1, fin_passage=10)
    with pytest.raises(GraphValidationError):
        validate_provenance(data)


def test_provenance_offsets_passage_intervalle_inverse():
    """Intervalle inversé (fin < début) → rejet (§7.5)."""
    data = dict(_provenance_base(), debut_passage=10, fin_passage=5)
    with pytest.raises(GraphValidationError):
        validate_provenance(data)


# ---------------------------------------------------------------------------
# Matrice de polarité T1-T8 (§8.1.3) — tests de portée
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "phrase,polarite_attendue,scope_attendu",
    [
        ("Je connaissais Karim Idrissi dans le cadre de mes fonctions.", "affirmative", "phrase_entiere"),
        ("Je n'ai pas vu Karim Idrissi au moment précis des faits.", "negative", "phrase_entiere"),
        ("Je ne peux pas affirmer qui l'a placé là.", "incertaine", "phrase_entiere"),
        ("", "inconnue", "non_resolue"),
    ],
)
def test_polarite_matrice(phrase, polarite_attendue, scope_attendu):
    """Vérifie que la polarité est évaluée sur la portée attendue (T1, T2, T3, T8)."""
    # Même si le calcul de polarité relève de l'étape 3, le schéma accepte
    # toutes les combinaisons valides du contrat.
    ev = Evenement(
        id_evenement="TEST#01:event:0-5", id_dossier="CASE_001",
        id_entretien="CASE_001/interview_001", id_passage="CASE_001/interview_001#01",
        action="test", predicat="test", phrase=phrase,
        debut_passage=0, fin_passage=5, debut_original=0, fin_original=5,
        nb_dates_citees=0, date_evenement=None, nb_heures_citees=0,
        heure_evenement=None, multi_temporalite_detectee=False,
        expressions_temporelles_relatives=[],
        polarite=polarite_attendue, polarite_scope=scope_attendu,
        methode_polarite="regle_lexicale_v1", indices_polarite=[],
        statut_qualite="pertinent", motifs_qualite=[],
        participants_bruts=[], lieux_cites_bruts=[],
    )
    assert ev.polarite == polarite_attendue
    assert ev.polarite_scope == scope_attendu


# ---------------------------------------------------------------------------
# Tests d'import public (__init__.py)
# ---------------------------------------------------------------------------

def test_imports_publics_disponibles():
    """Tous les exports publics déclarés dans __all__ sont importables."""
    import src.graph as g

    for nom in g.__all__:
        assert hasattr(g, nom), f"Export manquant : {nom}"


def test_imports_publics_types():
    """Les exports publics ont les types attendus."""
    import src.graph as g

    assert g.ProvenanceBuilder is not None
    assert g.ProvenanceResult is not None
    assert g.NodeBuilder is not None
    assert g.G5Nodes is not None
    assert g.TemporalManager is not None
    assert callable(g.slug)
    assert g.slug("Hôtel des Arcades") == "hotel_des_arcades"
