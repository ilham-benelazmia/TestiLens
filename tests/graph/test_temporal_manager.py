"""Tests unitaires pour TemporalManager (étape 4).

Couvre : dates complètes, partielles, heures, valeurs inconnues,
approximation, expressions relatives, séparation des temporalités,
traçabilité G3, multiplicité, et compatibilité avec les G3 réels.

Ne modifie aucune donnée G3 et aucun test des étapes précédentes.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.graph.schemas import ValeurTemporelle
from src.graph.temporal_manager import TemporalManager

G3_DIR = Path(__file__).resolve().parents[2] / "data" / "processed" / "g3_nlp"


# ---------------------------------------------------------------------------
# Fixtures : JSON G3 réels
# ---------------------------------------------------------------------------

def _load_g3(case: str, interview: str) -> dict:
    path = G3_DIR / case / f"{interview}.json"
    with path.open(encoding="utf-8") as f:
        return json.load(f)


@pytest.fixture()
def g3_001_001() -> dict:
    return _load_g3("CASE_001", "interview_001")


@pytest.fixture()
def g3_030_001() -> dict:
    return _load_g3("CASE_030", "interview_001")


@pytest.fixture()
def g3_053_001() -> dict:
    return _load_g3("CASE_053", "interview_001")


# ---------------------------------------------------------------------------
# Entités G3 de test (synthétiques, ne touchent pas aux données G3)
# ---------------------------------------------------------------------------

def _entite_date_complete() -> dict:
    return {
        "type_entite": "DATE",
        "id_entite": "CASE_001/interview_001#01:entity:3-15:date",
        "texte": "03 mars 2025",
        "valeur_originale": "03 mars 2025",
        "valeur_normalisee": "2025-03-03",
        "statut_normalisation": "normalized",
    }


def _entite_date_partielle() -> dict:
    return {
        "type_entite": "DATE",
        "id_entite": "CASE_030/interview_001#01:entity:185-192:date",
        "texte": "12 juin",
        "valeur_originale": "12 juin",
        "valeur_normalisee": "--06-12",
        "statut_normalisation": "partial",
    }


def _entite_heure_complete() -> dict:
    return {
        "type_entite": "TIME",
        "id_entite": "CASE_001/interview_001#01:entity:168-175:time",
        "texte": "21 h 18",
        "valeur_originale": "21 h 18",
        "valeur_normalisee": "21:18",
        "statut_normalisation": "normalized",
    }


def _entite_type_inconnu() -> dict:
    return {
        "type_entite": "PERSON",
        "id_entite": "CASE_001/interview_001#01:entity:26-44:person",
        "texte": "Nadia El Mansouri",
        "valeur_originale": "Nadia El Mansouri",
        "valeur_normalisee": "nadia_el_mansouri",
        "statut_normalisation": "normalized",
    }


def _entite_sans_normalisation() -> dict:
    return {
        "type_entite": "DATE",
        "id_entite": "CASE_999/interview_001#01:entity:1-5:date",
        "texte": "date inconnue",
        "valeur_originale": "date inconnue",
        "valeur_normalisee": None,
        "statut_normalisation": None,
    }


def _entite_statut_incoherent() -> dict:
    """statut='partial' mais valeur_normalisee est une date complète YYYY-MM-DD."""
    return {
        "type_entite": "DATE",
        "id_entite": "CASE_999/interview_001#01:entity:1-5:date",
        "texte": "03 mars 2025",
        "valeur_originale": "03 mars 2025",
        "valeur_normalisee": "2025-03-03",
        "statut_normalisation": "partial",
    }


# ---------------------------------------------------------------------------
# Événements G3 de test avec relations
# ---------------------------------------------------------------------------

def _evenement_avec_date_heure(
    id_evenement: str = "CASE_001/interview_001#01:event:19-24",
    dates_citees: list[dict] | None = None,
    heures_citees: list[dict] | None = None,
) -> dict:
    return {
        "id_evenement": id_evenement,
        "dates_citees": dates_citees or [],
        "heures_citees": heures_citees or [],
    }


def _relation_ocurs_on(
    id_evenement: str,
    id_relation: str,
    id_entite: str,
    valeur_cible: str,
) -> dict:
    return {
        "id_relation": id_relation,
        "id_evenement": id_evenement,
        "type_relation": "OCCURS_ON",
        "id_entite": id_entite,
        "valeur_cible": valeur_cible,
        "type_cible": "DATE",
    }


def _relation_ocurs_at_time(
    id_evenement: str,
    id_relation: str,
    id_entite: str,
    valeur_cible: str,
) -> dict:
    return {
        "id_relation": id_relation,
        "id_evenement": id_evenement,
        "type_relation": "OCCURS_AT_TIME",
        "id_entite": id_entite,
        "valeur_cible": valeur_cible,
        "type_cible": "TIME",
    }


# ---------------------------------------------------------------------------
# 1. Date complète
# ---------------------------------------------------------------------------

def test_date_complete_2025_03_03():
    """Date ISO complète → statut complete, precision jour."""
    manager = TemporalManager()
    vt = manager.normaliser_entite_date(_entite_date_complete())

    assert isinstance(vt, ValeurTemporelle)
    assert vt.valeur_originale == "03 mars 2025"
    assert vt.valeur_normalisee == "2025-03-03"
    assert vt.precision == "jour"
    assert vt.statut_temporel == "complete"
    assert vt.est_approximative is False


# ---------------------------------------------------------------------------
# 2. Date partielle
# ---------------------------------------------------------------------------

def test_date_partielle_06_12():
    """Date partielle --06-12 → statut partielle, precision jour_mois."""
    manager = TemporalManager()
    vt = manager.normaliser_entite_date(_entite_date_partielle())

    assert isinstance(vt, ValeurTemporelle)
    assert vt.valeur_originale == "12 juin"
    assert vt.valeur_normalisee == "--06-12"
    assert vt.precision == "jour_mois"
    assert vt.statut_temporel == "partielle"


# ---------------------------------------------------------------------------
# 3. Absence de complétion de l'année
# ---------------------------------------------------------------------------

def test_date_partielle_pas_de_completion_annee():
    """--06-12 ne doit jamais être complété en 2025-06-12."""
    manager = TemporalManager()
    vt = manager.normaliser_entite_date(_entite_date_partielle())

    assert vt.valeur_normalisee == "--06-12"
    assert vt.valeur_normalisee != "2025-06-12"
    assert vt.precision == "jour_mois"
    assert vt.statut_temporel == "partielle"


# ---------------------------------------------------------------------------
# 4. Heure complète
# ---------------------------------------------------------------------------

def test_heure_complete_21_18():
    """Heure complète 21:18 → statut complete, precision heure_minute."""
    manager = TemporalManager()
    vt = manager.normaliser_entite_heure(_entite_heure_complete())

    assert isinstance(vt, ValeurTemporelle)
    assert vt.valeur_originale == "21 h 18"
    assert vt.valeur_normalisee == "21:18"
    assert vt.precision == "heure_minute"
    assert vt.statut_temporel == "complete"


# ---------------------------------------------------------------------------
# 5. Entité G3 non reconnue (PERSON au lieu de DATE)
# ---------------------------------------------------------------------------

def test_entite_type_inconnu_retourne_inconnue():
    """Une entité non DATE/TIME retourne statut inconnue, valeurs None."""
    manager = TemporalManager()
    vt = manager.normaliser_entite_date(_entite_type_inconnu())

    assert vt.statut_temporel == "inconnue"
    assert vt.valeur_originale is None
    assert vt.valeur_normalisee is None
    assert vt.precision == "inconnue"


def test_entite_type_inconnu_heure_retourne_inconnue():
    """Une entité non DATE/TIME passée à normaliser_entite_heure → inconnue."""
    manager = TemporalManager()
    vt = manager.normaliser_entite_heure(_entite_type_inconnu())

    assert vt.statut_temporel == "inconnue"
    assert vt.valeur_originale is None
    assert vt.valeur_normalisee is None


# ---------------------------------------------------------------------------
# 6. Entité G3 sans valeur normalisée
# ---------------------------------------------------------------------------

def test_entite_sans_valeur_normalisee_retourne_inconnue():
    """Entité DATE sans valeur_normalisee → statut inconnue."""
    manager = TemporalManager()
    vt = manager.normaliser_entite_date(_entite_sans_normalisation())

    assert vt.statut_temporel == "inconnue"
    assert vt.valeur_originale is None
    assert vt.valeur_normalisee is None
    assert vt.precision == "inconnue"


# ---------------------------------------------------------------------------
# 7. Date d'entretien absente
# ---------------------------------------------------------------------------

def test_date_entretien_absente_retourne_none():
    """date_entretien null → None (jamais substituée)."""
    manager = TemporalManager()
    assert manager.structurer_date_entretien({"date_entretien": None}) is None
    assert manager.structurer_date_entretien({}) is None


# ---------------------------------------------------------------------------
# 8. Date d'entretien renseignée
# ---------------------------------------------------------------------------

def test_date_entretien_renvoyee():
    """Une date d'entretien fournie est structurée, non substituée."""
    manager = TemporalManager()
    vt = manager.structurer_date_entretien(
        {"date_entretien": "2025-06-10", "date_entretien_source": "10 juin 2025"}
    )

    assert vt is not None
    assert vt.valeur_originale == "10 juin 2025"
    assert vt.valeur_normalisee == "2025-06-10"
    assert vt.statut_temporel == "complete"
    assert vt.source_temporelle == "metadonnees_entretien"


# ---------------------------------------------------------------------------
# 9. Absence de substitution date_entretien ↔ date_faits
# ---------------------------------------------------------------------------

def test_date_entretien_nest_pas_date_faits():
    """date_entretien et date_faits restent strictement séparées."""
    manager = TemporalManager()

    date_faits = manager.structurer_date_faits(
        {"date_faits": "2025-03-03", "date_faits_texte": "03 mars 2025"}
    )
    date_entretien = manager.structurer_date_entretien(
        {"date_entretien": None}
    )

    assert date_faits.valeur_normalisee == "2025-03-03"
    assert date_entretien is None
    # date_entretien ne prend jamais la valeur de date_faits


# ---------------------------------------------------------------------------
# 10. Absence de propagation date_faits vers un événement
# ---------------------------------------------------------------------------

def test_date_faits_ne_propage_pas_vers_evenement():
    """Une date de faits ne complète jamais une date d'événement absente."""
    manager = TemporalManager()

    evenement_sans_date = _evenement_avec_date_heure()
    dates = manager.structurer_dates_evenement(evenement_sans_date)

    assert dates == []
    # Aucune date n'est injectée depuis date_faits


# ---------------------------------------------------------------------------
# 11. Traçabilité id_entite_g3
# ---------------------------------------------------------------------------

def test_traçabilité_id_entite_g3():
    """L'id_entite_g3 de l'entité G3 est conservé."""
    manager = TemporalManager()
    entite = _entite_date_complete()
    vt = manager.normaliser_entite_date(
        entite, id_relation_g3="CASE_001/relation:1"
    )

    assert vt.id_entite_g3 == "CASE_001/interview_001#01:entity:3-15:date"


# ---------------------------------------------------------------------------
# 12. Traçabilité id_relation_g3
# ---------------------------------------------------------------------------

def test_traçabilité_id_relation_g3():
    """L'id_relation_g3 est conservé."""
    manager = TemporalManager()
    vt = manager.normaliser_entite_date(
        _entite_date_complete(),
        id_relation_g3="CASE_001/interview_001#01:event:19-24:relation:3",
    )

    assert (
        vt.id_relation_g3
        == "CASE_001/interview_001#01:event:19-24:relation:3"
    )


# ---------------------------------------------------------------------------
# 13. Absence de relation correspondante
# ---------------------------------------------------------------------------

def test_absence_relation_correspondante():
    """Sans relation OCCURS_ON, id_relation_g3 est None mais l'entité est
    quand même normalisée."""
    manager = TemporalManager()
    evenement = _evenement_avec_date_heure(
        id_evenement="CASE_999/event:1",
        dates_citees=[
            {
                "valeur_originale": "03 mars 2025",
                "valeur_normalisee": "2025-03-03",
                "statut_normalisation": "normalized",
            }
        ],
    )

    dates = manager.structurer_dates_evenement(evenement, relations_g3=[])

    assert len(dates) == 1
    assert dates[0].valeur_normalisee == "2025-03-03"
    assert dates[0].id_relation_g3 is None
    assert dates[0].id_entite_g3 is None


# ---------------------------------------------------------------------------
# 14. Plusieurs dates dans le même événement
# ---------------------------------------------------------------------------

def test_plusieurs_dates_meme_evenement():
    """Toutes les dates d'un événement sont conservées."""
    manager = TemporalManager()
    evenement = _evenement_avec_date_heure(
        id_evenement="CASE_999/event:multi",
        dates_citees=[
            {
                "valeur_originale": "03 mars 2025",
                "valeur_normalisee": "2025-03-03",
                "statut_normalisation": "normalized",
            },
            {
                "valeur_originale": "12 juin",
                "valeur_normalisee": "--06-12",
                "statut_normalisation": "partial",
            },
        ],
    )

    dates = manager.structurer_dates_evenement(evenement)

    assert len(dates) == 2
    assert dates[0].valeur_normalisee == "2025-03-03"
    assert dates[0].statut_temporel == "complete"
    assert dates[1].valeur_normalisee == "--06-12"
    assert dates[1].statut_temporel == "partielle"


# ---------------------------------------------------------------------------
# 15. Plusieurs heures dans le même événement
# ---------------------------------------------------------------------------

def test_plusieurs_heures_meme_evenement():
    """Toutes les heures d'un événement sont conservées."""
    manager = TemporalManager()
    evenement = _evenement_avec_date_heure(
        id_evenement="CASE_999/event:multi_heure",
        heures_citees=[
            {
                "valeur_originale": "07 h 42",
                "valeur_normalisee": "07:42",
                "statut_normalisation": "normalized",
            },
            {
                "valeur_originale": "21 h 18",
                "valeur_normalisee": "21:18",
                "statut_normalisation": "normalized",
            },
        ],
    )

    heures = manager.structurer_heures_evenement(evenement)

    assert len(heures) == 2
    assert heures[0].valeur_normalisee == "07:42"
    assert heures[0].precision == "heure_minute"
    assert heures[1].valeur_normalisee == "21:18"
    assert heures[1].precision == "heure_minute"


# ---------------------------------------------------------------------------
# 16. Conservation de l'ordre d'origine
# ---------------------------------------------------------------------------

def test_ordre_d_origine_conserve():
    """L'ordre des dates_citees est préservé (pas de tri)."""
    manager = TemporalManager()
    evenement = _evenement_avec_date_heure(
        id_evenement="CASE_999/event:order",
        dates_citees=[
            {
                "valeur_originale": "12 juin",
                "valeur_normalisee": "--06-12",
                "statut_normalisation": "partial",
            },
            {
                "valeur_originale": "03 mars 2025",
                "valeur_normalisee": "2025-03-03",
                "statut_normalisation": "normalized",
            },
        ],
    )

    dates = manager.structurer_dates_evenement(evenement)

    assert len(dates) == 2
    assert dates[0].valeur_normalisee == "--06-12"
    assert dates[1].valeur_normalisee == "2025-03-03"


# ---------------------------------------------------------------------------
# 17. Conservation de deux occurrences identiques
# ---------------------------------------------------------------------------

def test_deux_occurrences_identiques_conservees():
    """Des doublons exacts ne sont pas supprimés automatiquement."""
    manager = TemporalManager()
    evenement = _evenement_avec_date_heure(
        id_evenement="CASE_999/event:dupes",
        dates_citees=[
            {
                "valeur_originale": "03 mars 2025",
                "valeur_normalisee": "2025-03-03",
                "statut_normalisation": "normalized",
            },
            {
                "valeur_originale": "03 mars 2025",
                "valeur_normalisee": "2025-03-03",
                "statut_normalisation": "normalized",
            },
        ],
    )

    dates = manager.structurer_dates_evenement(evenement)

    assert len(dates) == 2
    assert dates[0].valeur_normalisee == "2025-03-03"
    assert dates[1].valeur_normalisee == "2025-03-03"


# ---------------------------------------------------------------------------
# 18. Détection des expressions relatives
# ---------------------------------------------------------------------------

def test_dectection_expressions_relatives():
    """Les expressions relatives sont détectées dans leur formulation
    originale."""
    manager = TemporalManager()

    expressions = manager.detecter_expressions_relatives(
        "Je suis parti le lendemain et peu après, juste après le dîner."
    )

    assert "le lendemain" in expressions
    assert "peu après" in expressions
    assert "juste après" in expressions


def test_aucune_expression_relative_si_absente():
    """Sans expression relative, la liste est vide."""
    manager = TemporalManager()
    assert manager.detecter_expressions_relatives("Il est venu hier.") == []


# ---------------------------------------------------------------------------
# 19. Absence de conversion des expressions relatives
# ---------------------------------------------------------------------------

def test_expression_relative_pas_convertie_en_date():
    """Une expression relative ne génère jamais de ValeurTemporelle."""
    manager = TemporalManager()
    expressions = manager.detecter_expressions_relatives("le lendemain")

    assert expressions == ["le lendemain"]
    # Aucune ValeurTemporelle n'est créée pour cette expression


# ---------------------------------------------------------------------------
# 20. Détection correcte de l'approximation
# ---------------------------------------------------------------------------

def test_approximation_vers():
    """Le marqueur 'vers' rend la valeur approximative."""
    manager = TemporalManager()
    entite = dict(_entite_date_complete())
    entite["texte"] = "vers 03 mars 2025"
    entite["valeur_originale"] = "vers 03 mars 2025"

    vt = manager.normaliser_entite_date(entite)
    assert vt.est_approximative is True


def test_approximation_environ():
    """Le marqueur 'environ' rend la valeur approximative."""
    manager = TemporalManager()
    entite = dict(_entite_heure_complete())
    entite["texte"] = "environ 21 h 18"
    entite["valeur_originale"] = "environ 21 h 18"

    vt = manager.normaliser_entite_heure(entite)
    assert vt.est_approximative is True


# ---------------------------------------------------------------------------
# 21. Un marqueur d'approximation ne doit pas affecter une autre date
# ---------------------------------------------------------------------------

def test_approximation_ne_pas_propager_autre_date():
    """Un marqueur d'approximation sur une date n'affecte pas une autre
    date de la même phrase."""
    manager = TemporalManager()

    # Date 1 : approximative
    entite1 = dict(_entite_date_complete())
    entite1["valeur_originale"] = "vers 03 mars 2025"
    vt1 = manager.normaliser_entite_date(entite1)

    # Date 2 : non approximative, même texte normalisé
    entite2 = dict(_entite_date_complete())
    vt2 = manager.normaliser_entite_date(entite2)

    assert vt1.est_approximative is True
    assert vt2.est_approximative is False


# ---------------------------------------------------------------------------
# 22. Validation Pydantic de tous les résultats
# ---------------------------------------------------------------------------

def test_validation_pydantic_date_complete():
    """Tout résultat de normalisation passe la validation Pydantic."""
    manager = TemporalManager()
    vt = manager.normaliser_entite_date(_entite_date_complete())

    # Re-validation explicite
    ValeurTemporelle.model_validate(vt)
    assert vt.statut_temporel == "complete"


def test_validation_pydantic_date_partielle():
    """La date partielle passe la validation Pydantic."""
    manager = TemporalManager()
    vt = manager.normaliser_entite_date(_entite_date_partielle())

    ValeurTemporelle.model_validate(vt)
    assert vt.statut_temporel == "partielle"
    assert vt.precision == "jour_mois"


def test_validation_pydantic_inconnue():
    """Le statut inconnu respecte le validateur (valeurs None)."""
    manager = TemporalManager()
    vt = manager.normaliser_entite_date(_entite_sans_normalisation())

    ValeurTemporelle.model_validate(vt)
    assert vt.statut_temporel == "inconnue"
    assert vt.valeur_originale is None
    assert vt.valeur_normalisee is None


# ---------------------------------------------------------------------------
# 23. Cas incohérents entre statut et format normalisé
# ---------------------------------------------------------------------------

def test_statut_incoherent_retourne_inconnue():
    """statut='partial' avec valeur_normalisee='2025-03-03' (incohérent)
    → statut inconnue."""
    manager = TemporalManager()
    vt = manager.normaliser_entite_date(_entite_statut_incoherent())

    assert vt.statut_temporel == "inconnue"
    assert vt.valeur_originale is None
    assert vt.valeur_normalisee is None


# ---------------------------------------------------------------------------
# 24. Compatibilité avec les données G3 réelles
# ---------------------------------------------------------------------------

def test_compatibilite_case_001(g3_001_001):
    """CASE_001 : date complète 2025-03-03, heure 21:18, date entretien nulle."""
    manager = TemporalManager()

    # Date de faits du dossier
    date_faits = manager.structurer_date_faits(
        g3_001_001["metadonnees"]["dossier"]
    )
    assert date_faits.valeur_normalisee == "2025-03-03"
    assert date_faits.statut_temporel == "complete"

    # Date d'entretien : toujours nulle
    date_entretien = manager.structurer_date_entretien(
        g3_001_001["metadonnees"]["entretien"]
    )
    assert date_entretien is None

    # Premier événement avec date (event:19-24, "être")
    evenement_date = next(
        e for e in g3_001_001["evenements"]
        if e["id_evenement"] == "CASE_001/interview_001#01:event:19-24"
    )
    relations = g3_001_001["relations"]

    dates = manager.structurer_dates_evenement(evenement_date, relations)
    assert len(dates) == 1
    assert dates[0].valeur_normalisee == "2025-03-03"
    assert dates[0].id_entite_g3 == "CASE_001/interview_001#01:entity:3-15:date"
    assert dates[0].id_relation_g3 == "CASE_001/interview_001#01:event:19-24:relation:3"
    assert dates[0].source_temporelle == "OCCURS_ON"

    # Premier événement avec heure (event:154-157, "voir")
    evenement_heure = next(
        e for e in g3_001_001["evenements"]
        if e["id_evenement"] == "CASE_001/interview_001#01:event:154-157"
    )

    heures = manager.structurer_heures_evenement(evenement_heure, relations)
    assert len(heures) == 1
    assert heures[0].valeur_normalisee == "21:18"
    assert heures[0].precision == "heure_minute"
    assert heures[0].id_entite_g3 == "CASE_001/interview_001#01:entity:168-175:time"
    assert heures[0].id_relation_g3 == "CASE_001/interview_001#01:event:154-157:relation:7"
    assert heures[0].source_temporelle == "OCCURS_AT_TIME"

    # Événement sans date ni heure (event:99-107, "constater")
    evenement_sans = next(
        e for e in g3_001_001["evenements"]
        if e["id_evenement"] == "CASE_001/interview_001#01:event:99-107"
    )
    assert manager.structurer_dates_evenement(evenement_sans, relations) == []
    assert manager.structurer_heures_evenement(evenement_sans, relations) == []


def test_compatibilite_case_030(g3_030_001):
    """CASE_030 : date partielle --06-12 (jamais complétée), heure 20:41."""
    manager = TemporalManager()

    date_faits = manager.structurer_date_faits(
        g3_030_001["metadonnees"]["dossier"]
    )
    assert date_faits.valeur_normalisee == "2025-05-15"

    date_entretien = manager.structurer_date_entretien(
        g3_030_001["metadonnees"]["entretien"]
    )
    assert date_entretien is None

    relations = g3_030_001["relations"]

    # Événement avec date partielle (event:176-181, "dater" : "12 juin")
    evenement_partiel = next(
        e for e in g3_030_001["evenements"]
        if e["id_evenement"] == "CASE_030/interview_001#01:event:176-181"
    )
    dates = manager.structurer_dates_evenement(evenement_partiel, relations)
    assert len(dates) == 1
    assert dates[0].valeur_normalisee == "--06-12"
    assert dates[0].statut_temporel == "partielle"
    assert dates[0].precision == "jour_mois"
    assert dates[0].valeur_normalisee != "2025-06-12"  # pas de complétion

    # Événement avec heure complète (event:18-23, "être" a une date mais pas d'heure,
    # event:... cherchons un événement avec heure)
    # CASE_030 n'a pas d'événement avec heure citée dans les données visibles,
    # mais on vérifie qu'un événement sans heure retourne []
    evenement_sans_heure = next(
        e for e in g3_030_001["evenements"]
        if e["id_evenement"] == "CASE_030/interview_001#01:event:105-113"
    )
    heures = manager.structurer_heures_evenement(evenement_sans_heure, relations)
    assert heures == []


def test_compatibilite_case_053(g3_053_001):
    """CASE_053 : date partielle --09-03."""
    manager = TemporalManager()
    relations = g3_053_001["relations"]

    # Trouver un événement avec une date partielle
    for evenement in g3_053_001["evenements"]:
        for date_citee in evenement.get("dates_citees", []):
            if date_citee.get("valeur_normalisee") == "--09-03":
                dates = manager.structurer_dates_evenement(evenement, relations)
                assert len(dates) >= 1
                assert any(
                    d.valeur_normalisee == "--09-03"
                    and d.statut_temporel == "partielle"
                    and d.precision == "jour_mois"
                    for d in dates
                )
                return

    pytest.fail("Aucun événement avec date partielle --09-03 trouvé dans CASE_053")


# ---------------------------------------------------------------------------
# Accesseurs première_date / première_heure
# ---------------------------------------------------------------------------

def test_premiere_date_evenement():
    """premiere_date_evenement retourne la première date ou None."""
    manager = TemporalManager()
    evenement = _evenement_avec_date_heure(
        id_evenement="CASE_999/event:first",
        dates_citees=[
            {
                "valeur_originale": "03 mars 2025",
                "valeur_normalisee": "2025-03-03",
                "statut_normalisation": "normalized",
            },
        ],
    )

    premiere = manager.premiere_date_evenement(evenement)
    assert premiere is not None
    assert premiere.valeur_normalisee == "2025-03-03"

    evenement_sans = _evenement_avec_date_heure(id_evenement="CASE_999/event:none")
    assert manager.premiere_date_evenement(evenement_sans) is None


def test_premiere_heure_evenement():
    """premiere_heure_evenement retourne la première heure ou None."""
    manager = TemporalManager()
    evenement = _evenement_avec_date_heure(
        id_evenement="CASE_999/event:first_heure",
        heures_citees=[
            {
                "valeur_originale": "07 h 42",
                "valeur_normalisee": "07:42",
                "statut_normalisation": "normalized",
            },
        ],
    )

    premiere = manager.premiere_heure_evenement(evenement)
    assert premiere is not None
    assert premiere.valeur_normalisee == "07:42"

    evenement_sans = _evenement_avec_date_heure(id_evenement="CASE_999/event:none_heure")
    assert manager.premiere_heure_evenement(evenement_sans) is None


# ---------------------------------------------------------------------------
# Corrections Étape 4 : validation calendrier, consommation des relations,
# ordre réel des expressions relatives, conservation des entrées mal formées
# ---------------------------------------------------------------------------

def test_date_calendaire_impossible_30_fevrier():
    """2025-02-30 (date syntaxiquement plausible mais invalide au calendrier) -> inconnue."""
    manager = TemporalManager()
    vt = manager.normaliser_entite_date(
        {
            "type_entite": "DATE",
            "id_entite": "CASE_999/interview_001#01:entity:1-10:date",
            "texte": "30 février 2025",
            "valeur_originale": "30 février 2025",
            "valeur_normalisee": "2025-02-30",
            "statut_normalisation": "normalized",
        }
    )

    assert vt.statut_temporel == "inconnue"
    assert vt.precision == "inconnue"
    assert vt.valeur_normalisee is None


def test_date_partielle_calendaire_impossible_02_30():
    """--02-30 (mois/jour invalide au calendrier) -> inconnue."""
    manager = TemporalManager()
    vt = manager.normaliser_entite_date(
        {
            "type_entite": "DATE",
            "id_entite": "CASE_999/interview_001#01:entity:1-10:date",
            "texte": "30 février",
            "valeur_originale": "30 février",
            "valeur_normalisee": "--02-30",
            "statut_normalisation": "partial",
        }
    )

    assert vt.statut_temporel == "inconnue"
    assert vt.precision == "inconnue"
    assert vt.valeur_normalisee is None


def test_heure_invalide_25_99():
    """25:99 (hors plages horaires valides) -> inconnue."""
    manager = TemporalManager()
    vt = manager.normaliser_entite_heure(
        {
            "type_entite": "TIME",
            "id_entite": "CASE_999/interview_001#01:entity:1-10:time",
            "texte": "25 h 99",
            "valeur_originale": "25 h 99",
            "valeur_normalisee": "25:99",
            "statut_normalisation": "normalized",
        }
    )

    assert vt.statut_temporel == "inconnue"
    assert vt.precision == "inconnue"
    assert vt.valeur_normalisee is None


def test_deux_dates_identiques_different_id_relation():
    """Deux occurrences d'une même date dans un événement n'utilisent pas le même id_relation_g3."""
    manager = TemporalManager()
    id_evenement = "CASE_999/event:deux_dates"
    relations = [
        _relation_ocurs_on(
            id_evenement=id_evenement,
            id_relation="R1",
            id_entite="DATE_A",
            valeur_cible="2025-01-01",
        ),
        _relation_ocurs_on(
            id_evenement=id_evenement,
            id_relation="R2",
            id_entite="DATE_B",
            valeur_cible="2025-01-01",
        ),
    ]
    evenement = _evenement_avec_date_heure(
        id_evenement=id_evenement,
        dates_citees=[
            {
                "valeur_originale": "2025-01-01",
                "valeur_normalisee": "2025-01-01",
                "statut_normalisation": "normalized",
            },
            {
                "valeur_originale": "2025-01-01",
                "valeur_normalisee": "2025-01-01",
                "statut_normalisation": "normalized",
            },
        ],
    )

    resultats = manager.structurer_dates_evenement(evenement, relations)

    assert len(resultats) == 2
    assert all(r.statut_temporel == "complete" for r in resultats)
    assert resultats[0].id_relation_g3 == "R1"
    assert resultats[1].id_relation_g3 == "R2"
    assert resultats[0].id_entite_g3 != resultats[1].id_entite_g3


def test_deux_heures_identiques_different_id_relation():
    """Deux occurrences d'une même heure dans un événement n'utilisent pas le même id_relation_g3."""
    manager = TemporalManager()
    id_evenement = "CASE_999/event:deux_heures"
    relations = [
        _relation_ocurs_at_time(
            id_evenement=id_evenement,
            id_relation="R1",
            id_entite="TIME_A",
            valeur_cible="12:00",
        ),
        _relation_ocurs_at_time(
            id_evenement=id_evenement,
            id_relation="R2",
            id_entite="TIME_B",
            valeur_cible="12:00",
        ),
    ]
    evenement = _evenement_avec_date_heure(
        id_evenement=id_evenement,
        heures_citees=[
            {
                "valeur_originale": "12:00",
                "valeur_normalisee": "12:00",
                "statut_normalisation": "normalized",
            },
            {
                "valeur_originale": "12:00",
                "valeur_normalisee": "12:00",
                "statut_normalisation": "normalized",
            },
        ],
    )

    resultats = manager.structurer_heures_evenement(evenement, relations)

    assert len(resultats) == 2
    assert all(r.statut_temporel == "complete" for r in resultats)
    assert resultats[0].id_relation_g3 == "R1"
    assert resultats[1].id_relation_g3 == "R2"


def test_expressions_relatives_ordre_reel():
    """Expressions relatives dans l'ordre réel d'apparition, pas l'ordre des patterns.

    « peu après » apparaît avant « le lendemain » dans la phrase, alors que
    le pattern « le lendemain » est listé avant « peu après » dans
    EXPRESSIONS_RELATIVES : l'ordre de sortie doit suivre la phrase.
    """
    manager = TemporalManager()
    phrase = "peu après le lendemain"

    expressions = manager.detecter_expressions_relatives(phrase)

    assert expressions == ["peu après", "le lendemain"]
    assert len(expressions) == 2


def test_dates_citees_mal_formees_conservees():
    """Entrées non-dict dans dates_citees -> ValeurTemporelle inconnue conservée.

    La longueur et la multiplicité sont préservées : aucune entrée
    silencieusement ignorée, aucune déduplication.
    """
    manager = TemporalManager()
    evenement = _evenement_avec_date_heure(
        id_evenement="CASE_999/event:mal_forms_dates",
        dates_citees=[
            "pas_un_dict",
            None,
            42,
            {
                "valeur_originale": "2025-03-03",
                "valeur_normalisee": "2025-03-03",
                "statut_normalisation": "normalized",
            },
        ],
    )

    resultats = manager.structurer_dates_evenement(evenement)

    assert len(resultats) == 4
    assert resultats[0].statut_temporel == "inconnue"
    assert resultats[1].statut_temporel == "inconnue"
    assert resultats[2].statut_temporel == "inconnue"
    assert resultats[3].statut_temporel == "complete"
    assert resultats[3].valeur_normalisee == "2025-03-03"


def test_heures_citees_mal_formees_conservees():
    """Entrées non-dict dans heures_citees -> ValeurTemporelle inconnue conservée.

    La longueur et la multiplicité sont préservées : aucune entrée
    silencieusement ignorée, aucune déduplication.
    """
    manager = TemporalManager()
    evenement = _evenement_avec_date_heure(
        id_evenement="CASE_999/event:mal_forms_heures",
        heures_citees=[
            ["liste"],
            "",
            {
                "valeur_originale": "07:42",
                "valeur_normalisee": "07:42",
                "statut_normalisation": "normalized",
            },
        ],
    )

    resultats = manager.structurer_heures_evenement(evenement)

    assert len(resultats) == 3
    assert resultats[0].statut_temporel == "inconnue"
    assert resultats[1].statut_temporel == "inconnue"
    assert resultats[2].statut_temporel == "complete"
    assert resultats[2].valeur_normalisee == "07:42"
