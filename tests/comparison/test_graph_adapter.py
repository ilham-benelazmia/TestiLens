
import pytest

from src.comparison.graph_adapter import (
    MARQUEUR_GRAPHE,
    REQUETE_EVENEMENTS_DOSSIER,
    charger_evenements_dossier,
    reconstruire_evenement,
)
from src.graph.schemas import Evenement, ValeurTemporelle


def proprietes_evenement(
    numero=1,
    *,
    id_dossier="CASE_001",
    graphe=MARQUEUR_GRAPHE,
):
    entretien = f"{id_dossier}/interview_{numero:03d}"
    phrase = "Il a vu une voiture"

    return {
        "graphe": graphe,
        "id_evenement": f"{id_dossier}:event:{numero:03d}",
        "id_dossier": id_dossier,
        "id_entretien": entretien,
        "id_passage": f"{entretien}#01",
        "action": "voir",
        "predicat": "une voiture",
        "phrase": phrase,
        "debut_passage": 0,
        "fin_passage": len(phrase),
        "debut_original": 0,
        "fin_original": len(phrase),
        "nb_dates_citees": 0,
        "nb_heures_citees": 0,
        "multi_temporalite_detectee": False,
        "expressions_temporelles_relatives": [],
        "polarite": "affirmative",
        "polarite_scope": "proposition",
        "methode_polarite": "regle_lexicale_v1",
        "indices_polarite": [],
        "statut_qualite": "pertinent",
        "motifs_qualite": [],
        "participants_bruts": [],
        "lieux_cites_bruts": [],
        "doublon_de_g3": None,
        "date_evenement_statut": "inconnue",
        "date_evenement_originale": None,
        "date_evenement_normalisee": None,
        "heure_evenement_statut": "inconnue",
        "heure_evenement_originale": None,
        "heure_evenement_normalisee": None,
        "dates_citees_originales": [],
        "dates_citees_normalisees": [],
        "dates_citees_precisions": [],
        "dates_citees_approximatives": [],
        "dates_citees_statuts": [],
        "dates_citees_ids_entites_g3": [],
        "dates_citees_ids_relations_g3": [],
        "heures_citees_originales": [],
        "heures_citees_normalisees": [],
        "heures_citees_precisions": [],
        "heures_citees_approximatives": [],
        "heures_citees_statuts": [],
        "heures_citees_ids_entites_g3": [],
        "heures_citees_ids_relations_g3": [],
    }


class FauxEnregistrement(dict):
    pass


class FausseSession:
    def __init__(self, enregistrements):
        self.enregistrements = enregistrements
        self.requete = None
        self.parametres = None

    def run(self, requete, **parametres):
        self.requete = requete
        self.parametres = parametres
        return self.enregistrements


def test_reconstruire_evenement_valide():
    proprietes = proprietes_evenement()

    evenement = reconstruire_evenement(proprietes, "CASE_001")

    assert isinstance(evenement, Evenement)
    assert evenement.id_evenement == "CASE_001:event:001"
    assert evenement.id_dossier == "CASE_001"
    assert evenement.action == "voir"
    assert evenement.statut_qualite == "pertinent"


def test_refuser_un_noeud_sans_marqueur_g5():
    proprietes = proprietes_evenement(graphe="AUTRE_GRAPHE")

    with pytest.raises(ValueError, match="graphe G5"):
        reconstruire_evenement(proprietes, "CASE_001")


def test_refuser_evenement_d_un_autre_dossier():
    proprietes = proprietes_evenement(id_dossier="CASE_002")

    with pytest.raises(ValueError, match="dossier"):
        reconstruire_evenement(proprietes, "CASE_001")


def test_reconstruire_date_complete():
    proprietes = proprietes_evenement()
    proprietes.update({
        "nb_dates_citees": 1,
        "date_evenement_originale": "10 janvier 2026",
        "date_evenement_normalisee": "2026-01-10",
        "date_evenement_precision": "jour",
        "date_evenement_approximative": False,
        "date_evenement_statut": "complete",
        "date_evenement_source": "extrait_entretien",
        "dates_citees_originales": ["10 janvier 2026"],
        "dates_citees_normalisees": ["2026-01-10"],
        "dates_citees_precisions": ["jour"],
        "dates_citees_approximatives": [False],
        "dates_citees_statuts": ["complete"],
        "dates_citees_ids_entites_g3": [None],
        "dates_citees_ids_relations_g3": [None],
    })

    evenement = reconstruire_evenement(proprietes, "CASE_001")

    assert evenement.date_evenement is not None
    assert evenement.date_evenement.valeur_normalisee == "2026-01-10"
    assert evenement.date_evenement.precision == "jour"
    assert len(evenement.dates_citees) == 1


def test_reconstruire_date_inconnue_comme_none():
    proprietes = proprietes_evenement()

    evenement = reconstruire_evenement(proprietes, "CASE_001")

    assert evenement.date_evenement is None
    assert evenement.heure_evenement is None


def test_refuser_listes_temporelles_incoherentes():
    proprietes = proprietes_evenement()
    proprietes["dates_citees_originales"] = ["10 janvier 2026"]

    with pytest.raises(ValueError, match="Listes temporelles incohérentes"):
        reconstruire_evenement(proprietes, "CASE_001")


def test_charger_evenements_dossier():
    proprietes = proprietes_evenement()
    session = FausseSession([
        FauxEnregistrement(proprietes=proprietes)
    ])

    evenements = charger_evenements_dossier(session, "CASE_001")

    assert len(evenements) == 1
    assert evenements[0].id_evenement == "CASE_001:event:001"
    assert session.parametres == {
        "marqueur": MARQUEUR_GRAPHE,
        "id_dossier": "CASE_001",
    }
    assert session.requete == REQUETE_EVENEMENTS_DOSSIER


def test_charger_dossier_vide():
    session = FausseSession([])

    evenements = charger_evenements_dossier(session, "CASE_001")

    assert evenements == []


def test_refuser_identifiant_dossier_vide():
    session = FausseSession([])

    with pytest.raises(ValueError, match="obligatoire"):
        charger_evenements_dossier(session, "")


def test_refuser_identifiants_evenements_dupliques():
    proprietes = proprietes_evenement()
    session = FausseSession([
        FauxEnregistrement(proprietes=proprietes),
        FauxEnregistrement(proprietes=proprietes),
    ])

    with pytest.raises(ValueError, match="dupliqués"):
        charger_evenements_dossier(session, "CASE_001")
