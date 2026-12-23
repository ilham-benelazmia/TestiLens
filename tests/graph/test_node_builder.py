"""Tests unitaires pour le constructeur de nœuds G5 (étape 3).

Couvre : construction des six types de nœuds, règles V1-V3 de §8.3,
identifiants §5, polarité §8.1.2, qualité §8.2, conservation des données G3.

Utilise les JSON G3 réels de data/processed/g3_nlp/ comme source principale,
complétés par des JSON G3 synthétiques pour les règles V1-V3.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.graph.node_builder import G5Nodes, NodeBuilder, slug
from src.graph.validator import GraphValidationError, validate_g3_file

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
def g3_030_001() -> dict:
    return _load_g3("CASE_030", "interview_001")


# ---------------------------------------------------------------------------
# Helper : JSON G3 synthétique minimal pour tester V1-V3
# ---------------------------------------------------------------------------

def _g3_minimal(
    id_dossier: str = "CASE_999",
    id_entretien: str = "CASE_999/interview_001",
    site: str = "Hôtel Central",
    voie: str = "rue Principale",
    personne_centrale: str = "Jean Dupont",
    entites: list[dict] | None = None,
    evenements: list[dict] | None = None,
    relations: list[dict] | None = None,
) -> dict:
    """Construit un JSON G3 minimal valide pour tester les règles V1-V3."""
    return {
        "schema_version": "1.0",
        "groupe": "G3",
        "id_dossier": id_dossier,
        "id_entretien": id_entretien,
        "metadonnees": {
            "dossier": {
                "id_dossier": id_dossier,
                "titre": "Titre test",
                "categorie": "Catégorie test",
                "date_faits_texte": "03 mars 2025",
                "date_faits": "2025-03-03",
                "site": site,
                "voie": voie,
                "incident": "Incident test",
                "personne_centrale": personne_centrale,
                "fictif": True,
                "cree_le": "2026-12-04T22:48:33.000000",
            },
            "entretien": {
                "id_entretien": id_entretien,
                "id_dossier": id_dossier,
                "id_personne": f"{id_dossier}/P1",
                "code_entretien": "interview_001",
                "numero_session": 1,
                "date_entretien": None,
                "date_entretien_source": None,
                "ingere_le": "2026-12-04T22:48:33.000000",
                "chemin_fichier": "test.pdf",
                "sha256": "abc123",
            },
            "personne": {
                "id_personne": f"{id_dossier}/P1",
                "id_dossier": id_dossier,
                "nom": "Déclarant Test",
                "role": "témoin",
                "perimetre_connaissance": "observation",
            },
        },
        "source": {
            "transcription_originale": "texte test",
            "passages": [
                {
                    "id_passage": f"{id_entretien}#01",
                    "id_entretien": id_entretien,
                    "id_dossier": id_dossier,
                    "ordre": 1,
                    "section": "declaration",
                    "type_passage": "declaration",
                    "texte": "texte test",
                    "debut": 0,
                    "fin": 10,
                    "id_passage_question": None,
                    "doublon_de": None,
                }
            ],
        },
        "entites": entites or [],
        "evenements": evenements or [],
        "relations": relations or [],
        "validation": {
            "statut": "valide",
            "nombre_erreurs": 0,
            "traceabilite_verifiee": True,
        },
    }


# ---------------------------------------------------------------------------
# Slug (§5.1)
# ---------------------------------------------------------------------------

def test_slug_supprime_diacritiques():
    assert slug("Hôtel des Arcades") == "hotel_des_arcades"


def test_slug_reduit_underscores():
    assert slug("A  B___C") == "a_b_c"


def test_slug_rogne_extrémités():
    assert slug("  Leïla El Mansouri  ") == "leila_el_mansouri"


# ---------------------------------------------------------------------------
# Construction des six types de nœuds (§3)
# ---------------------------------------------------------------------------

def test_six_types_depuis_g3_reel(g3_001_001):
    """Tous les nœuds sont construits depuis un fichier G3 réel."""
    builder = NodeBuilder()
    nodes = builder.build_from_g3(g3_001_001)

    assert isinstance(nodes, G5Nodes)
    assert len(nodes.dossiers) == 1
    assert len(nodes.entretiens) == 1
    assert len(nodes.passages) == 7
    assert len(nodes.evenements) == 15
    assert len(nodes.personnes) == 2
    assert len(nodes.lieux) == 2

    # Dossier
    d = nodes.dossiers[0]
    assert d.id_dossier == "CASE_001"
    assert d.site_reference == "Hôtel des Arcades"
    assert d.voie_reference == "rue des Forges"

    # Entretien
    e = nodes.entretiens[0]
    assert e.id_entretien == "CASE_001/interview_001"
    assert e.id_dossier == "CASE_001"

    # Passage
    p = nodes.passages[0]
    assert p.id_passage == "CASE_001/interview_001#01"

    # Evenement
    ev = nodes.evenements[0]
    assert ev.id_evenement == "CASE_001/interview_001#01:event:19-24"

    # Personne
    assert any(p.id_personne_g5 == "CASE_001/P1" for p in nodes.personnes)
    assert any(
        p.id_personne_g5 == "CASE_001/personne:central:nadia_el_mansouri"
        for p in nodes.personnes
    )

    # Lieu
    assert any(l.id_lieu_g5 == "CASE_001/lieu:site:hotel_des_arcades" for l in nodes.lieux)
    assert any(l.id_lieu_g5 == "CASE_001/lieu:voie:rue_des_forges" for l in nodes.lieux)


def test_identifiants_deterministes(g3_001_001):
    """Les identifiants sont déterministes (§5)."""
    builder = NodeBuilder()
    nodes1 = builder.build_from_g3(g3_001_001)
    nodes2 = builder.build_from_g3(g3_001_001)

    assert [p.id_personne_g5 for p in nodes1.personnes] == [
        p.id_personne_g5 for p in nodes2.personnes
    ]
    assert [l.id_lieu_g5 for l in nodes1.lieux] == [l.id_lieu_g5 for l in nodes2.lieux]


def test_identifiants_section5(g3_001_001):
    """Confrontation des identifiants avec §5.2 du contrat."""
    builder = NodeBuilder()
    nodes = builder.build_from_g3(g3_001_001)

    # Dossier : ID G3 exact
    assert nodes.dossiers[0].id_dossier == "CASE_001"

    # Entretien : ID G3 exact
    assert nodes.entretiens[0].id_entretien == "CASE_001/interview_001"

    # Personne déclarant : ID G3 exact
    declarant = next(p for p in nodes.personnes if p.origine_personne == "declarant")
    assert declarant.id_personne_g5 == "CASE_001/P1"
    assert declarant.id_personne_g3 == "CASE_001/P1"

    # Personne centrale : {id_dossier}/personne:central:{slug(nom)}
    centrale = next(
        p for p in nodes.personnes if p.origine_personne == "personne_centrale"
    )
    assert centrale.id_personne_g5 == "CASE_001/personne:central:nadia_el_mansouri"

    # Lieu site : {id_dossier}/lieu:site:{slug(site)}
    site = next(l for l in nodes.lieux if l.type_lieu == "site")
    assert site.id_lieu_g5 == "CASE_001/lieu:site:hotel_des_arcades"

    # Lieu voie : {id_dossier}/lieu:voie:{slug(voie)}
    voie = next(l for l in nodes.lieux if l.type_lieu == "voie")
    assert voie.id_lieu_g5 == "CASE_001/lieu:voie:rue_des_forges"


def test_conservation_dates_heures(g3_001_001):
    """Les listes dates_citees / heures_citees et compteurs sont préservés (§10.1)."""
    builder = NodeBuilder()
    nodes = builder.build_from_g3(g3_001_001)

    for ev in nodes.evenements:
        assert ev.nb_dates_citees == len(ev.dates_citees)
        assert ev.nb_heures_citees == len(ev.heures_citees)

    # Événement avec date (événement 0 : "être")
    ev0 = nodes.evenements[0]
    assert ev0.nb_dates_citees == 1
    assert ev0.date_evenement is not None
    assert ev0.date_evenement.valeur_normalisee == "2025-03-03"

    # Événement sans date ni heure
    ev1 = nodes.evenements[1]
    assert ev1.nb_dates_citees == 0
    assert ev1.nb_heures_citees == 0
    assert ev1.date_evenement is None
    assert ev1.heure_evenement is None

    # Événement avec heure (événement 3 : "voir" à 21 h 18)
    ev3 = nodes.evenements[3]
    assert ev3.nb_heures_citees == 1
    assert ev3.heure_evenement is not None
    assert ev3.heure_evenement.valeur_normalisee == "21:18"


def test_date_partielle_conservée(g3_030_001):
    """Une date partielle --MM-DD est conservée sans complétion d'année (§6.2)."""
    builder = NodeBuilder()
    nodes = builder.build_from_g3(g3_030_001)

    partiels = [
        ev for ev in nodes.evenements
        if ev.date_evenement is not None
        and ev.date_evenement.statut_temporel == "partielle"
    ]
    assert len(partiels) >= 1
    for ev in partiels:
        assert ev.date_evenement.valeur_normalisee.startswith("--")
        assert ev.date_evenement.precision == "jour_mois"


def test_aucun_ecrasement_evenements(g3_001_001):
    """Aucun événement n'est supprimé ni écrasé injustifié."""
    builder = NodeBuilder()
    nodes = builder.build_from_g3(g3_001_001)

    # 15 événements dans le fichier source
    assert len(nodes.evenements) == 15

    # Tous les IDs G3 sont conservés
    ids_source = {ev["id_evenement"] for ev in g3_001_001["evenements"]}
    ids_construits = {ev.id_evenement for ev in nodes.evenements}
    assert ids_source == ids_construits


# ---------------------------------------------------------------------------
# Règle V1 : PERSON classé site/voie → Lieu (§8.3 point 1)
# ---------------------------------------------------------------------------

def test_v1_person_classifie_site_cree_lieu():
    """Une entité PERSON dont le texte est un site du dossier devient un Lieu."""
    entites = [
        {
            "id_entite": "CASE_999/interview_001#01:entity:10-20:person",
            "texte": "Hôtel Central",
            "type_entite": "PERSON",
            "valeur_originale": "Hôtel Central",
            "id_passage": "CASE_999/interview_001#01",
        }
    ]
    raw = _g3_minimal(entites=entites)
    builder = NodeBuilder()
    nodes = builder.build_from_g3(raw)

    lieux_site = [l for l in nodes.lieux if l.type_lieu == "site"]
    assert len(lieux_site) == 1
    assert lieux_site[0].id_lieu_g5 == "CASE_999/lieu:site:hotel_central"
    assert lieux_site[0].statut_resolution == "identifie"
    assert lieux_site[0].ids_entites_g3 == ["CASE_999/interview_001#01:entity:10-20:person"]
    assert "ner_g3_reclassifie_depuis_person" in lieux_site[0].sources_verification

    # Aucune personne n'est créée depuis cette entité PERSON
    assert len(nodes.personnes) == 2  # déclarant + centrale uniquement

    # Audit V1
    audit_v1 = [a for a in nodes.audit_reclassification if a["rule"] == "V1"]
    assert len(audit_v1) == 1
    assert audit_v1[0]["type_origine"] == "PERSON"
    assert audit_v1[0]["type_cible"] == "Lieu"


def test_v1_person_classifie_voie_cree_lieu():
    """Une entité PERSON dont le texte est une voie du dossier devient un Lieu."""
    entites = [
        {
            "id_entite": "CASE_999/interview_001#01:entity:10-20:person",
            "texte": "rue Principale",
            "type_entite": "PERSON",
            "id_passage": "CASE_999/interview_001#01",
        }
    ]
    raw = _g3_minimal(entites=entites)
    builder = NodeBuilder()
    nodes = builder.build_from_g3(raw)

    lieux_voie = [l for l in nodes.lieux if l.type_lieu == "voie"]
    assert len(lieux_voie) == 1
    assert lieux_voie[0].id_lieu_g5 == "CASE_999/lieu:voie:rue_principale"


# ---------------------------------------------------------------------------
# Règle V2 : LOCATION → Personne (§8.3 point 2)
# ---------------------------------------------------------------------------

def test_v2_location_match_centrale_personne_identifiee():
    """Une entité LOCATION matchant exactement la personne_centrale devient une Personne identifiée."""
    entites = [
        {
            "id_entite": "CASE_999/interview_001#01:entity:5-15:location",
            "texte": "Jean Dupont",
            "type_entite": "LOCATION",
            "id_passage": "CASE_999/interview_001#01",
        }
    ]
    raw = _g3_minimal(entites=entites)
    builder = NodeBuilder()
    nodes = builder.build_from_g3(raw)

    # La personne centrale existe déjà (depuis metadonnees.dossier)
    centrales = [p for p in nodes.personnes if p.origine_personne == "personne_centrale"]
    assert len(centrales) == 1
    assert centrales[0].statut_resolution == "identifiee"
    # L'id_entite G3 est ajouté à ids_entites_g3
    assert "CASE_999/interview_001#01:entity:5-15:location" in centrales[0].ids_entites_g3
    assert "ner_g3_reclassifie_depuis_location" in centrales[0].sources_verification

    # Aucune nouvelle personne n'est créée (pas de fusion)
    assert len(nodes.personnes) == 2  # déclarant + centrale


def test_v2_jeton_centrale_personne_partielle_sans_fusion():
    """Un jeton de personne_centrale (ex. 'Dupont') crée une Personne partielle sans fusion."""
    entites = [
        {
            "id_entite": "CASE_999/interview_001#01:entity:5-10:location",
            "texte": "Dupont",
            "type_entite": "LOCATION",
            "id_passage": "CASE_999/interview_001#01",
        }
    ]
    raw = _g3_minimal(personne_centrale="Jean Dupont", entites=entites)
    builder = NodeBuilder()
    nodes = builder.build_from_g3(raw)

    parties = [p for p in nodes.personnes if p.origine_personne == "entite_mentionnee"]
    assert len(parties) == 1
    assert parties[0].statut_resolution == "partielle"
    assert parties[0].nom_complet_candidat == "Jean Dupont"
    assert parties[0].id_personne_g5 == "CASE_999/personne:entity:interview_001#01:5-10:location"

    # La centrale garde son propre nœud (pas de fusion)
    centrales = [p for p in nodes.personnes if p.origine_personne == "personne_centrale"]
    assert len(centrales) == 1
    assert len(nodes.personnes) == 3  # déclarant + centrale + entité partielle


def test_personne_entity_match_centrale_reutilise_id_centrale():
    """Entité PERSON avec nom = personne_centrale → réutilise l'ID centrale (§5.2 règle 1)."""
    entites = [
        {
            "id_entite": "CASE_999/interview_001#01:entity:5-15:person",
            "texte": "Jean Dupont",
            "type_entite": "PERSON",
            "id_passage": "CASE_999/interview_001#01",
        }
    ]
    raw = _g3_minimal(entites=entites)
    builder = NodeBuilder()
    nodes = builder.build_from_g3(raw)

    # La centrale existe déjà, pas de nouveau nœud entite_mentionnee
    centrales = [p for p in nodes.personnes if p.origine_personne == "personne_centrale"]
    assert len(centrales) == 1
    assert centrales[0].id_personne_g5 == "CASE_999/personne:central:jean_dupont"
    assert (
        "CASE_999/interview_001#01:entity:5-15:person"
        in centrales[0].ids_entites_g3
    )

    # Pas de nouveau nœud entite_mentionnee
    mentions = [p for p in nodes.personnes if p.origine_personne == "entite_mentionnee"]
    assert len(mentions) == 0


def test_personne_entity_match_declarant_reutilise_id_declarant():
    """Entité PERSON avec nom = déclarant → réutilise l'ID déclarant (§5.2 règle 2)."""
    entites = [
        {
            "id_entite": "CASE_999/interview_001#01:entity:5-15:person",
            "texte": "Déclarant Test",
            "type_entite": "PERSON",
            "id_passage": "CASE_999/interview_001#01",
        }
    ]
    raw = _g3_minimal(entites=entites)
    builder = NodeBuilder()
    nodes = builder.build_from_g3(raw)

    # Le déclarant existe déjà, pas de nouveau nœud entite_mentionnee
    declarants = [p for p in nodes.personnes if p.origine_personne == "declarant"]
    assert len(declarants) == 1
    assert declarants[0].id_personne_g5 == "CASE_999/P1"
    assert (
        "CASE_999/interview_001#01:entity:5-15:person"
        in declarants[0].ids_entites_g3
    )

    # Pas de nouveau nœud entite_mentionnee
    mentions = [p for p in nodes.personnes if p.origine_personne == "entite_mentionnee"]
    assert len(mentions) == 0


def test_v2_location_match_declarant_personne_identifiee():
    """Entité LOCATION avec nom = déclarant → réutilise l'ID déclarant (V2, §8.3)."""
    entites = [
        {
            "id_entite": "CASE_999/interview_001#01:entity:5-15:location",
            "texte": "Déclarant Test",
            "type_entite": "LOCATION",
            "id_passage": "CASE_999/interview_001#01",
        }
    ]
    raw = _g3_minimal(entites=entites)
    builder = NodeBuilder()
    nodes = builder.build_from_g3(raw)

    declarants = [p for p in nodes.personnes if p.origine_personne == "declarant"]
    assert len(declarants) == 1
    assert declarants[0].id_personne_g5 == "CASE_999/P1"
    assert (
        "CASE_999/interview_001#01:entity:5-15:location"
        in declarants[0].ids_entites_g3
    )
    assert "ner_g3_reclassifie_depuis_location" in declarants[0].sources_verification

    # Pas de nouveau nœud entite_mentionnee
    mentions = [p for p in nodes.personnes if p.origine_personne == "entite_mentionnee"]
    assert len(mentions) == 0


def test_v2_location_jeton_centrale_chevauche_declarant_ambigue():
    """Jeton de personne_centrale qui chevauche aussi un déclarant → ambigue, nom_complet_candidat omis (§8.3)."""
    entites = [
        {
            "id_entite": "CASE_999/interview_001#01:entity:5-10:location",
            "texte": "Dupont",
            "type_entite": "LOCATION",
            "id_passage": "CASE_999/interview_001#01",
        }
    ]
    # personne_centrale = "Jean Dupont", déclarant = "Dupont" (jeton chevauche les deux)
    raw = _g3_minimal(
        personne_centrale="Jean Dupont",
        entites=entites,
    )
    # Ajouter un déclarant nommé "Dupont"
    raw["metadonnees"]["personne"] = {
        "id_personne": "CASE_999/P2",
        "id_dossier": "CASE_999",
        "nom": "Dupont",
        "role": "témoin",
        "perimetre_connaissance": "observation",
    }
    builder = NodeBuilder()
    nodes = builder.build_from_g3(raw)

    ambigues = [
        p for p in nodes.personnes
        if p.origine_personne == "entite_mentionnee"
        and p.statut_resolution == "ambigue"
    ]
    assert len(ambigues) == 1
    assert ambigues[0].nom_complet_candidat is None
    assert ambigues[0].id_personne_g5 == "CASE_999/personne:entity:interview_001#01:5-10:location"

    # Le déclarant garde son propre nœud (pas de fusion)
    declarants = [p for p in nodes.personnes if p.origine_personne == "declarant"]
    assert len(declarants) == 1
    assert declarants[0].id_personne_g5 == "CASE_999/P2"

    # La centrale garde son propre nœud (pas de fusion)
    centrales = [p for p in nodes.personnes if p.origine_personne == "personne_centrale"]
    assert len(centrales) == 1

    # 3 personnes au total : déclarant + centrale + ambigue (pas de fusion)
    assert len(nodes.personnes) == 3


# ---------------------------------------------------------------------------
# Règle V3 : voie/site tronqué → Lieu mention (§8.3 point 3)
# ---------------------------------------------------------------------------

def test_v3_sous_chaine_unique_cree_lieu_mention():
    """Une sous-chaîne (len >= 4) d'un unique site/voie crée un Lieu mention."""
    entites = [
        {
            "id_entite": "CASE_999/interview_001#01:entity:5-9:location",
            "texte": "Central",
            "type_entite": "LOCATION",
            "id_passage": "CASE_999/interview_001#01",
        }
    ]
    raw = _g3_minimal(site="Hôtel Central", entites=entites)
    builder = NodeBuilder()
    nodes = builder.build_from_g3(raw)

    mentions = [l for l in nodes.lieux if l.type_lieu == "lieu_mentionne"]
    assert len(mentions) == 1
    assert mentions[0].id_lieu_g5 == "CASE_999/lieu:mention:central"
    assert mentions[0].statut_resolution == "partiel"
    assert mentions[0].lieu_parent_candidat == "CASE_999/lieu:site:hotel_central"


def test_v3_sous_chaine_ambigue_pas_de_lien_parent():
    """Une sous-chaîne matchant plusieurs sites/voies ne crée pas de lien parent V3."""
    entites = [
        {
            "id_entite": "CASE_999/interview_001#01:entity:5-9:location",
            "texte": "rue",
            "type_entite": "LOCATION",
            "id_passage": "CASE_999/interview_001#01",
        }
    ]
    # "rue" est sous-chaîne de "avenue_rue" et "rue_principale" (2 matches,
    # pas d'unique) et len < 4 → pas V3. Créé comme lieu ordinaire ambigue.
    raw = _g3_minimal(site="Avenue rue", voie="rue Principale", entites=entites)
    builder = NodeBuilder()
    nodes = builder.build_from_g3(raw)

    mentions = [l for l in nodes.lieux if l.type_lieu == "lieu_mentionne"]
    assert len(mentions) == 1
    # Pas de lieu_parent_candidat → pas de lien V3
    assert mentions[0].lieu_parent_candidat is None
    assert mentions[0].statut_resolution == "ambigue"


# ---------------------------------------------------------------------------
# Règle V4 : PARTICIPANT_IN non liés → aucun nœud Personne (§8.3 point 4)
# ---------------------------------------------------------------------------

def test_v4_participant_in_sans_entite_pas_de_personne(g3_001_001):
    """Les PARTICIPANT_IN avec id_entite null ne créent aucun nœud Personne."""
    builder = NodeBuilder()
    nodes = builder.build_from_g3(g3_001_001)

    # CASE_001 a des PARTICIPANT_IN avec id_entite null (j', un élément, etc.)
    # Aucune personne ne doit être créée depuis ces mentions non résolues
    noms_personnes = {p.nom for p in nodes.personnes}
    assert "j'" not in noms_personnes
    assert "un élément" not in noms_personnes


# ---------------------------------------------------------------------------
# Pas de fusion inter-dossiers
# ---------------------------------------------------------------------------

def test_pas_de_fusion_inter_dossiers():
    """Même nom dans deux dossiers distincts = deux nœuds distincts."""
    raw_a = _g3_minimal(id_dossier="CASE_100", id_entretien="CASE_100/interview_001", personne_centrale="Jean Dupont")
    raw_b = _g3_minimal(id_dossier="CASE_200", id_entretien="CASE_200/interview_001", personne_centrale="Jean Dupont")

    builder = NodeBuilder()
    nodes_a = builder.build_from_g3(raw_a)
    nodes_b = builder.build_from_g3(raw_b)

    centrales_a = [p for p in nodes_a.personnes if p.origine_personne == "personne_centrale"]
    centrales_b = [p for p in nodes_b.personnes if p.origine_personne == "personne_centrale"]

    assert centrales_a[0].id_personne_g5 == "CASE_100/personne:central:jean_dupont"
    assert centrales_b[0].id_personne_g5 == "CASE_200/personne:central:jean_dupont"
    assert centrales_a[0].id_personne_g5 != centrales_b[0].id_personne_g5


# ---------------------------------------------------------------------------
# Collision de noms entre déclarants (§8.3)
# ---------------------------------------------------------------------------

def test_collision_deux_entites_personne_meme_nom_statut_ambigue():
    """Deux entités PERSON même nom normalisé : pas de fusion, second ambigue (§8.3)."""
    entites = [
        {
            "id_entite": "CASE_999/interview_001#01:entity:5-15:person",
            "texte": "Martin Durand",
            "type_entite": "PERSON",
            "id_passage": "CASE_999/interview_001#01",
        },
        {
            "id_entite": "CASE_999/interview_001#01:entity:20-30:person",
            "texte": "Martin Durand",
            "type_entite": "PERSON",
            "id_passage": "CASE_999/interview_001#01",
        },
    ]
    raw = _g3_minimal(entites=entites)
    builder = NodeBuilder()
    nodes = builder.build_from_g3(raw)

    # Deux nœuds distincts avec des IDs différents (pas de fusion).
    entites_mentionnees = [
        p for p in nodes.personnes if p.origine_personne == "entite_mentionnee"
    ]
    assert len(entites_mentionnees) == 2
    ids = {p.id_personne_g5 for p in entites_mentionnees}
    assert len(ids) == 2

    # Le second (par ordre de traitement) est ambiguë.
    ambigus = [p for p in entites_mentionnees if p.statut_resolution == "ambigue"]
    assert len(ambigus) == 1
    assert ambigus[0].nom_complet_candidat is None

    # Le premier est identifié.
    identifies = [p for p in entites_mentionnees if p.statut_resolution == "identifiee"]
    assert len(identifies) == 1


# ---------------------------------------------------------------------------
# Polarité (§8.1.2)
# ---------------------------------------------------------------------------

def test_polarite_affirmative_simple():
    """T1 : phrase affirmative sans séparateur → phrase_entiere / affirmative."""
    builder = NodeBuilder()
    pol, scope, indices = builder.calculer_polarite(
        "Je connaissais Karim Idrissi dans le cadre de mes fonctions.",
        "connaissais", 0, 50
    )
    assert pol == "affirmative"
    assert scope == "phrase_entiere"


def test_polarite_negative_simple():
    """T2 : phrase négative → negative."""
    builder = NodeBuilder()
    pol, scope, _ = builder.calculer_polarite(
        "Je n'ai pas vu Karim Idrissi au moment précis des faits.", "vu", 7, 20
    )
    assert pol == "negative"


def test_polarite_incertaine():
    """T3 : réserve → incertaine."""
    builder = NodeBuilder()
    pol, scope, _ = builder.calculer_polarite(
        "Je ne peux pas affirmer qui l'a placé là.", "affirmer", 0, 40
    )
    assert pol == "incertaine"


def test_polarite_multi_propositions():
    """T4 : multi-propositions, chaque proposition évaluée indépendamment."""
    builder = NodeBuilder()
    phrase = "Le document que j'ai consulté indique : le registre papier ne porte aucune signature de retour."
    # "consulté" est dans la première proposition (avant :)
    pol1, scope1, _ = builder.calculer_polarite(phrase, "consulté", 0, 50)
    assert pol1 == "affirmative"
    assert scope1 == "proposition"

    # "porte" est dans la deuxième proposition (après :)
    pol2, scope2, _ = builder.calculer_polarite(phrase, "porte", 50, 100)
    assert pol2 == "negative"


def test_polarite_phrase_vide():
    """T8 : phrase vide → inconnue / non_resolue."""
    builder = NodeBuilder()
    pol, scope, _ = builder.calculer_polarite("", "", 0, 0)
    assert pol == "inconnue"
    assert scope == "non_resolue"


def test_polarite_ancre_non_localisee():
    """Si le prédicat n'est pas dans phrase → inconnue / non_resolue."""
    builder = NodeBuilder()
    pol, scope, _ = builder.calculer_polarite(
        "Je suis allé au cinéma.", "manger", 0, 5
    )
    assert pol == "inconnue"
    assert scope == "non_resolue"


# ---------------------------------------------------------------------------
# Qualité (§8.2)
# ---------------------------------------------------------------------------

def test_qualite_bruit_extraction():
    """Action dans la liste bruit → bruit_extraction."""
    statut, motifs = NodeBuilder.classifie_qualite("palier", "palier", "texte")
    assert statut == "bruit_extraction"
    assert "action_bruite:palier" in motifs


def test_qualite_metadiscursif_verbe():
    """Verbe de cadrage → metadiscursif."""
    statut, motifs = NodeBuilder.classifie_qualite("situer", "situer", "Je peux situer cet événement.")
    assert statut == "metadiscursif"
    assert "verbe_cadrage:situer" in motifs


def test_qualite_metadiscursif_phrase_perimetre():
    """Phrase standardisée de périmètre → metadiscursif."""
    statut, motifs = NodeBuilder.classifie_qualite(
        "autre", "autre", "Mon rôle m'a donné accès à la zone."
    )
    assert statut == "metadiscursif"
    assert "phrase_perimetre" in motifs


def test_qualite_a_verifier_etre():
    """Verbe 'être' → a_verifier."""
    statut, motifs = NodeBuilder.classifie_qualite("être", "étais", "J'étais là.")
    assert statut == "a_verifier"
    assert "verbe_etat_generique" in motifs


def test_qualite_pertinent():
    """Action ordinaire → pertinent."""
    statut, motifs = NodeBuilder.classifie_qualite("voir", "vu", "J'ai vu la victime.")
    assert statut == "pertinent"
    assert motifs == []


def test_qualite_predicat_entite_personne_bruit():
    """Prédicat égal à un token d'entité PERSON → bruit_extraction (§8.2)."""
    statut, motifs = NodeBuilder.classifie_qualite(
        "voir", "victime", "J'ai vu la victime.",
        textes_entites_person_location={"la victime"},
    )
    assert statut == "bruit_extraction"
    assert "predicat_token_entite:victime" in motifs


def test_qualite_predicat_entite_location_bruit():
    """Prédicat égal à un token d'entité LOCATION → bruit_extraction (§8.2)."""
    statut, motifs = NodeBuilder.classifie_qualite(
        "mettre", "vestiaire", "Il a placé l'objet dans le vestiaire.",
        textes_entites_person_location={"le vestiaire"},
    )
    assert statut == "bruit_extraction"
    assert "predicat_token_entite:vestiaire" in motifs


def test_qualite_predicat_non_correspondant_pas_bruit():
    """Prédicat non présent dans le texte de l'entité liée → pas bruit (§8.2)."""
    # action="voir", predicat="vu", entité="la victime" : "vu" n'est pas
    # un token de "la victime" → pas de bruit par cette règle.
    statut, motifs = NodeBuilder.classifie_qualite(
        "voir", "vu", "J'ai vu la victime.",
        textes_entites_person_location={"la victime"},
    )
    assert statut == "pertinent"
    assert motifs == []


def test_qualite_predicat_non_correspondant_location_pas_bruit():
    """Prédicat non présent dans le texte de l'entité LOCATION → pas bruit."""
    # action="placer", predicat="placé", entité="le vestiaire" :
    # "placé" n'est pas un token de "le vestiaire" → pas de bruit.
    statut, motifs = NodeBuilder.classifie_qualite(
        "placer", "placé", "Il a placé l'objet dans le vestiaire.",
        textes_entites_person_location={"le vestiaire"},
    )
    assert statut == "pertinent"
    assert motifs == []


# ---------------------------------------------------------------------------
# Qualité : robustesse de la comparaison prédicat ↔ token d'entité (§8.2)
# ---------------------------------------------------------------------------

def test_qualite_predicat_casse_insensible():
    """Différence de casse : VICTIME / victime → match, bruit_extraction."""
    statut, motifs = NodeBuilder.classifie_qualite(
        "voir", "VICTIME", "J'ai vu la victime.",
        textes_entites_person_location={"la victime"},
    )
    assert statut == "bruit_extraction"
    assert "predicat_token_entite:victime" in motifs


def test_qualite_predicat_ponctuation_bords():
    """Ponctuation en bordure : victime. / victime → match, bruit_extraction."""
    statut, motifs = NodeBuilder.classifie_qualite(
        "voir", "victime", "J'ai vu la victime.",
        textes_entites_person_location={"la victime."},
    )
    assert statut == "bruit_extraction"
    assert "predicat_token_entite:victime" in motifs

    statut, motifs = NodeBuilder.classifie_qualite(
        "mettre", "vestiaire", "Il a placé l'objet dans le vestiaire.",
        textes_entites_person_location={"(le vestiaire)"},
    )
    assert statut == "bruit_extraction"
    assert "predicat_token_entite:vestiaire" in motifs


def test_qualite_predicat_accents_pas_normalises():
    """Accents : hôpital / hopital ne sont pas considérés comme égaux (§8.2)."""
    # "hôpital" (avec accent) ≠ "hopital" (sans accent) → pas de match.
    statut, motifs = NodeBuilder.classifie_qualite(
        "aller", "hopital", "Il va à l'hôpital.",
        textes_entites_person_location={"l'hôpital"},
    )
    assert statut == "pertinent"
    assert motifs == []


def test_qualite_predicat_espaces_multiples():
    """Espaces multiples et début/fin : normalisés, match retrouvé."""
    statut, motifs = NodeBuilder.classifie_qualite(
        "voir", "  victime  ", "J'ai vu la victime.",
        textes_entites_person_location={"  la  victime  "},
    )
    assert statut == "bruit_extraction"
    assert "predicat_token_entite:victime" in motifs


def test_qualite_predicat_apostrophe_mot_compose():
    """Apostrophes et mots composés : préservés, pas de faux positif."""
    # "d'après" est un seul token, différent de "après".
    statut, motifs = NodeBuilder.classifie_qualite(
        "aller", "après", "Il est parti d'après le registre.",
        textes_entites_person_location={"d'après le registre"},
    )
    assert statut == "pertinent"
    assert motifs == []

    # Même mot composé avec apostrophe : match exact.
    statut, motifs = NodeBuilder.classifie_qualite(
        "aller", "d'après", "Il est parti d'après le registre.",
        textes_entites_person_location={"d'après le registre"},
    )
    assert statut == "bruit_extraction"
    assert "predicat_token_entite:d'après" in motifs


# ---------------------------------------------------------------------------
# Polarité : double négation (§8.1.2 point 3)
# ---------------------------------------------------------------------------

def test_polarite_double_negation_litote():
    """Double négation / litote → incertaine, jamais negative."""
    builder = NodeBuilder()
    pol, scope, _ = builder.calculer_polarite(
        "Il n'est pas impossible qu'il soit venu.", "impossible", 0, 60
    )
    assert pol == "incertaine"
    assert scope == "phrase_entiere"


def test_polarite_double_negation_sans_negation_simple():
    """Double négation vérifiée avant la négation simple."""
    builder = NodeBuilder()
    pol, scope, _ = builder.calculer_polarite(
        "Il n'est pas sans importance.", "importance", 0, 35
    )
    assert pol == "incertaine"


# ---------------------------------------------------------------------------
# Polarité : localisation de l'ancre dans phrase (offsets)
# ---------------------------------------------------------------------------

def test_polarite_ancre_non_dans_phrase():
    """Si le prédicat n'est pas dans phrase → inconnue / non_resolue (§8.1.2)."""
    builder = NodeBuilder()
    pol, scope, _ = builder.calculer_polarite(
        "Je suis allé au cinéma.", "manger", 0, 5
    )
    assert pol == "inconnue"
    assert scope == "non_resolue"


# ---------------------------------------------------------------------------
# Audit : réinitialisation entre appels (§8.3 V5)
# ---------------------------------------------------------------------------

def test_audit_reinitialise_entre_appels():
    """L'audit ne conserve pas les résultats d'un appel précédent."""
    builder = NodeBuilder()

    # Premier appel avec reclassification V1.
    entites_v1 = [
        {
            "id_entite": "CASE_111/interview_001#01:entity:10-20:person",
            "texte": "Hôtel Central",
            "type_entite": "PERSON",
            "id_passage": "CASE_111/interview_001#01",
        }
    ]
    raw1 = _g3_minimal(id_dossier="CASE_111", entites=entites_v1)
    nodes1 = builder.build_from_g3(raw1)
    audit1 = [a for a in nodes1.audit_reclassification if a["rule"] == "V1"]
    assert len(audit1) == 1

    # Deuxième appel sans reclassification : l'audit doit être vide.
    raw2 = _g3_minimal(id_dossier="CASE_222")
    nodes2 = builder.build_from_g3(raw2)
    assert nodes2.audit_reclassification == []


# ---------------------------------------------------------------------------
# Rejet des fichiers G3 invalides
# ---------------------------------------------------------------------------

def test_rejet_fichier_g3_invalide():
    """Un fichier G3 invalide lève une GraphValidationError."""
    builder = NodeBuilder()
    with pytest.raises(GraphValidationError):
        builder.build_from_g3({"schema_version": "2.0"})


# ---------------------------------------------------------------------------
# Qualité : prédicat = token d'entité liée par une relation G3 (§8.2)
# ---------------------------------------------------------------------------

def _evenement_avec_predicat(
    id_evenement: str,
    predicat: str,
    phrase: str,
    relations: list[dict] | None = None,
) -> dict:
    return {
        "id_evenement": id_evenement,
        "id_passage": "CASE_999/interview_001#01",
        "action": predicat,
        "predicat": predicat,
        "phrase": phrase,
        "debut": 0,
        "fin": len(phrase),
    }


def test_qualite_predicat_entite_liee_via_relation():
    """Prédicat = token d'entité PERSON liée par PARTICIPANT_IN -> bruit_extraction.

    La règle utilise les entités réellement liées par une relation G3,
    pas les seules entités présentes dans le passage.
    """
    entites = [
        {
            "id_entite": "CASE_999/interview_001#01:entity:0-5:person",
            "texte": "marcher",
            "type_entite": "PERSON",
            "id_passage": "CASE_999/interview_001#01",
        }
    ]
    id_evenement = "CASE_999/interview_001#01:event:0-10"
    evenements = [
        _evenement_avec_predicat(id_evenement, "marcher", "marcher"),
    ]
    relations = [
        {
            "id_relation": "R1",
            "id_evenement": id_evenement,
            "type_relation": "PARTICIPANT_IN",
            "id_entite": "CASE_999/interview_001#01:entity:0-5:person",
            "id_passage": "CASE_999/interview_001#01",
        }
    ]
    raw = _g3_minimal(entites=entites, evenements=evenements, relations=relations)
    builder = NodeBuilder()
    nodes = builder.build_from_g3(raw)

    evenement = next(
        e for e in nodes.evenements if e.id_evenement == id_evenement
    )
    assert evenement.statut_qualite == "bruit_extraction"
    assert any(
        motif.startswith("predicat_token_entite:")
        for motif in evenement.motifs_qualite
    )


def test_qualite_predicat_entite_non_liee_pas_bruit():
    """Prédicat = token d'entité présente dans le passage mais non liée -> pas bruit_extraction.

    La simple présence d'une entité PERSON dans le passage ne suffit pas
    (§8.2) : sans relation liant l'entité à l'événement, pas de bruit.
    """
    entites = [
        {
            "id_entite": "CASE_999/interview_001#01:entity:0-5:person",
            "texte": "marcher",
            "type_entite": "PERSON",
            "id_passage": "CASE_999/interview_001#01",
        }
    ]
    id_evenement = "CASE_999/interview_001#01:event:0-10"
    evenements = [
        _evenement_avec_predicat(id_evenement, "marcher", "marcher"),
    ]
    # Aucune relation liant l'entité à l'événement.
    raw = _g3_minimal(entites=entites, evenements=evenements, relations=[])
    builder = NodeBuilder()
    nodes = builder.build_from_g3(raw)

    evenement = next(
        e for e in nodes.evenements if e.id_evenement == id_evenement
    )
    assert evenement.statut_qualite != "bruit_extraction"
    assert "predicat_token_entite:marcher" not in evenement.motifs_qualite


# ---------------------------------------------------------------------------
# Polarité : référentiel des offsets (§8.1.2)
# ---------------------------------------------------------------------------

def test_polarite_offsets_g3_non_utilises_comme_offsets_phrase():
    """Les offsets G3 ne sont jamais utilisés comme offsets dans phrase.

    `calculer_polarite` cherche le prédicat dans `phrase` ; les offsets
    `debut_passage`/`fin_passage` (offsets passage.texte G3) ne le remplacent
    pas et ne déterminent pas la portée de l'ancre.
    """
    builder = NodeBuilder()
    phrase = "Il n'est pas impossible qu'il soit venu."

    # Offsets G3 absolus incohérents (0/0) : le résultat doit rester correct.
    pol, scope, _ = builder.calculer_polarite(
        phrase, "impossible", 0, 0
    )
    assert pol == "incertaine"
    assert scope == "phrase_entiere"

    # Même phrase avec des offsets différents : résultat identique (indépendant
    # des offsets G3).
    pol2, scope2, _ = builder.calculer_polarite(
        phrase, "impossible", 100, 200
    )
    assert pol2 == "incertaine"
    assert scope2 == "phrase_entiere"