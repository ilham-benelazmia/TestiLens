"""Tests G5 - étapes 7 à 11 sans serveur Neo4j, sur les JSON G3 réels."""

from __future__ import annotations

import copy
import json
from collections import Counter

import pytest

from scripts.build_graph import main
from src.graph.config import G3_DIR
from src.graph.graph_builder import (
    RapportConstruction,
    construire_entretien,
    construire_graphe,
    construire_par_dossier,
    controler,
    fusionner,
    lister_fichiers,
)
from src.graph.loader import (
    MARQUEUR_GRAPHE,
    TYPES_NOEUDS,
    ChargementError,
    aplatir_noeud,
    executer_par_lots,
    lignes_noeuds,
)
from src.graph.provenance_manager import (
    RELATIONS_DECLARATIVES,
    TYPES_RELATIONS,
    proprietes_relation,
)
from src.graph.relationship_builder import charger_relations
from src.graph.schemas import Relation
from src.graph.validator import GraphValidationError


def charger(id_entretien: str) -> dict:
    return json.loads((G3_DIR / f"{id_entretien}.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def corpus():
    """Graphes de tous les dossiers réels, et leur rapport."""
    rapport = RapportConstruction()
    graphes = dict(construire_par_dossier(lister_fichiers(G3_DIR), rapport))
    return graphes, rapport


@pytest.fixture()
def raw() -> dict:
    return charger("CASE_001/interview_001")


class FauxTx:
    """Enregistre les écritures ; `perte` simule des extrémités absentes."""

    def __init__(self, perte: int = 0):
        self.appels: list[tuple[str, list[dict]]] = []
        self.perte = perte

    def run(self, requete, lignes):
        self.appels.append((requete, lignes))
        total = len(lignes) - self.perte

        class Resultat:
            def single(self):
                return {"total": total}

        return Resultat()


# ---------------------------------------------------------------------------
# Corpus complet
# ---------------------------------------------------------------------------

def test_corpus_complet_sans_erreur(corpus):
    graphes, rapport = corpus
    assert rapport.erreurs == []
    assert rapport.entretiens_traites == 215
    assert len(graphes) == 60
    assert rapport.noeuds["Dossier"] == 60
    assert rapport.noeuds["Passage"] == 1505
    assert rapport.noeuds["Evenement"] == 2701


def test_toutes_les_relations_g3_sont_comptees(corpus):
    """Chaque relation G3 est chargée ou comptée comme ignorée."""
    _graphes, rapport = corpus
    attendu = Counter()
    for fichier in lister_fichiers(G3_DIR):
        for relation in json.loads(fichier.read_text(encoding="utf-8"))["relations"]:
            attendu[relation["type_relation"]] += 1
    assert attendu["PARTICIPANT_IN"] == (
        rapport.relations["IMPLIQUE_PERSONNE"]
        + rapport.ignorees["PARTICIPANT_IN_sans_entite"]
    )
    assert attendu["OCCURS_AT"] == rapport.relations["A_LIEU"]


def test_provenance_pointe_sur_le_texte_exact(corpus):
    """Les positions de chaque relation redonnent bien l'élément cité."""
    graphes, _rapport = corpus
    verifiees = 0
    for graphe in graphes.values():
        passages = {p.id_passage: p for p in graphe.noeuds.passages}
        evenements = {e.id_evenement: e for e in graphe.noeuds.evenements}
        for element in graphe.relations:
            if element.relation.type not in RELATIONS_DECLARATIVES:
                continue
            p = element.provenance
            passage = passages[p.id_passage]
            assert not passage.est_doublon
            assert passage.debut_original <= p.debut_original
            assert p.fin_original <= passage.fin_original
            if element.relation.type == "CITE_EVENEMENT":
                extrait = passage.texte[p.debut_passage : p.fin_passage]
                assert extrait == evenements[p.id_evenement_g3].predicat
            verifiees += 1
    assert verifiees == 2701 + 88 + 220 + 121 + 53


def test_dates_gardent_leur_source_g3(corpus):
    graphes, _rapport = corpus
    valeurs = [
        v
        for g in graphes.values()
        for e in g.noeuds.evenements
        for v in [*e.dates_citees, *e.heures_citees]
    ]
    assert len(valeurs) == 185
    assert all(v.id_entite_g3 and v.id_relation_g3 for v in valeurs)
    # Une date partielle le reste : aucune année n'est ajoutée.
    partielles = [v for v in valeurs if v.statut_temporel == "partielle"]
    assert len(partielles) == 2
    assert all(v.valeur_normalisee.startswith("--") for v in partielles)


def test_expressions_relatives_conservees(corpus):
    graphes, _rapport = corpus
    assert any(
        e.expressions_temporelles_relatives
        for g in graphes.values()
        for e in g.noeuds.evenements
    )


def test_identifiants_de_relations_uniques(corpus):
    graphes, _rapport = corpus
    ids = [r.relation.id_relation_g5 for g in graphes.values() for r in g.relations]
    assert len(ids) == len(set(ids))


def test_aucune_entite_a_la_fois_personne_et_lieu(corpus):
    graphes, rapport = corpus
    for graphe in graphes.values():
        personnes = {i for p in graphe.noeuds.personnes for i in p.ids_entites_g3}
        lieux = {i for lieu in graphe.noeuds.lieux for i in lieu.ids_entites_g3}
        assert not personnes & lieux
    assert rapport.ignorees["lieu_reclassifie_en_personne"] == 6


# ---------------------------------------------------------------------------
# Relations et fusion
# ---------------------------------------------------------------------------

def test_types_de_relations_identiques_au_contrat():
    contrat = set(Relation.model_fields["type"].annotation.__args__)
    assert set(TYPES_RELATIONS) == contrat


def test_participant_sans_entite_ignore(raw):
    graphe = construire_entretien(raw)
    assert "IMPLIQUE_PERSONNE" not in graphe.volumes_relations()
    assert graphe.ignorees["PARTICIPANT_IN_sans_entite"] == 18


def test_construction_ne_modifie_pas_le_json(raw):
    avant = copy.deepcopy(raw)
    construire_entretien(raw)
    assert raw == avant


def test_fusion_cumule_les_entites_et_garde_le_premier_entretien():
    graphes = [
        construire_entretien(charger(f"CASE_001/interview_00{n}")) for n in (3, 1, 2)
    ]
    fusion = fusionner(graphes)
    site = next(lieu for lieu in fusion.noeuds.lieux if lieu.type_lieu == "site")
    entretiens = {i.split("#")[0] for i in site.ids_entites_g3}
    assert entretiens == {f"CASE_001/interview_00{n}" for n in (1, 2, 3)}

    assert len(fusion.noeuds.dossiers) == 1
    dossier = fusion.noeuds.dossiers[0]
    assert dossier.id_entretien_reference == "CASE_001/interview_001"
    centrale = [r for r in fusion.relations if r.relation.type == "A_PERSONNE_CENTRALE"]
    assert len(centrale) == 1
    assert centrale[0].relation.id_entretien == "CASE_001/interview_001"


def test_fusion_refuse_les_contradictions(raw):
    autre = charger("CASE_001/interview_002")
    autre["metadonnees"]["dossier"]["titre"] = "Autre titre"
    with pytest.raises(GraphValidationError, match="contradictoires"):
        fusionner([construire_entretien(raw), construire_entretien(autre)])


def test_controle_detecte_une_extremite_absente(raw):
    graphe = construire_entretien(raw)
    graphe.noeuds.evenements.pop()
    with pytest.raises(GraphValidationError, match="Evenement .* absent"):
        controler(graphe)


# ---------------------------------------------------------------------------
# Préparation Neo4j
# ---------------------------------------------------------------------------

def _valeur_neo4j_valide(valeur) -> bool:
    simples = (str, int, float, bool)
    if isinstance(valeur, list):
        return all(isinstance(v, simples) for v in valeur)
    return valeur is None or isinstance(valeur, simples)


def test_proprietes_acceptees_par_neo4j(corpus):
    graphes, _rapport = corpus
    for graphe in graphes.values():
        for attribut, _cle in TYPES_NOEUDS.values():
            for noeud in getattr(graphe.noeuds, attribut):
                props = aplatir_noeud(noeud)
                assert props["graphe"] == MARQUEUR_GRAPHE
                assert all(_valeur_neo4j_valide(v) for v in props.values())
        for element in graphe.relations:
            assert all(
                _valeur_neo4j_valide(v) for v in proprietes_relation(element).values()
            )


def test_date_entretien_inconnue_explicite(raw):
    props = aplatir_noeud(construire_entretien(raw).noeuds.entretiens[0])
    assert props["date_entretien_normalisee"] is None
    assert props["date_entretien_statut"] == "inconnue"


def test_listes_cumulatives_separees_des_proprietes(raw):
    """`SET n += props` ne doit pas écraser les listes d'autres entretiens."""
    lignes = lignes_noeuds("Lieu", construire_entretien(raw).noeuds.lieux)
    assert all("ids_entites_g3" not in ligne["props"] for ligne in lignes)
    assert any(ligne["cumul"]["ids_entites_g3"] for ligne in lignes)


def test_chargement_incomplet_detecte(raw):
    graphe = construire_entretien(raw)
    with pytest.raises(ChargementError, match="attendus"):
        charger_relations(FauxTx(perte=1), graphe.relations)


def test_ecriture_par_lots():
    tx = FauxTx()
    assert executer_par_lots(tx, "R", [{}] * 1200, "x") == 1200
    assert [len(lignes) for _requete, lignes in tx.appels] == [500, 500, 200]


# ---------------------------------------------------------------------------
# Sélection, erreurs et script
# ---------------------------------------------------------------------------

def test_limite_donne_un_lot_varie():
    fichiers = lister_fichiers(G3_DIR, limite=10)
    assert len({f.parent.name for f in fichiers}) == 10


def test_selection_introuvable():
    with pytest.raises(FileNotFoundError):
        lister_fichiers(G3_DIR, entretien="CASE_999/interview_001")
    with pytest.raises(FileNotFoundError):
        lister_fichiers(G3_DIR, dossiers=["CASE_999"])


def test_fichier_invalide_signale_sans_bloquer(tmp_path, raw):
    dossier = tmp_path / "CASE_001"
    dossier.mkdir()
    (dossier / "interview_001.json").write_text(json.dumps(raw), encoding="utf-8")
    (dossier / "interview_002.json").write_text("{invalide", encoding="utf-8")
    rapport = construire_graphe(lister_fichiers(tmp_path))
    assert rapport.entretiens_traites == 1
    assert [e["source"] for e in rapport.erreurs] == ["CASE_001/interview_002"]


def test_script_dry_run_et_rapport(tmp_path, capsys):
    sortie = tmp_path / "rapport.json"
    code = main(
        ["--dry-run", "--entretien", "CASE_001/interview_001", "--rapport", str(sortie)]
    )
    assert code == 0
    assert "Entretiens traités : 1" in capsys.readouterr().out
    assert json.loads(sortie.read_text(encoding="utf-8"))["noeuds"]["Evenement"] == 15


def test_script_selection_introuvable(capsys):
    assert main(["--dry-run", "--dossier", "CASE_999"]) == 1
    assert "ERREUR" in capsys.readouterr().out
