
import pytest
from pydantic import ValidationError

from src.comparison.schemas import (
    DemandeComparaison,
    PreuveSource,
    ObservationComparaison,
    ResultatComparaison,
)
from src.graph.schemas import Evenement


EVENT_1 = "CASE_001:event:001"
EVENT_2 = "CASE_001:event:002"


def make_event(
    event_id: str,
    interview_id: str = "CASE_001/interview_001",
    passage_id: str = "CASE_001/interview_001#01",
) -> Evenement:
    return Evenement(
        id_evenement=event_id,
        id_dossier="CASE_001",
        id_entretien=interview_id,
        id_passage=passage_id,
        action="rencontrer",
        predicat="personne rencontrée",
        phrase="J'ai rencontré une personne.",
        debut_passage=0,
        fin_passage=30,
        debut_original=0,
        fin_original=30,
        nb_dates_citees=0,
        dates_citees=[],
        nb_heures_citees=0,
        heures_citees=[],
        multi_temporalite_detectee=False,
        polarite="affirmative",
        polarite_scope="proposition",
        statut_qualite="pertinent",
    )


def make_evidence(
    event_id: str,
    interview_id: str = "CASE_001/interview_001",
    passage_id: str = "CASE_001/interview_001#01",
) -> PreuveSource:
    return PreuveSource(
        id_dossier="CASE_001",
        id_entretien=interview_id,
        id_passage=passage_id,
        id_evenement=event_id,
        extrait="J'ai rencontré une personne.",
        debut_original=0,
        fin_original=30,
    )


def make_observation() -> ObservationComparaison:
    return ObservationComparaison(
        id_observation="OBS_001",
        id_dossier="CASE_001",
        categorie="information_coherente",
        description="Les deux déclarations sont compatibles.",
        justification="Les extraits décrivent le même fait.",
        ids_evenements=[EVENT_1, EVENT_2],
        preuves=[
            make_evidence(EVENT_1),
            make_evidence(
                EVENT_2,
                "CASE_001/interview_002",
                "CASE_001/interview_002#01",
            ),
        ],
    )


def test_demande_accepte_deux_evenements():
    request = DemandeComparaison(
        id_dossier="CASE_001",
        evenements=[
            make_event(EVENT_1),
            make_event(
                EVENT_2,
                "CASE_001/interview_002",
                "CASE_001/interview_002#01",
            ),
        ],
    )

    assert len(request.evenements) == 2


def test_demande_refuse_un_autre_dossier():
    event_2 = make_event(EVENT_2).model_copy(
        update={"id_dossier": "CASE_002"}
    )

    with pytest.raises(ValidationError):
        DemandeComparaison(
            id_dossier="CASE_001",
            evenements=[
                make_event(EVENT_1),
                event_2,
            ],
        )


def test_demande_refuse_evenements_dupliques():
    event = make_event(EVENT_1)

    with pytest.raises(ValidationError):
        DemandeComparaison(
            id_dossier="CASE_001",
            evenements=[event, event],
        )


def test_preuve_refuse_offsets_invalides():
    with pytest.raises(ValidationError):
        PreuveSource(
            id_dossier="CASE_001",
            id_entretien="CASE_001/interview_001",
            id_passage="CASE_001/interview_001#01",
            id_evenement=EVENT_1,
            extrait="Texte",
            debut_original=20,
            fin_original=10,
        )


def test_observation_accepte_preuves_tracees():
    observation = make_observation()

    assert len(observation.preuves) == 2
    assert observation.necessite_verification_humaine is True


def test_observation_refuse_preuve_autre_dossier():
    invalid_evidence = make_evidence(EVENT_1).model_copy(
        update={"id_dossier": "CASE_002"}
    )

    with pytest.raises(ValidationError):
        ObservationComparaison(
            id_observation="OBS_002",
            id_dossier="CASE_001",
            categorie="contradiction_potentielle",
            description="Différence observée.",
            justification="Les deux extraits doivent être examinés.",
            ids_evenements=[EVENT_1],
            preuves=[invalid_evidence],
        )


def test_resultat_comparaison_valide():
    result = ResultatComparaison(
        id_dossier="CASE_001",
        ids_evenements_analyses=[EVENT_1, EVENT_2],
        observations=[make_observation()],
    )

    assert result.statut == "termine"
    assert len(result.observations) == 1


def test_resultat_insuffisant_sans_observations():
    result = ResultatComparaison(
        id_dossier="CASE_001",
        ids_evenements_analyses=[EVENT_1, EVENT_2],
        observations=[],
        statut="insuffisant",
        message="Les éléments disponibles ne permettent pas de comparer.",
    )

    assert result.statut == "insuffisant"
    assert result.observations == []


def test_resultat_insuffisant_refuse_observations():
    with pytest.raises(ValidationError):
        ResultatComparaison(
            id_dossier="CASE_001",
            ids_evenements_analyses=[EVENT_1, EVENT_2],
            observations=[make_observation()],
            statut="insuffisant",
        )
