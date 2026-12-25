
"""Tests unitaires du moteur de comparaison G6."""

import pytest

from src.graph.schemas import Evenement, ValeurTemporelle
from src.comparison.schemas import DemandeComparaison
from src.comparison.engine import MoteurComparaison, comparer_evenements


def make_date(
    value: str,
    *,
    precision: str = "jour",
    approximate: bool = False,
    status: str = "complete",
) -> ValeurTemporelle:
    return ValeurTemporelle(
        valeur_originale=value,
        valeur_normalisee=value,
        precision=precision,
        est_approximative=approximate,
        statut_temporel=status,
        source_temporelle="extrait_entretien",
    )


def make_event(
    number: int,
    *,
    interview: str | None = None,
    phrase: str = "Il a vu la voiture",
    polarity: str = "affirmative",
    polarity_scope: str = "proposition",
    event_date: ValeurTemporelle | None = None,
    quality: str = "pertinent",
) -> Evenement:
    interview_id = interview or f"interview_{number:03d}"

    return Evenement(
        id_evenement=f"CASE_001:event:{number:03d}",
        id_dossier="CASE_001",
        id_entretien=interview_id,
        id_passage=f"CASE_001/{interview_id}#01",
        action="voir",
        predicat="une voiture",
        phrase=phrase,
        debut_passage=0,
        fin_passage=len(phrase),
        debut_original=0,
        fin_original=len(phrase),
        nb_dates_citees=1 if event_date else 0,
        dates_citees=[event_date] if event_date is not None else [],
        nb_heures_citees=0,
        heures_citees=[],
        date_evenement=event_date,
        polarite=polarity,
        polarite_scope=polarity_scope,
        statut_qualite=quality,
    )


def compare(event_a: Evenement, event_b: Evenement):
    demande = DemandeComparaison(
        id_dossier="CASE_001",
        evenements=[event_a, event_b],
    )
    return comparer_evenements(demande)


def test_information_coherente():
    result = compare(make_event(1), make_event(2))

    assert len(result.observations) == 1
    assert result.observations[0].categorie == "information_coherente"
    assert result.statut == "termine"


def test_nouveau_detail():
    event_a = make_event(1, phrase="Il a vu la voiture")
    event_b = make_event(2, phrase="Il a vu la voiture rouge")

    result = compare(event_a, event_b)

    assert len(result.observations) == 1
    assert result.observations[0].categorie == "nouveau_detail"


def test_correction_explicite():
    event_a = make_event(1)
    event_b = make_event(
        2,
        phrase="Je corrige : il a vu la voiture rouge",
    )

    result = compare(event_a, event_b)

    assert len(result.observations) == 1
    assert result.observations[0].categorie == "correction"
    assert result.observations[0].necessite_verification_humaine is True


def test_contradiction_potentielle_meme_date():
    event_a = make_event(
        1,
        polarity="affirmative",
        event_date=make_date("2026-04-12"),
    )
    event_b = make_event(
        2,
        polarity="negative",
        event_date=make_date("2026-04-12"),
    )

    result = compare(event_a, event_b)

    assert len(result.observations) == 1
    assert result.observations[0].categorie == "contradiction_potentielle"
    assert result.observations[0].relation_temporelle == "identique"


def test_polarites_opposees_dates_incomparables():
    event_a = make_event(
        1,
        polarity="affirmative",
        event_date=make_date(
            "avril 2026",
            precision="inconnue",
            status="partielle",
        ),
    )
    event_b = make_event(
        2,
        polarity="negative",
        event_date=make_date("2026-04-12"),
    )

    result = compare(event_a, event_b)

    assert len(result.observations) == 1
    assert result.observations[0].categorie == "ambiguite"
    assert result.observations[0].relation_temporelle == "incomparable"


def test_variation_temporelle():
    event_a = make_event(
        1,
        event_date=make_date("2026-04-10"),
    )
    event_b = make_event(
        2,
        event_date=make_date("2026-04-12"),
    )

    result = compare(event_a, event_b)

    assert len(result.observations) == 1
    assert result.observations[0].categorie == "variation_temporelle"
    assert result.observations[0].relation_temporelle == "anterieur"


def test_date_approximative_non_comparee_comme_exacte():
    event_a = make_event(
        1,
        event_date=make_date(
            "vers avril 2026",
            precision="inconnue",
            approximate=True,
            status="partielle",
        ),
    )
    event_b = make_event(
        2,
        event_date=make_date("2026-04-12"),
    )

    result = compare(event_a, event_b)

    assert len(result.observations) == 1
    assert result.observations[0].relation_temporelle == "incomparable"
    assert result.observations[0].categorie == "information_coherente"


def test_ambiguite_polarite_inconnue():
    event_a = make_event(1)
    event_b = make_event(2, polarity="inconnue")

    result = compare(event_a, event_b)

    assert len(result.observations) == 1
    assert result.observations[0].categorie == "ambiguite"


def test_negation_ne_devient_pas_nouveau_detail():
    event_a = make_event(
        1,
        phrase="Il a vu la voiture",
        polarity="affirmative",
    )
    event_b = make_event(
        2,
        phrase="Il n'a pas vu la voiture rouge",
        polarity="affirmative",
    )

    result = compare(event_a, event_b)

    assert result.observations == []
    assert result.statut == "insuffisant"


def test_meme_entretien_non_compare():
    event_a = make_event(1, interview="interview_001")
    event_b = make_event(2, interview="interview_001")

    result = compare(event_a, event_b)

    assert result.observations == []
    assert result.statut == "insuffisant"


def test_omission_ne_devient_pas_contradiction():
    event_a = make_event(1, phrase="Il a vu la voiture")
    event_b = make_event(2, phrase="Il est arrivé au domicile")

    result = compare(event_a, event_b)

    assert result.observations == []
    assert result.statut == "insuffisant"


def test_preuves_sources_conservees():
    event_a = make_event(1)
    event_b = make_event(2)

    result = compare(event_a, event_b)
    observation = result.observations[0]

    assert len(observation.preuves) == 2
    assert observation.preuves[0].id_evenement == event_a.id_evenement
    assert observation.preuves[1].id_evenement == event_b.id_evenement
    assert observation.preuves[0].id_passage == event_a.id_passage
    assert observation.preuves[1].id_passage == event_b.id_passage
    assert observation.preuves[0].extrait == event_a.phrase
    assert observation.preuves[1].extrait == event_b.phrase


def test_evenement_a_verifier_exclu_par_defaut():
    event_a = make_event(1)
    event_b = make_event(2, quality="a_verifier")

    with pytest.raises(ValueError, match="explicitement autorisé"):
        DemandeComparaison(
            id_dossier="CASE_001",
            evenements=[event_a, event_b],
        )


def test_evenement_a_verifier_peut_etre_inclus():
    event_a = make_event(1)
    event_b = make_event(2, quality="a_verifier")

    demande = DemandeComparaison(
        id_dossier="CASE_001",
        evenements=[event_a, event_b],
        inclure_evenements_a_verifier=True,
    )

    result = MoteurComparaison().comparer(demande)

    assert result.observations == []
    assert result.statut == "insuffisant"


def test_dossier_different_refuse():
    event_a = make_event(1)
    event_b = make_event(2)

    event_b.id_dossier = "CASE_002"

    with pytest.raises(ValueError):
        DemandeComparaison(
            id_dossier="CASE_001",
            evenements=[event_a, event_b],
        )
