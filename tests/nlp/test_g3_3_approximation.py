from types import SimpleNamespace

from src.nlp.normalization.normalizer import normalize_time


def test_normalize_time_exact_no_prefix():
    r = normalize_time("20 h")
    assert r["valeur_normalisee"] == "20:00"
    assert r["approximative"] is False


def test_normalize_time_exact_a_prefix():
    r = normalize_time("à 20 h")
    assert r["valeur_normalisee"] == "20:00"
    assert r["approximative"] is False


def test_normalize_time_vers():
    r = normalize_time("vers 20 h")
    assert r["valeur_normalisee"] == "20:00"
    assert r["approximative"] is True


def test_normalize_time_environ():
    r = normalize_time("environ 20 h")
    assert r["valeur_normalisee"] == "20:00"
    assert r["approximative"] is True


def test_normalize_time_environ_a():
    r = normalize_time("environ à 20 h")
    assert r["valeur_normalisee"] == "20:00"
    assert r["approximative"] is True


def test_normalize_time_aux_alentours():
    r = normalize_time("aux alentours de 20 h")
    assert r["valeur_normalisee"] == "20:00"
    assert r["approximative"] is True


def test_normalize_time_exact_minutes():
    r = normalize_time("à 20 h 30")
    assert r["valeur_normalisee"] == "20:30"
    assert r["approximative"] is False


def test_normalize_time_vers_minutes():
    r = normalize_time("vers 20 h 30")
    assert r["valeur_normalisee"] == "20:30"
    assert r["approximative"] is True


def test_normalize_time_exact_21():
    r = normalize_time("à 21 h")
    assert r["valeur_normalisee"] == "21:00"
    assert r["approximative"] is False


def test_normalize_time_vers_21():
    r = normalize_time("vers 21 h")
    assert r["valeur_normalisee"] == "21:00"
    assert r["approximative"] is True


def test_normalize_time_preserves_original():
    r = normalize_time("vers 20 h")
    assert r["valeur_originale"] == "vers 20 h"


def test_normalize_time_invalid():
    r = normalize_time("25 h 70")
    assert r["valeur_normalisee"] is None
    assert r["statut_normalisation"] == "invalid"
    assert r["approximative"] is False


def test_normalize_time_unresolved():
    r = normalize_time("8 heures")
    assert r["valeur_normalisee"] is None
    assert r["statut_normalisation"] == "unresolved"
    assert r["approximative"] is False


def test_normalize_time_vers_midi():
    r = normalize_time("vers midi")
    assert r["valeur_normalisee"] == "12:00"
    assert r["approximative"] is True
