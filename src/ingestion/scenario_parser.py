"""ETAPE 2 (suite) - Analyse d'un scenario.pdf : metadonnees du dossier.

On n'extrait que l'en-tete du dossier (titre, categorie, date des faits, lieu, personne centrale).
Le texte complet du scenario est conserve tel quel par le depot (document de dossier) ;
il reste NON indexe par defaut car il reprend la chronologie et les elements de la verite terrain.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date

from .text_utils import normalize_ws

_MONTHS = {
    "janvier": 1, "février": 2, "mars": 3, "avril": 4, "mai": 5, "juin": 6,
    "juillet": 7, "août": 8, "septembre": 9, "octobre": 10, "novembre": 11, "décembre": 12,
}

_TITLE_RE = re.compile(r"^(?P<case>CASE_\d+)\s+—\s+(?P<titre>.+?)\s*$")
_SUBTITLE_RE = re.compile(r"^(?P<cat>.+?)\s*\|\s*(?P<fictif>Dossier fictif)\b.*$")
# Greedy sur l'incident : on coupe sur le DERNIER « à » avant « , situé »
_FACTS_RE = re.compile(
    r"Le dossier concerne (?P<incident>.+) à (?P<site>[^,]+?), situé (?P<voie>[^,]+?), "
    r"le (?P<jour>\d{1,2}) (?P<mois>[^\s\d]+) (?P<annee>\d{4})\."
)
_CENTRAL_RE = re.compile(r"La personne au centre du dossier est (?P<nom>[^.]+?)\.")


class ScenarioParseError(Exception):
    """Le scenario ne respecte pas la structure attendue."""


@dataclass
class ParsedScenario:
    texte_original: str
    id_dossier: str
    titre: str
    categorie: str
    fictif: bool
    incident: str
    site: str
    voie: str
    date_faits_texte: str  # tel qu'ecrit : « 03 mars 2025 »
    date_faits: date | None  # version ISO si le mois est reconnu
    personne_centrale: str | None


def parse_scenario(text: str) -> ParsedScenario:
    non_empty = [ln.strip() for ln in text.split("\n") if ln.strip()]
    if len(non_empty) < 3:
        raise ScenarioParseError("Scenario trop court")
    m_title = _TITLE_RE.match(non_empty[0])
    if not m_title:
        raise ScenarioParseError(f"Titre inattendu : {non_empty[0]!r}")
    m_sub = _SUBTITLE_RE.match(non_empty[1])
    if not m_sub:
        raise ScenarioParseError(f"Sous-titre inattendu : {non_empty[1]!r}")

    flat = normalize_ws(text)
    m_facts = _FACTS_RE.search(flat)
    if not m_facts:
        raise ScenarioParseError("Phrase de presentation du dossier introuvable")

    mois = m_facts.group("mois").lower()
    d = None
    if mois in _MONTHS:
        d = date(int(m_facts.group("annee")), _MONTHS[mois], int(m_facts.group("jour")))
    m_central = _CENTRAL_RE.search(flat)

    return ParsedScenario(
        texte_original=text,
        id_dossier=m_title.group("case"),
        titre=m_title.group("titre"),
        categorie=m_sub.group("cat").strip(),
        fictif=True,
        incident=m_facts.group("incident").strip(),
        site=m_facts.group("site").strip(),
        voie=m_facts.group("voie").strip(),
        date_faits_texte=f"{m_facts.group('jour')} {m_facts.group('mois')} {m_facts.group('annee')}",
        date_faits=d,
        personne_centrale=m_central.group("nom").strip() if m_central else None,
    )
