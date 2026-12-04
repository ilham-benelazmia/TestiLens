"""ETAPE 2 - Analyse de la structure fixe d'un PDF d'entretien.

Structure attendue (verifiee sur les 215 entretiens du corpus) :

    CASE_001 — Entretien interview_001
    <Nom> | <role> | Declaration fictive
    Identification        (Nom — / Role — / Affaire — CASE_xxx — titre)
    Déclaration
    Questions et réponses (Question ? — Reponse, plusieurs entrees)
    Périmètre de connaissance
    Fin de l'entretien

Le parseur ne modifie jamais le texte : il renvoie des positions (Span) dans le texte original.
Les titres de section sont reconnus comme LIGNES ENTIERES (le mot "Déclaration" apparait aussi
dans l'en-tete « Déclaration fictive »).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .text_utils import Span, block_span, index_lines, normalize_ws

SECTION_IDENTIFICATION = "Identification"
SECTION_DECLARATION = "Déclaration"
SECTION_QA = "Questions et réponses"
SECTION_SCOPE = "Périmètre de connaissance"
SECTION_END = "Fin de l'entretien"
SECTIONS_ORDER = [SECTION_IDENTIFICATION, SECTION_DECLARATION, SECTION_QA, SECTION_SCOPE, SECTION_END]

# Dans « Périmètre de connaissance », le paragraphe generique commence par cette phrase.
# Le perimetre propre au temoin est tout ce qui precede.
SCOPE_BOILERPLATE_MARKER = "Le témoin distingue"

_TITLE_RE = re.compile(r"^(?P<case>CASE_\d+)\s+—\s+Entretien\s+(?P<code>\S+)\s*$")
_NOM_RE = re.compile(r"^Nom\s+—\s+(?P<v>.+?)\s*$")
_ROLE_RE = re.compile(r"^Rôle\s+—\s+(?P<v>.+?)\s*$")
_AFFAIRE_RE = re.compile(r"^Affaire\s+—\s+(?P<case>CASE_\d+)\s+—\s+(?P<titre>.+?)\s*$")
# Debut d'une entree Q/R : « Question ? — debut de la reponse »
_QA_START_RE = re.compile(r"^(?P<lead>\s*)(?P<q>[^?\n]{3,300}\?)[ \t]+—(?:[ \t]+(?P<a>.*))?$")


class InterviewParseError(Exception):
    """Le PDF ne respecte pas la structure attendue."""


@dataclass(frozen=True)
class ParsedQA:
    question: Span
    answer: Span


@dataclass
class ParsedInterview:
    texte_original: str
    id_dossier: str
    code_entretien: str  # ex. interview_001 (unique seulement dans le dossier)
    titre_dossier: str
    nom: str
    role: str
    perimetre_connaissance: str
    declaration: Span
    qas: list[ParsedQA] = field(default_factory=list)


def _find_section_lines(lines) -> dict[str, int]:
    found: dict[str, int] = {}
    for i, ln in enumerate(lines):
        title = ln.texte.strip()
        if title in SECTIONS_ORDER and title not in found:
            found[title] = i
    missing = [s for s in SECTIONS_ORDER if s not in found]
    if missing:
        raise InterviewParseError(f"Sections manquantes : {missing}")
    idx = [found[s] for s in SECTIONS_ORDER]
    if idx != sorted(idx):
        raise InterviewParseError("Les sections ne sont pas dans l'ordre attendu")
    return found


def parse_interview(text: str) -> ParsedInterview:
    lines = index_lines(text)
    first_line = next((ln.texte.strip() for ln in lines if ln.texte.strip()), "")
    m_title = _TITLE_RE.match(first_line)
    if not m_title:
        raise InterviewParseError(f"Titre inattendu : {first_line!r}")

    sec = _find_section_lines(lines)

    # --- Identification ---
    nom = role = titre = case_affaire = None
    for ln in lines[sec[SECTION_IDENTIFICATION] + 1 : sec[SECTION_DECLARATION]]:
        t = ln.texte.strip()
        if (m := _NOM_RE.match(t)):
            nom = m.group("v")
        elif (m := _ROLE_RE.match(t)):
            role = m.group("v")
        elif (m := _AFFAIRE_RE.match(t)):
            case_affaire, titre = m.group("case"), m.group("titre")
    if not (nom and role and titre and case_affaire):
        raise InterviewParseError(
            f"Identification incomplete (nom={nom!r}, role={role!r}, affaire={case_affaire!r})"
        )
    if case_affaire != m_title.group("case"):
        raise InterviewParseError(
            f"Dossier incoherent : titre={m_title.group('case')} / identification={case_affaire}"
        )

    # --- Declaration ---
    decl = block_span(lines, sec[SECTION_DECLARATION] + 1, sec[SECTION_QA] - 1)
    if decl is None:
        raise InterviewParseError("Section Déclaration vide")

    # --- Questions et reponses ---
    qas: list[ParsedQA] = []
    cur = None  # dict(q=Span, a_start=int|None, a_end=int|None)

    def close():
        if cur is None:
            return
        if cur["a_start"] is None:
            raise InterviewParseError(f"Question sans reponse : {cur['q'].slice(text)!r}")
        qas.append(ParsedQA(cur["q"], Span(cur["a_start"], cur["a_end"])))

    for ln in lines[sec[SECTION_QA] + 1 : sec[SECTION_SCOPE]]:
        if not ln.texte.strip():
            continue
        m = _QA_START_RE.match(ln.texte)
        if m:
            close()
            q_span = Span(ln.debut + m.start("q"), ln.debut + m.end("q"))
            a_text = m.group("a")
            if a_text and a_text.strip():
                a_start = ln.debut + m.start("a")
                a_end = ln.fin - (len(ln.texte) - len(ln.texte.rstrip()))
                cur = {"q": q_span, "a_start": a_start, "a_end": a_end}
            else:
                cur = {"q": q_span, "a_start": None, "a_end": None}
        else:
            if cur is None:
                raise InterviewParseError(f"Texte avant la premiere question : {ln.texte!r}")
            start = ln.debut + (len(ln.texte) - len(ln.texte.lstrip()))
            end = ln.fin - (len(ln.texte) - len(ln.texte.rstrip()))
            if cur["a_start"] is None:
                cur["a_start"] = start
            cur["a_end"] = end
    close()
    if not qas:
        raise InterviewParseError("Aucune paire question/reponse trouvee")

    # --- Perimetre de connaissance (attribut de la personne) ---
    scope_lines = lines[sec[SECTION_SCOPE] + 1 : sec[SECTION_END]]
    kept = []
    for ln in scope_lines:
        if ln.texte.strip().startswith(SCOPE_BOILERPLATE_MARKER):
            break
        kept.append(ln.texte)
    perimetre = normalize_ws(" ".join(kept))
    if not perimetre:
        raise InterviewParseError("Périmètre de connaissance vide")

    return ParsedInterview(
        texte_original=text,
        id_dossier=case_affaire,
        code_entretien=m_title.group("code"),
        titre_dossier=titre,
        nom=nom,
        role=role,
        perimetre_connaissance=perimetre,
        declaration=decl,
        qas=qas,
    )
