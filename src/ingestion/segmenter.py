"""ETAPE 3 - Decoupage d'un entretien en passages sources.

Un passage = une unite citable par G3 (NLP), G4 (RAG) et G5 (graphe) :
    - la Déclaration                       (type "declaration")
    - chaque question du questionnaire     (type "question")
    - chaque reponse du questionnaire      (type "reponse")
Ces passages correspondent au « Passage source » du livrable (§5.1 : declaration ou reponse du questionnaire).

Regles :
    * `debut` / `fin` sont des positions dans la TRANSCRIPTION ORIGINALE (jamais dans un texte nettoye).
    * `texte` est le texte du passage avec espaces normalises (retours a la ligne joints), de sorte
      que « 07\\nh 42 » devienne « 07 h 42 ». L'original reste intact dans l'entretien.
    * Une reponse identique a la Déclaration est marquee `doublon_de_ordre` (le corpus repete la
      Déclaration mot pour mot dans la reponse a « Qu'avez-vous constate personnellement ? »).
      Le passage est conserve ; le drapeau evite de compter deux fois le meme fait en aval.
"""
from __future__ import annotations

from dataclasses import dataclass

from .interview_parser import ParsedInterview
from .text_utils import normalize_ws

TYPE_DECLARATION = "declaration"
TYPE_QUESTION = "question"
TYPE_REPONSE = "reponse"

SECTION_DECLARATION = "declaration"
SECTION_QA = "questions_reponses"


@dataclass(frozen=True)
class PassageDraft:
    ordre: int  # 1, 2, 3... dans l'entretien
    section: str
    type_passage: str
    texte: str  # espaces normalises
    debut: int  # position dans la transcription originale
    fin: int
    question_ordre: int | None = None  # pour une reponse : ordre de sa question
    doublon_de_ordre: int | None = None  # ordre du passage dont celui-ci est la copie exacte


def segment_interview(parsed: ParsedInterview) -> list[PassageDraft]:
    raw = parsed.texte_original
    drafts: list[PassageDraft] = []

    decl_text = normalize_ws(parsed.declaration.slice(raw))
    drafts.append(
        PassageDraft(1, SECTION_DECLARATION, TYPE_DECLARATION, decl_text,
                     parsed.declaration.debut, parsed.declaration.fin)
    )

    ordre = 2
    for qa in parsed.qas:
        q_ordre = ordre
        drafts.append(
            PassageDraft(q_ordre, SECTION_QA, TYPE_QUESTION, normalize_ws(qa.question.slice(raw)),
                         qa.question.debut, qa.question.fin)
        )
        a_text = normalize_ws(qa.answer.slice(raw))
        drafts.append(
            PassageDraft(
                q_ordre + 1, SECTION_QA, TYPE_REPONSE, a_text, qa.answer.debut, qa.answer.fin,
                question_ordre=q_ordre,
                doublon_de_ordre=1 if a_text == decl_text else None,
            )
        )
        ordre += 2
    return drafts


def verify_offsets(parsed: ParsedInterview, drafts: list[PassageDraft]) -> None:
    """Controle d'integrite : texte(passage) == normalisation de original[debut:fin]."""
    raw = parsed.texte_original
    for d in drafts:
        if not (0 <= d.debut < d.fin <= len(raw)):
            raise ValueError(f"Positions invalides pour le passage {d.ordre}")
        if normalize_ws(raw[d.debut : d.fin]) != d.texte:
            raise ValueError(f"Positions incoherentes avec le texte original (passage {d.ordre})")
