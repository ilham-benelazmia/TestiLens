"""Utilitaires texte partages par les parseurs et le segmenteur."""
from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Span:
    """Intervalle [debut, fin[ de caracteres dans le texte original."""

    debut: int
    fin: int

    def slice(self, text: str) -> str:
        return text[self.debut : self.fin]


@dataclass(frozen=True)
class Line:
    debut: int  # position du premier caractere de la ligne dans le texte
    fin: int  # position apres le dernier caractere (sans le \n)
    texte: str


def index_lines(text: str) -> list[Line]:
    """Decoupe le texte en lignes en gardant leurs positions exactes."""
    lines: list[Line] = []
    pos = 0
    for raw in text.split("\n"):
        lines.append(Line(pos, pos + len(raw), raw))
        pos += len(raw) + 1
    return lines


def block_span(lines: list[Line], first: int, last: int) -> Span | None:
    """Span du texte des lignes first..last incluses, sans espaces de bord.

    Renvoie None si le bloc est vide.
    """
    non_empty = [ln for ln in lines[first : last + 1] if ln.texte.strip()]
    if not non_empty:
        return None
    head, tail = non_empty[0], non_empty[-1]
    debut = head.debut + (len(head.texte) - len(head.texte.lstrip()))
    fin = tail.fin - (len(tail.texte) - len(tail.texte.rstrip()))
    return Span(debut, fin)


def normalize_ws(text: str) -> str:
    """Normalise les espaces (retours a la ligne inclus) - utilise pour le texte des passages."""
    return re.sub(r"\s+", " ", text).strip()
