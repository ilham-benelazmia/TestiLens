"""ETAPE 1 - Lecture d'un PDF : texte brut + empreinte SHA-256.

Le texte est renvoye tel qu'extrait, sans nettoyage (le texte original n'est jamais remplace).
Les PDF du corpus sont generes par logiciel : la couche texte existe deja, pas d'OCR.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import pdfplumber

from .config import MAX_PDF_SIZE_BYTES


class PdfReadError(Exception):
    """Fichier invalide, illisible ou sans texte exploitable."""


@dataclass(frozen=True)
class PdfContent:
    path: Path
    sha256: str
    n_pages: int
    text: str


def read_pdf(path: str | Path) -> PdfContent:
    path = Path(path)
    if not path.is_file():
        raise PdfReadError(f"Fichier introuvable : {path}")
    if path.suffix.lower() != ".pdf":
        raise PdfReadError(f"Extension non supportee (PDF attendu) : {path.name}")
    data = path.read_bytes()
    if not data:
        raise PdfReadError(f"Fichier vide : {path.name}")
    if len(data) > MAX_PDF_SIZE_BYTES:
        raise PdfReadError(f"Fichier trop volumineux ({len(data)} octets) : {path.name}")
    if not data.startswith(b"%PDF"):
        raise PdfReadError(f"Ce fichier n'est pas un PDF valide : {path.name}")

    try:
        with pdfplumber.open(path) as pdf:
            pages = [page.extract_text() or "" for page in pdf.pages]
    except Exception as exc:  # pdfminer leve des erreurs de types varies
        raise PdfReadError(f"PDF illisible ({path.name}) : {exc}") from exc

    text = "\n".join(pages).replace("\r\n", "\n")
    if not text.strip():
        raise PdfReadError(f"Aucun texte extractible (PDF scanne ?) : {path.name}")

    return PdfContent(path=path, sha256=hashlib.sha256(data).hexdigest(), n_pages=len(pages), text=text)
