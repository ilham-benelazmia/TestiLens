
"""Lecture robuste des PDF : extraction du texte + SHA-256."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

import pdfplumber
from pypdf import PdfReader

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
        raise PdfReadError(f"Extension non supportee : {path.name}")

    data = path.read_bytes()

    if not data:
        raise PdfReadError(f"Fichier vide : {path.name}")

    if len(data) > MAX_PDF_SIZE_BYTES:
        raise PdfReadError(
            f"PDF trop volumineux ({len(data)} octets) : {path.name}"
        )

    if not data.startswith(b"%PDF"):
        raise PdfReadError(f"PDF invalide : {path.name}")

    # 1. Lecteur principal : pdfplumber
    try:
        with pdfplumber.open(BytesIO(data)) as pdf:
            pages = [page.extract_text() or "" for page in pdf.pages]

        text = "\n".join(pages).replace("\r\n", "\n")

        if text.strip():
            return PdfContent(
                path=path,
                sha256=hashlib.sha256(data).hexdigest(),
                n_pages=len(pages),
                text=text,
            )

        raise ValueError("Aucun texte extractible")

    except Exception as primary_error:

        # 2. Lecteur de secours : pypdf
        try:
            reader = PdfReader(BytesIO(data), strict=False)

            pages = [
                page.extract_text() or ""
                for page in reader.pages
            ]

            text = "\n".join(pages).replace("\r\n", "\n")

            if not text.strip():
                raise ValueError("Aucun texte extractible avec pypdf")

            return PdfContent(
                path=path,
                sha256=hashlib.sha256(data).hexdigest(),
                n_pages=len(pages),
                text=text,
            )

        except Exception as fallback_error:
            raise PdfReadError(
                f"PDF illisible ({path.name}). "
                f"pdfplumber: {primary_error}. "
                f"pypdf: {fallback_error}"
            ) from fallback_error
