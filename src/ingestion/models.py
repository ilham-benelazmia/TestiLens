"""ETAPE 4 - Modele relationnel (SQLAlchemy 2.x).

Les noms suivent le livrable de l'etape conceptuelle (§4.2 et §5.1) :
    Dossier, Personne, Entretien (transcription_originale, date_entretien), Passage source.
+ DocumentDossier pour les scenario.pdf (conserves, non indexes par defaut).

Convention d'identifiants (livrable §9.1) :
    id_dossier    CASE_001
    id_personne   CASE_001/P1
    id_entretien  CASE_001/interview_001      (interview_001 n'est unique QUE dans le dossier)
    id_passage    CASE_001/interview_001#03

Regles : RG01 (id dossier unique), RG02 (dossier requis), RG03/RG04 (entretien lie a une personne,
plusieurs entretiens possibles), RG05 (original immuable), RG06 (id_dossier partout), RG08 (provenance).
"""
from __future__ import annotations

from datetime import date, datetime, timezone

from sqlalchemy import (
    Boolean, Date, DateTime, ForeignKey, Integer, String, Text, UniqueConstraint, event,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship
from sqlalchemy.orm.attributes import get_history


def _now() -> datetime:
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    pass


class Dossier(Base):
    __tablename__ = "dossier"

    id_dossier: Mapped[str] = mapped_column(String, primary_key=True)  # RG01
    titre: Mapped[str] = mapped_column(String)
    categorie: Mapped[str | None] = mapped_column(String)
    date_faits_texte: Mapped[str | None] = mapped_column(String)  # tel qu'ecrit : « 03 mars 2025 »
    date_faits: Mapped[date | None] = mapped_column(Date)
    site: Mapped[str | None] = mapped_column(String)
    voie: Mapped[str | None] = mapped_column(String)
    incident: Mapped[str | None] = mapped_column(String)
    personne_centrale: Mapped[str | None] = mapped_column(String)
    fictif: Mapped[bool] = mapped_column(Boolean, default=True)
    cree_le: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)

    personnes: Mapped[list["Personne"]] = relationship(back_populates="dossier")
    entretiens: Mapped[list["Entretien"]] = relationship(back_populates="dossier")
    documents: Mapped[list["DocumentDossier"]] = relationship(back_populates="dossier")


class DocumentDossier(Base):
    """Document de dossier (ex. scenario.pdf). Texte conserve tel quel."""

    __tablename__ = "document_dossier"

    id_document: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    id_dossier: Mapped[str] = mapped_column(ForeignKey("dossier.id_dossier"), index=True)
    type_document: Mapped[str] = mapped_column(String)  # "scenario"
    chemin_fichier: Mapped[str] = mapped_column(String)
    sha256: Mapped[str] = mapped_column(String, unique=True)
    texte_original: Mapped[str] = mapped_column(Text)
    indexable: Mapped[bool] = mapped_column(Boolean, default=False)  # non indexe par defaut (decision d'equipe)
    ingere_le: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)

    dossier: Mapped[Dossier] = relationship(back_populates="documents")
    __table_args__ = (UniqueConstraint("id_dossier", "type_document"),)


class Personne(Base):
    """Personne entendue. Identifiee par (id_dossier, nom) : un meme nom dans deux dossiers = deux personnes."""

    __tablename__ = "personne"

    id_personne: Mapped[str] = mapped_column(String, primary_key=True)
    id_dossier: Mapped[str] = mapped_column(ForeignKey("dossier.id_dossier"), index=True)  # RG06
    nom: Mapped[str] = mapped_column(String)
    role: Mapped[str | None] = mapped_column(String)
    perimetre_connaissance: Mapped[str | None] = mapped_column(Text)

    dossier: Mapped[Dossier] = relationship(back_populates="personnes")
    entretiens: Mapped[list["Entretien"]] = relationship(back_populates="personne")
    __table_args__ = (UniqueConstraint("id_dossier", "nom"),)


class Entretien(Base):
    __tablename__ = "entretien"

    id_entretien: Mapped[str] = mapped_column(String, primary_key=True)
    id_dossier: Mapped[str] = mapped_column(ForeignKey("dossier.id_dossier"), index=True)  # RG02, RG06
    id_personne: Mapped[str] = mapped_column(ForeignKey("personne.id_personne"), index=True)  # RG03
    code_entretien: Mapped[str] = mapped_column(String)  # ex. interview_001
    numero_session: Mapped[int] = mapped_column(Integer, default=1)  # RG04 : 2e entretien de la meme personne = 2
    # Temps de declaration : NON DECIDE a ce stade (le corpus ne contient aucune date d'entretien).
    date_entretien: Mapped[date | None] = mapped_column(Date, nullable=True)
    date_entretien_source: Mapped[str | None] = mapped_column(String, nullable=True)
    ingere_le: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)
    # Original immuable (RG05)
    transcription_originale: Mapped[str] = mapped_column(Text)
    chemin_fichier: Mapped[str] = mapped_column(String)
    sha256: Mapped[str] = mapped_column(String, unique=True)

    dossier: Mapped[Dossier] = relationship(back_populates="entretiens")
    personne: Mapped[Personne] = relationship(back_populates="entretiens")
    passages: Mapped[list["PassageSource"]] = relationship(
        back_populates="entretien", order_by="PassageSource.ordre"
    )
    __table_args__ = (
        UniqueConstraint("id_personne", "numero_session"),
        UniqueConstraint("id_dossier", "code_entretien"),
    )


class PassageSource(Base):
    __tablename__ = "passage_source"

    id_passage: Mapped[str] = mapped_column(String, primary_key=True)
    id_entretien: Mapped[str] = mapped_column(ForeignKey("entretien.id_entretien"), index=True)
    id_dossier: Mapped[str] = mapped_column(ForeignKey("dossier.id_dossier"), index=True)  # filtre d'isolation
    ordre: Mapped[int] = mapped_column(Integer)
    section: Mapped[str] = mapped_column(String)  # declaration | questions_reponses
    type_passage: Mapped[str] = mapped_column(String)  # declaration | question | reponse
    texte: Mapped[str] = mapped_column(Text)  # espaces normalises
    debut: Mapped[int] = mapped_column(Integer)  # positions dans transcription_originale
    fin: Mapped[int] = mapped_column(Integer)
    id_passage_question: Mapped[str | None] = mapped_column(ForeignKey("passage_source.id_passage"))
    doublon_de: Mapped[str | None] = mapped_column(ForeignKey("passage_source.id_passage"))

    entretien: Mapped[Entretien] = relationship(back_populates="passages")
    __table_args__ = (UniqueConstraint("id_entretien", "ordre"),)


class AuditIngestion(Base):
    """Journal d'ingestion minimisé : identifiants et statuts uniquement (RG audit)."""

    __tablename__ = "audit_ingestion"

    id_audit: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    evenement: Mapped[str] = mapped_column(String)  # scenario | entretien
    statut: Mapped[str] = mapped_column(String)       # ingere | rejet_echec | rejet_doublon
    id_dossier: Mapped[str | None] = mapped_column(String, nullable=True)
    id_objet: Mapped[str | None] = mapped_column(String, nullable=True)
    sha256: Mapped[str | None] = mapped_column(String, nullable=True)
    trace_le: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)


# --- RG05 : l'original d'un entretien ne peut jamais etre modifie ---
@event.listens_for(Entretien, "before_update")
def _forbid_original_update(mapper, connection, target):
    for col in ("transcription_originale", "sha256", "chemin_fichier"):
        if get_history(target, col).has_changes():
            raise ValueError(f"RG05 : le champ '{col}' d'un entretien est immuable")
