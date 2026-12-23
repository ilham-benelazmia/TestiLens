"""G5 - Schémas Pydantic des objets du graphe de connaissances temporel.

Contrat : docs/G5/G5_DATA_CONTRACT.md (version 1.1).
Niveau logique JSON/Pydantic : ValeurTemporelle et Provenance sont structurées.
L'aplatissement des propriétés pour Neo4j relève des étapes ultérieures.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


SourceType = Literal[
    "metadonnees_dossier",
    "metadonnees_entretien",
    "metadonnees_personne",
    "extraction_g3",
    "extraction_g3_reclassifiee",
]

StatutTemporel = Literal["complete", "partielle", "inconnue"]
Polarite = Literal["affirmative", "negative", "incertaine", "inconnue"]
PolariteScope = Literal["proposition", "phrase_entiere", "non_resolue"]
StatutQualite = Literal[
    "pertinent", "metadiscursif", "bruit_extraction", "a_verifier"
]


class G5Model(BaseModel):
    """Configuration commune des modèles G5."""

    model_config = ConfigDict(extra="forbid")


# ===========================================================================
# Valeurs temporelles et provenance
# ===========================================================================

class ValeurTemporelle(G5Model):
    """Expression temporelle conservant sa forme originale et sa normalisation."""

    valeur_originale: str | None = None
    valeur_normalisee: str | None = None
    precision: Literal[
        "jour", "jour_mois", "inconnue", "heure_minute"
    ] = "inconnue"
    est_approximative: bool = False
    statut_temporel: StatutTemporel = "inconnue"
    source_temporelle: str | None = None
    id_entite_g3: str | None = None
    id_relation_g3: str | None = None

    @model_validator(mode="after")
    def verifier_coherence_temporelle(self) -> "ValeurTemporelle":
        # Une date non normalisable peut conserver son texte original.
        if (
            self.statut_temporel == "complete"
            and not self.valeur_normalisee
        ):
            raise ValueError(
                "Une valeur temporelle complète doit avoir "
                "une valeur_normalisee."
            )

        if (
            self.statut_temporel == "inconnue"
            and (self.valeur_originale is not None
                 or self.valeur_normalisee is not None)
        ):
            raise ValueError(
                "Une valeur temporelle inconnue ne peut pas avoir "
                "de valeur_originale ni de valeur_normalisee."
            )

        return self


class Provenance(G5Model):
    """Informations de provenance d'un objet ou d'une relation G5."""

    id_dossier: str
    id_entretien: str
    id_passage: str
    debut_original: int = Field(ge=0)
    fin_original: int = Field(ge=0)
    debut_passage: int | None = Field(default=None, ge=0)
    fin_passage: int | None = Field(default=None, ge=0)
    id_evenement_g3: str | None = None
    id_relation_g3: str | None = None
    id_entite_g3: str | None = None
    source_type: SourceType

    @model_validator(mode="after")
    def verifier_offsets(self) -> "Provenance":
        if self.fin_original < self.debut_original:
            raise ValueError("fin_original doit être supérieur ou égal à debut_original.")

        if (self.debut_passage is None) != (self.fin_passage is None):
            raise ValueError(
                "debut_passage et fin_passage doivent être renseignés ensemble : "
                "tous deux présents ou tous deux absents."
            )

        if (
            self.debut_passage is not None
            and self.fin_passage is not None
            and self.fin_passage < self.debut_passage
        ):
            raise ValueError(
                "fin_passage doit être supérieur ou égal à debut_passage."
            )

        return self


# ===========================================================================
# Nœuds
# ===========================================================================

class Dossier(G5Model):
    """Nœud :Dossier."""

    id_dossier: str = Field(pattern=r"^CASE_\d{3}$")
    titre: str
    categorie: str
    incident: str
    fictif: bool
    date_faits: ValeurTemporelle
    site_reference: str
    voie_reference: str
    personne_centrale_nom: str
    cree_le_technique: str | None = None
    source_groupe: str = "G3"
    id_entretien_reference: str


class Personne(G5Model):
    """Nœud :Personne."""

    id_personne_g5: str
    id_personne_g3: str | None = None
    id_dossier: str
    nom: str
    nom_normalise: str
    origine_personne: Literal[
        "declarant", "personne_centrale", "entite_mentionnee", "multiple"
    ]
    role: str | None = None
    perimetre_connaissance: str | None = None
    statut_resolution: Literal["identifiee", "partielle", "ambigue"]
    nom_complet_candidat: str | None = None
    ids_entites_g3: list[str] = Field(default_factory=list)
    sources_verification: list[str] = Field(default_factory=list)


class Entretien(G5Model):
    """Nœud :Entretien."""

    id_entretien: str
    id_dossier: str
    id_personne_declarant: str
    code_entretien: str
    numero_session: int = Field(ge=1)
    date_entretien: ValeurTemporelle | None = None
    chemin_fichier: str
    sha256: str
    ingere_le_technique: str | None = None
    validation_g3_statut: str = "valide"
    validation_g3_traceabilite: bool = True

    @field_validator("id_entretien")
    @classmethod
    def verifier_id_entretien(cls, value: str) -> str:
        if not value.startswith("CASE_") or "/interview_" not in value:
            raise ValueError(
                "id_entretien doit respecter le format "
                "CASE_NNN/interview_NNN."
            )
        return value


class Passage(G5Model):
    """Nœud :Passage."""

    id_passage: str
    id_entretien: str
    id_dossier: str
    ordre: int = Field(ge=0)
    section: Literal["declaration", "questions_reponses"]
    type_passage: Literal["declaration", "question", "reponse"]
    texte: str
    debut_original: int = Field(ge=0)
    fin_original: int = Field(ge=0)
    id_passage_question: str | None = None
    doublon_de: str | None = None
    est_doublon: bool = False

    @field_validator("id_passage")
    @classmethod
    def verifier_id_passage(cls, value: str) -> str:
        if (
            not value.startswith("CASE_")
            or "/interview_" not in value
            or "#" not in value
        ):
            raise ValueError(
                "id_passage doit respecter le format "
                "CASE_NNN/interview_NNN#NN."
            )
        return value

    @model_validator(mode="after")
    def verifier_passage(self) -> "Passage":
        if self.fin_original < self.debut_original:
            raise ValueError(
                "fin_original doit être supérieur ou égal à debut_original."
            )

        if self.doublon_de is not None and not self.est_doublon:
            raise ValueError(
                "Un passage avec doublon_de renseigné doit avoir "
                "est_doublon=True."
            )

        if self.est_doublon and self.doublon_de is None:
            raise ValueError(
                "Un passage marqué comme doublon doit préciser doublon_de."
            )

        return self


class Evenement(G5Model):
    """Nœud :Evenement, rattaché à un passage précis.

    dates_citees et heures_citees conservent toutes les occurrences G3.
    date_evenement et heure_evenement restent disponibles pour compatibilité
    avec le modèle logique existant : elles représentent la première occurrence.
    """

    id_evenement: str
    id_dossier: str
    id_entretien: str
    id_passage: str
    action: str
    predicat: str
    phrase: str
    debut_passage: int = Field(ge=0)
    fin_passage: int = Field(ge=0)
    debut_original: int = Field(ge=0)
    fin_original: int = Field(ge=0)

    nb_dates_citees: int = Field(ge=0)
    date_evenement: ValeurTemporelle | None = None
    dates_citees: list[ValeurTemporelle] = Field(default_factory=list)

    nb_heures_citees: int = Field(ge=0)
    heure_evenement: ValeurTemporelle | None = None
    heures_citees: list[ValeurTemporelle] = Field(default_factory=list)

    multi_temporalite_detectee: bool = False
    expressions_temporelles_relatives: list[str] = Field(default_factory=list)

    polarite: Polarite
    polarite_scope: PolariteScope
    methode_polarite: str = "regle_lexicale_v1"
    indices_polarite: list[str] = Field(default_factory=list)

    statut_qualite: StatutQualite
    motifs_qualite: list[str] = Field(default_factory=list)
    participants_bruts: list[str] = Field(default_factory=list)
    lieux_cites_bruts: list[str] = Field(default_factory=list)
    doublon_de_g3: str | None = None

    @field_validator("id_evenement")
    @classmethod
    def verifier_id_evenement(cls, value: str) -> str:
        if ":event:" not in value:
            raise ValueError("id_evenement doit contenir ':event:'.")
        return value

    @model_validator(mode="after")
    def verifier_evenement(self) -> "Evenement":
        if self.fin_passage < self.debut_passage:
            raise ValueError("fin_passage doit être supérieur ou égal à debut_passage.")

        if self.fin_original < self.debut_original:
            raise ValueError("fin_original doit être supérieur ou égal à debut_original.")

        if len(self.dates_citees) != self.nb_dates_citees:
            raise ValueError(
                "Le nombre de dates conservées dans dates_citees "
                "doit correspondre à nb_dates_citees."
            )

        if len(self.heures_citees) != self.nb_heures_citees:
            raise ValueError(
                "Le nombre d'heures conservées dans heures_citees "
                "doit correspondre à nb_heures_citees."
            )

        if self.nb_dates_citees == 0 and (
            self.date_evenement is not None or self.dates_citees
        ):
            raise ValueError(
                "Aucune date ne doit être renseignée lorsque "
                "nb_dates_citees=0."
            )

        if self.nb_heures_citees == 0 and (
            self.heure_evenement is not None or self.heures_citees
        ):
            raise ValueError(
                "Aucune heure ne doit être renseignée lorsque "
                "nb_heures_citees=0."
            )

        if self.dates_citees and self.date_evenement is None:
            self.date_evenement = self.dates_citees[0]

        if self.heures_citees and self.heure_evenement is None:
            self.heure_evenement = self.heures_citees[0]

        if self.nb_dates_citees > 1 or self.nb_heures_citees > 1:
            self.multi_temporalite_detectee = True

        return self


class Lieu(G5Model):
    """Nœud :Lieu."""

    id_lieu_g5: str
    id_dossier: str
    nom: str
    nom_normalise: str
    type_lieu: Literal["site", "voie", "lieu_mentionne"]
    statut_resolution: Literal["identifie", "partiel", "ambigue"]
    lieu_parent_candidat: str | None = None
    ids_entites_g3: list[str] = Field(default_factory=list)
    sources_verification: list[str] = Field(default_factory=list)


# ===========================================================================
# Relations : les 12 types définis dans le contrat G5
# ===========================================================================

class Relation(G5Model):
    """Relation G5 entre deux nœuds."""

    id_relation_g5: str
    type: Literal[
        "CONTIENT_ENTRETIEN",
        "A_LIEU_REFERENCE",
        "A_PERSONNE_CENTRALE",
        "A_DECLARANT",
        "CONTIENT_PASSAGE",
        "REPOND_A",
        "DOUBLON_DE",
        "CITE_EVENEMENT",
        "MENTIONNE_PERSONNE",
        "MENTIONNE_LIEU",
        "IMPLIQUE_PERSONNE",
        "A_LIEU",
    ]
    depart: str
    arrivee: str
    id_dossier: str
    id_entretien: str
    source_type: SourceType

    id_passage: str | None = None
    debut_original: int | None = Field(default=None, ge=0)
    fin_original: int | None = Field(default=None, ge=0)
    id_evenement_g3: str | None = None
    id_relation_g3: str | None = None
    id_entite_g3: str | None = None

    chemin_fichier: str | None = None
    sha256: str | None = None
    role_relation: str | None = None

    polarite: Polarite | None = None
    polarite_scope: PolariteScope | None = None
    methode_polarite: str | None = None
    statut_qualite_evenement: StatutQualite | None = None

    @model_validator(mode="after")
    def verifier_relation(self) -> "Relation":
        t = self.type

        if not self.depart.strip() or not self.arrivee.strip():
            raise ValueError("depart et arrivee doivent être renseignés.")

        if (
            self.debut_original is not None
            and self.fin_original is not None
            and self.fin_original < self.debut_original
        ):
            raise ValueError("fin_original doit être supérieur ou égal à debut_original.")

        relations_non_declaratives = {
            "CONTIENT_ENTRETIEN",
            "A_LIEU_REFERENCE",
            "A_PERSONNE_CENTRALE",
            "A_DECLARANT",
            "CONTIENT_PASSAGE",
            "REPOND_A",
            "DOUBLON_DE",
        }

        relations_declaratives = {
            "CITE_EVENEMENT",
            "MENTIONNE_PERSONNE",
            "MENTIONNE_LIEU",
            "IMPLIQUE_PERSONNE",
            "A_LIEU",
        }

        if t == "CONTIENT_ENTRETIEN":
            if not self.chemin_fichier or not self.sha256:
                raise ValueError(
                    "CONTIENT_ENTRETIEN requiert chemin_fichier et sha256."
                )

        elif t == "A_LIEU_REFERENCE":
            if self.role_relation not in {"site", "voie"}:
                raise ValueError(
                    "A_LIEU_REFERENCE requiert role_relation='site' ou 'voie'."
                )

        elif t in {"CONTIENT_PASSAGE", "REPOND_A", "DOUBLON_DE"}:
            if not self.id_passage:
                raise ValueError(f"{t} requiert id_passage.")

        elif t == "CITE_EVENEMENT":
            if not self.id_passage or not self.id_evenement_g3:
                raise ValueError(
                    "CITE_EVENEMENT requiert id_passage et id_evenement_g3."
                )
            if self.statut_qualite_evenement is None:
                raise ValueError(
                    "CITE_EVENEMENT requiert statut_qualite_evenement."
                )

        elif t in {"MENTIONNE_PERSONNE", "MENTIONNE_LIEU"}:
            if not self.id_passage or not self.id_entite_g3:
                raise ValueError(
                    f"{t} requiert id_passage et id_entite_g3."
                )

        elif t in {"IMPLIQUE_PERSONNE", "A_LIEU"}:
            if not self.id_passage:
                raise ValueError(f"{t} requiert id_passage.")
            if not self.id_evenement_g3 or not self.id_relation_g3:
                raise ValueError(
                    f"{t} requiert id_evenement_g3 et id_relation_g3."
                )
            if not self.id_entite_g3:
                raise ValueError(f"{t} requiert id_entite_g3.")
            if self.statut_qualite_evenement is None:
                raise ValueError(
                    f"{t} requiert statut_qualite_evenement."
                )

            if (
                t == "IMPLIQUE_PERSONNE"
                and self.role_relation != "participant_cite_g3"
            ):
                raise ValueError(
                    "IMPLIQUE_PERSONNE requiert "
                    "role_relation='participant_cite_g3'."
                )

        if t in relations_declaratives:
            if self.polarite is None or self.polarite_scope is None:
                raise ValueError(
                    f"{t} requiert polarite et polarite_scope."
                )
            if not self.methode_polarite:
                raise ValueError(f"{t} requiert methode_polarite.")

        if t in relations_non_declaratives:
            if any(
                value is not None
                for value in (
                    self.polarite,
                    self.polarite_scope,
                    self.methode_polarite,
                )
            ):
                raise ValueError(
                    f"{t} ne doit pas porter de champs de polarité."
                )

        return self