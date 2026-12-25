
"""G6 - Schémas de comparaison inter-entretiens.

Les objets G5 sont réutilisés comme sources.
G6 ne modifie ni les événements ni leur provenance d'origine.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.graph.schemas import Evenement


CategorieComparaison = Literal[
    "information_coherente",
    "nouveau_detail",
    "correction",
    "ambiguite",
    "variation_temporelle",
    "contradiction_potentielle",
]

RelationTemporelle = Literal[
    "identique",
    "anterieur",
    "posterieur",
    "chevauchement",
    "incomparable",
    "inconnue",
]


class G6Model(BaseModel):
    """Configuration commune des modèles G6."""

    model_config = ConfigDict(extra="forbid")


class DemandeComparaison(G6Model):
    """Événements d'un même dossier à comparer."""

    id_dossier: str
    evenements: list[Evenement] = Field(min_length=2)

    inclure_evenements_a_verifier: bool = False

    @model_validator(mode="after")
    def verifier_perimetre(self) -> "DemandeComparaison":
        ids = [event.id_evenement for event in self.evenements]

        if len(ids) != len(set(ids)):
            raise ValueError(
                "La demande contient des identifiants d'événements dupliqués."
            )

        for event in self.evenements:
            if event.id_dossier != self.id_dossier:
                raise ValueError(
                    "Tous les événements doivent appartenir au même dossier."
                )

            if (
                event.statut_qualite != "pertinent"
                and not self.inclure_evenements_a_verifier
            ):
                raise ValueError(
                    "Un événement non pertinent doit être explicitement autorisé."
                )

        return self


class PreuveSource(G6Model):
    """Référence vérifiable vers un extrait d'entretien."""

    id_dossier: str
    id_entretien: str
    id_passage: str
    id_evenement: str

    extrait: str = Field(min_length=1)

    debut_original: int = Field(ge=0)
    fin_original: int = Field(ge=0)

    @model_validator(mode="after")
    def verifier_positions(self) -> "PreuveSource":
        if self.fin_original < self.debut_original:
            raise ValueError(
                "fin_original doit être supérieur ou égal à debut_original."
            )
        return self


class ObservationComparaison(G6Model):
    """Résultat interprétable d'une comparaison."""

    id_observation: str
    id_dossier: str

    categorie: CategorieComparaison

    description: str = Field(min_length=1)
    justification: str = Field(min_length=1)

    ids_evenements: list[str] = Field(min_length=1)
    preuves: list[PreuveSource] = Field(min_length=1)

    relation_temporelle: RelationTemporelle = "inconnue"

    confiance_analyse: float | None = Field(
        default=None, ge=0.0, le=1.0
    )

    necessite_verification_humaine: bool = True

    @model_validator(mode="after")
    def verifier_preuves(self) -> "ObservationComparaison":
        if len(self.ids_evenements) != len(set(self.ids_evenements)):
            raise ValueError("Les événements sources doivent être uniques.")

        for preuve in self.preuves:
            if preuve.id_dossier != self.id_dossier:
                raise ValueError(
                    "Une preuve appartient à un autre dossier."
                )

            if preuve.id_evenement not in self.ids_evenements:
                raise ValueError(
                    "Chaque preuve doit référencer un événement comparé."
                )

        return self


class ResultatComparaison(G6Model):
    """Résultat global produit par le moteur G6."""

    id_dossier: str

    ids_evenements_analyses: list[str] = Field(min_length=2)
    observations: list[ObservationComparaison] = Field(
        default_factory=list
    )

    statut: Literal[
        "termine",
        "partiel",
        "insuffisant"
    ] = "termine"

    message: str | None = None

    @model_validator(mode="after")
    def verifier_resultat(self) -> "ResultatComparaison":
        if len(self.ids_evenements_analyses) != len(
            set(self.ids_evenements_analyses)
        ):
            raise ValueError(
                "Les événements analysés doivent être uniques."
            )

        for observation in self.observations:
            if observation.id_dossier != self.id_dossier:
                raise ValueError(
                    "Une observation appartient à un autre dossier."
                )

            if not set(observation.ids_evenements).issubset(
                set(self.ids_evenements_analyses)
            ):
                raise ValueError(
                    "Une observation référence un événement non analysé."
                )

        if self.statut == "insuffisant" and self.observations:
            raise ValueError(
                "Un résultat insuffisant ne doit pas contenir "
                "d'observations de comparaison."
            )

        return self
