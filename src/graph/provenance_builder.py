"""G5 - Constructeur de provenances (étape 5, Rania).

Construit les objets Provenance (schémas G5, docs/G5/G5_DATA_CONTRACT.md §7)
à partir des données G3 validées. Ne se connecte pas à Neo4j, n'exécute
aucune requête Cypher et ne gère aucune transaction.

Interface avec Mohammed (provenance_manager.py)
------------------------------------------------

Paramètres d'entrée (par justification) :
    - id_dossier : str, identifiant du dossier G3/G5.
    - id_entretien : str, identifiant de l'entretien G3/G5.
    - id_passage : str, identifiant du passage G3/G5.
    - debut_original : int, offset début dans transcription_originale.
    - fin_original : int, offset fin dans transcription_originale.
    - debut_passage : int | None, offset début du prédicat/entité dans passage.texte.
    - fin_passage : int | None, offset fin du prédicat/entité dans passage.texte.
    - id_evenement_g3 : str | None, id de l'événement G3 concerné (CITE_EVENEMENT,
      IMPLIQUE_PERSONNE, A_LIEU).
    - id_relation_g3 : str | None, id de la relation G3 concernée (IMPLIQUE_PERSONNE,
      A_LIEU).
    - id_entite_g3 : str | None, id de l'entité G3 concernée (MENTIONNE_*,
      IMPLIQUE_PERSONNE, A_LIEU).
    - source_type : SourceType, l'une des valeurs autorisées par schemas.py.

Structure de sortie :
    - construire_provenance(...) -> Provenance (une justification).
    - construire_resultat(...) -> ProvenanceResult regroupant une liste de
      objets Provenance pour une même relation logique G5 (champ
      justifications), sans ajouter de champ au modèle Provenance.
    - ProvenanceResult expose id_relation_g5, type_relation, depart, arrivee
      et justifications (list[Provenance]).

Association à une relation G5 :
    - Une arête Neo4j par justification (contrat §7.3), chacune avec son
      id_passage, ses offsets et sa source_type.
    - L'id_relation_g5 déterministe est construit par provenance_manager
      conformément au contrat §4.1 (ex. {id_passage}:CITE_EVENEMENT:{id_evenement_g3}).

Identifiants utilisés :
    - id_dossier, id_entretien, id_passage, id_evenement_g3,
      id_relation_g3, id_entite_g3. Aucun identifiant n'est inventé.

Règle des doublons (#05, contrat §7.4) :
    - Un passage est_doublon=True ne produit aucune justification métier.
    - Les informations nécessaires à DOUBLON_DE ne sont pas supprimées.

Limites d'intégration :
    - Aucun contrôle Neo4j / Cypher / transaction.
    - Le builder ne vérifie l'existence que des objets transmis au constructeur
      (dossiers, entretiens, passages, événements). Une justification
      CITE_EVENEMENT / MENTIONNE_PERSONNE / MENTIONNE_LIEU suppose que
      l'appelant fournisse les références G3 valides ; le builder ne les
      déduit pas.
    - Aucun calcul de polarité ni de qualité (réservés aux étapes amont/aval).
    - Aucune vérification des offsets contre transcription_originale (la
      validité positionnelle reste : 0 <= debut <= fin).
    - Les références G3 `id_relation_g3` et `id_entite_g3` sont vérifiées
      uniquement si les index `relations_g3` et `entites_g3` ont été fournis
      au constructeur ; sans ces index, le builder ne prétend pas les vérifier.

Exemple d'entrée sérialisable :
    {
        "id_dossier": "CASE_001",
        "id_entretien": "CASE_001/interview_001",
        "id_passage": "CASE_001/interview_001#01",
        "debut_original": 230,
        "fin_original": 235,
        "debut_passage": 19,
        "fin_passage": 24,
        "id_evenement_g3": "CASE_001/interview_001#01:event:19-24",
        "id_relation_g3": "CASE_001/interview_001#01:event:19-24:relation:3",
        "id_entite_g3": "CASE_001/interview_001#01:entity:3-15:date",
        "source_type": "extraction_g3",
    }

Exemple de sortie sérialisable (Provenance.model_dump()) :
    {
        "id_dossier": "CASE_001",
        "id_entretien": "CASE_001/interview_001",
        "id_passage": "CASE_001/interview_001#01",
        "debut_original": 230,
        "fin_original": 235,
        "debut_passage": 19,
        "fin_passage": 24,
        "id_evenement_g3": "CASE_001/interview_001#01:event:19-24",
        "id_relation_g3": "CASE_001/interview_001#01:event:19-24:relation:3",
        "id_entite_g3": "CASE_001/interview_001#01:entity:3-15:date",
        "source_type": "extraction_g3",
    }
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

from pydantic import ValidationError as PydanticValidationError

from .schemas import Dossier, Entretien, Evenement, Passage, Provenance, SourceType
from .validator import GraphValidationError


class ProvenanceBuilderError(GraphValidationError):
    """Erreur explicite de construction d'une provenance G5."""


@dataclass(frozen=True)
class ProvenanceResult:
    """Ensemble de justifications Provenance pour une même relation logique G5.

    Plusieurs justifications (passages différents) peuvent appuyer une même
    relation logique sans qu'aucun champ ne soit ajouté au modèle Provenance.
    """

    id_relation_g5: str
    type_relation: str
    depart: str | None = None
    arrivee: str | None = None
    justifications: list[Provenance] = field(default_factory=list)

    def model_dump(self) -> dict[str, Any]:
        """Sérialise le résultat et ses justifications en dictionnaire plat.

        `justifications` contient des objets `Provenance` sérialisés
        (`model_dump()`), et non des maps brutes directement stockables
        en propriété Neo4j (contrat G5 §3.0 / §7.3 : aucun objet ni liste
        de maps en propriété Neo4j). Mohammed doit créer une arête Neo4j
        distincte par justification, chacune portant son propre
        `id_relation_g5`, son `id_passage`, ses offsets et sa `source_type`.
        La structure complète n'est pas directement stockable comme une
        seule propriété Neo4j.
        """
        return {
            "id_relation_g5": self.id_relation_g5,
            "type_relation": self.type_relation,
            "depart": self.depart,
            "arrivee": self.arrivee,
            "justifications": [
                justification.model_dump() for justification in self.justifications
            ],
        }


class ProvenanceBuilder:
    """Construit les provenances G5 à partir des données G3 validées.

    Le constructeur indexe les objets G5 transmis (dossiers, entretiens,
    passages, événements) et vérifie l'intégrité référentielle de chaque
    provenance avant de l'instancier via le modèle Provenance de schemas.py.

    Index G3 facultatifs
    --------------------
    `relations_g3` et `entites_g3` acceptent les listes brutes des
    `relations[]` et `entites[]` des JSON G3. Lorsqu'ils sont fournis,
    `id_relation_g3` et `id_entite_g3` font l'objet d'une validation
    stricte : existence dans l'index ET cohérence de leur association
    au passage (et, pour une relation, à l'événement) concerné.

    Lorsqu'un index n'est pas fourni, la référence G3 correspondante n'est
    pas vérifiée : le builder ne prétend jamais vérifier un identifiant
    pour lequel il ne dispose pas des données nécessaires.
    """

    def __init__(
        self,
        dossiers: list[Dossier],
        entretiens: list[Entretien],
        passages: list[Passage],
        evenements: list[Evenement] | None = None,
        relations_g3: list[dict[str, Any]] | None = None,
        entites_g3: list[dict[str, Any]] | None = None,
    ) -> None:
        self._dossiers = {dossier.id_dossier: dossier for dossier in dossiers}
        self._entretiens = {entretien.id_entretien: entretien for entretien in entretiens}
        self._passages = {passage.id_passage: passage for passage in passages}
        self._evenements = (
            {evenement.id_evenement: evenement for evenement in evenements}
            if evenements is not None
            else {}
        )
        self._evenements_disponibles = evenements is not None
        self._relations_g3 = (
            {relation["id_relation"]: relation for relation in relations_g3}
            if relations_g3 is not None
            else {}
        )
        self._relations_g3_disponibles = relations_g3 is not None
        self._entites_g3 = (
            {entite["id_entite"]: entite for entite in entites_g3}
            if entites_g3 is not None
            else {}
        )
        self._entites_g3_disponibles = entites_g3 is not None

    # ------------------------------------------------------------------
    # Vérifications de références
    # ------------------------------------------------------------------

    def _verifier_reference(
        self,
        id_dossier: str,
        id_entretien: str,
        id_passage: str,
        id_evenement_g3: str | None = None,
        id_relation_g3: str | None = None,
        id_entite_g3: str | None = None,
    ) -> None:
        """Vérifie l'existence et la cohérence des références G3/G5.

        Les références `id_evenement_g3`, `id_relation_g3` et `id_entite_g3`
        ne sont vérifiées que lorsque l'index G3 correspondant a été fourni
        au constructeur. Sans cet index, le builder ne prétend pas vérifier
        l'identifiant : il ne dispose pas des données nécessaires et ne
        crée aucune validation artificielle.

        L'existence d'un identifiant G3 ne suffit pas : on vérifie également
        sa cohérence d'association au passage (et, pour une relation, à
        l'événement) concerné.
        """

        dossier = self._dossiers.get(id_dossier)
        if dossier is None:
            raise ProvenanceBuilderError(f"Dossier inconnu : {id_dossier!r}.")

        entretien = self._entretiens.get(id_entretien)
        if entretien is None:
            raise ProvenanceBuilderError(f"Entretien inconnu : {id_entretien!r}.")
        if entretien.id_dossier != id_dossier:
            raise ProvenanceBuilderError(
                f"Incohérence dossier/entretien : {id_entretien} "
                f"n'appartient pas au dossier {id_dossier}."
            )

        passage = self._passages.get(id_passage)
        if passage is None:
            raise ProvenanceBuilderError(f"Passage inconnu : {id_passage!r}.")
        if passage.id_entretien != id_entretien:
            raise ProvenanceBuilderError(
                f"Incohérence entretien/passage : {id_passage} "
                f"n'appartient pas à l'entretien {id_entretien}."
            )
        if passage.id_dossier != id_dossier:
            raise ProvenanceBuilderError(
                f"Incohérence dossier/passage : {id_passage} "
                f"n'appartient pas au dossier {id_dossier}."
            )

        if passage.est_doublon:
            raise ProvenanceBuilderError(
                f"Passage {id_passage} est un doublon "
                f"(doublon_de={passage.doublon_de}): "
                "aucune justification métier ne peut être produite."
            )

        if id_evenement_g3 is not None and self._evenements_disponibles:
            evenement = self._evenements.get(id_evenement_g3)
            if evenement is None:
                raise ProvenanceBuilderError(
                    f"Événement G3 inconnu : {id_evenement_g3!r}."
                )
            if (
                evenement.id_passage != id_passage
                or evenement.id_entretien != id_entretien
                or evenement.id_dossier != id_dossier
            ):
                raise ProvenanceBuilderError(
                    f"Incohérence événement/passage : {id_evenement_g3} "
                    f"ne correspond pas au passage {id_passage}."
                )

        # Référence G3 de relation : existence + cohérence d'association.
        if id_relation_g3 is not None and self._relations_g3_disponibles:
            relation = self._relations_g3.get(id_relation_g3)
            if relation is None:
                raise ProvenanceBuilderError(
                    f"Relation G3 inconnue : {id_relation_g3!r}."
                )
            if relation.get("id_passage") != id_passage:
                raise ProvenanceBuilderError(
                    f"Incohérence relation/passage : {id_relation_g3} "
                    f"n'est pas associée au passage {id_passage}."
                )
            if (
                id_evenement_g3 is not None
                and relation.get("id_evenement") != id_evenement_g3
            ):
                raise ProvenanceBuilderError(
                    f"Incohérence relation/événement : {id_relation_g3} "
                    f"n'est pas associée à l'événement {id_evenement_g3}."
                )

        # Référence G3 d'entité : existence + cohérence d'association.
        if id_entite_g3 is not None and self._entites_g3_disponibles:
            entite = self._entites_g3.get(id_entite_g3)
            if entite is None:
                raise ProvenanceBuilderError(
                    f"Entité G3 inconnue : {id_entite_g3!r}."
                )
            if entite.get("id_passage") != id_passage:
                raise ProvenanceBuilderError(
                    f"Incohérence entité/passage : {id_entite_g3} "
                    f"n'est pas associée au passage {id_passage}."
                )

    # ------------------------------------------------------------------
    # Vérification des positions
    # ------------------------------------------------------------------

    @staticmethod
    def _verifier_positions(
        debut_original: int,
        fin_original: int,
        debut_passage: int | None = None,
        fin_passage: int | None = None,
    ) -> None:
        if debut_original < 0 or fin_original < 0:
            raise ProvenanceBuilderError(
                "Les offsets originaux doivent être positifs ou nuls."
            )
        if fin_original < debut_original:
            raise ProvenanceBuilderError(
                "fin_original doit être supérieur ou égal à debut_original."
            )
        if (debut_passage is None) != (fin_passage is None):
            raise ProvenanceBuilderError(
                "Les offsets de passage doivent être renseignés ensemble : "
                "debut_passage et fin_passage, ou tous deux absents."
            )
        if debut_passage is not None and fin_passage is not None:
            if debut_passage < 0 or fin_passage < 0:
                raise ProvenanceBuilderError(
                    "Les offsets de passage doivent être positifs ou nuls."
                )
            if fin_passage < debut_passage:
                raise ProvenanceBuilderError(
                    "fin_passage doit être supérieur ou égal à debut_passage."
                )

    # ------------------------------------------------------------------
    # Point d'entrée : une justification
    # ------------------------------------------------------------------

    def construire_provenance(
        self,
        id_dossier: str,
        id_entretien: str,
        id_passage: str,
        debut_original: int,
        fin_original: int,
        *,
        debut_passage: int | None = None,
        fin_passage: int | None = None,
        id_evenement_g3: str | None = None,
        id_relation_g3: str | None = None,
        id_entite_g3: str | None = None,
        source_type: SourceType = "extraction_g3",
    ) -> Provenance:
        """Construit et valide une provenance pour une justification unique.

        Jamais un identifiant, un passage, une position ou une information
        manquante n'est inventé : toute référence invalide ou tout passage
        doublon lève une ProvenanceBuilderError.
        """

        self._verifier_reference(
            id_dossier,
            id_entretien,
            id_passage,
            id_evenement_g3=id_evenement_g3,
            id_relation_g3=id_relation_g3,
            id_entite_g3=id_entite_g3,
        )
        self._verifier_positions(
            debut_original,
            fin_original,
            debut_passage=debut_passage,
            fin_passage=fin_passage,
        )

        try:
            return Provenance(
                id_dossier=id_dossier,
                id_entretien=id_entretien,
                id_passage=id_passage,
                debut_original=debut_original,
                fin_original=fin_original,
                debut_passage=debut_passage,
                fin_passage=fin_passage,
                id_evenement_g3=id_evenement_g3,
                id_relation_g3=id_relation_g3,
                id_entite_g3=id_entite_g3,
                source_type=source_type,
            )
        except PydanticValidationError as exc:
            raise ProvenanceBuilderError(
                f"Provenance invalide pour {id_passage}: {exc}"
            ) from exc

    # ------------------------------------------------------------------
    # Plusieurs justifications pour une même relation logique
    # ------------------------------------------------------------------

    @staticmethod
    def _cle_justification(provenance: Provenance) -> tuple:
        """Clé de tri déterministe d'une provenance."""

        return (
            provenance.id_passage,
            provenance.debut_original,
            provenance.fin_original,
            provenance.id_evenement_g3 or "",
            provenance.id_relation_g3 or "",
            provenance.id_entite_g3 or "",
        )

    def construire_justifications(
        self, specs: Iterable[dict[str, Any]]
    ) -> list[Provenance]:
        """Construit une liste de justifications, ordre déterministe.

        Chaque spécification produit une provenance distincte ; aucune
        justification n'est écrasée ni fusionnée, même si deux spécifications
        sont identiques.
        """

        provenances = [self.construire_provenance(**spec) for spec in specs]
        provenances.sort(key=self._cle_justification)
        return provenances

    def construire_resultat(
        self,
        id_relation_g5: str,
        type_relation: str,
        specs: Iterable[dict[str, Any]],
        depart: str | None = None,
        arrivee: str | None = None,
    ) -> ProvenanceResult:
        """Construit le résultat d'association d'une relation G5.

        Regroupe toutes les justifications de specs sous l'identifiant
        déterministe id_relation_g5 fourni par l'appelant (contrat §4.1).
        """

        justifications = self.construire_justifications(specs)
        return ProvenanceResult(
            id_relation_g5=id_relation_g5,
            type_relation=type_relation,
            depart=depart,
            arrivee=arrivee,
            justifications=justifications,
        )
