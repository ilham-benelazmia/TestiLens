"""Package G5 - Graphe de connaissances temporel."""

from .schemas import (
    Dossier,
    Personne,
    Entretien,
    Passage,
    Evenement,
    Lieu,
    ValeurTemporelle,
    Provenance,
    Relation,
)

from .validator import (
    GraphValidationError,
    validate_dossier,
    validate_personne,
    validate_entretien,
    validate_passage,
    validate_evenement,
    validate_lieu,
    validate_valeur_temporelle,
    validate_provenance,
    validate_relation,
    validate_referential_integrity,
    validate_doublon_passages,
    validate_g3_file,
)

from .provenance_builder import (
    ProvenanceBuilder,
    ProvenanceResult,
)

from .node_builder import (
    NodeBuilder,
    G5Nodes,
    slug,
)

from .temporal_manager import (
    TemporalManager,
)

__all__ = [
    "Dossier",
    "Personne",
    "Entretien",
    "Passage",
    "Evenement",
    "Lieu",
    "ValeurTemporelle",
    "Provenance",
    "Relation",
    "ProvenanceBuilder",
    "ProvenanceResult",
    "NodeBuilder",
    "G5Nodes",
    "slug",
    "TemporalManager",
    "GraphValidationError",
    "validate_dossier",
    "validate_personne",
    "validate_entretien",
    "validate_passage",
    "validate_evenement",
    "validate_lieu",
    "validate_valeur_temporelle",
    "validate_provenance",
    "validate_relation",
    "validate_referential_integrity",
    "validate_doublon_passages",
    "validate_g3_file",
]