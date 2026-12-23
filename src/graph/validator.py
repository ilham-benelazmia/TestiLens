"""G5 - Validation des objets du graphe de connaissances temporel.

Valide les objets issus des JSON G3 sans modifier les fichiers G3.
Ne construit pas les nœuds Neo4j : cette opération relève de l'étape 3.
"""

from __future__ import annotations

from typing import Any

from pydantic import ValidationError as PydanticValidationError

from .schemas import (
    Dossier,
    Entretien,
    Evenement,
    Lieu,
    Passage,
    Personne,
    Provenance,
    Relation,
    ValeurTemporelle,
)


class GraphValidationError(Exception):
    """Erreur de validation explicite du graphe G5."""


# ===========================================================================
# Utilitaires
# ===========================================================================

def _format_pydantic_errors(exc: PydanticValidationError) -> str:
    """Transforme les erreurs Pydantic en messages lisibles."""
    messages: list[str] = []

    for error in exc.errors():
        location = " -> ".join(str(part) for part in error["loc"])
        messages.append(f"  - {location}: {error['msg']}")

    return "\n".join(messages)


def _validate_model(model: type, data: dict[str, Any], label: str):
    """Valide un dictionnaire et convertit les erreurs en GraphValidationError."""
    try:
        return model.model_validate(data)
    except PydanticValidationError as exc:
        raise GraphValidationError(
            f"{label} invalide :\n{_format_pydantic_errors(exc)}"
        ) from exc


def _as_dict(value: Any, field_name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise GraphValidationError(
            f"{field_name} doit être un objet JSON."
        )
    return value


def _as_list(value: Any, field_name: str) -> list:
    if value is None:
        return []
    if not isinstance(value, list):
        raise GraphValidationError(
            f"{field_name} doit être une liste."
        )
    return value


def _map_statut_temporel(
    statut_g3: str | None,
    valeur_normalisee: str | None,
) -> str:
    """Convertit le statut G3 en statut temporel G5 sans inventer de date."""
    if statut_g3 == "normalized" and valeur_normalisee:
        return "complete"

    if statut_g3 == "partial":
        return "partielle"

    if valeur_normalisee:
        return "complete"

    return "inconnue"


def _build_valeur_temporelle(
    item: dict[str, Any],
    source: str,
    precision: str = "inconnue",
) -> dict[str, Any]:
    """Construit une valeur temporelle en conservant le texte original."""

    valeur_originale = item.get("valeur_originale")
    valeur_normalisee = item.get("valeur_normalisee")

    if valeur_originale is not None and not isinstance(valeur_originale, str):
        valeur_originale = str(valeur_originale)

    if valeur_normalisee is not None and not isinstance(valeur_normalisee, str):
        valeur_normalisee = str(valeur_normalisee)

    statut = _map_statut_temporel(
        item.get("statut_normalisation"),
        valeur_normalisee,
    )

    precision_g3 = item.get("precision")
    if precision_g3 in {"jour", "jour_mois", "inconnue", "heure_minute"}:
        precision = precision_g3
    elif statut == "partielle":
        precision = "jour_mois"

    return {
        "valeur_originale": valeur_originale,
        "valeur_normalisee": valeur_normalisee,
        "precision": precision,
        "est_approximative": bool(item.get("est_approximative", False)),
        "statut_temporel": statut,
        "source_temporelle": source,
        "id_entite_g3": item.get("id_entite"),
        "id_relation_g3": item.get("id_relation"),
    }


# ===========================================================================
# Validation unitaire
# ===========================================================================

def validate_dossier(data: dict[str, Any]) -> Dossier:
    return _validate_model(
        Dossier, data,
        f"Dossier (id_dossier={data.get('id_dossier', '?')})",
    )


def validate_personne(data: dict[str, Any]) -> Personne:
    return _validate_model(
        Personne, data,
        f"Personne (id_personne_g5={data.get('id_personne_g5', '?')})",
    )


def validate_entretien(data: dict[str, Any]) -> Entretien:
    return _validate_model(
        Entretien, data,
        f"Entretien (id_entretien={data.get('id_entretien', '?')})",
    )


def validate_passage(data: dict[str, Any]) -> Passage:
    return _validate_model(
        Passage, data,
        f"Passage (id_passage={data.get('id_passage', '?')})",
    )


def validate_evenement(data: dict[str, Any]) -> Evenement:
    return _validate_model(
        Evenement, data,
        f"Evenement (id_evenement={data.get('id_evenement', '?')})",
    )


def validate_lieu(data: dict[str, Any]) -> Lieu:
    return _validate_model(
        Lieu, data,
        f"Lieu (id_lieu_g5={data.get('id_lieu_g5', '?')})",
    )


def validate_valeur_temporelle(
    data: dict[str, Any],
) -> ValeurTemporelle:
    return _validate_model(ValeurTemporelle, data, "ValeurTemporelle")


def validate_provenance(data: dict[str, Any]) -> Provenance:
    return _validate_model(Provenance, data, "Provenance")


def validate_relation(data: dict[str, Any]) -> Relation:
    return _validate_model(
        Relation, data,
        f"Relation (id_relation_g5={data.get('id_relation_g5', '?')})",
    )


# ===========================================================================
# Contrôles d'identifiants
# ===========================================================================

def _validate_id_format(
    value: str,
    field_name: str,
    pattern_desc: str,
) -> None:
    """Vérifie qu'un identifiant est une chaîne non vide."""
    if not isinstance(value, str) or not value.strip():
        raise GraphValidationError(
            f"{field_name} doit être une chaîne non vide "
            f"(format attendu : {pattern_desc})."
        )


# ===========================================================================
# Intégrité référentielle
# ===========================================================================

def validate_referential_integrity(
    dossiers: list[Dossier],
    entretiens: list[Entretien],
    passages: list[Passage],
    evenements: list[Evenement],
    relations: list[Relation],
) -> None:
    """Vérifie les références entre les objets validés."""

    dossier_ids = {obj.id_dossier for obj in dossiers}
    entretien_ids = {obj.id_entretien for obj in entretiens}
    passage_ids = {obj.id_passage for obj in passages}
    evenement_ids = {obj.id_evenement for obj in evenements}

    erreurs: list[str] = []

    # Entretien -> Dossier
    for entretien in entretiens:
        if entretien.id_dossier not in dossier_ids:
            erreurs.append(
                f"Entretien {entretien.id_entretien} : dossier inexistant "
                f"{entretien.id_dossier}."
            )

    # Passage -> Entretien et Dossier
    for passage in passages:
        if passage.id_entretien not in entretien_ids:
            erreurs.append(
                f"Passage {passage.id_passage} : entretien inexistant "
                f"{passage.id_entretien}."
            )

        if passage.id_dossier not in dossier_ids:
            erreurs.append(
                f"Passage {passage.id_passage} : dossier inexistant "
                f"{passage.id_dossier}."
            )

        if passage.id_passage_question is not None:
            if passage.id_passage_question not in passage_ids:
                erreurs.append(
                    f"Passage {passage.id_passage} : passage question "
                    f"inexistant {passage.id_passage_question}."
                )

        if passage.doublon_de is not None:
            if passage.doublon_de not in passage_ids:
                erreurs.append(
                    f"Passage {passage.id_passage} : passage original "
                    f"inexistant {passage.doublon_de}."
                )

    # Evenement -> Passage, Entretien et Dossier
    for evenement in evenements:
        if evenement.id_passage not in passage_ids:
            erreurs.append(
                f"Evenement {evenement.id_evenement} : passage inconnu "
                f"{evenement.id_passage}."
            )

        if evenement.id_entretien not in entretien_ids:
            erreurs.append(
                f"Evenement {evenement.id_evenement} : entretien inexistant "
                f"{evenement.id_entretien}."
            )

        if evenement.id_dossier not in dossier_ids:
            erreurs.append(
                f"Evenement {evenement.id_evenement} : dossier inexistant "
                f"{evenement.id_dossier}."
            )

        # Vérifie la cohérence du rattachement au même entretien/dossier.
        passage = next(
            (p for p in passages if p.id_passage == evenement.id_passage),
            None,
        )
        if passage is not None:
            if passage.id_entretien != evenement.id_entretien:
                erreurs.append(
                    f"Evenement {evenement.id_evenement} : son entretien "
                    "ne correspond pas à celui de son passage."
                )
            if passage.id_dossier != evenement.id_dossier:
                erreurs.append(
                    f"Evenement {evenement.id_evenement} : son dossier "
                    "ne correspond pas à celui de son passage."
                )

    # Relations -> objets sources
    for relation in relations:
        if relation.id_dossier not in dossier_ids:
            erreurs.append(
                f"Relation {relation.id_relation_g5} : dossier inexistant "
                f"{relation.id_dossier}."
            )

        if relation.id_entretien not in entretien_ids:
            erreurs.append(
                f"Relation {relation.id_relation_g5} : entretien inexistant "
                f"{relation.id_entretien}."
            )

        if relation.id_passage is not None:
            if relation.id_passage not in passage_ids:
                erreurs.append(
                    f"Relation {relation.id_relation_g5} : passage inconnu "
                    f"{relation.id_passage}."
                )

        if relation.id_evenement_g3 is not None:
            if relation.id_evenement_g3 not in evenement_ids:
                erreurs.append(
                    f"Relation {relation.id_relation_g5} : événement "
                    f"inexistant {relation.id_evenement_g3}."
                )

    if erreurs:
        raise GraphValidationError(
            "Erreurs d'intégrité référentielle :\n"
            + "\n".join(f"  - {erreur}" for erreur in erreurs)
        )


def validate_doublon_passages(passages: list[Passage]) -> None:
    """Vérifie la cohérence des passages doublons."""

    passage_ids = {p.id_passage for p in passages}

    for passage in passages:
        if passage.est_doublon and passage.doublon_de is None:
            raise GraphValidationError(
                f"Passage {passage.id_passage} : est_doublon=True "
                "mais doublon_de est absent."
            )

        if passage.doublon_de is not None:
            if passage.doublon_de not in passage_ids:
                raise GraphValidationError(
                    f"Passage {passage.id_passage} : doublon_de référence "
                    f"un passage absent ({passage.doublon_de})."
                )

            if passage.doublon_de == passage.id_passage:
                raise GraphValidationError(
                    f"Passage {passage.id_passage} ne peut pas être "
                    "un doublon de lui-même."
                )


# ===========================================================================
# Contrôle du fichier G3
# ===========================================================================

def _validate_g3_header(raw: dict[str, Any]) -> dict[str, Any]:
    """Vérifie l'en-tête et le bloc validation du fichier G3."""

    erreurs: list[str] = []

    if raw.get("schema_version") != "1.0":
        erreurs.append(
            f"schema_version invalide : {raw.get('schema_version')!r}"
        )

    if raw.get("groupe") != "G3":
        erreurs.append(f"groupe invalide : {raw.get('groupe')!r}")

    validation = raw.get("validation")
    if not isinstance(validation, dict):
        erreurs.append("Le champ validation est absent ou invalide.")
        validation = {}
    else:
        if validation.get("statut") != "valide":
            erreurs.append(
                f"validation.statut invalide : {validation.get('statut')!r}"
            )

        if validation.get("nombre_erreurs") != 0:
            erreurs.append(
                "validation.nombre_erreurs doit être égal à 0."
            )

        if validation.get("traceabilite_verifiee") is not True:
            erreurs.append(
                "validation.traceabilite_verifiee doit être true."
            )

    if erreurs:
        raise GraphValidationError(
            "Fichier G3 rejeté :\n"
            + "\n".join(f"  - {erreur}" for erreur in erreurs)
        )

    return validation


def _build_date_faits(
    metadonnees_dossier: dict[str, Any],
) -> dict[str, Any]:
    """Construit date_faits sans supposer qu'une date est complète."""

    original = metadonnees_dossier.get("date_faits_texte")
    normalisee = metadonnees_dossier.get("date_faits")

    item = {
        "valeur_originale": original,
        "valeur_normalisee": normalisee,
        "statut_normalisation": (
            "normalized" if normalisee else "unknown"
        ),
    }

    return _build_valeur_temporelle(
        item,
        source="metadonnees.dossier.date_faits",
        precision="jour",
    )


def _build_date_entretien(
    metadonnees_entretien: dict[str, Any],
) -> dict[str, Any] | None:
    original = metadonnees_entretien.get("date_entretien")
    normalisee = metadonnees_entretien.get("date_entretien_normalisee")

    if original is None and normalisee is None:
        return None

    item = {
        "valeur_originale": original,
        "valeur_normalisee": normalisee,
        "statut_normalisation": (
            "normalized" if normalisee else "unknown"
        ),
    }

    return _build_valeur_temporelle(
        item,
        source="metadonnees.entretien.date_entretien",
        precision="jour",
    )


# ===========================================================================
# Validation complète d'un JSON G3
# ===========================================================================

def validate_g3_file(raw: dict[str, Any]) -> dict[str, list[Any]]:
    """Valide un fichier G3 et retourne les objets logiques G5.

    Ce module (validator) effectue la **validation et la conversion mécanique**
    des données G3 vers les objets G5 (Dossier, Entretien, Passage, Evenement,
    Relation). Il ne applique **pas** les règles de reclassification V1-V3
    (§8.3) : ces règles relèvent de NodeBuilder (node_builder.py).

    Les identifiants G3 des entités et relations temporelles sont conservés.
    Les relations G3 PARTICIPANT_IN et OCCURS_AT sont reclassifiées
    uniquement lorsqu'elles possèdent un id_entite.
    """

    if not isinstance(raw, dict):
        raise GraphValidationError(
            "Le fichier G3 doit être un objet JSON."
        )

    validation = _validate_g3_header(raw)

    id_dossier = raw.get("id_dossier")
    id_entretien = raw.get("id_entretien")

    _validate_id_format(id_dossier, "id_dossier", "CASE_NNN")
    _validate_id_format(
        id_entretien,
        "id_entretien",
        "CASE_NNN/interview_NNN",
    )

    metadonnees = _as_dict(
        raw.get("metadonnees", {}),
        "metadonnees",
    )

    # -----------------------------------------------------------------------
    # Dossier
    # -----------------------------------------------------------------------

    md_dossier = _as_dict(
        metadonnees.get("dossier", {}),
        "metadonnees.dossier",
    )

    dossier_data = {
        "id_dossier": id_dossier,
        "titre": md_dossier.get("titre", ""),
        "categorie": md_dossier.get("categorie", ""),
        "incident": md_dossier.get("incident", ""),
        "fictif": md_dossier.get("fictif", False),
        "date_faits": _build_date_faits(md_dossier),
        "site_reference": md_dossier.get("site", ""),
        "voie_reference": md_dossier.get("voie", ""),
        "personne_centrale_nom": md_dossier.get(
            "personne_centrale", ""
        ),
        "cree_le_technique": md_dossier.get("cree_le"),
        "source_groupe": raw.get("groupe", "G3"),
        "id_entretien_reference": id_entretien,
    }

    dossier = validate_dossier(dossier_data)

    # -----------------------------------------------------------------------
    # Entretien
    # -----------------------------------------------------------------------

    md_entretien = _as_dict(
        metadonnees.get("entretien", {}),
        "metadonnees.entretien",
    )

    entretien_data = {
        "id_entretien": id_entretien,
        "id_dossier": id_dossier,
        "id_personne_declarant": md_entretien.get("id_personne", ""),
        "code_entretien": md_entretien.get("code_entretien", ""),
        "numero_session": md_entretien.get("numero_session", 1),
        "date_entretien": _build_date_entretien(md_entretien),
        "chemin_fichier": md_entretien.get("chemin_fichier", ""),
        "sha256": md_entretien.get("sha256", ""),
        "ingere_le_technique": md_entretien.get("ingere_le"),
        "validation_g3_statut": validation.get("statut", "valide"),
        "validation_g3_traceabilite": validation.get(
            "traceabilite_verifiee", True
        ),
    }

    entretien = validate_entretien(entretien_data)

    # -----------------------------------------------------------------------
    # Passages
    # -----------------------------------------------------------------------

    passages: list[Passage] = []

    source = _as_dict(raw.get("source", {}), "source")
    source_passages = _as_list(
        source.get("passages", []),
        "source.passages",
    )

    for item in source_passages:
        p = _as_dict(item, "source.passages[]")

        passage_data = {
            "id_passage": p.get("id_passage", ""),
            "id_entretien": p.get("id_entretien", id_entretien),
            "id_dossier": p.get("id_dossier", id_dossier),
            "ordre": p.get("ordre", 0),
            "section": p.get("section", ""),
            "type_passage": p.get("type_passage", ""),
            "texte": p.get("texte", ""),
            "debut_original": p.get("debut", 0),
            "fin_original": p.get("fin", 0),
            "id_passage_question": p.get("id_passage_question"),
            "doublon_de": p.get("doublon_de"),
            "est_doublon": p.get("doublon_de") is not None,
        }

        passages.append(validate_passage(passage_data))

    # -----------------------------------------------------------------------
    # Événements
    # -----------------------------------------------------------------------

    evenements: list[Evenement] = []

    source_evenements = _as_list(
        raw.get("evenements", []),
        "evenements",
    )

    for item in source_evenements:
        ev = _as_dict(item, "evenements[]")

        dates_g3 = _as_list(
            ev.get("dates_citees", []),
            "evenements[].dates_citees",
        )
        heures_g3 = _as_list(
            ev.get("heures_citees", []),
            "evenements[].heures_citees",
        )

        # Toutes les dates sont conservées, pas uniquement la première.
        dates_citees = [
            _build_valeur_temporelle(
                _as_dict(date_item, "dates_citees[]"),
                source=f"evenements[].dates_citees[{index}]",
                precision="jour",
            )
            for index, date_item in enumerate(dates_g3)
        ]

        # Toutes les heures sont conservées.
        heures_citees = [
            _build_valeur_temporelle(
                _as_dict(heure_item, "heures_citees[]"),
                source=f"evenements[].heures_citees[{index}]",
                precision="heure_minute",
            )
            for index, heure_item in enumerate(heures_g3)
        ]

        participants = _as_list(
            ev.get("participants", []),
            "evenements[].participants",
        )

        participants_bruts = [
            (
                participant.get("valeur_originale", "")
                if isinstance(participant, dict)
                else str(participant)
            )
            for participant in participants
        ]

        lieux_cites = _as_list(
            ev.get("lieux_cites", []),
            "evenements[].lieux_cites",
        )

        lieux_cites_bruts = [
            (
                lieu.get("valeur_originale", "")
                if isinstance(lieu, dict)
                else str(lieu)
            )
            for lieu in lieux_cites
        ]

        evenement_data = {
            "id_evenement": ev.get("id_evenement", ""),
            "id_dossier": id_dossier,
            "id_entretien": id_entretien,
            "id_passage": ev.get("id_passage", ""),
            "action": ev.get("action", ""),
            "predicat": ev.get("predicat", ""),
            "phrase": ev.get("phrase", ""),
            "debut_passage": ev.get("debut", 0),
            "fin_passage": ev.get("fin", 0),
            "debut_original": ev.get("debut_original", 0),
            "fin_original": ev.get("fin_original", 0),

            "nb_dates_citees": len(dates_citees),
            "date_evenement": dates_citees[0] if dates_citees else None,
            "dates_citees": dates_citees,

            "nb_heures_citees": len(heures_citees),
            "heure_evenement": heures_citees[0] if heures_citees else None,
            "heures_citees": heures_citees,

            "multi_temporalite_detectee": (
                len(dates_citees) > 1 or len(heures_citees) > 1
            ),
            "expressions_temporelles_relatives": ev.get(
                "expressions_temporelles_relatives", []
            ),

            # Ces valeurs restent explicitement non résolues lorsque
            # le JSON G3 ne fournit pas d'annotation correspondante.
            "polarite": ev.get("polarite", "inconnue"),
            "polarite_scope": ev.get(
                "polarite_scope", "non_resolue"
            ),
            "methode_polarite": ev.get(
                "methode_polarite", "regle_lexicale_v1"
            ),
            "indices_polarite": ev.get("indices_polarite", []),

            "statut_qualite": ev.get(
                "statut_qualite", "a_verifier"
            ),
            "motifs_qualite": ev.get("motifs_qualite", []),
            "participants_bruts": participants_bruts,
            "lieux_cites_bruts": lieux_cites_bruts,
            "doublon_de_g3": ev.get("doublon_de"),
        }

        evenements.append(validate_evenement(evenement_data))

    # -----------------------------------------------------------------------
    # Relations G3 reclassifiables en relations G5
    # -----------------------------------------------------------------------

    relations: list[Relation] = []

    source_relations = _as_list(
        raw.get("relations", []),
        "relations",
    )

    for item in source_relations:
        rel = _as_dict(item, "relations[]")

        type_g3 = rel.get("type_relation")
        id_relation_g3 = rel.get("id_relation")
        id_evenement_g3 = rel.get("id_evenement")
        id_entite_g3 = rel.get("id_entite")

        # Les relations temporelles OCCURS_ON et OCCURS_AT_TIME
        # restent conservées dans les objets temporels correspondants.
        # Elles ne deviennent pas des relations métier supplémentaires.
        if type_g3 in {"OCCURS_ON", "OCCURS_AT_TIME"}:
            continue

        if type_g3 == "PARTICIPANT_IN":
            if id_entite_g3 is None:
                continue

            type_g5 = "IMPLIQUE_PERSONNE"
            role_relation = "participant_cite_g3"

        elif type_g3 == "OCCURS_AT":
            if id_entite_g3 is None:
                continue

            type_g5 = "A_LIEU"
            role_relation = None

        else:
            # Les types G3 non prévus dans cette reclassification
            # ne sont pas transformés arbitrairement.
            continue

        if not id_evenement_g3:
            raise GraphValidationError(
                f"Relation G3 {id_relation_g3!r} : "
                "id_evenement absent."
            )

        if not id_relation_g3:
            raise GraphValidationError(
                f"Relation G3 associée à {id_evenement_g3!r} : "
                "id_relation absent."
            )

        relation_data = {
            "id_relation_g5": id_relation_g3,
            "type": type_g5,

            # Une relation événement -> personne/lieu doit partir
            # de l'événement et non de l'entretien.
            "depart": id_evenement_g3,
            "arrivee": rel.get("valeur_cible") or id_entite_g3,

            "id_dossier": id_dossier,
            "id_entretien": id_entretien,
            "source_type": "extraction_g3",

            "id_passage": rel.get("id_passage"),
            "debut_original": rel.get("debut_original"),
            "fin_original": rel.get("fin_original"),
            "id_evenement_g3": id_evenement_g3,
            "id_relation_g3": id_relation_g3,
            "id_entite_g3": id_entite_g3,

            "role_relation": role_relation,

            # Le fichier G3 fourni ne permet pas toujours de déterminer
            # la polarité de la proposition. On conserve donc "inconnue"
            # plutôt que d'inventer une polarité affirmative/négative.
            "polarite": rel.get("polarite", "inconnue"),
            "polarite_scope": rel.get(
                "polarite_scope", "non_resolue"
            ),
            "methode_polarite": rel.get(
                "methode_polarite", "regle_lexicale_v1"
            ),
            "statut_qualite_evenement": rel.get(
                "statut_qualite_evenement", "a_verifier"
            ),
        }

        relations.append(validate_relation(relation_data))

    # -----------------------------------------------------------------------
    # Intégrité référentielle et cohérence des doublons
    # -----------------------------------------------------------------------

    validate_referential_integrity(
        dossiers=[dossier],
        entretiens=[entretien],
        passages=passages,
        evenements=evenements,
        relations=relations,
    )

    validate_doublon_passages(passages)

    # -----------------------------------------------------------------------
    # Résultat
    # -----------------------------------------------------------------------

    return {
        "dossiers": [dossier],
        "entretiens": [entretien],
        "passages": passages,
        "evenements": evenements,
        "lieux": [],
        "personnes": [],
        "relations": relations,
    }