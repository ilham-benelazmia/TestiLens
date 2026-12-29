

"""Extraction d'événements à partir des prédicats et dépendances spaCy."""
from __future__ import annotations

import re
from dataclasses import dataclass

from spacy.language import Language
from spacy.tokens import Doc, Span, Token

from src.nlp.extraction.ner_extractor import Entity
from src.nlp.preprocessing.text_preprocessor import ProcessedInterview

_SUBJECT_DEPS = {
    "nsubj",
    "expl:subj",
    "nsubj:pass",
    "nsubjpass",
    "csubj",
}

_PARTICIPANT_DEPS = _SUBJECT_DEPS | {
    "obj",
    "iobj",
}

_EVENT_DEPENDENCIES = {
    "ROOT",
    "conj",
    "ccomp",
    "xcomp",
    "acl:relcl",
    "advcl",
}

_COMPOUND_NOUNS = {"accès", "lieu"}
_COPULAR_EVENT_COMPLEMENTS = {"conforme"}

_HUMAN_NOUNS = {
    "personne", "individu", "homme", "femme", "enfant",
    "victime", "témoin", "temoin", "suspect", "suspecte",
    "accusé", "accuse", "accusée", "accusee",
    "prévenu", "prevenu", "prévenue", "prevenue",
    "agent", "policier", "policière", "policiere",
    "voisin", "voisine", "collègue", "collegue",
    "employé", "employe", "employée", "employee",
    "médecin", "medecin", "conducteur", "conductrice",
    "propriétaire", "proprietaire", "gardien", "gardienne",
    "serveur", "serveuse", "client", "cliente",
    "passager", "passagère", "passagere",
    "auteur", "autrice", "responsable",
}

_PERSON_PRONOUNS = {
    "je", "j'", "j", "moi", "tu", "toi", "il", "elle",
    "nous", "vous", "ils", "elles", "lui", "eux",
}

_PARTICIPIAL_COMPLEMENT_DEPS = {
    "obj",
    "iobj",
    "obl",
    "obl:arg",
    "obl:mod",
    "xcomp",
    "ccomp",
}

_CONTEXT_MARKERS = {
    "LOCATION": re.compile(
        r"(?:\bà\s+proximité\s+de|\bcôté\s+rue\s+du|\bà|\bau|\baux|\bdu|"
        r"\bdans|\bdevant|\bprès\s+de|\bvers|\bsur)\s*$",
        re.IGNORECASE,
    ),
    "DATE": re.compile(
        r"(?:\ble|\bdu|\bdepuis|\bvers|\bjusqu['’]au)\s*$",
        re.IGNORECASE,
    ),
    "TIME": re.compile(
        r"(?:\bà|\bvers|\bautour\s+de)\s*$",
        re.IGNORECASE,
    ),
}


@dataclass(frozen=True)
class Event:
    id_evenement: str
    id_passage: str
    doublon_de: str | None
    action: str
    predicat: str
    debut: int
    fin: int
    debut_original: int
    fin_original: int
    participants: tuple[str, ...]
    lieux_cites: tuple[str, ...]
    dates_citees: tuple[str, ...]
    heures_citees: tuple[str, ...]
    phrase: str


def extract_events(
    processed: ProcessedInterview,
    entities: list[Entity],
    nlp: Language,
) -> list[Event]:
    """Relie les prédicats aux arguments et aux mentions de leur phrase source."""
    events: list[Event] = []
    entities_by_passage: dict[str, list[Entity]] = {}

    for entity in entities:
        entities_by_passage.setdefault(entity.id_passage, []).append(entity)

    for passage in processed.passages:
        if (
            passage.source.type_passage == "question"
            or passage.source.doublon_de is not None
        ):
            continue

        doc = nlp(passage.texte)
        sentences = (
            list(doc.sents)
            if doc.has_annotation("SENT_START")
            else [doc[:]]
        )

        for sentence in sentences:
            sentence_entities = [
                entity
                for entity in entities_by_passage.get(
                    passage.source.id_passage, []
                )
                if sentence.start_char <= entity.debut
                and entity.fin <= sentence.end_char
            ]

            predicates = _predicate_spans(sentence, sentence_entities)
            assignments = _assign_contexts(
                sentence, predicates, sentence_entities
            )

            for predicate_index, (
                token,
                start,
                end,
                predicate,
                action,
            ) in enumerate(predicates):

                locations, dates, times = assignments[predicate_index]

                participants = _participants(
                    token,
                    sentence,
                    doc,
                    sentence_entities,
                )

                if _has_access_complement(token):
                    participants = tuple(
                        mention
                        for mention in participants
                        if mention.casefold()
                        not in {
                            "accès",
                            "l'accès",
                            "un accès",
                            "le accès",
                        }
                    )

                original_start, original_end = passage.span_original(
                    start, end
                )

                events.append(
                    Event(
                        id_evenement=(
                            f"{passage.source.id_passage}:event:{start}-{end}"
                        ),
                        id_passage=passage.source.id_passage,
                        doublon_de=passage.source.doublon_de,
                        action=action,
                        predicat=predicate,
                        debut=start,
                        fin=end,
                        debut_original=original_start,
                        fin_original=original_end,
                        participants=participants,
                        lieux_cites=locations,
                        dates_citees=dates,
                        heures_citees=times,
                        phrase=sentence.text,
                    )
                )

    return events


def _predicate_spans(
    sentence: Span,
    entities: list[Entity],
) -> list[tuple[Token, int, int, str, str]]:
    candidates: list[tuple[Token, int, int, str, str]] = []

    entity_spans = [
        (entity.debut, entity.fin)
        for entity in entities
        if entity.type_entite in {"DATE", "TIME"}
    ]

    time_spans = [
        (entity.debut, entity.fin)
        for entity in entities
        if entity.type_entite == "TIME"
    ]

    location_spans = [
        (entity.debut, entity.fin)
        for entity in entities
        if entity.type_entite == "LOCATION"
    ]

    for token in sentence:
        if token.pos_ == "VERB":
            if (
                not _is_event_verb(token)
                or _is_compound_complement(token)
                or _is_aspectual_venir(token, location_spans)
                or _overlaps_entity(
                    token.idx,
                    token.idx + len(token.text),
                    entity_spans,
                )
            ):
                continue

            candidates.append(_verb_predicate_span(token, sentence))

        elif _is_misparsed_montre(token, sentence):
            candidates.append(
                _verb_predicate_span(
                    token, sentence, action_override="montrer"
                )
            )

        elif _is_misparsed_date_predicate(
            token, sentence, time_spans
        ):
            candidates.append(
                _verb_predicate_span(
                    token, sentence, action_override="dater"
                )
            )

        elif _is_misparsed_partir_predicate(token):
            candidates.append(
                _verb_predicate_span(
                    token, sentence, action_override="partir"
                )
            )

        elif _is_misparsed_enfuir_predicate(token):
            override = (
                "enfuir"
                if token.lemma_.lower() in {"enfuie", "enfui", "enfuir"}
                else token.lemma_.lower()
            )
            candidates.append(
                _verb_predicate_span(
                    token, sentence, action_override=override
                )
            )

        elif (
            token.pos_ == "NOUN"
            and token.lemma_.lower() in _COMPOUND_NOUNS
        ):
            candidate = _nominal_predicate_span(token, sentence)
            if candidate is not None:
                candidates.append(candidate)

        elif (
            token.pos_ == "ADJ"
            and any(child.dep_ == "cop" for child in token.children)
            and token.lemma_.lower() in _COPULAR_EVENT_COMPLEMENTS
        ):
            candidates.append(
                _copular_predicate_span(token, sentence)
            )

    unique: dict[
        tuple[int, int],
        tuple[Token, int, int, str, str],
    ] = {}

    for candidate in candidates:
        _, start, end, _, _ = candidate
        span = (start, end)

        if span not in unique:
            unique[span] = candidate

    return sorted(
        unique.values(),
        key=lambda candidate: candidate[1],
    )


def _is_event_verb(token: Token) -> bool:
    # Le verbe copulatif être ne constitue pas un événement autonome.
    # Les participes passifs comme « vue » restent traités séparément.
    if token.lemma_.lower() in {"être", "palier"}:
        return False

    if (
        _is_modal_support(token)
        or _is_topic_frame(token)
        or _is_copular_identity(token)
        or _is_non_event_reflexive(token)
        or _is_attributive_state_participle(token)
        or _is_abstract_or_state_movement(token)
        or _is_object_oriented_participial_modifier(token)
    ):
        return False

    if token.dep_ in _EVENT_DEPENDENCIES:
        return True

    if token.lemma_.lower() == "avoir" and any(
        child.text.casefold() == "accès"
        and child.dep_ in {"obj", "xcomp"}
        for child in token.children
    ):
        return True

    verb_form = token.morph.get("VerbForm")

    if token.dep_ == "case" and verb_form == ["Fin"]:
        return True

    if token.dep_ == "acl" and verb_form == ["Inf"]:
        return token.head.pos_ == "PRON" and any(
            child.dep_ in {"obj", "obl:arg"}
            for child in token.children
        )

    if token.dep_ != "acl" or verb_form != ["Part"]:
        return False

    if token.morph.get("Tense") == ["Past"]:
        return not _is_non_eventive_participle(token)

    return any(
        child.dep_ in _PARTICIPIAL_COMPLEMENT_DEPS
        for child in token.children
    )


def _is_modal_support(token: Token) -> bool:
    return token.lemma_.lower() == "pouvoir" and any(
        child.dep_ == "xcomp"
        and child.morph.get("VerbForm") == ["Inf"]
        for child in token.children
    )


def _is_topic_frame(token: Token) -> bool:
    return token.lemma_.lower() == "concerner" and any(
        child.dep_ in {
            "nsubj",
            "nsubj:pass",
            "nsubjpass",
        }
        and child.lemma_.lower() == "intervention"
        for child in token.children
    )


def _is_copular_identity(token: Token) -> bool:
    movement_verbs = {
        "aller", "sortir", "rentrer", "revenir", "arriver",
        "partir", "rester", "entrer", "monter", "descendre",
        "retourner", "repartir", "fuir", "enfuir", "éloigner",
        "diriger", "rendre", "déplacer", "précipiter", "réfugier",
    }
    if token.lemma_.lower() in movement_verbs:
        return False
    if (
        token.dep_ != "ROOT"
        or token.morph.get("VerbForm") != ["Part"]
    ):
        return False

    has_simple_copula = any(
        child.dep_ == "aux:pass"
        and child.lemma_.lower() == "être"
        and child.morph.get("VerbForm") == ["Fin"]
        for child in token.children
    )

    has_finite_auxiliary = any(
        child.dep_ == "aux:tense"
        for child in token.children
    )

    has_pronominal_subject = any(
        child.dep_ in _SUBJECT_DEPS
        and child.pos_ == "PRON"
        for child in token.children
    )

    has_passive_agent = any(
        child.dep_ in {"obl", "obl:arg", "obl:agent"}
        and any(
            case.lower_ == "par"
            for case in child.children
        )
        for child in token.children
    )

    return (
        has_simple_copula
        and not has_finite_auxiliary
        and has_pronominal_subject
        and not has_passive_agent
    )


def _is_non_event_reflexive(token: Token) -> bool:
    return (
        token.lemma_.lower() in {"souvenir", "sentir"}
        and any(
            child.dep_ == "expl:comp"
            and child.lemma_.lower() == "se"
            for child in token.children
        )
    )


def _is_attributive_state_participle(token: Token) -> bool:
    """Rejette les attributs adjectivaux/participiaux et verbes copulatifs d'état."""
    lemma = token.lemma_.lower()
    has_obj = any(child.dep_ == "obj" for child in token.children)
    if has_obj:
        return False

    if lemma in {"sembler", "paraître"} and any(
        child.dep_ == "xcomp" for child in token.children
    ):
        return True

    if token.morph.get("VerbForm") == ["Part"]:
        if token.dep_ == "xcomp" and token.head.lemma_.lower() in {
            "sentir", "sembler", "paraître", "rester", "devenir", "être",
        }:
            return True
        if any(
            child.dep_ == "aux:tense"
            and child.lemma_.lower() in {"sembler", "paraître"}
            for child in token.children
        ):
            return True

    return False


def _is_abstract_or_state_movement(token: Token) -> bool:
    """Distingue les déplacements physiques des états, changements scalaires et emplois figurés."""
    lemma = token.lemma_.lower()
    if lemma == "rester" and any(
        child.dep_ == "xcomp"
        for child in token.children
    ):
        return True

    if lemma in {"monter", "descendre"}:
        has_noun_subject = any(
            child.dep_ in _SUBJECT_DEPS and child.pos_ == "NOUN"
            for child in token.children
        )
        has_spatial_obl = any(
            child.dep_.startswith("obl")
            for child in token.children
        )
        if has_noun_subject and not has_spatial_obl:
            return True

    if lemma == "entrer":
        abstract_states = {
            "colère", "panique", "fureur", "transe", "détail", "vigueur", "jeu",
        }
        if any(
            child.dep_.startswith("obl") and child.lemma_.lower() in abstract_states
            for child in token.children
        ):
            return True

    return False


def _is_object_oriented_participial_modifier(
    token: Token,
) -> bool:
    if (
        token.dep_ != "xcomp"
        or token.morph.get("VerbForm") != ["Part"]
        or token.head.pos_ != "VERB"
        or any(
            child.dep_ in _PARTICIPIAL_COMPLEMENT_DEPS
            for child in token.children
        )
    ):
        return False

    return any(
        child.dep_ == "obj" and child.i < token.i
        for child in token.head.children
    )


def _is_non_eventive_participle(token: Token) -> bool:
    has_complement = any(
        child.dep_ in _PARTICIPIAL_COMPLEMENT_DEPS
        for child in token.children
    )

    if not has_complement:
        has_locative_head_modifier = any(
            child.dep_ == "nmod"
            and any(
                marker.dep_ == "case"
                and marker.lower_ in {"à", "dans", "sur"}
                for marker in child.children
            )
            for child in token.head.children
            if child.i != token.i
        )

        if not has_locative_head_modifier:
            return True

    if (
        token.lemma_.lower() == "décrire"
        and token.head.lemma_.lower() == "scène"
        and any(
            child.lemma_.lower() == "dossier"
            for child in token.children
        )
    ):
        return True

    return False


def _is_misparsed_date_predicate(
    token: Token,
    sentence: Span,
    time_spans: list[tuple[int, int]],
) -> bool:
    if (
        token.text.casefold() != "date"
        or token.pos_ != "NOUN"
        or not token.dep_.startswith("obl")
        or token.head.pos_ != "VERB"
        or token.head.morph.get("VerbForm") != ["Part"]
    ):
        return False

    token_end = token.idx + len(token.text)

    return any(
        token_end < time_start <= sentence.end_char
        and re.fullmatch(
            r"\s+de\s+",
            sentence.doc.text[token_end:time_start],
            flags=re.IGNORECASE,
        )
        is not None
        for time_start, _ in time_spans
    )


def _is_misparsed_montre(
    token: Token,
    sentence: Span,
) -> bool:
    if (
        token.text.casefold() != "montre"
        or token.pos_ != "ADJ"
        or token.dep_ != "amod"
        or token.head.lemma_.lower() != "veille"
    ):
        return False

    following = [
        item for item in sentence if item.i > token.i
    ]

    return any(
        item.pos_ == "NUM"
        and any(
            candidate.pos_ in {"NOUN", "PROPN"}
            for candidate in following[index + 1:index + 5]
        )
        for index, item in enumerate(following)
    )


def _is_misparsed_enfuir_predicate(token: Token) -> bool:
    return (
        (
            token.pos_ in {"NOUN", "ADJ", "ADV"}
            and token.lemma_.lower() in {"enfuie", "enfui", "enfuir"}
            and any(
                child.dep_ == "aux:tense"
                and child.lemma_.lower() == "être"
                for child in token.children
            )
        )
        or (
            token.pos_ == "ADJ"
            and token.lemma_.lower() in {
                "entrer", "monter", "descendre", "repartir",
                "retourner", "sortir", "rentrer", "revenir", "arriver", "partir",
            }
            and any(
                child.dep_ in {"aux:tense", "aux:pass"}
                and child.lemma_.lower() == "être"
                for child in token.children
            )
        )
    )


def _is_misparsed_partir_predicate(token: Token) -> bool:
    return (
        token.pos_ == "ADJ"
        and token.text.casefold() == "parti"
        and any(
            child.dep_ == "cop"
            and child.lemma_.lower() == "être"
            for child in token.children
        )
    )


def _verb_predicate_span(
    token: Token,
    sentence: Span,
    *,
    action_override: str | None = None,
) -> tuple[Token, int, int, str, str]:
    members = {token.i}

    action = (
        action_override
        or token.lemma_.strip().lower()
        or token.text.lower()
    )

    complement = next(
        (
            child
            for child in token.children
            if token.lemma_.lower() == "avoir"
            and child.dep_ in {"obj", "xcomp"}
            and _is_bare_compound_noun(child)
        ),
        None,
    )

    if complement is not None:
        members.add(complement.i)
        members.update(
            child.i
            for child in token.children
            if child.dep_.startswith("aux")
        )
        action = (
            f"{token.lemma_.strip().lower()} "
            f"{complement.lemma_.lower()}"
        )

    start, end = _span_bounds(sentence.doc, members)
    span = sentence.doc.char_span(start, end)

    if span is None:
        raise ValueError(
            "Les offsets du prédicat ne correspondent pas aux tokens spaCy."
        )

    return token, start, end, span.text, action


def _nominal_predicate_span(
    token: Token,
    sentence: Span,
) -> tuple[Token, int, int, str, str] | None:
    auxiliaries = [
        child
        for child in token.children
        if child.dep_.startswith("aux")
        and child.lemma_.lower() == "avoir"
    ]

    if not _is_bare_compound_noun(token):
        return None

    if (
        token.head != token
        and token.head.lemma_.lower() == "avoir"
        and token.dep_ in {"obj", "xcomp"}
    ):
        auxiliaries.append(token.head)

    if not auxiliaries:
        return None

    members = {
        token.i,
        *(auxiliary.i for auxiliary in auxiliaries),
    }

    for auxiliary in auxiliaries:
        members.update(
            child.i
            for child in auxiliary.children
            if child.lemma_.lower() == "avoir"
            and child.dep_.startswith("aux")
            and child.i < token.i
        )

    start, end = _span_bounds(sentence.doc, members)
    action = f"avoir {token.lemma_.lower()}"
    span = sentence.doc.char_span(start, end)

    if span is None:
        raise ValueError(
            "Les offsets du prédicat ne correspondent pas aux tokens spaCy."
        )

    return token, start, end, span.text, action


def _copular_predicate_span(
    token: Token,
    sentence: Span,
) -> tuple[Token, int, int, str, str]:
    members = {token.i}
    members.update(
        child.i
        for child in token.children
        if child.dep_ == "cop"
    )
    members.update(
        child.i
        for child in token.children
        if child.dep_ == "advmod"
        and child.morph.get("Polarity") == ["Neg"]
    )

    start, end = _span_bounds(sentence.doc, members)
    copula = next(
        child for child in token.children if child.dep_ == "cop"
    )
    span = sentence.doc.char_span(start, end)

    if span is None:
        raise ValueError(
            "Les offsets du prédicat ne correspondent pas aux tokens spaCy."
        )

    return (
        token,
        start,
        end,
        span.text,
        f"{copula.lemma_.lower()} {token.lemma_.lower()}",
    )


def _is_compound_complement(token: Token) -> bool:
    return (
        token.dep_ in {"obj", "xcomp"}
        and _is_bare_compound_noun(token)
        and token.head.lemma_.lower() == "avoir"
    )


def _is_bare_compound_noun(token: Token) -> bool:
    return (
        token.text.lower() in _COMPOUND_NOUNS
        or token.lemma_.lower() in _COMPOUND_NOUNS
    ) and not any(
        child.dep_ == "det"
        for child in token.children
    )


def _has_access_complement(token: Token) -> bool:
    return token.lemma_.lower() in {"avoir", "donner"} and any(
        child.text.casefold() == "accès"
        and child.dep_ in {"obj", "xcomp"}
        for child in token.children
    )


def _is_aspectual_venir(
    token: Token,
    location_spans: list[tuple[int, int]],
) -> bool:
    if token.lemma_.lower() != "venir":
        return False

    for complement in token.children:
        if complement.dep_ == "xcomp":
            is_infinitive = (
                complement.morph.get("VerbForm") == ["Inf"]
            )

            has_de_marker = any(
                child.lower_ == "de"
                and child.dep_ in {"case", "mark"}
                for child in complement.children
            )

            looks_like_infinitive = complement.text.lower().endswith(
                ("er", "ir", "re", "oir")
            )

            if has_de_marker and (
                is_infinitive or looks_like_infinitive
            ):
                return True

        if (
            complement.dep_ != "obl:arg"
            or complement.pos_ == "PROPN"
            or _overlaps_entity(
                complement.idx,
                complement.idx + len(complement.text),
                location_spans,
            )
            or any(
                child.dep_ == "det"
                for child in complement.children
            )
        ):
            continue

        has_de_marker = any(
            child.lower_ == "de"
            and child.dep_ in {"case", "mark"}
            for child in complement.children
        )

        looks_like_infinitive = complement.text.lower().endswith(
            ("er", "ir", "re", "oir")
        )

        if has_de_marker and looks_like_infinitive:
            return True

    return False


def _span_bounds(
    doc: Doc,
    token_indices: set[int],
) -> tuple[int, int]:
    start_token = min(token_indices)
    end_token = max(token_indices) + 1

    return (
        doc[start_token].idx,
        doc[end_token - 1].idx + len(doc[end_token - 1].text),
    )


def _overlaps_entity(
    start: int,
    end: int,
    entity_spans: list[tuple[int, int]],
) -> bool:
    return any(
        start < entity_end and entity_start < end
        for entity_start, entity_end in entity_spans
    )


def _assign_contexts(
    sentence: Span,
    predicates: list[tuple[Token, int, int, str, str]],
    entities: list[Entity],
) -> list[tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]]:
    assignments: list[list[list[str]]] = [
        [[], [], []] for _ in predicates
    ]

    if not predicates:
        return []

    predicate_start = min(
        predicate[1] for predicate in predicates
    )

    predicate_by_token = {
        predicate[0].i: index
        for index, predicate in enumerate(predicates)
    }

    for entity in entities:
        type_index = {
            "LOCATION": 0,
            "DATE": 1,
            "TIME": 2,
        }.get(entity.type_entite)

        if type_index is None:
            continue

        preposed = entity.debut < predicate_start

        if preposed:
            # Regle prudente G3.6 : contexte prepose (avant le premier
            # predicat) rattache au premier evenement, uniquement s'il n'y
            # a pas de contexte concurrent du meme type prepose.
            if len(predicates) > 1:
                same_type_preposed = [
                    other
                    for other in entities
                    if other is not entity
                    and other.type_entite == entity.type_entite
                    and other.debut < predicate_start
                ]
                if same_type_preposed:
                    continue
            target = assignments[0][type_index]
            if entity.texte not in target:
                target.append(entity.texte)
            continue

        if not _has_context_marker(sentence, entity):
            continue

        entity_span = sentence.doc.char_span(
            entity.debut,
            entity.fin,
            alignment_mode="contract",
        )

        if entity_span is None:
            continue

        token = entity_span.root
        predicate_index = None

        while True:
            predicate_index = predicate_by_token.get(token.i)

            if predicate_index is not None or token.head == token:
                break

            token = token.head

        if predicate_index is None:
            continue

        target = assignments[predicate_index][type_index]

        if entity.texte not in target:
            target.append(entity.texte)

    return [
        (
            tuple(assignment[0]),
            tuple(assignment[1]),
            tuple(assignment[2]),
        )
        for assignment in assignments
    ]



def _has_context_marker(
    sentence: Span,
    entity: Entity,
) -> bool:
    marker = _CONTEXT_MARKERS.get(entity.type_entite)

    if marker is None:
        return False

    relative_start = entity.debut - sentence.start_char
    prefix = sentence.text[
        max(0, relative_start - 32):relative_start
    ]


    if entity.type_entite == "LOCATION":
        prefix = re.sub(
            r"\b(?:le|la|les|l['’])\s+$",
            "",
            prefix,
            flags=re.IGNORECASE,
        )

    return marker.search(prefix) is not None


def _is_person_argument(
    token: Token,
    mention: str,
    entities: list[Entity],
) -> bool:
    """Identifie les arguments humains sans confondre les objets et lieux."""

    start = token.idx
    end = token.idx + len(token.text)

    overlapping_entities = [
        entity
        for entity in entities
        if start < entity.fin and entity.debut < end
    ]

    # Une entité PERSON est une indication explicite.
    if any(
        entity.type_entite == "PERSON"
        for entity in overlapping_entities
    ):
        return True

    # Ne pas transformer un lieu, une date ou une autre entité
    # explicitement identifiée en personne.
    if overlapping_entities:
        return False

    if token.pos_ == "PRON" and token.lower_ in _PERSON_PRONOUNS:
        return True

    if token.pos_ in {"NOUN", "PROPN"}:
        if token.lemma_.casefold() in _HUMAN_NOUNS:
            return True

    # Les noms propres non reconnus par le NER restent des
    # candidats personnes lorsqu'ils occupent un rôle argumental.
    if token.pos_ == "PROPN":
        return True

    normalized = " ".join(mention.casefold().split())

    return any(
        entity.type_entite == "PERSON"
        and normalized == " ".join(entity.texte.casefold().split())
        for entity in entities
    )

def _participants(
    token: Token,
    sentence: Span,
    doc: Doc,
    entities: list[Entity],
) -> tuple[str, ...]:
    """Extrait les participants humains liés au prédicat."""

    if not doc.has_annotation("DEP"):
        return ()

    arguments: list[Token] = []

    # 1. Sujets et objets directs ou indirects.
    # Le filtrage humain sera effectué après leur récupération.
    arguments.extend(
        child
        for child in token.children
        if child.dep_ in _PARTICIPANT_DEPS
    )

    # 2. Sujet nominal racine dans certaines analyses de coordination.
    if token.dep_ == "conj" and token.head.pos_ in {
        "NOUN", "PROPN", "PRON"
    }:
        arguments.append(token.head)

    # 3. Récupération du groupe coordonné lorsque le sujet est ROOT.
    if token.dep_ == "ROOT" and token.pos_ == "VERB":
        for candidate in sentence:
            if (
                candidate.dep_ == "ROOT"
                and candidate.pos_ in {"NOUN", "PROPN", "PRON"}
                and candidate.i < token.i
                and candidate.conjuncts
            ):
                arguments.append(candidate)

    # 4. Héritage du sujet d'un prédicat coordonné.
    if token.dep_ == "conj" and token.head.pos_ == "VERB":
        has_own_subject = any(
            child.dep_ in _SUBJECT_DEPS
            for child in token.children
        )

        if not has_own_subject:
            arguments.extend(
                child
                for child in token.head.children
                if child.dep_ in _SUBJECT_DEPS
            )

    # 5. Certains modèles rattachent un objet à xcomp.

    arguments.extend(
        child
        for child in token.children
        if child.dep_ == "xcomp"
        and child.pos_ in {"NOUN", "PROPN", "PRON"}
    )

    # 6. Développer les coordinations nominales.
    expanded: list[Token] = []

    for argument in arguments:
        expanded.append(argument)
        expanded.extend(
            conjunct
            for conjunct in argument.conjuncts
            if conjunct.pos_ in {"NOUN", "PROPN", "PRON"}
        )

    participants: list[str] = []
    seen_tokens: set[int] = set()

    movement_verb = token.lemma_.lower() in {
        "aller", "sortir", "rentrer", "revenir", "arriver",
        "partir", "rester", "entrer", "monter", "descendre",
        "retourner", "repartir", "fuir", "enfuir", "éloigner",
        "diriger", "rendre", "déplacer", "précipiter", "réfugier",
    }

    subject_persons = {
        tuple(child.morph.get("Person"))
        for child in token.children
        if child.dep_ in _SUBJECT_DEPS and child.morph.get("Person")
    }

    reflexive_lemmas = {
        "me", "te", "se", "nous", "vous", "m'", "t'", "s'"
    }

    for argument in expanded:
        if argument.i in seen_tokens:
            continue

        seen_tokens.add(argument.i)

        # Écarter les pronoms réfléchis qui ne représentent
        # pas un participant distinct.
        if (
            argument.dep_ in {"expl:comp", "obj", "iobj"}
            and argument.lemma_.lower() in reflexive_lemmas
            and (
                argument.morph.get("Reflex") == ["Yes"]
                or tuple(argument.morph.get("Person")) in subject_persons
            )
        ):
            continue

        mention = _participant_text(argument, sentence, doc)

        if not mention:
            continue

        if movement_verb and mention.casefold() in {"en", "y"}:
            continue

        if not _is_person_argument(argument, mention, entities):
            continue

        if mention not in participants:
            participants.append(mention)

    return tuple(participants)


def _participant_text(
    token: Token,
    sentence: Span,
    doc: Doc,
) -> str:
    """Récupère le groupe nominal associé à un participant."""

    phrase_deps = {
        "det",
        "amod",
        "compound",
        "flat:name",
        "name",
        "nummod",
    }

    included = {token.i}

    included.update(
        child.i
        for child in token.children
        if child.dep_ in phrase_deps
        and sentence.start <= child.i < sentence.end
    )

    start = min(included)
    end = max(included) + 1

    return doc[start:end].text.strip()
