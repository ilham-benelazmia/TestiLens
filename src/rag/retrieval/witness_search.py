"""
G4 - Questions about a witness, for TestiLens.

Witnesses speak as "je", so their own name is not in the text of their passages and
a similarity search cannot find "Que dit Amira Chraïbi ?". The name and the role of
the speaker are in the metadata of each passage. This module recognises the witness
in the question and uses that metadata. The index does not change.

    Que dit Amira ?                 -> all the passages of Amira
    Que dit Amira sur le badge ?    -> search "le badge" in the passages of Amira only
    Que dit-on sur Amira ?          -> passages of the other witnesses that name her
    Que dit le gardien ?            -> same as a name, with the role
    no witness in the question      -> normal search

Everything is done with fixed rules: the same question always gives the same result.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace
from difflib import get_close_matches

from src.rag.retrieval.reranker import (
    RerankerProtocol,
    RerankingRetriever,
)
from src.rag.schemas import DocumentChunk, RetrievalRequest, VectorSearchHit


# Lowest relevance inside the passages of one witness. It is lower than
# DEFAULT_MIN_RELEVANCE because there are only a few passages, all from the right
# person. Measured with scripts/evaluate_witnesses.py.
WITNESS_MIN_RELEVANCE = 0.002

# Upper limit when every passage of a witness is asked. ContextManager applies its
# own token limit afterwards.
MAX_PASSAGES = 500


def _words(text: str) -> frozenset[str]:
    return frozenset(text.split())


_PARTICLES = _words("el al ben bin ibn de du des la le van von da di dos y")
_TITLES = _words("m mr mme mlle monsieur madame mademoiselle docteur dr maitre me")

# Verbs with a witness as subject. They are compared without accents.
_SPEECH = _words(
    "dit disent dire raconte racontent raconter declare declarent declarer explique "
    "expliquent expliquer affirme affirment affirmer indique indiquent indiquer temoigne "
    "temoignent rapporte rapportent precise precisent mentionne mentionnent confirme "
    "confirment repond repondent sait savent pense pensent decrit decrivent evoque "
    "evoquent signale signalent parle parlent"
)
_DONE = _words(
    "dit raconte declare explique affirme indique temoigne rapporte precise mentionne "
    "confirme repondu decrit evoque signale parle vu constate remarque observe entendu "
    "apercu note fait su appris"
)
_STATEMENT = _words(
    "temoignage declaration deposition version recit entretien interview reponse "
    "reponses propos"
)
_ROLE = _words("role metier profession fonction travail")
_SEEN = _words("vu constate remarque observe entendu apercu note fait su")
_COMPARE = _words("meme chose choses contradiction contradictions difference differences "
                  "entre compare comparer comparez accord contredisent")
# Words that add no subject: "Peux-tu me résumer le témoignage d'Amira ?"
_EMPTY = (
    _SPEECH | _DONE | _STATEMENT | _ROLE | _COMPARE | _TITLES
    | _words(
        "que qu quoi quel quelle quels quelles qui est ce c se s a t il elle ils elles ont "
        "on le la les l un une de du des d son sa ses et ou en y dans pour selon apres "
        "exactement au aux avec cette cet affaire dossier enquete tout tous toute toutes "
        "peux peut pouvez tu vous me moi nous donne donner montre montrer resume resumer "
        "resumez affiche liste ete etait sur propos sujet concernant temoin temoins "
        "personne passages passage declarations temoignages bien alors stp svp merci plait "
        "apprend apprennent appelle si sont etre comment veux voudrais je savoir connaitre lire"
    )
)
_ABOUT_VERBS = _words("parle parlent parler parlait connait connaissait pense accuse mentionne evoque cite")
_ANYONE = re.compile(r"\b(?:dit|sait|raconte|pense|parle|reproche|connait)(?: t)? on\b")


def normalize(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text.lower())
    return "".join(c for c in decomposed if not unicodedata.combining(c))


@dataclass(frozen=True, slots=True)
class _Token:
    raw: str
    norm: str
    start: int
    end: int


def _tokens(text: str) -> list[_Token]:
    return [
        _Token(m.group(), normalize(m.group()), m.start(), m.end())
        for m in re.finditer(r"\w+", text)
    ]


def _role_stem(word: str) -> str:
    """voisin/voisine, serveur/serveuse, technicien/technicienne: same role."""

    for feminine, masculine in (("trice", "teur"), ("euse", "eur"), ("ienne", "ien")):
        if word.endswith(feminine):
            return word[: -len(feminine)] + masculine

    return word[:-1] if len(word) > 4 and word.endswith("e") else word


@dataclass(frozen=True, slots=True)
class Witness:
    id_personne: str
    nom: str
    role: str

    @property
    def label(self) -> str:
        return f"{self.nom} ({self.role})" if self.role else self.nom


def list_witnesses(chunks: Iterable[DocumentChunk]) -> tuple[Witness, ...]:
    """The people interviewed, in the order of their identifiers."""

    found: dict[str, Witness] = {}

    for chunk in chunks:
        id_personne = chunk.metadata.get("id_personne")
        nom = chunk.metadata.get("personne")

        if isinstance(id_personne, str) and isinstance(nom, str) and nom.strip():
            found.setdefault(
                id_personne, Witness(id_personne, nom, chunk.metadata.get("role") or "")
            )

    return tuple(found[key] for key in sorted(found))


@dataclass(frozen=True, slots=True)
class _Mention:
    first: int  # position of the first and last words in the question
    last: int
    witnesses: tuple[Witness, ...]  # several: the question does not say which one
    about: bool = False


@dataclass(frozen=True, slots=True)
class WitnessQuestion:
    """What the question asks, once the witnesses are recognised."""

    speakers: tuple[Witness, ...] = ()
    about: tuple[Witness, ...] = ()
    ambiguous: tuple[Witness, ...] = ()
    unknown: str | None = None
    topic: str | None = None  # question to search in the passages; None = everything
    summary: bool = False  # "Que dit Amira ?": the answer must cover every passage

    @property
    def is_normal(self) -> bool:
        return not (self.speakers or self.about or self.ambiguous or self.unknown)


def _name_mentions(
    tokens: Sequence[_Token], witnesses: Sequence[Witness], known_names: frozenset[str]
) -> list[_Mention]:
    names = {w.id_personne: [normalize(p) for p in re.findall(r"\w+", w.nom)] for w in witnesses}
    vocabulary = {part for parts in names.values() for part in parts}
    mentions = []
    i = 0

    while i < len(tokens):
        if tokens[i].norm not in vocabulary:
            i += 1
            continue

        j = i
        while j + 1 < len(tokens) and tokens[j + 1].norm in vocabulary:
            j += 1

        # Longest group of words that belongs to at least one witness.
        matches: tuple[Witness, ...] = ()
        while j >= i and not matches:
            run = {t.norm for t in tokens[i:j + 1]}
            if run - _PARTICLES:
                matches = tuple(w for w in witnesses if run <= set(names[w.id_personne]))
            j -= 1
        j += 1

        if not matches:
            i += 1
            continue

        # Amira Berrada is not the witness Amira Chraïbi: look at the words next to it.
        neighbours = []
        if i > 1 and tokens[i].start - tokens[i - 1].end == 1:
            neighbours.append(tokens[i - 1])
        if j + 1 < len(tokens) and tokens[j + 1].start - tokens[j].end == 1:
            neighbours.append(tokens[j + 1])

        if not any(
            t.norm not in _EMPTY and (t.raw[0].isupper() or t.norm in known_names)
            for t in neighbours
        ):
            mentions.append(_Mention(i, j, matches))

        i = j + 1

    return mentions


def _role_mentions(
    tokens: Sequence[_Token], witnesses: Sequence[Witness], taken: set[int]
) -> list[_Mention]:
    """A role counts only where a speaker is expected: "que dit le gardien", "selon le gardien"."""

    roles = {
        w.id_personne: [_role_stem(normalize(p)) for p in re.findall(r"\w+", w.role)]
        for w in witnesses
    }
    mentions = []

    for i in range(1, len(tokens)):
        if tokens[i - 1].norm not in {"le", "la", "l", "du"} or i in taken:
            continue

        best: tuple[int, tuple[Witness, ...]] = (0, ())

        for size in range(1, len(tokens) - i + 1):
            run = [_role_stem(t.norm) for t in tokens[i:i + size]]
            matches = tuple(w for w in witnesses if roles[w.id_personne][:size] == run)
            if not matches:
                break
            exact = tuple(w for w in matches if len(roles[w.id_personne]) == size)
            best = (size, exact or matches)

        size, matches = best
        if not matches:
            continue

        last = i + size - 1
        before = [t.norm for t in tokens[max(0, i - 3):i - 1]]
        after = [t.norm for t in tokens[last + 1:last + 6]]
        introduced = bool(before) and (
            before[-1] in _SPEECH | _DONE | {"selon", "appelle"}
            or before[-2:] == ["d", "apres"]
            or (tokens[i - 1].norm == "du" and before[-1] in _STATEMENT | _ROLE)
            or (before[-1] == "de" and len(before) > 1 and before[-2] in _STATEMENT | _ROLE)
        )
        subject = bool(after) and (
            after[0] in _SPEECH
            or (after[0] == "a" and any(word in _DONE for word in after[1:5]))
        )

        who_is = i == 3 and [t.norm for t in tokens[:2]] == ["qui", "est"]

        # "Qui a vu le gardien ?" is about the guard, not a question to them.
        if (introduced and tokens[0].norm != "qui") or subject or who_is:
            mentions.append(_Mention(i, last, matches))

    return mentions


def _is_about(tokens: Sequence[_Token], mention: _Mention, sentence: str) -> bool:
    """True when the person is the subject discussed, not the one speaking."""

    before = [t.norm for t in tokens[:mention.first] if t.norm not in _TITLES]

    if not before:
        return False

    if before[-1] == "selon" or before[-2:] == ["d", "apres"]:
        return False

    if before[-1] in {"sur", "concernant", "contre", "envers", "avec"}:
        return True

    if before[-1] in {"de", "d"}:
        if before[-3:-1] in (["a", "propos"], ["au", "sujet"]):
            return True
        if _ANYONE.search(sentence) or any(word in _ABOUT_VERBS for word in before[-3:-1]):
            return True

    if _ANYONE.search(sentence):
        return True

    return before[0] == "quelqu" or (before[0] == "qui" and before[1:2] != ["est"])


def _unknown_speaker(question: str, tokens: Sequence[_Token], taken: set[int]) -> str | None:
    """« Que dit Nadia El Mansouri ? » when she was not interviewed."""

    for i, token in enumerate(tokens):
        if i == 0 or i in taken or not token.raw[0].isupper() or token.norm in _TITLES or "_" in token.raw:
            continue

        before = [t.norm for t in tokens[:i] if t.norm not in _TITLES]
        introduced = bool(before) and (
            before[-1] in _SPEECH
            or before[-1] == "selon"
            or before[-2:] == ["d", "apres"]
            or (before[-1] in {"de", "d"} and before[-2:-1] and before[-2] in _STATEMENT)
        )

        if introduced:
            j = i
            while j + 1 < len(tokens) and tokens[j + 1].raw[0].isupper():
                j += 1
            return question[token.start:tokens[j].end]

    return None


def analyze_question(
    question: str, witnesses: Sequence[Witness], known_names: frozenset[str] = frozenset()
) -> WitnessQuestion:
    """Recognise the witnesses. known_names: proper names found in the case."""

    question = unicodedata.normalize("NFC", question)
    tokens = _tokens(question)
    sentence = " ".join(t.norm for t in tokens)
    mentions = [
        replace(m, about=_is_about(tokens, m, sentence))
        for m in _name_mentions(tokens, witnesses, known_names)
    ]

    # "Amira a-t-elle vu Yanis ?": Amira speaks about Yanis. "Amira et Yanis": both speak.
    for n in range(1, len(mentions)):
        previous, current = mentions[n - 1], mentions[n]
        between = question[tokens[previous.last].end:tokens[current.first].start]
        listed = re.fullmatch(r"\s*(,|,?\s*(et|ou)(\s+(de\s+|d['’])?)?)\s*", between.lower())
        if listed:
            mentions[n] = replace(current, about=previous.about)
        elif any(not m.about for m in mentions[:n]):
            mentions[n] = replace(current, about=True)

    taken = {i for m in mentions for i in range(m.first, m.last + 1)}
    mentions += _role_mentions(tokens, witnesses, taken)
    taken = {i for m in mentions for i in range(m.first, m.last + 1)}

    unknown = _unknown_speaker(question, tokens, taken)
    if unknown:
        return WitnessQuestion(unknown=unknown)

    # "Amira ... Amira Chraïbi": the full name says which Amira.
    certain = {m.witnesses[0] for m in mentions if len(m.witnesses) == 1}
    speakers: dict[Witness, None] = {}
    about: dict[Witness, None] = {}

    for mention in sorted(mentions, key=lambda m: m.first):
        options = mention.witnesses
        if len(options) > 1:
            options = tuple(w for w in options if w in certain)
        if len(options) != 1:
            return WitnessQuestion(ambiguous=mention.witnesses)
        (about if mention.about else speakers)[options[0]] = None

    speaking = [m for m in mentions if not m.about]
    subject = [t for i, t in enumerate(tokens) if i not in taken and t.norm not in _EMPTY]
    topic = None

    if speaking and subject:
        # The name brings nothing to the search: the passages are already hers.
        topic = question
        for mention in sorted(speaking, key=lambda m: -m.first):
            first = mention.first
            while first and tokens[first - 1].norm in _TITLES | {"le", "la", "l"}:
                first -= 1
            topic = (
                topic[:tokens[first].start] + "le témoin" + topic[tokens[mention.last].end:]
            )

    others = {t.norm for i, t in enumerate(tokens) if i not in taken}
    summary = topic is None and not about and not others & (_ROLE | _SEEN | _COMPARE | {"qui", "appelle"})

    return WitnessQuestion(
        speakers=tuple(speakers), about=tuple(about), topic=topic,
        summary=bool(speakers) and summary,
    )


def _of(name: str) -> str:
    return f"d'{name}" if normalize(name)[0] in "aeiou" else f"de {name}"


class WitnessRetriever:
    """
    Search used by the RAG: recognises a witness in the question, then retrieves.

    ``retriever`` is the AdaptiveRetriever returned by load_retriever(). With a
    ``reranker``, a passage must also answer the question (see reranker.py).
    """

    def __init__(
        self,
        retriever,
        reranker: RerankerProtocol | None = None,
    ) -> None:
        self.retriever = retriever
        self.search = retriever
        self.witness_search = retriever

        if reranker is not None:
            self.search = RerankingRetriever(retriever, reranker)
            self.witness_search = RerankingRetriever(
                retriever, reranker, min_relevance=WITNESS_MIN_RELEVANCE
            )

        self._cases: dict[str, tuple[tuple[Witness, ...], frozenset[str]]] = {}

    def _case(self, id_dossier: str) -> tuple[tuple[Witness, ...], frozenset[str]]:
        if id_dossier not in self._cases:
            store = self.retriever.vector_store
            chunks = [
                chunk for chunk in map(store.get_chunk, store.chunk_ids())
                if chunk.id_dossier == id_dossier
            ]
            # Capitalised words that do not start a sentence.
            names = frozenset(
                normalize(word) for chunk in chunks
                for word in re.findall(r"(?<=[a-zà-ÿ,] )[A-ZÀ-Ý][\w-]+", chunk.text)
            )
            self._cases[id_dossier] = (list_witnesses(chunks), names)

        return self._cases[id_dossier]

    def analyze(self, request: RetrievalRequest) -> WitnessQuestion:
        return analyze_question(request.query, *self._case(request.id_dossier))

    def _everything(
        self, request: RetrievalRequest, id_personne: str | None = None
    ) -> list[VectorSearchHit]:
        wide = replace(request, top_k=MAX_PASSAGES, min_similarity=0.0)
        hits = self.retriever.retrieve(wide, id_personne=id_personne)
        return sorted(hits, key=lambda h: (h.chunk.id_entretien, h.chunk.source_start))

    def retrieve(self, request: RetrievalRequest) -> list[VectorSearchHit]:
        asked = self.analyze(request)

        if asked.is_normal:
            return self.search.retrieve(request)

        if asked.ambiguous or asked.unknown:
            return []

        ids = [w.id_personne for w in asked.speakers]

        if asked.about:
            return self._naming(request, asked.about, ids)

        if asked.topic is None:
            return [hit for i in ids for hit in self._everything(request, i)]

        topic = replace(request, query=asked.topic)
        return [hit for i in ids for hit in self.witness_search.retrieve(topic, id_personne=i)]

    def _naming(
        self, request: RetrievalRequest, people: Sequence[Witness], speakers: Sequence[str]
    ) -> list[VectorSearchHit]:
        """Passages of the speakers (or of everybody else) that contain the full name."""

        ids = {w.id_personne for w in people}
        patterns = [re.compile(rf"\b{re.escape(normalize(w.nom))}\b") for w in people]

        return [
            hit for hit in self._everything(request)
            if (
                hit.chunk.metadata.get("id_personne") in speakers if speakers
                else hit.chunk.metadata.get("id_personne") not in ids
            )
            and any(p.search(normalize(hit.chunk.text)) for p in patterns)
        ]

    def question_for_llm(self, request: RetrievalRequest) -> str:
        """
        "Que dit Amira ?" is too vague for a small LLM, which then quotes one passage
        and forgets the others. Ask for each passage explicitly.
        """

        asked = self.analyze(request)

        if not asked.summary:
            return request.query

        names = " et ".join(w.nom for w in asked.speakers)
        return (
            f"Résume ce que dit {names} dans chacun des passages, dans l'ordre et sans en "
            "oublier : les faits constatés avec leurs heures, le lien avec l'affaire, puis "
            "ce qui ne peut pas être confirmé."
        )

    def no_answer_message(self, request: RetrievalRequest) -> str | None:
        """Why nothing was found, for the user; None = use the general message."""

        asked = self.analyze(request)
        witnesses, _ = self._case(request.id_dossier)

        if asked.ambiguous:
            names = " ou ".join(w.label for w in asked.ambiguous)
            return f"Plusieurs témoins correspondent. De qui parlez-vous : {names} ?"

        if asked.unknown:
            parts = {normalize(p): w for w in witnesses for p in (w.nom, *w.nom.split())}
            close = get_close_matches(normalize(asked.unknown), parts, n=1, cutoff=0.8)
            hint = f" Vouliez-vous dire {parts[close[0]].nom} ?" if close else ""
            return (
                f"« {asked.unknown} » n'est pas un témoin interrogé dans {request.id_dossier}."
                f"{hint} Témoins : {', '.join(w.label for w in witnesses)}."
            )

        if asked.about:
            names = " ou ".join(_of(w.nom) for w in asked.about)
            who = " et ".join(w.nom for w in asked.speakers) or "Aucun autre témoin"
            verb = "ne cite" if len(asked.speakers) < 2 else "ne citent"
            return f"{who} {verb} le nom {names} dans ce dossier."

        if asked.speakers:
            names = " et ".join(_of(w.nom) for w in asked.speakers)
            return f"Aucun passage du témoignage {names} ne semble répondre à cette question."

        return None
