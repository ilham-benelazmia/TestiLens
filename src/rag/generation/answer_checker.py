"""
G4 - Check an LLM statement against the sentence it is based on.

Only fixed rules, no AI: the same statement always gets the same verdict. A statement
is refused when it contains a time, date, number, name or colour that its sentence does
not contain, when it mixes facts of two sentences, when it gives the time of the
observation as the time of the event, or when it loses a negation.

It does not understand the meaning: a statement that uses only words of the sentence but
twists them can pass. That is why the sentence is always shown beside the statement.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from src.rag.schemas import VectorSearchHit


# The second case is a missing full stop, common in the answers of the interviews:
# "une sortie à 21 h 32 Je ne dispose pas d'un élément".
_SENTENCE_END = re.compile(
    r"(?<=[.!?…])\s+(?=[A-ZÀ-Ý«\"])"
    r"|(?<=[a-zà-ÿ0-9])\s+(?=(?:Je|Nous|Il|Elle|Ils|Elles|On|Cette|Cela)\s|J['’])"
)
# "M. Tahiri" is not the end of a sentence.
_ABBREVIATION = re.compile(r"\b(?:M|MM|Mme|Mlle|Dr|Me)\.$")

_MONTHS = {
    name: number for number, name in enumerate(
        "janvier fevrier mars avril mai juin juillet aout septembre octobre novembre "
        "decembre".split(), start=1)
}
_NUMBERS = {
    word: value for value, word in enumerate(
        "deux trois quatre cinq six sept huit neuf dix onze douze treize quatorze "
        "quinze seize".split(), start=2)
} | {"vingt": 20, "trente": 30, "quarante": 40, "cinquante": 50, "soixante": 60,
     "cent": 100, "mille": 1000}
_COLOURS = tuple(
    "bleu rouge vert jaune noir blanc blanch gris rose violet orange marron brun beige".split()
)
_NEGATIONS = frozenset(
    "ne n pas aucun aucune jamais rien ni sans non ignore ignorent impossible incapable "
    "inconnu inconnue inconnus".split()
)
_DENIALS = frozenset("pas aucun aucune jamais rien".split())
# Words without a precise fact: grammar, and verbs that only report what was said.
_NEUTRAL = frozenset(
    "avec avait avaient ayant avoir aussi alors apres avant autre autres cela celle celui "
    "cette ceux chaque comme comment dans depuis dont elle elles encore entre etaient etait "
    "etant ete etre fait faits faire fois ils juste leur leurs lors lorsque mais meme moins "
    "notre nous parce personne peut peuvent plus pour pouvoir quand quel quelle quelque qui "
    "sans selon sera seule seulement sont sous souvent suis tous tout toute toutes tres vers "
    "votre vous ainsi donc temoin temoigne temoignage cependant egalement propre element "
    "elements information informations chose".split()
)
_REPORTING = tuple(
    "affir ajout annon appre appri assur confi const decla decri dire disai enten expli "
    "indiq menti not obser parl poss preci racon rappo recon remar repon savoi signa souli "
    "souvi trouv connai conna capab incap".split()
)
_PRONOUN = re.compile(r"\b(?:l'(?:a|ai|ont|avait|est)|cet|cette|ce|ces|celui|celle|notre|nos|nous)\b")
_IDENTIFIER = re.compile(r"\b(?:CASE|interview)_\d+\S*", re.IGNORECASE)


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKD", text.lower().replace("’", "'").replace("œ", "oe"))
    return "".join(c for c in text if not unicodedata.combining(c))


@dataclass(frozen=True, slots=True)
class SourceSentence:
    """One exact sentence of a testimony."""

    text: str
    hit: VectorSearchHit

    @property
    def witness(self) -> str:
        return self.hit.chunk.metadata.get("personne") or ""

    @property
    def label(self) -> str:
        """Words that come with the sentence: who speaks, and what they were asked."""

        metadata = self.hit.chunk.metadata
        return " ".join(str(metadata.get(k) or "") for k in ("personne", "role", "question"))


def split_sentences(hits: Iterable[VectorSearchHit]) -> list[SourceSentence]:
    """Cut the passages into sentences, without changing a character."""

    sentences = []

    for hit in hits:
        start = 0
        text = hit.chunk.text
        for end in _SENTENCE_END.finditer(text):
            if not _ABBREVIATION.search(text[start:end.start()]):
                sentences.append(SourceSentence(text[start:end.start()], hit))
                start = end.end()
        sentences.append(SourceSentence(text[start:], hit))

    return [s for s in sentences if s.text.strip()]


@dataclass(frozen=True, slots=True)
class _Facts:
    times: frozenset[tuple[int, int]]
    dates: frozenset[tuple[int, int]]
    numbers: frozenset[int]


def _facts(text: str) -> _Facts:
    text = normalize(_IDENTIFIER.sub(" ", text))
    times, dates, numbers = set(), set(), set()

    def time(match) -> str:
        hour, minute = int(match[1]), int(match[2] or 0)
        if hour > 24 or minute > 59:
            return match[0]
        times.add((hour, minute))
        return " "

    def date(match) -> str:
        month = _MONTHS.get(match[2]) or int(match[2])
        if not 1 <= month <= 12:
            return match[0]
        dates.add((int(match[1]), month))
        return f" {match[3] or ''} "

    text = re.sub(r"\b(\d{1,2})(?:er)?\s*/\s*(\d{1,2})(?:\s*/\s*(\d{4}))?\b", date, text)
    text = re.sub(rf"\b(\d{{1,2}})(?:er)?\s+({'|'.join(_MONTHS)})(?:\s+(\d{{4}}))?\b", date, text)
    text = re.sub(r"\b(\d{1,2})\s*(?:heures?|h|:)\s*(\d{2})?\b", time, text)

    if re.search(r"\bminuit\b", text):
        times.add((0, 0))
    if re.search(r"\bmidi\b", text):
        times.add((12, 0))

    numbers.update(int(value) for value in re.findall(r"\d+", text))
    numbers.update(_NUMBERS[w] for w in re.findall(r"[a-z]+", text) if w in _NUMBERS)

    return _Facts(frozenset(times), frozenset(dates), frozenset(numbers))


def _words(text: str) -> list[str]:
    return re.findall(r"[^\W\d_]+", normalize(_IDENTIFIER.sub(" ", text)))


def _stems(text: str) -> dict[str, str]:
    """Content words, cut to 5 letters so that "enregistré" matches "enregistrée"."""

    return {
        word[:5]: word for word in _words(text)
        if len(word) >= 4 and word not in _NEUTRAL and word not in _NUMBERS
        and word not in _MONTHS and not word.startswith(_REPORTING)
    }


def _names(text: str) -> list[str]:
    """Capitalised words that do not start a sentence."""

    return re.findall(r"(?<![.!?:«\"]\s)(?<!^)\b[A-ZÀ-Ý][^\W\d_]+", _IDENTIFIER.sub(" ", text))


def _time(value: tuple[int, int]) -> str:
    return f"{value[0]} h {value[1]:02d}"


def _swapped_times(statement: str, sentence: str) -> list[str]:
    """ "À 09 h 26, j'ai constaté un élément : le tiroir a été ouvert à 12 h 30."

    Both times are in the sentence, but the drawer was not opened at 09 h 26.
    """

    observed, _, fact = sentence.partition(" : ")
    first, second = _facts(observed).times, _facts(fact).times
    said = _facts(statement).times
    about_fact = bool(_stems(statement).keys() & (_stems(fact).keys() - _stems(observed).keys()))

    if not first or not second:
        return []
    if about_fact:
        wrong, right, other = first - second, second, "du constat"
    else:
        wrong, right, other = second - first, first, "du fait constaté"
    if not said & wrong or said & right:
        return []

    return [
        f"l'heure {_time(min(said & wrong))} est celle {other} ; "
        f"l'heure à donner est {' et '.join(map(_time, sorted(right)))}"
    ]


def check_statement(
    statement: str, sentence: SourceSentence, evidence: Sequence[SourceSentence]
) -> list[str]:
    """Why the statement is refused, in French; an empty list means it is accepted."""

    problems = []
    said, source = _facts(statement), _facts(sentence.text)

    for value in sorted(said.times - source.times):
        problems.append(f"l'heure {_time(value)} n'est pas dans la phrase")
    for day, month in sorted(said.dates - source.dates):
        problems.append(f"la date {day}/{month:02d} n'est pas dans la phrase")
    for value in sorted(said.numbers - source.numbers - _facts(sentence.label).numbers):
        problems.append(f"le nombre {value} n'est pas dans la phrase")

    problems += _swapped_times(statement, sentence.text)

    # "Je ne sais pas qui l'a placé", "notre dernier échange": what "l'" and "notre"
    # mean is in the sentence before.
    before = ""
    position = evidence.index(sentence)
    if (
        position and _PRONOUN.search(normalize(sentence.text))
        and evidence[position - 1].hit is sentence.hit
    ):
        before = evidence[position - 1].text

    known = set(_words(f"{sentence.text} {sentence.label} {before}"))
    people = {w for s in evidence for w in _words(s.witness)}
    names = [normalize(name) for name in _names(statement)]
    names += [word for word in _words(statement)[:1] if word in people]
    for name in dict.fromkeys(names):
        if name not in known:
            problems.append(f"le nom « {name} » n'est pas dans la phrase")

    used = _stems(statement)
    own = _stems(sentence.text)
    allowed = own.keys() | _stems(f"{sentence.label} {before}").keys()
    elsewhere = {stem for s in evidence for stem in _stems(s.text)}

    for stem, word in used.items():
        if stem in allowed or word in names:
            continue
        if stem in elsewhere:
            problems.append(f"le mot « {word} » vient d'une autre phrase")
        elif word.startswith(_COLOURS):
            problems.append(f"la couleur « {word} » n'est pas dans la phrase")

    missing = [word for stem, word in used.items() if stem not in allowed]
    if not problems and used and len(missing) * 2 > len(used):
        problems.append("elle ajoute des informations : " + ", ".join(missing))

    def count(text: str) -> int:
        return sum(word in _DENIALS for word in _words(text))

    denied = bool(_NEGATIONS.intersection(_words(sentence.text)))
    denies = bool(_NEGATIONS.intersection(_words(statement)))
    if denied and not denies:
        problems.append("la phrase contient une négation qui a disparu")
    if denies and (not denied or count(statement) > count(sentence.text)):
        problems.append("elle ajoute une négation")

    return problems


def subject_words(question: str, text: str, evidence: Sequence[SourceSentence]) -> int:
    """How many content words of the question are in the text (names count only if alone)."""

    people = {stem for s in evidence for stem in _stems(s.witness)}
    asked = _stems(question).keys() - {"heure", "date", "momen", "combi", "endro", "lieu"}

    return len((asked - people or asked) & _stems(text).keys())
