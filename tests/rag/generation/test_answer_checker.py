"""Statement against sentence, without any model."""

import json
import re
from pathlib import Path

import pytest

from src.rag.generation.answer_checker import (
    check_statement,
    split_sentences,
    subject_words,
)
from src.rag.schemas import DocumentChunk, VectorSearchHit

TEXT = (
    "Le 03 mars 2025, j'étais à Hôtel des Arcades. À 07 h 42, j'ai constaté un élément : la "
    "victime a été vue vivante à 21 h 18 près du vestiaire. J'ai ensuite remarqué un badge "
    "magnétique bleu. Je ne peux pas affirmer qui l'a placé là. Trois personnes étaient dans "
    "le couloir."
)
PLACE, VICTIM, BADGE, UNKNOWN, CORRIDOR = range(5)


def make_hit(text=TEXT, nom="Amira Chraïbi", number=1, **metadata):
    return VectorSearchHit(DocumentChunk(
        chunk_id=f"CASE_001/interview_00{number}#01:chunk:0", text=text, id_dossier="CASE_001",
        id_entretien=f"CASE_001/interview_00{number}",
        id_passage=f"CASE_001/interview_00{number}#01", source_start=0, source_end=len(text),
        metadata={"personne": nom, "role": "voisin de palier", **metadata},
    ), 0.6)


TIME = re.compile(r"\d+ h \d+")
SENTENCES = split_sentences([
    make_hit(), make_hit("J'ai vu un verre à 22 h 10.", "Yanis Kettani", 2),
])


def test_sentences_are_exact_copies():
    assert len(SENTENCES) == 6
    assert all(s.text in s.hit.chunk.text for s in SENTENCES)


def test_a_missing_full_stop_still_separates_two_sentences():
    found = split_sentences([make_hit(
        "le registre mentionne une sortie à 21 h 32 Je ne dispose pas d'un élément. "
        "M. Tahiri est parti."
    )])

    assert [s.text for s in found] == [
        "le registre mentionne une sortie à 21 h 32",
        "Je ne dispose pas d'un élément.",
        "M. Tahiri est parti.",
    ]


@pytest.mark.parametrize("number, statement", [
    (BADGE, "Amira Chraïbi a remarqué un badge magnétique bleu."),
    (VICTIM, "La victime a été vue vivante à 21h18, près du vestiaire."),
    (VICTIM, "La victime a été vue vivante à 21:18."),
    (PLACE, "Amira était à l'Hôtel des Arcades le 3 mars 2025."),
    (PLACE, "Amira était à l'Hôtel des Arcades le 03/03/2025."),
    (UNKNOWN, "Amira ne peut pas affirmer qui a placé le badge."),
    (CORRIDOR, "Il y avait 3 personnes dans le couloir."),
])
def test_faithful_statements_are_accepted(number, statement):
    assert check_statement(statement, SENTENCES[number], SENTENCES) == []


@pytest.mark.parametrize("number, statement, reason", [
    # The real mistake of llama3.2, with each of the two possible proofs.
    (BADGE, "Amira a remarqué un badge à 21 h 18.", "21 h 18"),
    (VICTIM, "Le badge a été vu à 21 h 18.", "badge"),
    (PLACE, "Amira était à l'Hôtel des Arcades le 4 mars 2025.", "4/03"),
    (PLACE, "Amira était à l'Hôtel des Arcades en 2024.", "2024"),
    (CORRIDOR, "Quatre personnes étaient dans le couloir.", "4"),
    (BADGE, "Yanis a remarqué un badge magnétique bleu.", "yanis"),
    (BADGE, "Amira a remarqué un badge de Nikon.", "nikon"),
    (BADGE, "Amira a remarqué un badge rouge.", "rouge"),
    (UNKNOWN, "Amira peut affirmer qui a placé le badge.", "négation"),
    (UNKNOWN, "Amira ne peut pas affirmer que personne n'a pas placé le badge.", "négation"),
    (BADGE, "Amira n'a pas remarqué le badge.", "négation"),
    (BADGE, "Amira cachait plusieurs preuves importantes.", "ajoute des informations"),
])
def test_wrong_statements_are_refused(number, statement, reason):
    assert reason in " ".join(check_statement(statement, SENTENCES[number], SENTENCES))


def test_the_time_of_the_observation_is_not_the_time_of_the_event():
    sentences = split_sentences([make_hit(
        "À 09 h 26, j'ai personnellement constaté un élément lié à l'affaire : le tiroir a été "
        "ouvert pendant la pause de 12 h 30."
    )])

    def problems(statement):
        return check_statement(statement, sentences[0], sentences)

    assert "12 h 30" in problems("Le tiroir a été ouvert à 09 h 26.")[0]
    assert "9 h 26" in problems("Amira a constaté un élément lié à l'affaire à 12 h 30.")[0]
    assert problems("Le tiroir a été ouvert pendant la pause de 12 h 30.") == []
    assert problems("À 09 h 26, Amira a constaté un élément lié à l'affaire.") == []
    assert problems("À 09 h 26, Amira a constaté que le tiroir a été ouvert à 12 h 30.") == []


def test_a_name_from_the_sentence_before_is_known():
    sentences = split_sentences([make_hit(
        "Je connaissais Omar Naciri. Notre dernier échange a eu lieu à 22 h 30. J'ai vu un reçu."
    )])

    assert check_statement("Amira a eu un échange avec Omar Naciri à 22 h 30.", sentences[1], sentences) == []
    assert check_statement("Amira a vu un reçu avec Omar Naciri.", sentences[2], sentences)


def test_subject_of_the_question():
    assert subject_words("Que dit Amira sur le badge ?", SENTENCES[BADGE].text, SENTENCES)
    assert not subject_words("Que dit Amira sur le badge ?", "Amira Chraïbi était là.", SENTENCES)
    # Only a name in the question: the name is the subject.
    assert subject_words("Que dit Amira ?", "Amira Chraïbi était là.", SENTENCES)


def test_the_check_on_the_real_testimonies():
    """Every sentence accepts itself, and refuses the times and names of the others."""

    path = Path(__file__).resolve().parents[3] / "data/index/g4/chunks.jsonl"
    if not path.is_file():
        pytest.skip("no index")

    cases: dict = {}
    with path.open(encoding="utf-8") as lines:
        for line in lines:
            row = json.loads(line)
            row.pop("content_hash")
            cases.setdefault(row["id_dossier"], []).append(
                VectorSearchHit(DocumentChunk(**row), 0.5)
            )

    swapped = 0

    for hits in cases.values():
        sentences = split_sentences(hits)
        times = {t for s in sentences for t in TIME.findall(s.text)}
        witnesses = {hit.chunk.metadata["personne"] for hit in hits}

        for sentence in sentences:
            assert check_statement(sentence.text, sentence, sentences) == []

            own_times = TIME.findall(sentence.text)
            for own in own_times:
                for other in times - set(own_times):
                    swapped += 1
                    assert check_statement(sentence.text.replace(own, other), sentence, sentences)

            for name in witnesses - {sentence.hit.chunk.metadata["personne"]}:
                if name not in sentence.text:
                    assert check_statement(f"{name} : {sentence.text}", sentence, sentences)

    assert swapped > 400
