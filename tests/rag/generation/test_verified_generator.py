"""Checked answers, with a fake LLM."""

import json
from unittest.mock import MagicMock, patch

import pytest

from src.rag.context.context_manager import ContextResult
from src.rag.generation.llm_client import OllamaClient, OllamaConfig
from src.rag.generation.response_generator import ResponseGenerationError
from src.rag.generation.verified_generator import VerifiedResponseGenerator
from src.rag.schemas import DocumentChunk, VectorSearchHit

TEXT = (
    "La victime a été vue vivante à 21 h 18 près du vestiaire. "
    "J'ai ensuite remarqué un badge magnétique bleu. "
    "Je ne peux pas affirmer qui l'a placé là."
)


def make_context(text=TEXT, **metadata):
    hit = VectorSearchHit(DocumentChunk(
        chunk_id="CASE_001/interview_001#01:chunk:0", text=text, id_dossier="CASE_001",
        id_entretien="CASE_001/interview_001", id_passage="CASE_001/interview_001#01",
        source_start=0, source_end=len(text),
        metadata={"personne": "Amira Chraïbi", "role": "voisin de palier", **metadata},
    ), 0.6)
    return ContextResult(text=text, hits=(hit,), token_count=30)


def rows(*pairs):
    return json.dumps({"affirmations": [{"phrase": n, "texte": t} for n, t in pairs]})


class LLM:
    """Gives the answers in order; an exception is raised."""

    def __init__(self, *answers):
        self.answers = list(answers)
        self.prompts = []

    def generate(self, prompt, *, system_prompt=None, response_format=None):
        assert response_format is not None
        self.prompts.append(prompt)
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer


def ask(llm, question="Que dit Amira sur le badge ?"):
    return VerifiedResponseGenerator(llm).generate(question, make_context())


GOOD = (2, "Amira Chraïbi a remarqué un badge magnétique bleu.")
WRONG = (2, "Amira Chraïbi a remarqué un badge à 21 h 18.")


def test_an_accepted_statement_is_shown_with_its_exact_sentence():
    llm = LLM(rows(GOOD))
    result = ask(llm)

    assert result.answer == (
        "- Amira Chraïbi a remarqué un badge magnétique bleu.\n"
        "  Preuve : « J'ai ensuite remarqué un badge magnétique bleu. » "
        "(Amira Chraïbi, CASE_001/interview_001#01)"
    )
    assert len(llm.prompts) == 1 and not result.is_abstained
    assert "[2] J'ai ensuite remarqué un badge magnétique bleu." in llm.prompts[0]
    assert result.sources[0][2] == "CASE_001/interview_001#01"


def test_a_refused_statement_is_corrected_once_with_the_reason():
    llm = LLM(rows(WRONG), rows(GOOD))
    result = ask(llm)

    assert "l'heure 21 h 18 n'est pas dans la phrase" in llm.prompts[1]
    assert [s.text for s in result.statements] == [GOOD[1]]


@pytest.mark.parametrize("second", [rows(WRONG), rows(), "???", RuntimeError("timeout")])
def test_after_two_failures_the_exact_words_are_shown(second):
    llm = LLM(rows(WRONG), second)
    result = ask(llm)

    assert len(llm.prompts) == 2
    assert "21 h 18" not in result.answer
    assert result.answer.startswith("- Mots exacts : « J'ai ensuite remarqué un badge")


def test_good_statements_survive_the_failure_of_another_one():
    llm = LLM(rows((1, "La victime a été vue vivante à 21 h 18."), WRONG), rows(WRONG))
    result = ask(llm, "Résume ce que dit Amira.")

    assert [s.text for s in result.statements] == ["La victime a été vue vivante à 21 h 18.", None]


def test_sentences_nobody_asked_for_are_removed():
    result = ask(LLM(rows((1, "La victime a été vue vivante à 21 h 18."), GOOD)))
    assert [s.text for s in result.statements] == [GOOD[1]]


def test_a_sentence_missed_by_the_model_is_quoted():
    result = ask(
        LLM(rows((3, "Amira ne peut pas affirmer qui l'a placé là."))),
        "À quelle heure la victime a-t-elle été vue vivante ?",
    )

    assert [s.text for s in result.statements] == [None]
    assert "« La victime a été vue vivante à 21 h 18 près du vestiaire. »" in result.answer


def test_nothing_is_shown_when_the_only_statement_is_wrong_and_off_subject():
    colour = (2, "La voiture était bleue.")
    result = ask(LLM(rows(colour), rows(colour)), "De quelle couleur était la voiture ?")

    assert result.is_abstained and result.sources == ()


def test_what_the_witness_cannot_confirm_does_not_look_like_a_fact():
    context = make_context(
        "le registre mentionne une sortie à 21 h 32 Je ne dispose pas d'un élément indépendant.",
        question="Quelle information ne pouvez-vous pas confirmer ?",
    )
    llm = LLM(rows(
        (1, "Le registre mentionne une sortie à 21 h 32."),
        (2, "Amira ne dispose pas d'un élément indépendant."),
    ))
    answer = VerifiedResponseGenerator(llm).generate("Résume ce que dit Amira.", context).answer

    assert "- Le témoin ne peut pas confirmer ceci : Le registre mentionne" in answer
    assert "- Amira ne dispose pas" in answer
    assert "réponse à « Quelle information ne pouvez-vous pas confirmer ? »" in answer


def test_no_statement_means_no_answer():
    result = ask(LLM(rows()))
    assert result.is_abstained
    assert result.answer == VerifiedResponseGenerator.INSUFFICIENT_CONTEXT_ANSWER


def test_an_unreadable_answer_gives_the_exact_words():
    result = ask(LLM("Amira a vu un badge à 21 h 18."))
    assert [s.text for s in result.statements] == [None, None, None]


def test_an_answer_cut_by_the_length_limit_keeps_its_complete_statements():
    result = ask(LLM(rows(GOOD)[:-2] + ', {"phrase": 1, "texte": "La vict'))
    assert [s.text for s in result.statements] == [GOOD[1]]


def test_a_sentence_number_that_does_not_exist_is_ignored():
    assert [s.text for s in ask(LLM(rows((9, "Rien."), GOOD))).statements] == [GOOD[1]]


def test_empty_context_and_llm_failure():
    llm = LLM()
    empty = ContextResult(text="", hits=(), token_count=0)
    assert VerifiedResponseGenerator(llm).generate("Question ?", empty).is_abstained
    assert llm.prompts == []

    with pytest.raises(ResponseGenerationError):
        ask(LLM(RuntimeError("Ollama stopped")))


@patch("src.rag.generation.llm_client.urlopen")
def test_the_format_and_the_length_limit_reach_ollama(mock_urlopen):
    response = MagicMock()
    response.read.return_value = b'{"message": {"content": "{}"}}'
    mock_urlopen.return_value.__enter__.return_value = response

    OllamaClient(OllamaConfig(num_predict=50)).generate("Q", response_format={"type": "object"})

    payload = json.loads(mock_urlopen.call_args.args[0].data.decode("utf-8"))
    assert payload["format"] == {"type": "object"}
    assert payload["options"]["num_predict"] == 50
