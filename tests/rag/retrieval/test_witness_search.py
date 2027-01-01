"""Questions about a witness (no Ollama and no reranker needed)."""

import numpy as np
import pytest

from src.rag.context.context_manager import ContextManager
from src.rag.generation.response_generator import ResponseGenerator
from src.rag.indexing.vector_store import NumpyVectorStore
from src.rag.memory.memory_manager import MemoryManager
from src.rag.pipeline.rag_pipeline import RAGPipeline
from src.rag.retrieval.retriever import AdaptiveRetriever
from src.rag.retrieval.witness_search import (
    WITNESS_MIN_RELEVANCE,
    Witness,
    WitnessRetriever,
    analyze_question,
    list_witnesses,
)
from src.rag.schemas import DocumentChunk, RetrievalRequest

AMIRA = Witness("P1", "Amira Chraïbi", "voisin de palier")
YANIS = Witness("P2", "Yanis Kettani", "serveuse de la réception")
LINA = Witness("P3", "Lina Saïdi", "médecin de garde")
NADIA = Witness("P4", "Nadia El Mansouri", "agent de sécurité")
AMIRA2 = Witness("P5", "Amira Tahiri", "agent d'accueil")
CASE = (AMIRA, YANIS, LINA, NADIA)


@pytest.mark.parametrize("question, witness", [
    ("Que dit Amira Chraïbi ?", AMIRA),
    ("que dit amira chraibi", AMIRA),
    ("QUE DIT CHRAÏBI AMIRA ?", AMIRA),
    ("Que raconte Mme Chraïbi ?", AMIRA),
    ("Que dit Mansouri ?", NADIA),
    ("Quels sont les propos de Nadia El-Mansouri ?", NADIA),
    ("Résume le témoignage d'Amira.", AMIRA),
    ("Que nous apprend Lina ?", LINA),
    ("Que dit le voisin ?", AMIRA),
    ("Que dit la voisine de palier ?", AMIRA),
    ("Que dit le serveur ?", YANIS),
    ("Quel est le témoignage du médecin ?", LINA),
])
def test_everything_a_witness_says(question, witness):
    asked = analyze_question(question, CASE)

    assert asked.speakers == (witness,)
    assert asked.topic is None and asked.about == () and asked.summary


@pytest.mark.parametrize("question, witness, topic", [
    ("Que dit Amira sur le badge ?", AMIRA, "Que dit le témoin sur le badge ?"),
    ("Selon M. El Mansouri, que s'est-il passé ?", NADIA, "Selon le témoin, que s'est-il passé ?"),
    ("Qui, selon Amira, a posé le badge ?", AMIRA, "Qui, selon le témoin, a posé le badge ?"),
    ("Le médecin a-t-il vu la victime ?", LINA, "le témoin a-t-il vu la victime ?"),
])
def test_one_subject_in_the_words_of_a_witness(question, witness, topic):
    asked = analyze_question(question, CASE)

    assert asked.speakers == (witness,) and asked.topic == topic and not asked.summary


@pytest.mark.parametrize("question", [
    "Quel est le rôle d'Amira ?", "Qui est Amira ?", "Qu'a vu Amira ?", "Qui est le voisin de palier ?",
])
def test_all_passages_but_the_question_is_kept(question):
    asked = analyze_question(question, CASE)

    assert asked.speakers == (AMIRA,) and asked.topic is None and not asked.summary


@pytest.mark.parametrize("question, speakers, about", [
    ("Que dit-on sur Amira ?", (), (AMIRA,)),
    ("Que dit-on d'Amira Chraïbi ?", (), (AMIRA,)),
    ("Qui a vu Amira ?", (), (AMIRA,)),
    ("Que dit Yanis à propos de Mme Chraïbi ?", (YANIS,), (AMIRA,)),
    ("Amira connaît-elle Yanis ?", (AMIRA,), (YANIS,)),
    ("Que disent Amira et Yanis ?", (AMIRA, YANIS), ()),
    ("Y a-t-il une contradiction entre Amira et Yanis ?", (AMIRA, YANIS), ()),
])
def test_who_speaks_and_who_is_discussed(question, speakers, about):
    asked = analyze_question(question, CASE)

    assert (asked.speakers, asked.about) == (speakers, about)


@pytest.mark.parametrize("question", [
    "Que dit le registre du personnel ?",
    "Qui a remarqué le badge ?",
    "Qui a appelé le médecin ?",
    "Quand la victime a-t-elle été vue ?",
    "Que dit le témoin sur le badge ?",
    "Quelle est la capitale du Japon ?",
])
def test_other_questions_are_not_changed(question):
    assert analyze_question(question, CASE).is_normal


def test_two_possible_witnesses():
    everyone = (*CASE, AMIRA2)

    assert analyze_question("Que dit Amira ?", everyone).ambiguous == (AMIRA, AMIRA2)
    assert analyze_question("Que dit l'agent ?", everyone).ambiguous == (NADIA, AMIRA2)
    assert analyze_question("Que dit Amira Tahiri ?", everyone).speakers == (AMIRA2,)
    assert analyze_question("Que dit l'agent d'accueil ?", everyone).speakers == (AMIRA2,)


def test_a_person_who_was_not_interviewed():
    assert analyze_question("Que dit Amira Berrada ?", CASE).unknown == "Amira Berrada"
    assert analyze_question("Que dit Karim Benali ?", CASE).unknown == "Karim Benali"

    # In small letters, the names found in the case still separate the two Amira.
    asked = analyze_question("que dit amira berrada ?", CASE, frozenset({"berrada"}))
    assert asked.speakers == ()


# ---- search


class Embedder:
    """Every question looks the same: only the witness can make a difference."""

    def embed_query(self, text):
        return (1.0, 0.0)


class Reranker:
    def __init__(self, score):
        self.value = score
        self.questions = []

    def score(self, question, passages):
        self.questions.append(question)
        return [self.value] * len(passages)


class LLM:
    def __init__(self):
        self.prompts = []

    def generate(self, prompt, *, system_prompt=None):
        self.prompts.append(prompt)
        return "Réponse."


def make_retriever(people=(AMIRA, YANIS)):
    store = NumpyVectorStore("fake", 2)
    texts = {AMIRA: ["J'ai vu un badge.", "Je suis voisin."], YANIS: ["J'ai rencontré Amira Chraïbi."]}

    for person in people:
        for n, text in enumerate(texts.get(person, ["Rien."])):
            passage = f"CASE_001/{person.id_personne}#{n}"
            # Amira's passages look less similar to the question than the others.
            vector = np.array([0.1, 1.0] if person is AMIRA else [1.0, 0.1], dtype=np.float32)
            store.upsert(DocumentChunk(
                chunk_id=passage, text=text, id_dossier="CASE_001",
                id_entretien=f"CASE_001/{person.id_personne}", id_passage=passage,
                source_start=n * 100, source_end=n * 100 + len(text),
                metadata={"id_personne": person.id_personne, "personne": person.nom,
                          "role": person.role},
            ), vector / np.linalg.norm(vector), "0" * 64)

    return AdaptiveRetriever(Embedder(), store)


def request(question, **options):
    return RetrievalRequest(query=question, id_dossier="CASE_001", **options)


def texts(hits):
    return [hit.chunk.text for hit in hits]


def test_witnesses_come_from_the_metadata():
    store = make_retriever().vector_store
    assert list_witnesses(map(store.get_chunk, store.chunk_ids())) == (AMIRA, YANIS)


def test_everything_ignores_the_threshold_and_keeps_the_interview_order():
    search = WitnessRetriever(make_retriever(), Reranker(0.0))

    hits = search.retrieve(request("Que dit Amira ?", min_similarity=0.9, top_k=1))

    assert texts(hits) == ["J'ai vu un badge.", "Je suis voisin."]


def test_a_subject_is_searched_in_the_right_passages_only():
    reranker = Reranker(WITNESS_MIN_RELEVANCE)
    search = WitnessRetriever(make_retriever(), reranker)

    # top_k=1: the person is filtered before the selection, or nothing would be left.
    hits = search.retrieve(request("Que dit Amira sur le badge ?", top_k=1))

    assert len(hits) == 1 and hits[0].chunk.metadata["personne"] == "Amira Chraïbi"
    assert reranker.questions == ["Que dit le témoin sur le badge ?"]


def test_a_subject_the_witness_never_mentions():
    search = WitnessRetriever(make_retriever(), Reranker(0.0))
    asked = request("Que dit Amira sur la voiture ?")

    assert search.retrieve(asked) == []
    assert "témoignage d'Amira Chraïbi" in search.no_answer_message(asked)


def test_what_the_others_say_about_a_witness():
    search = WitnessRetriever(make_retriever())

    assert texts(search.retrieve(request("Que dit-on sur Amira ?"))) == ["J'ai rencontré Amira Chraïbi."]
    assert search.retrieve(request("Que dit-on sur Yanis ?")) == []
    assert "Aucun autre témoin" in search.no_answer_message(request("Que dit-on sur Yanis ?"))


def test_messages_help_to_ask_again():
    search = WitnessRetriever(make_retriever((AMIRA, AMIRA2)))

    ambiguous = search.no_answer_message(request("Que dit Amira ?"))
    assert "Amira Chraïbi (voisin de palier) ou Amira Tahiri" in ambiguous

    typing_error = search.no_answer_message(request("Que dit Chraibbi ?"))
    assert "Vouliez-vous dire Amira Chraïbi ?" in typing_error

    assert search.no_answer_message(request("Capitale du Japon ?")) is None


def make_pipeline(llm, people=(AMIRA, YANIS)):
    return RAGPipeline(
        WitnessRetriever(make_retriever(people)),
        ContextManager(MemoryManager()),
        ResponseGenerator(llm_client=llm),
    )


def test_the_llm_receives_the_name_of_the_speaker():
    llm = LLM()
    make_pipeline(llm).run_and_generate("s", request("Que dit Amira ?"))

    assert "[Témoin: Amira Chraïbi (voisin de palier) | Dossier: CASE_001" in llm.prompts[0]
    assert "Résume ce que dit Amira Chraïbi dans chacun des passages" in llm.prompts[0]
    assert "rencontré" not in llm.prompts[0]


def test_the_message_replaces_the_answer_without_calling_the_llm():
    llm = LLM()
    result = make_pipeline(llm, (AMIRA, AMIRA2)).run_and_generate("s", request("Que dit Amira ?"))

    assert result.answer.startswith("Plusieurs témoins correspondent")
    assert result.generated_response.is_abstained and llm.prompts == []
