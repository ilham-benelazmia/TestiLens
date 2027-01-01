# G4: all the fixes in one zip

This zip replaces **all** the earlier G4 zips: `G4_indexing_fix`, `G4_threshold_fix` (v1 and v2) and `G4_questions_fix`. Install only this one. It also works if you already installed one of them.

## 1. In short

| Part | Before | Now |
|---|---|---|
| **A. Checked answers (new)** | "badge vu à 21 h 18" (that is the time of another fact) | each statement is checked and shown with the exact sentence of the witness |
| **B. Questions about a witness** | "Que dit Amira Chraïbi ?" was refused or used the wrong passages | all her passages, and only hers |
| **C. Unrelated questions** | "Qui a peint la Joconde ?" was answered | refused, the LLM is not called |
| **D. Indexing (your part)** | 2 failing tests, and a wrong folder could erase the index | fixed |

- **The LLM is still `llama3.2`.** No new model to choose or pay for.
- **The index does not change.** You do not need to rebuild it.
- All the tests: **962 passed, 5 skipped** (the skipped ones need a running Neo4j server).

## 2. How to install

**Step 1.** Commit or save your current work, so that you can go back.

**Step 2.** Unzip `G4_final.zip` **at the root of the project** (the folder that contains `src`, `scripts` and `tests`) and accept to replace the files.

**Step 3.** Add these two lines to `requirements.txt` by hand. The file is not in the zip, because the G7 zip changes it too.

```
onnxruntime>=1.20         # reranker
tokenizers>=1.0           # reranker
```

**Step 4.** Install the reranker (once, 590 MB, free and local):

```
pip install onnxruntime "tokenizers>=1.0"
python scripts/download_reranker.py
```

Expected: `The reranker is ready in ...`. Without it the project still works, but it refuses fewer bad questions (section 6, point 3).

**Step 5.** Run `git status` and compare with the list in section 7.

No file is in common with the G7 zip, so the order of the two zips does not matter.

## 3. The new part: each fact is checked

You chose these three steps instead of a larger model.

**Step 1, the proof.** The code cuts the passages into numbered sentences. The LLM must give, for each statement, the number of **one** sentence. The code then copies that sentence itself, so the LLM cannot invent or modify a proof.

**Step 2, the check.** Fixed rules, without AI, compare the statement with its sentence. It is refused if:

| Reason | Example that is refused |
|---|---|
| a time, date or number is not in the sentence | "badge remarqué à 21 h 18" |
| a name is not in the sentence (the speaker's own name is accepted) | "Yanis a remarqué un badge", when Amira is speaking |
| a word comes from another sentence, or a colour is invented | "badge rouge" |
| a negation is lost or added | "Amira peut affirmer qui a placé le badge" |
| the time of the observation is given as the time of the event | "le tiroir a été ouvert à 09 h 26", for « À 09 h 26, j'ai constaté [...] : le tiroir a été ouvert pendant la pause de 12 h 30 » |
| most of the words are not in the sentence | "Amira cachait des preuves" |

Different spellings are accepted: `21h18`, `21:18` and `21 h 18`; `3 mars 2025`, `03 mars 2025` and `03/03/2025`; `trois` and `3`.

**Step 3, the safe fallback.** The LLM gets the reasons and can correct itself **once**. If the statement is still wrong, it is not shown. You see the exact words of the witness instead.

This is what you will see:

```
- Amira Chraïbi a remarqué un badge magnétique bleu.
  Preuve : « J'ai ensuite remarqué un badge magnétique bleu. » (Amira Chraïbi, CASE_001/interview_001#01)
- Mots exacts : « Je ne peux pas affirmer qui l'a placé là. » (Amira Chraïbi, CASE_001/interview_001#01)
```

The second line is a fallback: the statement of the LLM was refused twice.

Two more details:

- Sentences that nobody asked for are removed from the answer of a precise question.
- Answers to "Quelle information ne pouvez-vous pas confirmer ?" start with `Le témoin ne peut pas confirmer ceci :`. Otherwise a doubt would look like a sure fact.

### Results with the real llama3.2

I read every answer and compared it with the testimonies. "Before" is the last zip, "Now" is this one. The passages given to the LLM are the same.

| 20 questions on 10 cases, never used to adjust the check | Before | Now |
|---|---|---|
| Answers with at least one mistake | 11 | 2 |
| Statements replaced by the exact words | | 8 of 72 |
| Typical time (longest) | 28 s (138 s) | 18 s (141 s) |

- Mistakes **before**, for example: "Aucun verre n'a été brisé" (a glass was broken), "badge vu à 14 h 03" (the time of the alarm), "reçu trouvé à 22 h 16" (the time of another fact).
- Mistakes **now**: the drawer opened "à 09 h 26" (the time of the observation), and an envelope that "contenait une carte expirée" (see section 6).

I then added the rule for the time of the observation. The drawer question now shows the exact words, with 12 h 30.

**10 other questions**, almost all "à quelle heure ... ?", on 10 new cases:

- Before: the 10 times were right, but 3 answers added a detail that is false or not in the testimony.
- Now: 9 answers were right. One missed the answer, because the LLM skipped the right sentence. I fixed this too: in that case the code quotes the sentence that shares the most words with the question. That question now gives the right sentence.

So the two last fixes were checked on the questions that showed the problem and with unit tests, not on a new full set.

### The check alone, on your 60 cases

I changed real sentences on purpose, to see if the check notices:

| Change | Refused |
|---|---|
| Time replaced by another time of the same case | 419 / 419 |
| Day or month changed | 184 / 184 |
| Another witness named as the speaker | 4950 / 4950 |
| Time of the observation given to the event | 31 / 31 |
| "ne ... pas" removed | 303 / 318 |
| Statement linked to the wrong sentence of the same passage | 3498 / 3650 |
| No change (it must be accepted) | 0 refused by mistake |

## 4. The other parts

### B. Questions about a witness

Witnesses say "je", so their name is not in their text. The index stores the name and the role beside each passage, but the search did not use them. Now it does, with fixed rules:

| You write | Understood as |
|---|---|
| `Que dit Amira Chraïbi ?`, `que dit amira chraibi`, `Que dit le voisin ?` | everything Amira says |
| `Que dit Amira sur le badge ?`, `Selon Amira, où était le badge ?` | the badge, in Amira's passages only |
| `Que disent Amira et Yanis ?` | both witnesses |
| `Que dit-on sur Amira ?`, `Qui a vu Amira ?` | passages where the **other** witnesses name her |

When there is no answer, the message says why: unknown witness (with the list of the real ones), typing error (`Vouliez-vous dire Amira Chraïbi ?`), or subject never mentioned by this witness.

Measured on 559 questions: **557 right** (the search only, without the LLM).

### C. Unrelated questions

- **The reranker** reads the question and each passage together, and removes the passages that do not answer. If none is left, the LLM is not called.
- **A minimum similarity of 0.45** is used when the reranker is not installed.
- **Old passages no longer open the door**: an unrelated question cannot be answered with the passages of an earlier question. In exchange, "Dis-m'en plus" alone may get no answer.
- **More room for the model** (8,192 tokens). Before, Ollama silently cut long contexts.

| 160 questions | Before | Now |
|---|---|---|
| Unrelated, blocked | 0 / 64 | 64 / 64 |
| Sounds like the case but has no answer, blocked | 0 / 32 | 30 / 32 |
| Related, right passage kept | 64 / 64 | 62 / 64 |

### D. Indexing

| Before | Now |
|---|---|
| `build_index.py --g3-json <wrong folder>` deleted the whole index without an error | refused, the index is not touched |
| Two tests failed, because they searched without a case | fixed |
| `ask.py` without a case, or with an unknown one: unclear error | `--dossier` is required, clear messages |
| Nothing said that the index was older than the interviews | warning in `ask.py`, details with `build_index.py --check` |
| The person filter lost passages | it now works before the best 5 are kept |
| If replacing the index failed halfway, it could be lost | the previous index is put back |

Optional: `python scripts/build_index.py --g3-json data/processed/g3_nlp_final` adds the dates and times of G3 to the index, without embedding again (`embedded=0 reused=645`).

## 5. How to test it on your computer

Open a terminal at the root of the project, with your virtual environment active.

### Without Ollama

**Test 1: the G4 tests**

```
python -m pytest tests/rag -q
```

Expected: `468 passed`, or one passed less and `1 skipped` without the reranker.

**Test 2: all the tests** (one or two minutes)

```
python -m pytest tests -q
```

Expected: no failure. Here: `962 passed, 5 skipped`. The total is higher if you added the G7 files.

**Test 3: your index**

```
python scripts/build_index.py --check
```

Expected: `current=True` and `The index is up to date.` If it says "out of date", run `python scripts/build_index.py` with Ollama open.

### With Ollama open (`ollama pull bge-m3` and `ollama pull llama3.2` once)

**Test 4: checked answers (new)**

```
python scripts/ask.py "Que dit Amira sur le badge ?" --dossier CASE_001 --generate
python scripts/ask.py "Quand le tiroir a-t-il été ouvert ?" --dossier CASE_018 --generate
python scripts/ask.py "Que dit Amira Chraïbi ?" --dossier CASE_001 --generate
```

Look at the `ANSWER` part. The wording can vary, but:

1. the blue badge, **without** 21 h 18, with its proof
2. **12 h 30**, never 09 h 26 alone (or the exact words)
3. a list of statements, each with `Preuve`, and maybe some `Mots exacts`

**Test 5: compare with the raw LLM**

```
python scripts/ask.py "Que dit Amira sur le badge ?" --dossier CASE_001 --generate --no-check
```

`--no-check` shows the answer as it was before, so that you can see the difference. It can be right or wrong from one run to the next.

**Test 6: questions about a witness** (search only, fast)

```
python scripts/ask.py "Que dit le voisin ?" --dossier CASE_001
python scripts/ask.py "Que dit Yanis sur le badge ?" --dossier CASE_001
python scripts/ask.py "Que dit Nadia El Mansouri ?" --dossier CASE_001
python scripts/ask.py "Que dit Chraibbi ?" --dossier CASE_001
```

Expected, in order: `WITNESS: Amira Chraïbi (voisin de palier)` and 3 passages of `interview_001`; no passage, because Yanis never mentions it; not an interviewed witness, with the list; `Vouliez-vous dire Amira Chraïbi ?`

**Test 7: unrelated question**

```
python scripts/ask.py "Qui a peint la Joconde ?" --dossier CASE_010 --generate
```

Expected: `(no passage answers the question)` and the French refusal, almost at once.

**Test 8: the protections of the index**, in a temporary folder that you can delete after

```
python scripts/build_index.py --embedder hashing --index-dir g4_tmp --dossier CASE_001
python scripts/build_index.py --g3-json docs --embedder hashing --index-dir g4_tmp
python scripts/ask.py "badge bleu"
```

Expected, in order: `index_chunks=9`; `ERROR: No chunks to index. The existing index was not modified.`; `the following arguments are required: --dossier`.

**Test 9, optional: the measurements** (a few minutes each, without the LLM)

```
python scripts/evaluate_witnesses.py
python scripts/evaluate_threshold.py
```

Expected: on the first one, only `sujet_absent` is not perfect (108/110 in the test column). On the second one, the line `Reranker 0.01` lets no unrelated question through.

## 6. What is not solved

1. **A twisted meaning can still pass.** The check compares facts and words; it does not understand the sentence. Real example: the witness says « la réception a remis une enveloppe au porteur d'une carte expirée », and the answer was "L'enveloppe contenait une carte expirée". **This is why the proof is always shown: read it.**
2. **Some answers take longer.** A refused statement costs a second call to the LLM. On the test computer most answers took 7 to 30 seconds, a full summary 1 to 2 and a half minutes. The limit is now 5 minutes per call, and the message says when it is reached.
3. **Without the reranker**, only 70 of 157 subjects never mentioned by a witness are refused, instead of 155.
4. **Some wordings can be misread**, because the rules are fixed: "À quelle heure Amira a-t-elle été vue ?" searches Amira's own passages. The lines `WITNESS` and `SEARCHED` show what was understood.
5. **These numbers come from your 60 cases, which look alike**, and I wrote the questions. Results on real testimonies can be lower.
6. **G8 must use the same parts as `ask.py`**, with one session per case:

   ```python
   search = WitnessRetriever(load_retriever(service), OnnxReranker())
   pipeline = RAGPipeline(search, ContextManager(MemoryManager()), VerifiedResponseGenerator(), min_similarity=0.0)
   ```

   `generated_response.statements` gives each statement with its proof, witness and passage, ready to display.

Most of the files outside `src/rag/indexing` are Sara's: tell her before she edits them.

## 7. The files

| File | Part | Change |
|---|---|---|
| `src/rag/generation/verified_generator.py` | A | **new**: numbered sentences, retry, exact words |
| `src/rag/generation/answer_checker.py` | A | **new**: the rules of the check |
| `src/rag/generation/response_generator.py` | A, C | `Statement` (statement and proof), refusal in French |
| `src/rag/generation/llm_client.py` | A, C | answer format, length limit, larger context, clear timeout message |
| `src/rag/generation/prompt_builder.py` | B | tells the LLM who "je" is |
| `src/rag/context/context_manager.py` | B | name and role of the witness in each passage |
| `src/rag/retrieval/witness_search.py` | B | **new**: recognises the witness |
| `src/rag/retrieval/retriever.py` | B, D | person filter before the best passages are kept |
| `src/rag/retrieval/reranker.py` | C | **new** |
| `src/rag/schemas.py`, `src/rag/pipeline/rag_pipeline.py` | C | minimum similarity, refusal messages |
| `src/rag/indexing/` (`__init__`, `index_builder`, `loader`, `vector_store`) | D | see section 4, D |
| `scripts/ask.py` | all | uses everything above; new `--no-check` |
| `scripts/build_index.py`, `scripts/build_chunks.py` | D | `--check`, clear errors |
| `scripts/download_reranker.py`, `evaluate_threshold.py`, `evaluate_witnesses.py` | B, C | **new** |
| `data/evaluation/questions_seuil_g4.json`, `questions_temoins_g4.json` | B, C | **new**: test questions |
| `tests/rag/` (10 files) | all | new and updated tests |
| `.gitignore`, `README.md`, `README_G4.md` | all | the reranker is not sent to Git; documentation |
| `README_G4_FINAL.md` | | this file |
