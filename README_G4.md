# G4 : RAG for TestiLens

This document explains what G4 is, what was built in each phase, how the pieces fit together,
why we did not use LangChain, and what every teammate must do to run the project on a new machine.

- Phase B (retrieval, memory, context, generation, pipeline) : built by Sara
- Phase A (indexing side: chunks, embeddings, vector store) : built by Ilham, in two parts
- G3 batch exporter : added by Ilham (support task for G3, needed by the data flow)

---

## 1. What G4 does

A language model alone does not know what the witnesses said and may invent facts. A RAG
(Retrieval-Augmented Generation) system forces the model to answer **only from evidence
found in the dossier**, and to say which testimony it used.

```
PHASE A: preparation (offline, run once or when data changes)
  interviews in SQLite
     -> load + validate           (Part 1)
     -> choose passages, chunk    (Part 1)  -> list of DocumentChunk
     -> embed each chunk          (Part 2)
     -> store vectors on disk     (Part 2)  -> data/index/g4/

PHASE B: answering (online, every question)
  question
     -> embed the question
     -> search the index, restricted to the dossier        (retriever)
     -> filter, deduplicate, sort, keep top-k               (ranking)
     -> remember the evidence for follow-up questions       (memory)
     -> build a bounded context with source headers         (context)
     -> grounded prompt -> local LLM                        (generation)
     -> each statement checked against one exact sentence   (generation)
     -> answer + proofs + sources                           (pipeline)
```

The most important rules of the project are enforced in code: every chunk stays traceable to its
dossier, interview, passage and exact character offsets in the original transcript, a dossier can
never see another dossier's testimony, and the LLM is never called when there is no evidence.

### Where G4 sits in the project

| Group | Role | Output |
|---|---|---|
| G1 | Dataset (60 dossiers, 215 interviews) | PDFs and reference JSON |
| G2 | Ingestion | SQLite database `data/db/app.sqlite` (dossiers, persons, interviews, source passages) |
| G3 | NLP (spaCy) | One JSON per interview in `data/processed/g3_nlp/` (passages, entities, events, relations) |
| **G4** | **RAG** | **Vector index in `data/index/g4/` and grounded answers** |

`data/raw/.../00_REFERENCE_JSON` is the ground truth reserved for evaluation (G10). Nothing in
G2, G3 or G4 reads it.

---

## 2. Shared contracts (`src/rag/schemas.py`)

Both phases speak the same three objects, which is what made the two halves independent:

- `DocumentChunk`: a searchable piece of testimony. Fields: `chunk_id`, `text`, `id_dossier`,
  `id_entretien`, `id_passage`, `source_start`, `source_end` (offsets in the original transcript),
  `chunk_index`, `metadata`.
- `RetrievalRequest`: the question, the **mandatory** `id_dossier`, `top_k`, `min_similarity`, optional `id_entretien`.
  `RAGPipeline` raises `min_similarity` to `DEFAULT_MIN_SIMILARITY` (0.45, measured for `bge-m3`) when the request asks for less.
- `VectorSearchHit`: a chunk and its similarity, always between 0 and 1.

Identifier conventions (from G2): dossier `CASE_001`, interview `CASE_001/interview_001`
(`interview_001` alone is only unique inside a dossier), passage `CASE_001/interview_001#03`,
chunk `CASE_001/interview_001#03:chunk:0`.

---

## 3. Phase B: retrieval and generation (Sara)

| Module | Purpose |
|---|---|
| `src/rag/schemas.py` | The shared data contracts above, with strict validation. |
| `src/rag/retrieval/retriever.py` | `AdaptiveRetriever`. Embeds the question, asks the vector store for 3x more candidates than needed, applies the ranking. It does not know how embeddings or the store work; it only requires two small interfaces (`embed_query`, `search`). |
| `src/rag/retrieval/ranking.py` | `rank_hits`: re-applies dossier/interview filters as a safety net, removes duplicates, applies `min_similarity`, sorts deterministically, optionally limits chunks per passage, keeps `top_k`. |
| `src/rag/retrieval/reranker.py` | `OnnxReranker` (bge-reranker-v2-m3, local, optional) and `RerankingRetriever`, which wraps the retriever and keeps only the passages that answer the question (relevance >= 0.01). |
| `src/rag/retrieval/witness_search.py` | `WitnessRetriever`: recognises a witness (name or role) in the question and searches only their passages, using the metadata of the index. Wraps the retriever and the reranker; used by `scripts/ask.py`. |
| `src/rag/memory/memory_manager.py` | `MemoryManager`: per-session memory of retrieved evidence, isolated between sessions, with inactivity TTL and least-recently-used eviction. Lets a follow-up question ("and who said that?") reuse earlier evidence, but only if that question also finds a passage of its own. |
| `src/rag/context/context_manager.py` | `ContextManager`: merges new results with remembered ones, deduplicates, formats each chunk with a source header (witness, dossier, interview, passage, chunk, score, offsets) and respects a token budget. |
| `src/rag/generation/prompt_builder.py` | Strict system prompt and user prompt: use only the evidence, never invent facts or identifiers, say when evidence is insufficient, cite sources. |
| `src/rag/generation/llm_client.py` | `OllamaClient`: HTTP client for the local Ollama `/api/chat` (default model `llama3.2:latest`, temperature 0.2, context `num_ctx` 8192) using only the standard library. |
| `src/rag/generation/response_generator.py` | Guard rails: never calls the LLM without evidence (returns an "insufficient information" answer), wraps errors, rejects empty answers. |
| `src/rag/generation/verified_generator.py` | `VerifiedResponseGenerator`, used by `scripts/ask.py`: the LLM links each statement to one numbered sentence, the code checks it and shows the exact sentence as proof. One retry, then the witness's exact words are shown instead. |
| `src/rag/generation/answer_checker.py` | The check itself, with fixed rules and no AI: times, dates, numbers, names, colours, negations and words taken from another sentence. |
| `src/rag/pipeline/rag_pipeline.py` | `RAGPipeline.run()` (retrieval + memory + context) and `run_and_generate()` (+ LLM answer). |

All of it is covered by unit tests with fake embedders, fake vector stores and a fake LLM
(`tests/rag/...`). `tests/rag/test_real_ollama.py` is a manual script that checks the real
Ollama connection.

---

## 4. Phase A: indexing side (Ilham)

Phase B was complete but had nothing real behind it: no embedding service, no vector store, and
nothing that filled a store. Phase A provides exactly the two objects `AdaptiveRetriever` expects,
plus the offline process that builds the index. All code is in `src/rag/indexing/`.

### Part 1: data side (no machine learning)

| File | Purpose |
|---|---|
| `chunker.py` | Selects passages and produces `DocumentChunk` objects. |
| `loader.py` | Loads the corpus and returns a `ChunkingResult` (chunks + report). |
| `scripts/build_chunks.py` | Read-only dry run that prints the report and a preview. |

Reused, not rewritten: `load_interview` (G3 loader on top of the G2 repository, already validates
ids, dossier isolation and offsets), `preprocess_interview` (sentence boundaries and the exact
normalized-to-original offset mapping), `normalize_ws`, and the `DocumentChunk` contract.

Decisions:
- **Source**: the G2 database by default. G3 JSON exports are also supported (`--g3-json`) and
  give identical chunks, plus the dates and times found by G3 in the metadata (`date_citee`, `heure`,
  `heure_approximative`), where the temporal search looks for them. Use the official export
  `data/processed/g3_nlp_final`. `00_REFERENCE_JSON` is never read.
- **What is indexed**: declarations and answers. **Skipped**: the three questions (identical
  boilerplate in all 215 interviews) and answers flagged `doublon_de` (verbatim copy of the
  declaration; they would waste top-k slots).
- **Chunking**: passages are short, so a chunk is normally the whole passage. Only passages over
  `max_chars` (default 800) are split, on sentence boundaries, never mid-sentence. Offsets of every
  chunk are checked against the original transcript.
- **Answers keep their question** in `metadata["question"]`; `build_embedding_text` prepends it when
  computing the embedding, while `chunk.text` stays the exact testimony that is shown and cited.
- **Failures**: a broken interview is reported in `result.errors` and adds nothing; the rest continues.

### Part 2: vector side

| File | Purpose |
|---|---|
| `embeddings.py` | `OllamaEmbeddingService` (semantic, default model `bge-m3`, via Ollama `/api/embed`) and `HashingEmbeddingService` (offline, lexical, for tests and as a fallback). Both expose `embed_query` and `embed_documents` and return normalized vectors. |
| `vector_store.py` | `NumpyVectorStore`: exact cosine search, persistence, integrity checks. |
| `index_builder.py` | `build_index` (create or synchronize the index), `expected_hashes` / `check_index` (is the index up to date?) and `load_retriever` (open the index and return the existing `AdaptiveRetriever`). |
| `scripts/build_index.py` | Chunks -> embeddings -> index. |
| `scripts/ask.py` | Question -> retriever -> memory -> context (-> LLM answer). |
| `scripts/download_reranker.py` | Downloads the reranker once (590 MB). |
| `scripts/evaluate_witnesses.py` | Measures the questions about a witness on `data/evaluation/questions_temoins_g4.json`. |
| `scripts/evaluate_threshold.py` | Measures the similarity and reranker thresholds on `data/evaluation/questions_seuil_g4.json`. |

Vector store guarantees:
- Metadata **pre-filtering** by `id_dossier`, `id_entretien`, `id_passage`, `id_personne` before ranking, so another
  dossier can never push the right testimony out of the top-k.
- Scores are `max(0, cosine)` clipped to 1, as `VectorSearchHit` requires.
- Deterministic order (ties broken by `chunk_id`).
- The model name and vector dimension are saved with the index; loading or querying with another
  model is refused ("Rebuild the index").
- The build date (`updated_at`) and `max_chars` are saved too.
- Saved atomically (temporary directory, then swap; the previous index is put back if the swap fails). Files: `manifest.json`, `vectors.npy`, `chunks.jsonl`.
- With about 650 chunks, brute-force search is exact and instant; no vector database is needed.

Index builder guarantees:
- **Idempotent**: running it twice embeds nothing the second time and creates no duplicates.
- **Incremental**: only chunks whose text-to-embed changed are re-embedded; offset or metadata changes
  refresh the stored record without re-embedding; chunks removed from the corpus are removed.
- `--dossier` synchronizes one dossier and leaves the others untouched.
- An embedding failure (for example Ollama stopped) happens before any write, so the existing index survives.
- An empty input (wrong folder, unknown dossier) is refused and never erases the index.
- `check_index` compares the index with the current interviews without embedding anything: missing, extra
  and changed chunks (through `validate_index`), model, dimension, and also offsets or metadata that
  changed while the text did not. `build_index.py --check` prints it, and `ask.py` uses it to warn.
- It aborts if Part 1 reports errors, since a partial index would silently drop those chunks.

### G3 batch exporter (support task)

`scripts/run_g3_batch.py` (logic in `src/nlp/batch.py`) runs the existing `run_pipeline()` and
`export_interview_json()` on all interviews, loads the spaCy model once, writes one validated JSON per
interview to `data/processed/g3_nlp/<CASE>/<interview>.json`, re-checks each file, never stops on a
single failure, and writes `_batch_report.json`. It only reads the database.

---

## 5. Did we use LangChain?

**No.** The repository does not depend on LangChain (or LlamaIndex, Chroma, FAISS, or
sentence-transformers). Everything is written directly on top of the standard library, numpy and Ollama.

Reasons that follow from the project and are visible in the code:

1. **Traceability is the core requirement.** The system works on judicial testimony; every
   answer must point to the exact dossier, interview, passage and character offsets. Our `DocumentChunk`
   carries these end to end and the index builder checks them. Generic document abstractions in
   frameworks do not guarantee this by default, and we would have had to wrap them to enforce it anyway.
2. **Strict dossier isolation.** Mixing two investigations is the failure the project exists to prevent.
   We enforce it in three places (pre-filter in the store, filter in the retriever request, re-filter in
   ranking). Doing this with generic components means depending on each backend's filter behaviour.
3. **Control of the abstention behaviour.** The generator refuses to call the LLM when there is no
   evidence, and the prompt forbids invented identifiers. Writing this ourselves is a few lines and
   fully testable.
4. **Small corpus, small needs.** About 650 chunks: a numpy matrix is exact and fast. A framework plus a
   vector database would add heavy dependencies for no gain.
5. **Testability.** Each component depends on a tiny interface (`embed_query`, `search`, `generate`), so
   the whole chain is unit-tested with fakes and no network. The suite runs in seconds.
6. **Learning and ownership.** For an academic project it is valuable that the team understands and can
   explain every step (retrieval, ranking, memory, context, prompt, generation) rather than hiding them
   behind a framework; this also fits the "explainable" goal in the project title.
7. **Stability.** LangChain's API changes often between versions; our code has no such exposure.

(These are the technical reasons the design supports. If the team recorded its own rationale elsewhere,
that takes precedence; ask the colleague who started Phase B.)

What we used instead, component by component:

| In LangChain | In TestiLens |
|---|---|
| `Document` | `DocumentChunk` |
| Text splitters | `chunker.py` (sentence-aware, offset-exact) |
| `Embeddings` (e.g. OllamaEmbeddings) | `OllamaEmbeddingService` / `HashingEmbeddingService` |
| Vector store (Chroma, FAISS) | `NumpyVectorStore` |
| Retriever | `AdaptiveRetriever` + `rank_hits` |
| Conversation memory | `MemoryManager` |
| Prompt templates | `PromptBuilder` |
| Chat model wrapper (ChatOllama) | `OllamaClient` |
| Chain / LCEL | `RAGPipeline` |

Trade-offs: we maintain more code ourselves and do not get ready-made integrations (other vector
databases, other LLM providers). If the project later needs one, the small interfaces make it easy to
write an adapter, so adopting a library for one component would not require a rewrite.

---

## 6. Setup for a teammate who just cloned the repository

Prerequisites: Python 3.10 or newer (3.12 was used for testing), Git, and about 2 GB of disk for the
Ollama models. Commands are for macOS/Linux; on Windows activate the environment with `.venv\Scripts\activate`.

```bash
# 1. Python environment
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # includes the French spaCy model

# 2. Dataset: the PDFs must be in
#    data/raw/INVESTIGATION_DATASET/01_SCENARIOS_ET_ENTRETIENS/CASE_xxx/{scenario,interview_xxx}.pdf
#    (ask the team if the folder is missing; or set RAG_DATASET_DIR)

# 3. G2: build the SQLite database
python scripts/load_dataset.py           # expected: 60 dossiers, 60 scenarios, 215 entretiens, 1505 passages

# 4. G3: export the NLP JSON files (needed by G5 and any G3-based work)
python scripts/run_g3_batch.py --limit 3     # quick check first
python scripts/run_g3_batch.py               # all 215

# 5. Ollama (separate application, not a pip package)
#    install from https://ollama.com/download, start it, then:
ollama pull llama3.2                     # answer generation
ollama pull bge-m3                       # embeddings

# 6. G4: build the vector index, then try a question
python scripts/build_index.py            # expected: chunks=645 (if no passage was split)
python scripts/build_index.py --check    # is the index up to date? (Ollama not needed)
python scripts/ask.py "Que dit le registre ?" --dossier CASE_001            # evidence only
python scripts/ask.py "Que dit le registre ?" --dossier CASE_001 --generate # with the LLM answer

# 7. Run the tests
python -m pytest tests -q
```

Notes:
- The database, the G3 JSON files and the index are **generated**, not committed. Each person builds
  them locally with the commands above. Suggested `.gitignore` lines: `data/index/` and `data/processed/`
  (the team decides whether `data/processed/g3_nlp/` should be versioned).
- Configuration through environment variables: `RAG_DATASET_DIR`, `RAG_DB_URL`, `RAG_INDEX_DIR`.
- To rebuild the database from scratch, delete `data/db/app.sqlite` and rerun step 3
  (`--reset` is deliberately refused by the loader).
- The index must be built and queried with the same embedder. Changing the model needs
  `python scripts/build_index.py --rebuild`.
- Without Ollama you can still test the chain offline: add `--embedder hashing` to `build_index.py` and
  `ask.py` (lexical matching only, not semantic). Answer generation always needs Ollama.
- Some tests need the spaCy French model (installed by `requirements.txt`), and several G2 tests read the
  real PDFs, so run the test suite only after the dataset is in place.

### Troubleshooting

| Message | Cause and fix |
|---|---|
| `Database not found` | Run `scripts/load_dataset.py` first. |
| `Could not connect to Ollama` | Start Ollama (`ollama serve` or open the app). |
| `Ollama did not answer within ... seconds` | The computer is slow for this question. Try again, or raise `timeout` in `OllamaConfig`. |
| `HTTP 404 ... is the model pulled?` | `ollama pull bge-m3` or `ollama pull llama3.2`. |
| `The index was built with model ..., not ...` | Rebuild: `python scripts/build_index.py --rebuild`. |
| `No index in data/index/g4` | Run `scripts/build_index.py`. |
| `the following arguments are required: --dossier` | Give the case to search, e.g. `--dossier CASE_001`. |
| `CASE_xxx is not in the index` | Check the identifier, or run `scripts/build_index.py`. |
| `WARNING: the interviews of ... changed since the index was built` | Run `scripts/build_index.py` (only the changes are embedded). |
| `No chunks to index` | Wrong `--g3-json` folder or dossier. The index was not modified. |
| `Modèle spaCy 'fr_core_news_sm' indisponible` | `pip install -r requirements.txt` again. |
| `Aborted: fix the errors first` (build_index) | Read the printed per-interview errors; usually a data problem in G2/G3. |

---

## 7. Quick reference

| Task | Command |
|---|---|
| Inspect the chunks without indexing | `python scripts/build_chunks.py --preview 5` |
| One dossier only | add `--dossier CASE_025` to `build_chunks.py`, `build_index.py`, `run_g3_batch.py`, `ask.py` |
| Resume the G3 export | `python scripts/run_g3_batch.py --skip-existing` |
| Check that the index is up to date | `python scripts/build_index.py --check` |
| Rebuild the index from scratch | `python scripts/build_index.py --rebuild` |
| Index from the G3 JSON files | `python scripts/build_index.py --g3-json data/processed/g3_nlp_final` |

---

## 8. Limits and possible next tasks

Current limits: session memory lives in RAM only; questions are not indexed; semantic quality depends on
the embedding model (`bge-m3` recommended, the hashing fallback is lexical); generation quality depends
on `llama3.2` (its statements are checked, but a statement that uses only words of its sentence and
twists the meaning can still pass, so read the proof shown under it); there is no automatic evaluation against the ground truth yet.

Natural next steps that plug into the existing interfaces (none of these is implemented yet):
- **Evaluation (G10)**: measure retrieval and answer quality against `00_REFERENCE_JSON`, for example
  with a fixed list of questions per dossier.
- **Adaptive retrieval ideas from the original README**: analyse the question to choose `top_k`,
  rerank candidates, and flag contradictory evidence between witnesses.
- **Using the G3 entities, events and timeline** (times, places, persons) as extra metadata or filters.
- **Another embedding model or vector store**: write a new class with `embed_query` / `embed_documents`
  or `search`; the rest does not change.
