# TestiLens

An Adaptive RAG Framework Integrating Temporal Knowledge Graphs for Explainable and Longitudinal Analysis of Interview Narratives in Judicial Contexts.

# G4 — Adaptive Retrieval

## 1. Work completed by Sara

G4 introduces a dossier-aware adaptive retrieval layer.

### G4.1 — Dossier isolation
- Made `id_dossier` mandatory in `RetrievalRequest`.
- Ensured retrieval and ranking are scoped to the requested dossier.
- Prevented mixing evidence from different dossiers.

### G4.2 — Similarity threshold
- Added configurable `min_similarity`.
- Excluded results below the relevance threshold.
- Improved retrieval result quality.

### G4.3 — Adaptive retrieval
Implemented the following modules:

| Module | Responsibility |
|---|---|
| `entity_search.py` | Entity-based search/refinement |
| `temporal_search.py` | Temporal search/refinement |
| `graph_search.py` | Graph-based search/refinement |
| `hybrid_fusion.py` | Candidate fusion and deduplication |
| `retriever.py` | Adaptive retrieval orchestration |
| `ranking.py` | Filtering, ranking and top-k selection |

### G4.4 — Person filtering and index validation
- Added optional `id_personne` filtering.
- Added `index_validation.py`.
- Added validation of expected chunk identifiers/hashes.
- Added optional embedding model and vector dimension checks.

### Tests added and updated

Six new dedicated test modules were added:

- `test_entity_search.py`
- `test_temporal_search.py`
- `test_graph_search.py`
- `test_hybrid_fusion.py`
- `test_person_search.py`
- `test_index_validation.py`

Existing ranking, retriever, schema and pipeline tests were also updated.

**Validation results:**
- G4 retrieval tests: **103 passed**.
- Full test suite at the time of validation: **745 passed, 2 failed, 9 skipped**.

## 2. Important technical limitation

Entity, temporal and graph helpers currently refine/intersect semantic candidates. They do not yet independently retrieve chunks absent from the semantic candidate set.

A future improvement is to make these sources independent candidate generators and fuse their results.

## 3. Remaining tasks — Ilham (Indexing integration)

The following tasks are pending verification and completion on the indexing side.

| ID | Task | Priority |
|---|---|---|
| I1 | Update indexing tests and call sites to provide mandatory `id_dossier` when constructing `RetrievalRequest`. | High |
| I2 | Ensure every indexed chunk preserves `id_dossier` and source metadata. | High |
| I3 | Verify vector-store dossier filtering compatibility with G4. | High |
| I4 | Provide expected chunk IDs/hashes to the index validation module. | High |
| I5 | Provide embedding model identifier and vector dimension for index compatibility checks. | Medium |
| I6 | Run indexing tests and fix integration regressions. | High |
| I7 | Run the complete test suite after integration. | High |
| I8 | Verify end-to-end dossier isolation with multiple dossiers. | High |

### Known integration failures

Two indexing tests failed because they instantiate `RetrievalRequest` without the newly mandatory `id_dossier`:

1. `tests/rag/indexing/test_end_to_end.py::test_without_filter_the_best_dossier_wins`
2. `tests/rag/indexing/test_index_builder.py::test_load_retriever_returns_a_working_adaptive_retriever`

**Required correction:** update these tests and their relevant indexing call sites to provide a valid dossier ID. Do not make `id_dossier` optional, because that would weaken G4.1 dossier isolation.

## 4. Responsibility split

**Sara — G4 Retrieval**
- Request schemas and dossier isolation.
- Similarity filtering and ranking.
- Adaptive retrieval orchestration.
- Entity, temporal, graph and person search helpers.
- Hybrid fusion.
- Index validation logic.
- Dedicated retrieval tests.

**Ilham — Indexing integration**
- Chunk generation and metadata persistence.
- Embedding generation and vector-store population.
- Dossier metadata and filtering compatibility.
- Supplying index fingerprints and embedding metadata.
- Updating indexing integration tests.
- End-to-end validation.

## 5. Integration objective

The objective is to ensure that G4 retrieval and the indexing pipeline work together without compromising dossier isolation, evidence traceability or retrieval relevance.