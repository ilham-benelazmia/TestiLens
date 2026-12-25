# G6 — Cross-Interview Event Comparison

## 1. Overview

G6 is a cross-interview event comparison module designed to identify and analyze similarities, differences, and potential inconsistencies between events reported in multiple interviews belonging to the same case dossier.

The module operates on structured events extracted from interviews and represented in the G5 Temporal Knowledge Graph. It provides a traceable and neutral comparison process while preserving links to the original source evidence.

## 2. Objectives

The main objectives of G6 are to:

- Compare events reported across different interviews.
- Identify potentially corresponding events.
- Analyze temporal similarities and differences.
- Classify comparison results using explicit and neutral categories.
- Preserve evidence and source traceability.
- Ensure that comparisons remain restricted to the same dossier.

## 3. Architecture and Components

G6 is implemented in the `src/comparison/` package.

| Component | Responsibility |
|---|---|
| `schemas.py` | Defines comparison data models and validation rules. |
| `engine.py` | Implements the main comparison engine. |
| `event_matcher.py` | Identifies potentially corresponding events. |
| `temporal_comparator.py` | Compares event dates and temporal information. |
| `classifier.py` | Classifies comparison results. |
| `evidence_manager.py` | Manages supporting evidence and source traceability. |
| `comparison_service.py` | Coordinates the comparison workflow. |
| `graph_adapter.py` | Retrieves and adapts G5 events from Neo4j. |

## 4. Comparison Categories

G6 supports six comparison categories:

1. `information_coherente` — Information reported across interviews is consistent.
2. `nouveau_detail` — An interview introduces additional information about an event.
3. `correction` — New information corrects or modifies previously reported information.
4. `ambiguite` — Available information is insufficient or ambiguous.
5. `variation_temporelle` — Different temporal information is reported for a potentially corresponding event.
6. `contradiction_potentielle` — Reported information presents a potential contradiction requiring further examination.

## 5. Comparison Rules and Design Principles

The comparison process follows several important principles:

- **Dossier isolation:** Events are compared only when they belong to the same dossier.
- **Evidence-based comparison:** Results retain references to their supporting source evidence.
- **Neutral classification:** Categories describe relationships between reported information, not the credibility of interviewees.
- **Missing information:** The absence of a detail in an interview is not automatically considered a contradiction.
- **Temporal precision:** Exact, approximate, partial, and incomplete dates retain their original precision.
- **Date distinction:** Event dates are distinguished from interview dates.
- **Human review:** A potential contradiction is an analytical signal, not a definitive conclusion.

G6 does not determine truthfulness, credibility, guilt, or responsibility.

## 6. G5 Knowledge Graph Integration

The `graph_adapter.py` component provides a read-only integration with the G5 Temporal Knowledge Graph stored in Neo4j.

Its responsibilities include:

- Retrieving structured events and their associated information.
- Restricting retrieval to the requested dossier.
- Reconstructing temporal information from graph properties.
- Preserving relationships between events, passages, and source evidence.
- Converting graph data into G6 comparison models.

The adapter is designed to consume G5 data without modifying the knowledge graph.

## 7. Testing and Validation

G6 includes automated tests covering:

- Comparison schemas and validation.
- Event matching.
- Temporal comparison.
- Classification.
- Evidence management.
- Comparison service orchestration.
- Neo4j graph adapter behavior.

### Regression test command

```bash
python -m pytest tests/comparison tests/graph tests/rag -v
```

### Test results

**551 passed, 9 skipped**

These results correspond to the regression test suite executed during G6 development.

**Integration limitation:** The Neo4j adapter tests use a simulated database session. Validation against a configured live Neo4j instance remains necessary.

## 8. Project Structure

```text
src/
└── comparison/
    ├── __init__.py
    ├── schemas.py
    ├── engine.py
    ├── event_matcher.py
    ├── temporal_comparator.py
    ├── classifier.py
    ├── evidence_manager.py
    ├── comparison_service.py
    └── graph_adapter.py

tests/
└── comparison/
    ├── __init__.py
    └── ...
```

## 9. Contribution Summary

The G6 contribution introduces a structured and evidence-oriented cross-interview event comparison layer to TestiLens.

It connects structured information from the G5 temporal knowledge graph to a comparison workflow capable of identifying coherent information, additional details, corrections, ambiguities, temporal variations, and potential contradictions.

The implementation emphasizes dossier isolation, temporal accuracy, source traceability, neutral interpretation, and automated regression testing.