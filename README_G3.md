# README — Module NLP G3 (TestiLens)

> Documentation technique du module **G3 — Traitement NLP / extraction d'entités, d'événements et de relations**.
> Destinée à tout développeur (interne ou nouvelle main d'œuvre) qui souhaite comprendre, maintenir ou utiliser G3 sans reconstituer son historique.
>
> - Projet : **TestiLens**
> - Module : **G3 — NLP**
> - Dernière mise à jour : **2026-12-29**
> - Version documentée : code post-corrections **G3.1 → G3.6**
> - Sortie officielle : `data/processed/g3_nlp_final/`

---

## Sommaire

1. [Présentation de G3](#1-présentation-de-g3)
2. [Entrées du module](#2-entrées-du-module)
3. [Architecture et organisation du code](#3-architecture-et-organisation-du-code)
4. [Pipeline de traitement NLP](#4-pipeline-de-traitement-nlp)
5. [Résultats produits par G3](#5-résultats-produits-par-g3)
6. [Corrections G3.1 à G3.6](#6-corrections-g31-à-g36)
7. [Organisation des exports G3](#7-organisation-des-exports-g3)
8. [Intégration avec G5 (section prioritaire)](#8-intégration-avec-g5--section-prioritaire)
9. [Tests et validation](#9-tests-et-validation)
10. [Limites connues](#10-limites-connues)
11. [Commandes d'utilisation](#11-commandes-dutilisation)
12. [État final et recommandations](#12-état-final-et-recommandations)

---

## 1. Présentation de G3

### 1.1 Définition

**G3 (NLP)** est le module de traitement automatique du langage naturel de TestiLens. Il lit les entretiens d'enquête (transcriptions segmentées en passages, produites par **G2**), en extrait les **entités nommées**, les **événements** et les **relations**, puis **normalise** les dates et les heures et **exporte** un document JSON par entretien.

G3 ne « comprend » pas le texte au sens sémantique profond : il combine un modèle de NER spaCy (français), des expressions régulières ciblées (dates/heures/lieux) et des règles syntaxiques (dépendances) pour produire des résultats **explicites, typés et traçables** vers le texte source.

### 1.2 Objectif dans TestiLens

- Convertir du texte libre (entretiens) en données structurées et typées exploitables par les étapes suivantes (**G4** analyse, **G5** graphe de connaissances Neo4j).
- Fournir une **source d'extraction reproductible** : mêmes entrées → mêmes exports (code déterministe, modèle spaCy fixé).
- Garantir la **traçabilité** : chaque entité/événement/relation pointe vers un passage et des offsets exacts dans la transcription originale.
- Produire des **dates et heures normalisées** (ISO) avec un statut de complétude/approximativité explicite.

### 1.3 Place de G3 dans le pipeline global

```
G1 (scénarios/dossiers) ─► G2 (données + transcriptions, SQLite) ─► G3 (NLP : entités/événements/relations + JSON) ─► G4 (analyse) ─► G5 (graphe Neo4j) ─► …
                                                              ▲
                                                exports JSON consommés
```

- **Entrée de G3** : données exportées par **G2** (via la couche d'ingestion `src/ingestion` / SQLite `data/db/app.sqlite`).
- **Sortie de G3** : fichiers JSON par entretien (voir §7), la référence officielle étant `data/processed/g3_nlp_final/`.
- **Consommateurs** : **G4** (analyse) et **G5** (construction du graphe Neo4j). Le présent README se concentre sur G3`.

### 1.4 Responsabilités et périmètre

**G3 responsable de :**

- le chargement et la validation des données d'entretien issues de G2 (identifiants, offsets, intégrité des passages) ;
- le prétraitement du texte (copie de travail, aplatissement des espaces, segmentation en phrases, conservation des offsets) ;
- l'extraction **PERSON / LOCATION / DATE / TIME** ;
- l'extraction des **événements** (prédicats + participants + lieux/dates/heures cités) ;
- l'extraction des **relations** entre événements et entités ;
- la **normalisation** des dates/heures/noms et l'étiquetage du statut de normalisation ;
- la **validation de traçabilité** (identifiants uniques, offsets, correspondance avec le texte source) ;
- l'**export JSON** (écriture atomique, version de schéma, bloc `validation`).

**G3 ne fait pas (hors périmètre) :**

- l'extraction depuis les PDF bruts (G2 s'en charge) ;
- la fourniture de `date_entretien` (absente dans G2/G3 : voir §10) ;
- le calcul de la **polarité** (négation/incertitude) ni du **niveau de qualité** des événements — ces dérivations sont assurées par **G5** selon son contrat ;
- la construction du graphe Neo4j ni la fusion/déduplication inter-dossiers ;
- la modification des données G2 (G3 ne jamais écrit en base).

---

## 2. Entrées du module

### 2.1 Origine des données

G3 interroge la base **G2** (`data/db/app.sqlite`) via la couche d'ingestion (`src/ingestion.repository.export_interview`) et charge un entretien complet (dossier + entretien + personne + transcription + passages). Aucun PDF n'est lu par G3.

### 2.2 Données fournies par G2

Par entretien, G2 fournit (via `InterviewData` / `InterviewData.load_interview`) :

- `id_dossier`, `id_entretien` ;
- `dossier` : `id_dossier`, `titre`, `categorie`, `date_faits_texte`, `date_faits`, `site`, `voie`, `incident`, `personne_centrale`, `fictif`, `cree_le` ;
- `entretien` : `id_entretien`, `id_dossier`, `id_personne`, `code_entretien`, `numero_session`, `date_entretien` (toujours `null`), `date_entretien_source` (toujours `null`), `ingere_le`, `transcription_originale`, `chemin_fichier`, `sha256` ;
- `personne` : déclarant (`id_personne`, `id_dossier`, `nom`, `role`, `perimetre_connaissance`) ;
- `transcription_originale` : texte brut (retours à la ligne conservés) ;
- `passages[]` : chacun avec `id_passage`, `id_entretien`, `id_dossier`, `ordre`, `section`, `type_passage` (`declaration`/`question`/`reponse`), `texte`, `debut`, `fin`, `id_passage_question`, `doublon_de`.

### 2.3 Entretiens, passages, identifiants et métadonnées

- Chaque entretien comporte **exactement 7 passages** dans ce corpus (1 `declaration` + 3 paires `question`/`reponse`), soit **1 505 passages** pour 215 entretiens.
- Le passage `#05` est un **doublon** de `#01` (`doublon_de = "#01"`) : il est exclu de l'extraction pour éviter le double comptage.
- Les **identifiants** suivent des motifs stables :
  - entretien : `CASE_NNN/interview_NNN` ;
  - passage : `CASE_NNN/interview_NNN#NN` ;
  - entité : `…:entity:D-F:type` ;
  - événement : `…:event:D-F` ;
  - relation : `…:event:D-F:relation:K`.
- Les **offsets** `debut`/`fin` sont **locaux au passage** (`passage.texte`) ; `debut_original`/`fin_original` sont **absolus dans `transcription_originale`**. G3 vérifie cette correspondance (§3, `traceability_validator.py`).

### 2.4 Format des fichiers d'entrée

G3 ne lit pas de fichier d'entrée au sens « fichier déposé » : il lit **en base** (G2). Un entretien est traité unitairement et exporté en un JSON de sortie (§5, §7). Le script batch `scripts/run_g3_batch.py` parcourt tous les entretiens de la base et écrit un JSON par entretien.

### 2.5 Ce que G3 ne doit pas refaire

- ne pas ré-extraire le texte depuis les PDF ;
- ne pas deviner `date_entretien` (non fournie) ;
- ne pas calculer la polarité / la qualité (G5) ;
- ne pas fusionner des personnes homonymes inter-dossiers (identifiants scopés au dossier) ;
- ne pas écrire en base de données (lecture seule).

---

## 3. Architecture et organisation du code

Arborescence de `src/nlp/` (fichiers Python pertinents ; `__init__.py` assurent les paquets) :

| Module / fichier | Rôle |
| :--- | :--- |
| `data_loader/interview_loader.py` | `InterviewData`, `SourcePassage`, `load_interview()` : charge un entretien depuis G2 et **valide** les passages (IDs uniques, offsets valides, `transcription_originale[debut:fin] == texte`, références `id_passage_question`/`doublon_de` existantes). |
| `preprocessing/text_preprocessor.py` | `ProcessedInterview`, `ProcessedPassage`, `preprocess_interview()` : copie de travail (espaces aplatis), segmentation en phrases, **mapping des offsets** traitement → original. Ne modifie jamais les sources. |
| `normalization/normalizer.py` | `normalize_date()`, `normalize_time()`, `normalize_name()`, `normalize_entities()`, `normalize_events()`, `normalize_relations()`, `normalize_g3_data()` : normalisation ISO des dates/heures, statuts (`normalized`/`partial`/`ambiguous`/`unresolved`/`relative`/`invalid`), `approximative` pour les heures. |
| `extraction/ner_extractor.py` | `Entity`, `load_french_model()`, `extract_entities()` : extraction spaCy (PERSON/LOCATION) + règles regex (DATE/TIME/LOCATION, dont départ), désambiguïsation PERSON/LOCATION, fusion de candidats, sélection non-chevauchante. |
| `extraction/event_extractor.py` | `Event`, `extract_events()` : détection des prédicats, participe/auxiliaire (être/avoir), filtrage des verbes non-événementiels (`palier`, états, participes), extraction des **participants** humains (`_participants`, `_is_person_argument`), des lieux/dates/heures cités et le **rattachement temporel** (`_assign_contexts`, `_has_context_marker`). |
| `extraction/relation_extractor.py` | `Relation`, `extract_relations()` : construit `PARTICIPANT_IN`, `OCCURS_AT`, `OCCURS_AT_TIME`, `OCCURS_ON` ; ne conserve comme participant que les mentions humaines ; type la cible par le type réel de l'entité ; non résolu = `id_entite: null`. |
| `validation/traceability_validator.py` | `validate_traceability()` : IDs uniques, offsets locaux/originals, correspondance avec le texte source, références d'événements/entités/relations valides, cible non vide. Retourne la liste des erreurs (ou lève si `raise_on_error=True`). |
| `export/json_exporter.py` | `build_g3_payload()`, `export_interview_json()` : construit le document complet (métadonnées, source/passages, entités/événements/relations normalisés, `validation`), écriture **atomique** (`.json.tmp` puis remplacement), `_to_jsonable` (ORM/datetime → JSON). |
| `batch.py` | `run_batch()`, `verify_export()`, `BatchReport`, `list_interviews()`, `expected_output_path()` : parcourt les entretiens, jamais bloquant sur une erreur (recordée dans `failures` avec l'étape), vérifie chaque export relu (`statut=valide`, `nombre_erreurs=0`, `source` non vide, listes). |
| `main.py` | `run_pipeline()` (orchestration chargement → prétraitement → NER → événements → relations → validation) + CLI `main()` pour un entretien unique (écrit un JSON). |

**Dépendances** : `spacy` + modèle `fr_core_news_sm` (français), `sqlalchemy` (accès G2), `python-dotenv`/config pour le chemin de la base (via `src.ingestion.config.DB_PATH`).

**Convention de nommage des données** : entités `PERSON`/`LOCATION`/`DATE`/`TIME` ; événements avec `action` (lemme), `predicat` (forme fléchie), `participants` (mentions), `lieux_cites`/`dates_citees`/`heures_citees` (mentions contextuelles) ; relations `PARTICIPANT_IN` (événement → personne), `OCCURS_AT` (événement → lieu), `OCCURS_AT_TIME` (événement → heure), `OCCURS_ON` (événement → date).

> Remarque : le module de normalisation est importé via `src.nlp.normalization.normalizer` (fichier `normalizer.py` dans `src/nlp/normalization/`).

---

## 4. Pipeline de traitement NLP

### 4.1 Étapes dans l'ordre réel

1. **Chargement des données** — `InterviewData.load_interview(session, id_dossier, id_entretien)` : récupère l'entretien chez G2, valide identifiants, passages, offsets et références. Échec → `InterviewDataError`.
2. **Prétraitement du texte** — `preprocess_interview()` : copie de travail avec espaces aplatis, segmentation en phrases, mapping des offsets (traitement → original). Les sources G2 restent intactes.
3. **Normalisation (contexte)** — dans ce pipeline, la normalisation des valeurs est appliquée à l'**export** (`build_g3_payload` → `normalize_g3_data`). Le prétraitement ne modifie pas les dates/heures.
4. **Extraction PERSON / LOCATION / DATE / TIME** — `extract_entities()` : modèle spaCy pour les noms propres + règles regex pour DATE/TIME/LOCATION (y compris départ), désambiguïsation PERSON/LOCATION, fusion des candidats de lieu, sélection non-chevauchante, offsets locaux + originaux.
5. **Extraction des événements** — `extract_events()` : par passage non-question/non-doublon, détection des prédicats (verbes, participes, être/avoir, constructions copuleuses), rejet des non-événements (`palier`, états, participes adjectivaux), extraction des participants humains et des contextes (lieux/dates/heures).
6. **Extraction des relations** — `extract_relations()` : `PARTICIPANT_IN` (participants humains), `OCCURS_AT` (lieux), `OCCURS_ON` (dates), `OCCURS_AT_TIME` (heures) ; résolution vers l'entité correspondante, sinon `id_entite: null` (sans inventer d'entité).
7. **Rattachement temporel** — `_assign_contexts()` associe chaque entité DATE/TIME/LOCATION au prédicat concerné (marqueurs de contexte, contextes préposés au premier événement, règle prudente en cas de concurrence — cf. G3.6).
8. **Traçabilité vers les passages** — `validate_traceability()` : IDs uniques, offsets, correspondance exacte (après normalisation des espaces) avec `transcription_originale`, cohérence des relations vers entités/événements/passages.
9. **Validation** — `build_g3_payload` réexécute la validation ; au moins une erreur ⇒ export refusé. Le bloc `validation` (`statut`, `nombre_erreurs`, `traceabilite_verifiee`) est inscrit dans chaque JSON.
10. **Export JSON** — `export_interview_json()` : écriture atomique de `<output_dir>/<CASE_xxx>/<interview_xxx>.json` (via `.json.tmp` puis remplacement), `ensure_ascii=False`, `indent=2`.

Le script batch (`src/nlp/batch.py` + `scripts/run_g3_batch.py`) enchaîne les étapes 1→10 pour chaque entretien, recharge le modèle spaCy une seule fois, et vérifie chaque fichier écrit.

### 4.2 Schéma Mermaid du pipeline

```mermaid
flowchart TD
    A[(G2 / SQLite<br/>dossiers, entretiens, transcriptions, passages)] --> B[Chargement<br/>load_interview]
    B --> C{Validation source<br/>IDs, offsets, références}
    C -->|erreur| CX[Échec / abandon]
    C -->|ok| D[Prétraitement<br/>espaces aplatis, phrases, offsets]
    D --> E[NER spaCy + règles<br/>PERSON / LOCATION / DATE / TIME]
    E --> F[Extraction événements<br/>prédicats, participants, contextes]
    F --> G[Extraction relations<br/>PARTICIPANT_IN / OCCURS_AT / OCCURS_ON / OCCURS_AT_TIME]
    G --> H[Rattachement temporel<br/>_assign_contexts]
    H --> I[Validation traçabilité<br/>offsets, IDs, cohérence]
    I -->|erreurs| CX
    I -->|ok| J[Normalisation<br/>dates/heures/noms + statuts]
    J --> K[Export JSON atomique<br/>validation.statut=valide]
    K --> L[(data/processed/g3_nlp_final/<br/>CASE_xxx/interview_xxx.json)]
    L --> M[G4 analyse / G5 graphe Neo4j]
```

---

## 5. Résultats produits par G3

Chaque export est un JSON racine avec `schema_version` (`"1.0"`), `groupe` (`"G3"`), `id_dossier`, `id_entretien`, `metadonnees`, `source` (transcription + passages), `entites`, `evenements`, `relations`, `validation`.

### 5.1 Entités (`entites[]`)

Chaque entité : `id_entite`, `texte`, `type_entite` (`PERSON`/`LOCATION`/`DATE`/`TIME`), `valeur_originale`, `valeur_normalisee`, `statut_normalisation`, `debut`/`fin` (locaux), `debut_original`/`fin_original` (absolus), `id_passage`.

- `DATE` : normalisée en `YYYY-MM-DD` (jour complet) ou `--MM-JJ` (jour+mois, année absente, statut `partial`), `AAAA-MM` (mois+année, `partial`), `relative` (avec référence), `ambiguous`, `unresolved`, `invalid`.
- `TIME` : normalisée en `HH:MM` (statut `normalized`), ou `unresolved` (heures 1–12 sans période et sans zéro de tête), `invalid`.
- `PERSON`/`LOCATION` : `valeur_normalisee` = forme normalisée du nom (minuscules/accents), statut `normalized`.

### 5.2 Événements (`evenements[]`)

Chaque événement : `id_evenement`, `id_passage`, `doublon_de`, `action` (lemme), `predicat` (forme fléchie), `participants` (liste de `{valeur_originale, valeur_normalisee}`), `lieux_cites` (liste de chaînes), `dates_citees` (liste d'objets temporels normalisés), `heures_citees` (liste d'objets temporels normalisés, avec `approximative`), `phrase`, `debut`/`fin` (prédicat, locaux), `debut_original`/`fin_original`.

- Les événements sont **uniquement** extraits des passages `declaration`/`reponse` non doublons (jamais `question` ni `#05`).
- `participants` = **mentions humaines** résolues ou non (objets/lieux/dates exclus — cf. G3.2).
- `lieux_cites`/`dates_citees`/`heures_citees` = contextes rattachés au prédicat (cf. G3.6).

### 5.3 Participants, relations

- **Participants** : mentions humaines du prédicat (sujets/objets/réfléchis filtrés). Non résolues restent en texte brut mais ne deviennent pas des entités inventées.
- **Relations** (`relations[]`) : `id_relation`, `id_evenement`, `type_relation`, `id_entite` (ou `null`), `valeur_cible`, `type_cible`, `id_passage`, `debut_original`/`fin_original` (présents ssi liés à une entité).
  - `PARTICIPANT_IN` : événement → personne (uniquement si humain ; cible typée par le type réel).
  - `OCCURS_AT` : événement → lieu ; `OCCURS_ON` : événement → date ; `OCCURS_AT_TIME` : événement → heure.

### 5.4 Dates et heures, provenance, identifiants

- **Dates/heures** : valeurs originales conservées + valeurs normalisées + statut (+ `approximative` pour les heures). Aucune année n'est inventée pour une date partielle.
- **Provenance** : `id_passage` sur tout objet, `id_dossier`/`id_entretien` à la racine, offsets locaux + originaux, `chemin_fichier`/`sha256` dans les métadonnées de l'entretien.
- **Identifiants** : motifs `CASE_NNN/interview_NNN…` (uniques, stables, scopés au dossier).

### 5.5 Exemple JSON représentatif (anonymisé, tiré d'un export réel)

Extrait simplifié de `data/processed/g3_nlp_final/CASE_001/interview_001.json` (noms personnels déjà absents/anonymisés ; structure et valeurs réelles) :

```json
{
  "schema_version": "1.0",
  "groupe": "G3",
  "id_dossier": "CASE_001",
  "id_entretien": "CASE_001/interview_001",
  "entites": [
    {
      "id_entite": "CASE_001/interview_001#01:entity:3-15:date",
      "texte": "03 mars 2025",
      "type_entite": "DATE",
      "valeur_originale": "03 mars 2025",
      "valeur_normalisee": "2025-03-03",
      "statut_normalisation": "normalized",
      "debut": 3,
      "fin": 15,
      "debut_original": 214,
      "fin_original": 226,
      "id_passage": "CASE_001/interview_001#01"
    }
  ],
  "evenements": [
    {
      "id_evenement": "CASE_001/interview_001#01:event:99-107",
      "id_passage": "CASE_001/interview_001#01",
      "doublon_de": null,
      "action": "constater",
      "predicat": "constaté",
      "participants": [
        { "valeur_originale": "j'", "valeur_normalisee": "j'" }
      ],
      "lieux_cites": [],
      "dates_citees": [],
      "heures_citees": [
        {
          "valeur_originale": "07 h 42",
          "valeur_normalisee": "07:42",
          "statut_normalisation": "normalized",
          "approximative": false
        }
      ],
      "phrase": "À 07 h 42, j'ai personnellement constaté un élément lié à l'affaire : la victime a été vue vivante à 21 h 18 près du vestiaire.",
      "debut": 99,
      "fin": 107,
      "debut_original": 310,
      "fin_original": 318
    }
  ],
  "relations": [
    {
      "id_relation": "CASE_001/interview_001#01:event:99-107:relation:2",
      "id_evenement": "CASE_001/interview_001#01:event:99-107",
      "type_relation": "OCCURS_AT_TIME",
      "id_entite": "CASE_001/interview_001#01:entity:69-76:time",
      "valeur_cible": "07 h 42",
      "type_cible": "TIME",
      "id_passage": "CASE_001/interview_001#01",
      "debut_original": 280,
      "fin_original": 287
    }
  ],
  "validation": {
    "statut": "valide",
    "nombre_erreurs": 0,
    "traceabilite_verifiee": true
  }
}
```

> Note sur l'exemple : l'heure `21 h 18` figure dans la `phrase` mais n'est pas listée dans `heures_citees` de cet événement : elle appartient à une proposition subordonnée (autre prédicat), et G3 ne rattache que les contextes effectivement associés au prédicat `constater` (cf. G3.6 et §10). Le `07 h 42` préposé est rattaché.

---

## 6. Corrections G3.1 à G3.6

Chaque correction est décrite par : anomalie, cause technique, fichier(s), correction, comportement attendu, tests de non-régression. Les corrections G3.1–G3.3 ont été documentées dans `reports/finalisation_g3/G3_CORRECTION_G3_3.json` et `G3_TESTS_CIBLES_1_2_3.json` ; G3.4–G3.6 dans `G3_AUDIT_CIBLE_G3_4_5_6.json` et `G3_AUDIT_FINAL_CORRECTIONS.json`.

### G3.1 — Événements au passé avec auxiliaire « être »

- **Anomalie** : événements passés construits avec l'auxiliaire *être* (ex. *rentrer/sortir/aller/revenir/rester/enfuir* au passé composé avec *être*) mal extractés ; à l'inverse, des noms (ex. *palier* dans « voisin de palier ») et des états (ex. *Il était dans la cuisine*) étaient traités comme événements.
- **Cause** : `_is_event_verb` / la détection de prédicats ne rejettaient pas les noms-verbaux falsifiés et ne différenciaient pas correctement les constructions *être* (événement vs état copulatif).
- **Fichiers** : `src/nlp/extraction/event_extractor.py` (`_is_event_verb`, détection des participes/auxiliaires, `_is_non_eventive_participle`, constructions copuleuses).
- **Correction** : rejet de la lemma *palier* ; reconnaissance des verbes de déplacement avec *être* comme événements ; traitement des états copulatifs (*être + lieu/état*) comme **non-événements** (pas d'action).
- **Comportement attendu** : *rentrer/sortir/aller/revenir/rester/enfuir* (passé avec *être*) extraits ; *palier* non extrait ; *Il était dans la cuisine* → aucun événement (état).
- **Tests** : `tests/nlp/test_event_extractor.py`, `tests/nlp/test_g3_3_to_7.py` ; audit cible G3.1 : 8/8 phrases (`reports/finalisation_g3/G3_TESTS_CIBLES_1_2_3.json`).

### G3.2 — Extraction fiable des entités/participants dans les réponses

- **Anomalie** : des **objets** (l'horloge, un élément, un registre, « Mon rôle », « cet événement ») étaient typés `PERSON` et conservés comme participants ; les relations `PARTICIPANT_IN` non résolues étaient toutes typées `PERSON`.
- **Cause** : `_participants` ne filtrait pas les arguments non humains ; `relation_extractor` conservait toute mention non résolue comme `PERSON`.
- **Fichiers** : `src/nlp/extraction/event_extractor.py` (`_participants` via `_is_person_argument`), `src/nlp/extraction/relation_extractor.py`.
- **Correction** : `_is_person_argument` n'accepte que des pronoms personnels, noms humains ou noms propres en rôle argumental ; les lieux/dates/objets explicitement identifiés sont exclus. `extract_relations` ne conserve comme `PARTICIPANT_IN` que les mentions humaines et **type la cible par le type réel** de l'entité ; non résolu non humain ⇒ ignoré. Les passages `reponse` restent destinés à l'extraction (cohérence déclaration/réponse/question).
- **Comportement attendu** : aucun participant-objet ; `PARTICIPANT_IN` uniquement pour de vraies personnes ; pas de faux `PERSON` depuis des objets ; les réponses produisent les mêmes entités/événements que les déclarations pour le même contenu.
- **Tests** : `tests/nlp/test_relation_extractor.py`, `tests/nlp/test_event_extractor.py`, `tests/nlp/test_g3_3_to_7.py` ; audit cible G3.2 : 7/7 contextes.

### G3.3 — Distinction heures exactes et approximatives

- **Anomalie** : heures numériques 1–12 sans zéro de tête laissées non résolues alors qu'elles sont inequivoques en 24 h (*07 h 42*, *15 h*) ; les marqueurs d'approximation (*vers*, *environ*, *aux alentours de*) n'étaient pas distingués de l'exact.
- **Cause** : `normalize_time` n'appliquait pas de zéro de tête aux heures à deux chiffres commençant par `0` ; l'information d'approximation n'était pas propagée au résultat.
- **Fichiers** : `src/nlp/normalization/normalizer.py` (`normalize_time`), `src/nlp/extraction/ner_extractor.py` (`_TIME_RE`, `_time_match_is_valid`).
- **Correction** : les heures à deux chiffres avec zéro de tête (ou ≥ 13 h) sont normalisées en 24 h ; les heures 1–12 sans zéro de tête et sans période restent `unresolved` (ambiguïté matin/soir) ; le résultat expose `approximative: true` pour *vers/environ/aux alentours de*.
- **Comportement attendu** : *07 h 42* → `07:42` (exact) ; *15 h* → `15:00` ; *8 heures* (sans période) → `unresolved` ; *vers 20 h* → `20:00` avec `approximative: true`.
- **Tests** : `tests/nlp/test_normalizer.py`, `tests/nlp/test_g3_3_approximation.py` (14 tests), `tests/nlp/test_g3_5_dates_times.py` ; audit cible G3.3 : 8/8 expressions.

### G3.4 — Distinction PERSON / LOCATION

- **Anomalie** : un prénom seul en sujet était classé `LOCATION` (ex. *Fatima travaille à Casablanca* → *Fatima* en LOCATION).
- **Cause** : `_is_person_reference` ne reclassifiait pas un `PROPN` seul sujet (`nsubj`) comme personne ; un bug d'indentation plaçait le test `nsubj` hors de la boucle des tokens.
- **Fichiers** : `src/nlp/extraction/ner_extractor.py` (`_is_person_reference`).
- **Correction** : acceptation d'un `PROPN` seul en `nsubj`/`nsubj:pass` comme personne ; correction de l'indentation.
- **Comportement attendu** : *Fatima* → `PERSON`, *Casablanca* → `LOCATION` ; pas de faux lieu depuis *rencontré Karim* / *pris son téléphone*.
- **Tests** : `tests/nlp/test_g3_4_person_location.py` (6 tests).

### G3.5 — Reconnaissance des dates, heures et lieux

- **Anomalie** : *8 h du matin* tronquait *du matin* ; *décembre 2023* ne produisait pas d'entité `DATE` ; *quitte la gare* n'extrait pas *gare* comme `LOCATION`.
- **Cause** : groupe optionnel *du matin/soir* mal placé dans `_TIME_RE` (uniquement pour *heures* pas *h*) ; `_DATE_RE` exigeait un jour ; `_LOCATION_RE` exigeait une préposition (absente après un verbe de départ).
- **Fichiers** : `src/nlp/extraction/ner_extractor.py` (`_TIME_RE`, `_DATE_RE`, nouvelle regex `_DEPARTURE_LOCATION_RE`), `src/nlp/normalization/normalizer.py` (`normalize_date` : mois+année en `partial`, strip des articles *le/la/l'*).
- **Correction** : déplacement du groupe *du matin/soir* hors de l'alternance du motif temps ; ajout d'une alternative *mois + année* (statut `partial`, `AAAA-MM`, sans jour inventé) ; ajout d'une regex de lieu de départ (*quitte/parti/sorti* + type de lieu).
- **Comportement attendu** : *8 h du matin* → `08:00` ; *décembre 2023* → `2023-12` (`partial`) ; *quitte la gare* → *gare* = `LOCATION` (sans faux positif depuis *rencontré Karim*/*pris son téléphone*).
- **Tests** : `tests/nlp/test_g3_5_dates_times.py` (17 tests).

### G3.6 — Rattachement prudent des dates et heures aux événements

- **Anomalie** : un contexte temporel placé **avant** le premier prédicat (phrase à plusieurs événements) n'était rattaché à **aucun** événement ; le marqueur de contexte échouait en début de phrase.
- **Cause** : `_assign_contexts` sautait les entités préposées quand plusieurs prédicats existaient ; `_has_context_marker` échouait avec un préfixe vide.
- **Fichiers** : `src/nlp/extraction/event_extractor.py` (`_assign_contexts`, `_has_context_marker`).
- **Correction** : le rattachement des contextes préposés est traité **avant** le test de marqueur ; une entité préposée est rattachée au **premier** événement uniquement s'il n'existe pas de contexte temporel **concurrent du même type** préposé (règle prudente : on conserve l'incertitude plutôt que de deviner) ; le rattachement **ne se propage pas** aux événements suivants ; un seul événement ⇒ rattachement toujours effectif.
- **Comportement attendu** : *Vers 20 h, j'ai quitté la gare et j'ai vu Karim Benali* → *quitté* a `heures_citees = ["Vers 20 h"]`, *vu* a `[]`.
- **Tests** : `tests/nlp/test_g3_6_context_attachment.py` (5 tests).

---

## 7. Organisation des exports G3

Il existe plusieurs dossiers de sorties. **Ne pas les mélanger.** Le dossier officiel pour G5 est `data/processed/g3_nlp_final/`. `data/processed/g3_nlp_reference/` **n'existe pas** dans le workspace.

| Dossier | Nature | Version / origine | Contenu observé | Usage |
| :--- | :--- | :--- | :--- | :--- |
| `data/processed/g3_nlp/` | **Ancienne référence** (lecture seule) | Code antérieur (avant G3.1–G3.6) | 215 exports ; anomalies connues (événements bruités *palier/boulevard*, participants-objets typés PERSON, etc.) documentés dans `docs/G5/G5_AUDIT_G3.md` | Comparaison / référence d'audit ; **ne pas consommer pour G5** |
| `data/processed/g3_nlp_backup/` | **Sauvegarde** de l'ancienne référence | Snapshot de secours | 215 fichiers (niveau ancien) ; `_batch_report.json` partiel/périmé (3 entretiens) | Secours uniquement ; **pas une sortie officielle**, ne pas consommer |
| `data/processed/g3_nlp_final/` | **Sortie corrigée officielle** | Code actuel (post-G3.1–G3.6), régénéré d'un seul passage (sans `--skip-existing`) | 215 exports cohérents ; compteurs mesurés : **906 entités** (DATE 144, LOCATION 461, TIME 197, PERSON 104), **2 634 événements**, **1 372 relations** (PARTICIPANT_IN 965, OCCURS_AT_TIME 186, OCCURS_AT 169, OCCURS_ON 52) ; temps : 182 normalisés / 15 non résolus ; 2 dates partielles | **Source officielle pour G5** |

**Règle architecturale** : `data/processed/g3_nlp_final/` est la source NLP G3 officielle destinée à G5, après vérification de sa génération et de sa compatibilité. Les anciennes sorties ne doivent pas être mélangées avec les nouvelles. **Ne pas renommer, déplacer ni supprimer** les dossiers existants.

**Compteurs et cohérence** : les compteurs de la référence ancienne (documentés dans `G5_AUDIT_G3.md`, ex. ~2 701 événements / 3 547 relations / 584 entités, 3 188 `PARTICIPANT_IN` non liés) décrivent l'**ancienne** version ; les compteurs de `g3_nlp_final/` diffèrent (correction G3.2 réduit fortement les participants non résolus, G3.1 réduit les événements bruités). Les compteurs exacts de l'ancienne référence ne sont pas réutilisés tels quels pour G5 : G5 doit les re-mesurer sur `g3_nlp_final/`.

> Remarque : un comptage direct du dossier `g3_nlp/` présent dans le workspace peut différer de quelques événements par rapport aux chiffres du document d'audit G5 (snapshot périmé). Ce qui est fiable, c'est la **nature ancienne/buggée** de `g3_nlp/` et le fait que `g3_nlp_final/` est la version corrigée et homogène.

---

## 8. Intégration avec G5 — section prioritaire

### 8.1 Statut de l'intégration (à lire en premier)

**L'intégration G3 → G5 n'est pas validée de bout en bout dans le cadre de cette documentation.** G3 produit des exports finaux (`g3_nlp_final/`) et des tests unitaires verts, mais **aucun import Neo4j n'a été exécuté ni prouvé ici**. G5 doit exécuter ses propres contrôles (§8.5) avant tout import. Le contrat de données G5 (`docs/G5/G5_DATA_CONTRACT.md`, v1.1) et l'audit G5 (`docs/G5/G5_AUDIT_G3.md`) ont été rédigés contre **l'ancienne référence `data/processed/g3_nlp/`** et ses compteurs anciens ; ils doivent être **re-valorisés contre `g3_nlp_final/`** (ce n'est pas modifié par cette mission, qui est documentation seule).

### 8.2 Point d'entrée officiel pour G5

- **Chemin officiel** : `data/processed/g3_nlp_final/CASE_*/interview_*.json` (215 fichiers), plus `_batch_report.json` (informatif, pas un index à utiliser pour découvrir les fichiers — découvrir par le motif `CASE_*/interview_*.json`).
- **Condition d'entrée** (depuis le contrat G5) : `schema_version == "1.0"`, `groupe == "G3"`, `validation.statut == "valide"`, `validation.nombre_erreurs == 0`, `validation.traceabilite_verifiee == true`. Tout fichier non conforme est rejeté/quarantaine.
- **Ne pas utiliser simultanément** les anciennes sorties (`g3_nlp/`) et les sorties finales (`g3_nlp_final/`). Choisir `g3_nlp_final/`.

### 8.3 Rôle des objets G3 dans G5

| Objet G3 | Nœud G5 | Rôle |
| :--- | :--- | :--- |
| `metadonnees.personne` (déclarant) | `:Personne` | Déclarant de l'entretien (identifiant G3 fiable `CASE_NNN/PN`). |
| `metadonnees.dossier.personne_centrale` + entités `PERSON` validées | `:Personne` | Personne centrale du dossier et personnes mentionnées (scopées au dossier, **jamais** de fusion inter-dossiers). |
| entités `LOCATION` + `metadonnees.dossier.site`/`voie` | `:Lieu` | Lieux (site/voie de référence et lieux mentionnés), scopés au dossier. |
| `evenements[]` | `:Evenement` | Une occurrence événementielle par passage (pas de fusion automatique). |
| `evenements[].dates_citees[]` / `heures_citees[]` | propriétés temporelles de `:Evenement` | Date/heure de l'événement (originale + normalisée + précision/statut/approximativité). |
| `relations[]` (`PARTICIPANT_IN`, `OCCURS_AT`) | arêtes `:Eveniment`→`:Personne` / `:Evenement`→`:Lieu` | Relations soutenues par les données (uniquement si liées à une entité validée et passage non doublon). |
| `source.passages[]` + `validation` | `:Passage` (et provenance) | Texte segmenté, offsets, chaînage Q/R, doublons (`#05`), provenance. |
| Identifiants G3 (`id_dossier`, `id_entretien`, `id_passage`, `id_entite`, `id_evenement`, `id_relation`) | clés / correspondance | Correspondance et idempotence (`MERGE`) ; IDs scopés au dossier. |

G5 doit **consommer les entités/événements/relations déjà typés par G3** ; il ne doit pas ré-extraire le texte. Les dérivations **polarité** et **qualité** (négation, bruit, métadiscours) sont faites par G5 (contrat), pas par G3.

### 8.4 Identifiants et correspondance

- G3 expose des IDs stables et uniques : `id_dossier`, `id_entretien`, `id_passage`, `id_entite`, `id_evenement`, `id_relation` (motifs décrits en §2.3/§5.4).
- G5 construit ses IDs propres (cf. contrat G5 §5, stratégie `slug`, scopés au dossier) en **référencant** les IDs G3 (`id_entite_g3`, `id_evenement_g3`, `id_relation_g3`) pour la traçabilité et l'idempotence.
- **Anti-fusion** : les personnes restent scopées au dossier (homonymes inter-dossiers fréquents : témoins et `personne_centrale` répétés) ; pas de fusion par nom global.

### 8.5 Contrôles nécessaires avant import Neo4j

1. **Validation des 215 JSON** : parser, schéma (`schema_version`, `groupe`, `validation.statut=valide`, `nombre_erreurs=0`, `traceabilite_verifiee=true`), listes de type correct.
2. **Compatibilité des champs avec le contrat G5** : mapper `entites[]/evenements[]/relations[]/metadonnees[]/source.passages[]` vers le schéma cible ; vérifier les types (chaînes, scalaires, tableaux) et l'absence d'objets imbriqués non projetables en Neo4j.
3. **Vérification des identifiants** : unicité, non-nullité des clés, cohérence `id_dossier`/`id_entretien`/`id_passage`, correspondance entité/événement/relation.
4. **Vérification des relations** : `id_evenement` existant, `id_entite` (si non null) existant et de bon type, passage cohérent, pas de `PARTICIPANT_IN` non lié vers un nœud `Personne`.
5. **Conservation des dates et heures** : conserver valeur originale + normalisée + statut + approximativité ; **pas d'invention d'année** pour les dates partielles ; pas de `LocalDate` sur une date partielle ; heures `HH:MM`.
6. **Conservation de la provenance** : `id_passage`, offsets, `chemin_fichier`/`sha256`, et (pour G5) la construction des arêtes de provenance.
7. **Exclusion des doublons** : ne pas générer de relations métier depuis le passage `#05` (`doublon_de`), ou le marquer explicitement.
8. **Re-mesure des compteurs sur `g3_nlp_final/`** : les volumes (entités/événements/relations, participants liés/non liés, négations) doivent être re-calculés sur la sortie finale et non repris du contrat rédigé sur l'ancienne référence.

> **Ne pas affirmer** qu'une intégration est « entièrement validée » sans preuve issue du code et des tests. À ce jour, seule la production et la validité des exports G3 (`g3_nlp_final/`, 215/215, 0 échec) est vérifiée ; l'ingestion Neo4j et la compatibilité G5 restent à démontrer par G5.

---

## 9. Tests et validation

### 9.1 Résultats connus

- **Suite NLP complète** : `python -m pytest tests/nlp -q` → **187 collected / 187 passés / 0 échoué** (vérifié le 2026-12-29).
- **Répartition par fichier** (collecte pytest) :

| Fichier | Tests |
| :--- | ---: |
| `test_ner_extractor.py` | 52 |
| `test_batch.py` | 20 |
| `test_g3_3_to_7.py` | 25 |
| `test_event_extractor.py` | 18 |
| `test_g3_3_approximation.py` | 14 |
| `test_g3_5_dates_times.py` | 17 |
| `test_interview_export.py` | 6 |
| `test_g3_4_person_location.py` | 6 |
| `test_normalizer.py` | 11 |
| `test_json_exporter.py` | 3 |
| `test_relation_extractor.py` | 5 |
| `test_traceability_validator.py` | 5 |
| `test_g3_6_context_attachment.py` | 5 |
| **Total** | **187** |

Les fichiers de régression dédiés G3.3–G3.6 (`test_g3_3_approximation.py`, `test_g3_4_person_location.py`, `test_g3_5_dates_times.py`, `test_g3_6_context_attachment.py`) totalisent 42 tests ; `test_g3_3_to_7.py` (25) couvre les comportements généraux G3.3–G3.7. (À l'étape G3.3, la suite complète comptait 159 tests ; l'ajout de G3.4–G3.6 — 28 tests — l'a portée à 187.)

- **Audits ciblés** (hors pytest) :
  - `G3_TESTS_CIBLES_1_2_3.json` : audit G3.1/G3.2/G3.3 sur des phrases/contexts ciblés (G3.1 8/8, G3.2 7/7, G3.3 8/8 — statuts `RESOLU`).
  - `G3_CORRECTION_G3_3.json` : correction G3.3 (14 tests unitaires, suite 159/159 à ce moment).
  - `G3_AUDIT_CIBLE_G3_4_5_6.json` : audit G3.4/G3.5/G3.6.
  - `G3_AUDIT_FINAL_CORRECTIONS.json` : corrections finales G3.1–G3.6, statut `G3_1_2_3_4_5_6_RESOLUS`.
  - `G3_FINAL_AUDIT.json` : audit final G3, statut `G3_TERMINÉ_PRÊT_POUR_G5`.

### 9.2 Tests unitaires NLP vs validation réelle d'intégration G3 → G5

- Les **187 tests** couvrent la logique G3 (extraction, normalisation, relations, batch, export, traçabilité) sur cas unitaires/synthétiques et quelques exports réels. Ils **ne valident pas** l'ingestion Neo4j ni la compatibilité G5.
- La **validation réelle G3 → G5** (import dans Neo4j, contrôles §8.5, re-mesure des compteurs) est **une étape G5 distincte**, non exécutée ici.

---

## 10. Limites connues

Ces limites sont souvent des **choix de prudence**, pas des bugs ; elles sont documentées pour G5 afin d'éviter toute interprétation incorrecte.

| Limite | Comportement | Raison | Impact éventuel sur G5 |
| :--- | :--- | :--- | :--- |
| Heures ambiguës sans période | Heures 1–12 sans zéro de tête et sans *matin/soir* restent `unresolved` (ex. *8 heures*, *11 h*). | Ambiguïté matin/soir non levée ; ne pas inventer. | G5 doit traiter `unresolved` comme incertitude, pas comme heure certaine. |
| Dates relatives non reconnues | « le lundi matin » / certaines expressions relatives ne sont pas converties ; relatives sans `reference_date` → `unresolved`/`relative`. | Pas de date de référence dans G3 ; couverture regex limitée. | Conserver le texte / marquer inconnu ; pas de date absolue inventée. |
| Approximation stockée en normalisation, pas dans l'objet `Event` en mémoire | L'objet `Event` en mémoire porte `heures_citees`/`dates_citees` en textes bruts ; le flag `approximative` est ajouté lors de la normalisation (JSON exporté). | Architecture : normalisation au moment de l'export. | G5 lit le JSON (flag présent) ; si un consommateur utilise les objets en mémoire, il doit re-dériver/relire le texte. |
| Noms communs humains non extraits comme `PERSON` | Un nom commun humain seul (ex. *chauffeur*, *témoin* sans contexte nominatif propre) ne produit pas d'entité `PERSON`. | Règle de prudence : ne pas créer d'entité pour chaque mot inconnu. | Les personnes doivent venir des noms propres/déclarants/métadonnées ; ne pas surinterpréter les communs. |
| Rattachement temporel non effectué en cas de contextes concurrents ambigus | Plusieurs contextes du même type préposés ⇒ aucun rattachement (incertitude conservée). | Règle prudente G3.6 (ne pas deviner). | G5 voit des événements sans contexte rattaché ; ne pas reconstituer une date/heure par devinette. |

**Précisions complémentaires (hors périmètre « bug G3 »)** :

- `date_entretien` est `null` partout : c'est une **limite amont G2/G3** (non fournie), pas un défaut d'extraction G3. G5 la modélise `inconnue` sans fallback.
- G3 ne fournit **ni polarité ni statut de qualité** : ce sont des dérivations G5 (contrat). G5 doit les calculer à partir de `evenements[].phrase` / offsets.
- Les événements peuvent être bruités/métadiscursifs (*palier*, *boulevard*, verbes de cadrage) : G3 les conserve pour audit (après les corrections G3.1/G3.2, les cas les plus flagrants sont éliminés) ; G5 applique son filtrage de qualité.

---

## 11. Commandes d'utilisation

Prérequis : Python 3.11, modèle spaCy français installé (`python -m spacy download fr_core_news_sm`), base G2 présente (`data/db/app.sqlite`). Toutes les commandes sont fournies pour **CMD Windows**.

### 11.1 Lancer les tests NLP

```bat
cd C:\Projects\TestiLens
python -m pytest tests/nlp -q
```

### 11.2 Régénérer les exports finaux (G3)

```bat
cd C:\Projects\TestiLens
python scripts\run_g3_batch.py --output-dir data\processed\g3_nlp_final
```

- **Sans `--skip-existing`** pour une régénération complète (évite les fichiers obsolètes/mélangés). Utiliser `--skip-existing` uniquement pour la reprise sur des exports déjà valides.
- Variantes : `--dossier CASE_025` (un dossier), `--limit 5` (essai rapide), `--model <nom>` (autre modèle).
- Le script écrit `<output-dir>\_batch_report.json` et renvoie le code 0 si tout réussit, 1 sinon.

### 11.3 Vérifier les JSON (validation rapide)

```bat
cd C:\Projects\TestiLens
python -c "import json,glob,sys; fs=[p for p in glob.glob('data/processed/g3_nlp_final/CASE_*/interview_*.json')]; bad=[p for p in fs if (lambda d: d.get('validation',{}).get('statut')!='valide' or d.get('validation',{}).get('nombre_erreurs')!=0 or d.get('schema_version')!='1.0' or d.get('groupe')!='G3')(json.load(open(p,encoding='utf-8')))]; print('files',len(fs),'invalid',len(bad)); sys.exit(1 if bad else 0)"
```

(Le batch écrit déjà `_batch_report.json` ; on peut aussi l'inspecter : `total`/`exported`/`skipped`/`failures`.)

### 11.4 Lancer le batch G3 (défaut = ancien dossier)

```bat
cd C:\Projects\TestiLens
python scripts\run_g3_batch.py
```

Par défaut, le batch écrit dans `data/processed/g3_nlp/` (ancienne référence). Pour écrire dans le dossier final, utiliser explicitement `--output-dir data\processed\g3_nlp_final` (cf. §11.2).

### 11.5 Précautions avant toute régénération

- **Sauvegarder** `data/processed/g3_nlp_final/` avant une régénération complète (copie de secours).
- Ne **pas** régénérer `data/processed/g3_nlp/` (référence ancienne à préserver) ni les dossiers G1/G2/G4/G5/G6.
- Ne **pas** utiliser `--skip-existing` pour une régénération complète visant à harmoniser les versions.
- Vérifier que `fr_core_news_sm` est chargé et que la base G2 est accessible ; un échec par entretien est isolé (journalisé dans `failures`) et n'arrête pas le batch.
- Ne pas modifier les tests, contrats ni exports pendant cette mission de documentation.

---

## 12. État final et recommandations

### 12.1 État du module G3

- **Statut** : **G3 terminé et prêt pour G5** (`G3_TERMINÉ_PRÊT_POUR_G5`), avec les limites documentées en §10.
- **Corrections G3.1–G3.6** : terminées et couvertes par des tests (§6).
- **Tests** : suite NLP complète **187/187 passés, 0 échoué** (§9).
- **Sortie officielle** : `data/processed/g3_nlp_final/` — 215 exports cohérents (906 entités / 2 634 événements / 1 372 relations), batch sans échec, JSON valides.
- **Anciennes sorties** : `g3_nlp/` (référence, lecture seule) et `g3_nlp_backup/` (sauvegarde) — **non** utilisées par G5.

### 12.2 Rôle de `g3_nlp_final/`

C'est **la source NLP G3 officielle** pour G5 : à scanner par `CASE_*/interview_*.json`, à valider (§8.5) puis à consommer pour construire le graphe (Personne/Lieu/Evenement/Passage/Dossier, relations, temporalités, provenance). Les anciennes sorties ne doivent pas être mélangées.

### 12.3 Vérifications encore nécessaires avant consommation par G5

1. **Basculer G5 sur `g3_nlp_final/`** et **re-valider le contrat/audit G5** (les documents G5 actuels citent encore `g3_nlp/` et les compteurs anciens) — mettre à jour la source et les compteurs (hors périmètre de cette mission de documentation).
2. **Exécuter les contrôles pré-import** (§8.5) : validation 215 JSON, compatibilité des champs, IDs, relations, conservation dates/heures/provenance, exclusion des doublons.
3. **Re-mesurer les compteurs** sur la sortie finale (entités/événements/relations, participants liés/non liés, négations) et confronter au contrat.
4. **Démontrer l'import Neo4j** et l'absence d'erreurs de intégrité référentielle (preuve d'intégration non encore fournie).
5. **Confirmer les choix G5 restants** (polarité/qualité, traitement des `PARTICIPANT_IN` non liés, stratégie d'identifiants scopés, `date_entretien` inconnue, statut des événements bruités) — tels que listés dans le contrat/audit G5.
6. **Dépendances** : noter que `pydantic` est présent dans l'environnement mais absent de `requirements.txt` (point du contrat G5, à traiter côté G5).

### 12.4 Recommandations

- Traiter `g3_nlp_final/` comme **artefact versionné et reproductible** : toute régénération doit être complète (sans `--skip-existing`) puis re-validée.
- Conserver `g3_nlp/` et `g3_nlp_backup/` en **lecture seule** pour l'audit/comparaison, sans les consommer.
- Documenter dans G5 la **provenance** (IDs G3 + offsets) et le **caractère non fusionné** des personnes/événements (anti-fusion inter-dossiers).
- Réviser ce README à chaque correction majeure de G3 ou changement de contrat G5.

---

## Annexe — Fichiers consultés pour cette documentation

- Code : `src/nlp/{main,batch}.py`, `src/nlp/data_loader/interview_loader.py`, `src/nlp/preprocessing/text_preprocessor.py`, `src/nlp/normalization/normalizer.py`, `src/nlp/extraction/{ner,event,relation}_extractor.py`, `src/nlp/validation/traceability_validator.py`, `src/nlp/export/json_exporter.py`, `scripts/run_g3_batch.py`.
- Tests : `tests/nlp/` (fichiers et collection : 187 tests).
- Exports : `data/processed/g3_nlp_final/` (compteurs mesurés), `data/processed/g3_nlp/` et `data/processed/g3_nlp_backup/` (références anciennes).
- Documents : `docs/G5/G5_DATA_CONTRACT.md`, `docs/G5/G5_AUDIT_G3.md`, `README_G5.md`, `reports/finalisation_g3/G3_CORRECTION_G3_3.json`, `G3_TESTS_CIBLES_1_2_3.json`, `G3_AUDIT_CIBLE_G3_4_5_6.json`, `G3_AUDIT_FINAL_CORRECTIONS.json`, `G3_FINAL_AUDIT.json`.

### Informations vérifiées

- Structure du code et ordre du pipeline (lecture des fichiers sources).
- `g3_nlp_final/` : 215 fichiers, 906 entités (DATE 144 / LOCATION 461 / TIME 197 / PERSON 104), 2 634 événements, 1 372 relations (PARTICIPANT_IN 965 / OCCURS_AT_TIME 186 / OCCURS_AT 169 / OCCURS_ON 52) ; temps 182 normalisés / 15 non résolus ; 2 dates partielles ; batch 215 exportés / 0 échec.
- Suite `tests/nlp` : 187 collectés / 187 passés / 0 échoué (répartition par fichier ci-dessus).
- Rapports G3.1–G3.6 : statuts `RESOLU` / `G3_1_2_3_4_5_6_RESOLUS` / `G3_TERMINÉ_PRÊT_POUR_G5`.
- Contrat/audit G5 : rédigés contre l'ancienne référence `g3_nlp/` (compteurs et hypothèses anciens), avec points ouverts (polarité/qualité, `date_entretien` null, `pydantic` absent de `requirements.txt`).

### Informations à confirmer (hors périmètre de la documentation)

- **Intégration G3 → G5 de bout en bout** (import Neo4j) : non exécutée/non prouvée ici.
- **Mise à jour du contrat/audit G5** vers `g3_nlp_final/` et les nouveaux compteurs : à faire par G5 (ce n'est pas modifié ici).
- **Compteurs anciens précis** de `g3_nlp/` : le snapshot du workspace et les chiffres du document d'audit G5 peuvent différer légèrement ; re-mesure facultative si exactitude exigée.
