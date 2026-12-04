**RAG adaptatif + graphe temporel — G2 : Stockage et ingestion des déclarations**  
Étapes réalisées : **1 lecture PDF · 2 analyse de la structure · 3 découpage en passages · 4 stockage**.  
   
 Étapes à venir : validation/audit (6), chargeur complet avec contrôles (7), tests étendus et contrat de données (8), API (9).  
**Installation**  
```  
python -m venv .venv && source .venv/bin/activate      # Windows : .venv\Scripts\activate  
 pip install -r requirements.txt  
   
```  
Placer le corpus dans `data/raw/INVESTIGATION_DATASET/01_SCENARIOS_ET_ENTRETIENS` (ou définir `RAG_DATASET_DIR`).  
**Utilisation**  
```  
python scripts/load_dataset.py --reset     # construit data/db/app.sqlite  
 python -m pytest tests -q                  # 13 tests  
   
```  
Résultat attendu : `dossiers 60 · documents_scenario 60 · personnes 215 · entretiens 215 · passages 1505`.  
**Structure**  
```  
rag-recits/  
 ├── data/  
 │   ├── raw/INVESTIGATION_DATASET/   # corpus G1 (lecture seule, jamais modifié)  
 │   └── db/                          # base SQLite générée (non versionnée)  
 ├── src/ingestion/  
 │   ├── config.py             # chemins, URL de base, taille max  
 │   ├── pdf_reader.py         # ÉTAPE 1  PDF -> texte brut + SHA-256  
 │   ├── text_utils.py         # positions (Span), lignes, normalisation d'espaces  
 │   ├── interview_parser.py   # ÉTAPE 2  entretien -> nom, rôle, déclaration, Q/R (positions)  
 │   ├── scenario_parser.py    # ÉTAPE 2  scenario.pdf -> métadonnées du dossier  
 │   ├── segmenter.py          # ÉTAPE 3  entretien -> passages sources  
 │   ├── models.py             # ÉTAPE 4  tables SQLAlchemy  
 │   ├── db.py                 # moteur et sessions  
 │   └── repository.py         # ÉTAPE 4  seul point d'accès à la base (filtré par id_dossier)  
 ├── scripts/load_dataset.py   # chargement du corpus  
 ├── tests/test_steps_1_4.py  
 ├── requirements.txt  
 └── .gitignore  
   
```  
**Conventions d'identifiants (livrable §9.1)**  
  
|  |  |  |  
| - | - | - |  
| **Objet** |  **Format** |  **Exemple** |  
| Dossier |  `CASE_xxx` |  `CASE_001` |  
| Personne |  `<dossier>/P<n>` |  `CASE_001/P1` |  
| Entretien |  `<dossier>/<code>` |  `CASE_001/interview_001` |  
| Passage |  `<entretien>#<ordre>` |  `CASE_001/interview_001#03` |  
  
   
`interview_001` n'est unique que dans un dossier, d'où l'identifiant composé.  
   
 Une personne est identifiée par `(id_dossier, nom)` : un même nom dans deux dossiers = deux personnes.  
**Passages sources (par entretien : 7)**  
Déclaration (1) + 3 questions + 3 réponses. `debut`/`fin` sont des positions dans `transcription_originale`  
   
 (jamais modifiée, RG05). `texte` a les espaces normalisés (« 07\nh 42 » -> « 07 h 42 »).  
   
 La réponse à « Qu'avez-vous constaté personnellement ? » est identique à la Déclaration dans les 215  
   
 entretiens : elle est conservée mais marquée `doublon_de`, pour ne pas compter deux fois le même fait.  
**Points laissés ouverts**  
- **Date d'entretien** : colonnes `date_entretien` / `date_entretien_source` nullables (aucune date dans le corpus).  
- **Entretiens supplémentaires** : une même personne peut avoir plusieurs entretiens (`numero_session`, RG04) ;  
   
 il suffit d'ajouter un PDF avec un nouveau code `interview_xxx`.  
- **scenario.pdf** : stocké comme document de dossier, `indexable = False` par défaut (il reprend la chronologie  
   
 et les éléments de la vérité terrain).  
- **Vérité terrain** : `00_REFERENCE_JSON` n'est jamais lu par le code d'ingestion (réservé à G10).  
