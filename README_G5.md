# G5 : graphe de connaissances temporel

G5 transforme les JSON de G3 (`data/processed/g3_nlp/`) en un graphe Neo4j : dossiers,
personnes, entretiens, passages, événements et lieux, reliés par des relations dont on peut
toujours retrouver l'entretien source.

Le graphe structure ce que les témoins **déclarent**. Il ne prouve ni la vérité d'un
témoignage, ni un mensonge, ni une culpabilité.

- Étapes 0 à 5 (schémas, nœuds, temporalités, modèle de provenance) : Rania
- Étapes 6 à 11 (Neo4j, chargement, relations, contrôles, exécution) : Mohammed

## 1. Prérequis

- Python 3.12 et les dépendances : `pip install -r requirements.txt`
- Un serveur Neo4j **5.7 ou plus** (Community suffit). Mode retenu : serveur local.
  Neo4j 5.26 LTS fonctionne avec Java 17 ou 21.

## 2. Configuration

Copier `.env.example` en `.env`, puis le compléter. `.env` est ignoré par Git : ne jamais
mettre de mot de passe ailleurs.

| Variable | Exemple |
|---|---|
| `NEO4J_URI` | `bolt://localhost:7687` |
| `NEO4J_USERNAME` | `neo4j` |
| `NEO4J_PASSWORD` | à définir |
| `NEO4J_DATABASE` | `neo4j` (valeur par défaut) |

## 3. Lancement

```bash
python scripts/build_graph.py --dry-run                            # construit sans Neo4j
python scripts/build_graph.py --entretien CASE_001/interview_001   # 1. un entretien
python scripts/build_graph.py --limite 10                          # 2. un petit lot varié
python scripts/build_graph.py --rapport rapport_g5.json            # 3. les 215 entretiens
python scripts/inspect_graph.py                                    # volumes et contrôles
python scripts/inspect_graph.py --dossier CASE_001                 # contenu d'un dossier
python scripts/inspect_graph.py --relation "<id_relation_g5>"      # texte source d'une relation
```

- Relancer ne crée pas de doublons : chaque nœud et chaque relation a un identifiant stable.
- Chaque dossier est écrit dans une seule transaction.
- Un fichier invalide est signalé et écarté ; les autres sont chargés et le script finit en code 1.
- `--reset` efface les nœuds créés par G5 (propriété `graphe = "TestiLens-G5"`) avant de recharger.
  À utiliser quand les JSON G3 ont changé, sinon les anciens éléments restent dans la base.

## 4. Modèle

| Nœud | Identifiant |
|---|---|
| `Dossier` | `id_dossier` |
| `Personne` | `id_personne_g5` |
| `Entretien` | `id_entretien` |
| `Passage` | `id_passage` |
| `Evenement` | `id_evenement` |
| `Lieu` | `id_lieu_g5` |

| Relation | Sens |
|---|---|
| `CONTIENT_ENTRETIEN` | Dossier → Entretien |
| `A_LIEU_REFERENCE` | Dossier → Lieu |
| `A_PERSONNE_CENTRALE` | Dossier → Personne |
| `A_DECLARANT` | Entretien → Personne |
| `CONTIENT_PASSAGE` | Entretien → Passage |
| `REPOND_A`, `DOUBLON_DE` | Passage → Passage |
| `CITE_EVENEMENT` | Passage → Evenement |
| `MENTIONNE_PERSONNE`, `MENTIONNE_LIEU` | Passage → Personne / Lieu |
| `IMPLIQUE_PERSONNE` | Evenement → Personne |
| `A_LIEU` | Evenement → Lieu |

**Provenance.** Les cinq dernières relations du tableau (déclaratives) portent `id_entretien`,
`id_passage`, les positions dans la transcription (`debut_original`, `fin_original`) et dans le
passage (`debut_passage`, `fin_passage`), et les identifiants G3. Plusieurs passages
justificatifs donnent plusieurs arêtes. Les relations issues des métadonnées
(`CONTIENT_ENTRETIEN`, `A_LIEU_REFERENCE`, `A_PERSONNE_CENTRALE`, `A_DECLARANT`) n'ont pas de
passage : elles portent l'entretien dont viennent les métadonnées.

**Temporalités.** La date de l'entretien (`Entretien.date_entretien_*`), la date des faits
(`Dossier.date_faits_*`) et les dates citées (`Evenement.dates_citees_*`, `heures_citees_*`)
sont séparées. Neo4j n'accepte pas les objets imbriqués : les dates citées sont donc des listes
parallèles (`dates_citees_originales[i]` va avec `dates_citees_normalisees[i]`), où `""` signifie
« inconnu ». Une date sans année reste `--MM-JJ`.

## 5. Volumes construits (215 entretiens)

| Nœuds | | Relations | |
|---|---:|---|---:|
| Dossier | 60 | CONTIENT_ENTRETIEN | 215 |
| Personne | 281 | A_LIEU_REFERENCE | 120 |
| Entretien | 215 | A_PERSONNE_CENTRALE | 60 |
| Passage | 1505 | A_DECLARANT | 215 |
| Evenement | 2701 | CONTIENT_PASSAGE | 1505 |
| Lieu | 165 | REPOND_A | 645 |
| | | DOUBLON_DE | 215 |
| | | CITE_EVENEMENT | 2701 |
| | | MENTIONNE_PERSONNE | 88 |
| | | MENTIONNE_LIEU | 220 |
| | | A_LIEU | 121 |
| | | IMPLIQUE_PERSONNE | 53 |

Éléments ignorés :

- 3188 participants sans entité G3 (« je », « on », « la victime »...) : les relier demanderait
  de deviner qui ils désignent. Le texte reste dans `Evenement.participants_bruts`.
- 6 faux lieux (« Jade », « El Mansouri ») : ce sont des fragments du nom de la personne centrale.

Exécution vérifiée sur Neo4j Community 5.26.20 : 1 entretien, puis 10, puis les 215. Les
volumes lus dans la base sont ceux du tableau, tous les contrôles donnent 0, et un second
chargement complet laisse les volumes identiques.

## 6. Contrôles

`build_graph.py` et `inspect_graph.py` exécutent les requêtes de `src/graph/queries.py`. Chaque
contrôle doit donner 0 : identifiants manquants, extrémités invalides, provenance absente,
positions hors du passage, justification par un doublon, mélange de dossiers, événements isolés,
temporalités mélangées ou sans source.

Exemple dans Neo4j Browser, les événements d'un dossier avec leur phrase source :

```cypher
MATCH (p:Passage)-[r:CITE_EVENEMENT]->(e:Evenement)-[:A_LIEU]->(l:Lieu)
WHERE e.id_dossier = 'CASE_001'
RETURN e.action, e.phrase, l.nom, r.id_passage, r.debut_original, r.fin_original
```

## 7. Tests

```bash
python -m pytest tests/graph -q
```

`tests/graph/test_neo4j_reel.py` vérifie le chargement sur un vrai serveur. Il est ignoré sans
`NEO4J_TEST_URI` (et `NEO4J_TEST_PASSWORD`), et refuse une base non vide.

## 8. Limites connues

- G3 ne fournit aucune date d'entretien : `date_entretien_statut` vaut toujours `inconnue`.
- Peu d'événements sont reliés à une personne (53), car G3 identifie rarement les participants.
- Les personnes ne sont jamais fusionnées par ressemblance de nom : une personne citée dans
  plusieurs passages peut avoir plusieurs nœuds, sauf la personne centrale et le déclarant.
- Environ la moitié des événements G3 sont métadiscursifs (« je peux situer »...). Ils sont
  conservés ; filtrer sur `statut_qualite = 'pertinent'` pour l'analyse.
- La polarité vient d'une règle lexicale : elle est indicative.
