# Contrat de données G2 vers G3

## Sortie G3

```json
{
  "id_dossier": "CASE_001",
  "id_entretien": "CASE_001/interview_001",
  "personne": "Nom fictif",
  "date_entretien": null,
  "transcription_originale": "texte extrait sans modification",
  "passages": [
    {
      "id_passage": "CASE_001/interview_001#01",
      "section": "declaration",
      "texte": "texte normalisé",
      "debut": 0,
      "fin": 100
    }
  ]
}
```

## Garanties

- `id_dossier` porte l'isolation du dossier (RG06).
- `id_entretien` utilise le format `<id_dossier>/<code_entretien>`.
- `personne` vient de l'identité déclarée par le PDF et reste fictive dans le corpus.
- `date_entretien` est nullable; le corpus ne fournit pas de date d'entretien.
- `transcription_originale` est l'extrait PDF conservé tel quel (RG05).
- Chaque `passage.texte` est normalisé pour les espaces, tandis que `debut`/`fin` indexent toujours `transcription_originale`.
- La sortie ne lit jamais `00_REFERENCE_JSON` (vérité terrain réservée à G10).
- Les `passage` sont ordonnés par leur identifiant numérique.

## Accès

Toutes les lectures passent par le dépôt G2 avec `id_dossier`; un objet d'un autre dossier est refusé.
