# Dossier `data/`

| Dossier | Contenu | Produit par | Modifiable ? |
|---|---|---|---|
| `raw/_archives/` | archives `.zip` Kaggle + métadonnées JSON (licence, auteurs) | `scripts/download_data.py` | non |
| `raw/sroie/SROIE2019/{train,test}/{img,box,entities}` | tickets SROIE : image, transcription, annotations | extraction de l'archive | **jamais** |
| `raw/invoice_images/batch_*/...` | factures (images + 3 CSV d'annotations dans `batch_1`) | extraction de l'archive | **jamais** |
| `processed/corpus.jsonl` | 1 document par ligne : texte de référence, boîtes, split, références | `scripts/prepare_corpus.py` | régénérable |
| `processed/ocr_<config>.jsonl` | texte OCR Tesseract (+ boîtes, confiance) — cache | `scripts/run_ocr.py` | régénérable |
| `annotations/references.json` | vérité terrain des 5 champs `{value, status, source}` | `scripts/prepare_corpus.py` | régénérable |
| `annotations/human_annotations_TODO.csv` | lot à annoter à la main (suggestions ≠ vérité) | `scripts/prepare_annotations.py` | à remplir |
| `splits/splits.json` | affectation dev / validation / test (graine 42) | `scripts/prepare_corpus.py` | régénérable |

## Récupérer les données
```bash
python -m scripts.download_data   # téléchargement anonyme, sinon API Kaggle, sinon manuel
```
Volume : ~2,1 Go d'archives, ~3,3 Go une fois extraites. Les données brutes ne
sont pas incluses dans le dépôt (taille + licences) : on les
retélécharge avec le script.

## Statuts d'annotation
`present` (valeur annotée) · `absent` (champ réellement absent du document) ·
`not_annotated` (le dataset ne fournit pas ce champ : **exclu** de l'évaluation) ·
`illegible` (annotation non interprétable) · `ambiguous` (ex. HT non dérivable).
