# Extraction automatique d'informations depuis des factures

Système **OCR + TALN** qui extrait cinq champs d'un ticket ou d'une facture — **fournisseur, date, numéro, montant HT, montant TTC** — et justifie chaque valeur par la ligne du document dont elle provient.

L'approche est **hybride et explicable**, sans modèle entraîné ni API externe : tout tourne en local, sur CPU.
- **Expressions régulières :** détection de tous les candidats (dates, montants, références).
- **Distance de Levenshtein :** reconnaissance des libellés mal lus par l'OCR (« TOTAI » → « TOTAL »).
- **Score de contexte :** choix de la bonne valeur à partir de la position, des rangées visuelles, des colonnes de tableau et des libellés à éviter.
- **Validation financière :** contrôle HT + TVA ≈ TTC.

![Analyse guidée dans l'application Streamlit](assets/app_analyse.png)

## Résultats (jeu de test, micro-F1)

| Condition | A — regex | B — regex + Levenshtein | C — hybride |
|---|---:|---:|---:|
| Tickets réels SROIE (347), transcription | 68,3 % | 68,3 % | **85,7 %** |
| Factures (211), transcription | 32,1 % | 32,1 % | **97,9 %** |
| Tickets réels SROIE, OCR Tesseract | 47,3 % | 46,9 % | **61,2 %** |
| Factures, OCR Tesseract | 39,1 % | 39,1 % | **98,8 %** |

- **Champs évalués :** 3 sur SROIE (fournisseur, date, TTC ; numéro et HT n'y sont pas annotés et sont **exclus**, pas comptés à zéro) et 5 sur les factures.
- **Factures :** il s'agit d'un corpus synthétique à gabarit unique ; ces scores ne représentent pas des factures réelles variées.
- **OCR :** sur les tickets SROIE de test, CER 18,25 %, WER 39,97 %, environ 1,3 s par ticket.
- **Ablations (C, test) :** sans Levenshtein, 61,2 → 57,9 % (SROIE OCR) ; sans reconstruction des rangées, 98,8 → 72,5 % (factures OCR).
- **Analyse d'erreurs :** sur SROIE OCR, environ 2/3 des erreurs sont attribuées à l'OCR (heuristique de comparaison avec la transcription).

Tableaux complets : `results/tables/` · figures : `results/figures/`.

## Données

Deux datasets publics Kaggle (non inclus dans le dépôt) :
- [SROIE Dataset v2](https://www.kaggle.com/datasets/urbikn/sroie-datasetv2) : 973 tickets réels.
- [High Quality Invoice Images for OCR](https://www.kaggle.com/datasets/osamahosamabdellatif/high-quality-invoice-images-for-ocr) : 1 413 factures annotées retenues.

**Protocole :** découpages dev / validation / test fixés avec la graine 42 (`data/splits/splits.json`). Les règles et le seuil de Levenshtein (0,80) ont été réglés uniquement sur le dev ; le test n'a servi qu'à la mesure finale.

## Installation

Testé avec Python 3.14 sous Ubuntu (WSL).

```bash
sudo apt install tesseract-ocr tesseract-ocr-eng      # moteur OCR
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m pytest tests/                               # tests unitaires
```

## Utilisation

```bash
# Application web (http://localhost:8501)
python -m streamlit run app.py

# Ligne de commande
python main.py --input facture.jpg --method hybrid --json-out resultat.json
python main.py --text "TOTAL TTC : 12,50 EUR"
```

Un exemple de sortie JSON (valeurs, preuves, scores, alternatives) se trouve dans `examples/resultat_exemple.json`.

**Reproduire les expériences :**

```bash
python -m scripts.download_data      # datasets Kaggle (téléchargement anonyme)
python -m scripts.prepare_corpus     # corpus, références, splits
python -m scripts.run_all            # OCR, extraction, évaluation, figures
```

## Application

L'application Streamlit propose :
- une **analyse guidée** en 7 étapes : lecture, prétraitement, regex, Levenshtein, contexte, validation, résultat ;
- la **comparaison** des méthodes A, B et C sur un même document ;
- un **laboratoire** interactif : matrice de Levenshtein, testeur de regex, normalisation ;
- des **tableaux de bord** de performances et d'analyse des erreurs ;
- l'**export** en CSV, JSON et Excel.

## Structure

```
app.py, main.py      application Streamlit et ligne de commande
config/              chemins, motifs regex et libellés, seuil réglé
src/                 prétraitement, regex, Levenshtein, contexte, validation, évaluation
                     (src/pipeline.py : unique implémentation de l'extraction)
interface/           pages et composants de l'application
scripts/             téléchargement, préparation, OCR, extraction, évaluation
tests/               tests unitaires (pytest)
results/             tableaux et figures des expériences
```

## Limites

- L'OCR des tickets réels reste la principale source d'erreur.
- Numéro et HT ne sont pas évalués sur des documents réels, faute d'annotations.
- Les règles visent surtout des libellés anglais et français ; les poids du score de contexte sont fixés à la main.

## Auteurs

Projet réalisé en binôme par Marwen Ben Haj Kacem et Farah Baaziz, dans le cadre du Mastère Professionnel en Science des Données (ISIMA Mahdia).
