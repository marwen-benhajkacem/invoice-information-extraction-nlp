"""
config/settings.py — Chemins et paramètres globaux du projet.

Tous les chemins sont RELATIFS à la racine du projet (calculée à partir de
l'emplacement de ce fichier) : le projet fonctionne quel que soit le dossier
où il est copié (Windows, WSL, autre machine).
"""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
ARCHIVES_DIR = RAW_DIR / "_archives"
SROIE_DIR = RAW_DIR / "sroie"
INVOICE_IMAGES_DIR = RAW_DIR / "invoice_images"
PROCESSED_DIR = DATA_DIR / "processed"
ANNOTATIONS_DIR = DATA_DIR / "annotations"
SPLITS_DIR = DATA_DIR / "splits"

RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
TABLES_DIR = RESULTS_DIR / "tables"
PREDICTIONS_DIR = RESULTS_DIR / "predictions"
ERRORS_DIR = RESULTS_DIR / "errors"
LOGS_DIR = RESULTS_DIR / "logs"

KAGGLE_DATASETS = {
    "sroie": "urbikn/sroie-datasetv2",
    "invoice_images": "osamahosamabdellatif/high-quality-invoice-images-for-ocr",
}

# Graine aléatoire fixe : rend les séparations dev/validation/test reproductibles.
RANDOM_SEED = 42

# Les cinq champs du sujet (ordre d'affichage).
FIELDS = ["supplier", "invoice_date", "invoice_number", "amount_ht", "amount_ttc"]
FIELD_LABELS_FR = {
    "supplier": "Fournisseur",
    "invoice_date": "Date de facture",
    "invoice_number": "Numéro de facture",
    "amount_ht": "Montant HT",
    "amount_ttc": "Montant TTC",
}

# Méthodes comparées (voir src/pipeline.py).
METHODS = ["regex", "regex_lev", "hybrid"]
METHOD_LABELS_FR = {
    "regex": "A — Regex (libellés exacts)",
    "regex_lev": "B — Regex + Levenshtein",
    "hybrid": "C — Hybride (contexte + validation)",
}


def ensure_dirs() -> None:
    """Crée les dossiers de sortie s'ils n'existent pas (jamais de suppression)."""
    for d in (PROCESSED_DIR, ANNOTATIONS_DIR, SPLITS_DIR, FIGURES_DIR, TABLES_DIR,
              PREDICTIONS_DIR, ERRORS_DIR, LOGS_DIR):
        d.mkdir(parents=True, exist_ok=True)
