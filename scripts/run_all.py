"""
scripts/run_all.py — Enchaîne toutes les étapes du projet.

Exécution :
    python -m scripts.run_all                 # tout (OCR compris si Tesseract est installé)
    python -m scripts.run_all --skip-ocr      # sans OCR (expérience 1 uniquement)
    python -m scripts.run_all --quick         # sous-ensemble de développement (OCR limité à 20 docs / dataset)

Étapes : vérification des données → exploration → corpus → OCR → extraction →
évaluation (validation puis test) → figures. Les résultats OCR déjà calculés
sont réutilisés (cache). Les données brutes ne sont jamais modifiées.
Le seuil Levenshtein N'EST PAS re-réglé ici (config/tuned_params.json, réglé
sur dev) ; pour le régler : python -m scripts.run_evaluation --tune-threshold --source ocr_gray
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time

from config.settings import SROIE_DIR
from src.ocr import tesseract_available


def step(title: str, args: list[str]) -> bool:
    """Lance une étape (python -m ...) et affiche sa durée et son statut, sans masquer les erreurs."""
    print(f"\n{'=' * 70}\n▶ {title}\n  $ python -m {' '.join(args)}\n{'=' * 70}", flush=True)
    t0 = time.perf_counter()
    code = subprocess.call([sys.executable, "-m", *args])
    status = "OK" if code == 0 else f"ÉCHEC (code {code})"
    print(f"  → {status} en {time.perf_counter() - t0:.1f} s", flush=True)
    return code == 0


def main() -> None:
    """Point d'entrée du script : lit les arguments de la ligne de commande et lance le traitement."""
    parser = argparse.ArgumentParser(description="Pipeline complet du projet.")
    parser.add_argument("--skip-ocr", action="store_true")
    parser.add_argument("--quick", action="store_true", help="sous-ensemble (résultats NON comparables au corpus complet)")
    args = parser.parse_args()
    report: list[tuple[str, str]] = []

    if not (SROIE_DIR / "SROIE2019").exists():
        if not step("Téléchargement des données", ["scripts.download_data"]):
            print("BLOQUÉ : données indisponibles. Voir README.md.")
            return
    for title, cmd in (("Exploration des données", ["scripts.explore_data"]),
                       ("Construction du corpus", ["scripts.prepare_corpus"])):
        report.append((title, "OK" if step(title, cmd) else "ÉCHEC"))

    sources = ["reference"]
    if args.skip_ocr:
        report.append(("OCR", "IGNORÉ (--skip-ocr)"))
    elif not tesseract_available():
        report.append(("OCR", "BLOQUÉ : Tesseract non installé"))
    else:
        limit = ["--limit-per-dataset", "20"] if args.quick else []
        ok = step("OCR Tesseract (validation + test)", ["scripts.run_ocr", "--config", "gray", *limit])
        report.append(("OCR", "OK" if ok else "ÉCHEC"))
        sources.append("ocr_gray")

    for source in sources:
        for split in ("validation", "test"):
            extra = ["--limit", "40"] if args.quick else []
            ok = step(f"Extraction {source}/{split}",
                      ["scripts.run_extraction", "--source", source, "--splits", split, *extra])
            ok &= step(f"Évaluation {source}/{split}",
                       ["scripts.run_evaluation", "--source", source, "--split", split])
            report.append((f"Extraction + évaluation {source}/{split}", "OK" if ok else "ÉCHEC"))
    if "ocr_gray" in sources:
        step("Origine des erreurs + CER/WER", ["scripts.run_evaluation", "--error-attribution", "--split", "test"])
    report.append(("Figures", "OK" if step("Figures", ["src.visualization"]) else "ÉCHEC"))

    print("\nRÉCAPITULATIF" + (" (SOUS-ENSEMBLE --quick : résultats non comparables)" if args.quick else ""))
    for title, status in report:
        print(f"  {status:35s} {title}")


if __name__ == "__main__":
    main()
