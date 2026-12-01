"""
scripts/download_data.py — Téléchargement des deux datasets Kaggle (sans secret dans le code).

Exécution :
    python -m scripts.download_data              # télécharge ce qui manque, puis extrait
    python -m scripts.download_data --force      # re-télécharge les archives

Méthodes, dans l'ordre :
    1. Téléchargement ANONYME via l'URL publique de l'API Kaggle
       (https://www.kaggle.com/api/v1/datasets/download/<owner>/<dataset>) :
       fonctionne pour les datasets publics, sans compte (vérifié le 2026-11-27).
    2. Si cela échoue : bibliothèque `kaggle` avec VOS identifiants, à placer
       dans ~/.kaggle/kaggle.json (chmod 600). Ils ne sont JAMAIS lus ni
       stockés par ce script ; c'est la bibliothèque officielle qui les lit.
    3. Méthode manuelle : bouton « Download » sur la page Kaggle, puis copier
       les .zip dans data/raw/_archives/ sous les noms sroie.zip et invoices.zip.

Le fichier de modèle LayoutLM (pytorch_model.bin) inclus dans l'archive SROIE
n'est PAS extrait : il n'est pas utilisé et un fichier pickle ne doit pas être
ouvert sans nécessité.
"""

from __future__ import annotations

import argparse
import shutil
import urllib.request
import zipfile
from pathlib import Path

from config.settings import ARCHIVES_DIR, INVOICE_IMAGES_DIR, KAGGLE_DATASETS, SROIE_DIR

# Noms d'archives courts (limite de 260 caractères des chemins Windows).
ARCHIVE_NAMES = {"sroie": "sroie-datasetv2.zip", "invoice_images": "invoices.zip"}
TARGETS = {"sroie": SROIE_DIR, "invoice_images": INVOICE_IMAGES_DIR}


def download_anonymous(ref: str, dest: Path) -> bool:
    """Télécharge l'archive publique Kaggle sans identifiant ; renvoie True si le ZIP est valide."""
    url = f"https://www.kaggle.com/api/v1/datasets/download/{ref}"
    print(f"  téléchargement anonyme : {url}")
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "invoice-nlp-student-project"})
        with urllib.request.urlopen(req, timeout=60) as resp, dest.open("wb") as out:
            shutil.copyfileobj(resp, out, length=1024 * 1024)
        return zipfile.is_zipfile(dest)
    except Exception as exc:
        print(f"  échec : {exc}")
        dest.unlink(missing_ok=True)
        return False


def download_with_kaggle_api(ref: str, dest: Path) -> bool:
    """Télécharge avec la bibliothèque kaggle et le jeton de l'utilisateur (~/.kaggle/kaggle.json)."""
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
    except ImportError:
        print("  bibliothèque kaggle absente (pip install kaggle) : méthode 2 ignorée")
        return False
    try:
        api = KaggleApi()
        api.authenticate()  # lit ~/.kaggle/kaggle.json (jamais ce script)
        api.dataset_download_files(ref, path=str(dest.parent), quiet=False)
        produced = dest.parent / (ref.split("/")[1] + ".zip")
        if produced.exists() and produced != dest:
            produced.rename(dest)
        return dest.exists()
    except Exception as exc:
        print(f"  échec de l'API Kaggle : {exc}")
        return False


def extract(name: str, archive: Path) -> None:
    """Extrait l'archive dans data/raw/ si ce n'est pas déjà fait (sans le modèle LayoutLM)."""
    target = TARGETS[name]
    if target.exists() and any(target.iterdir()):
        print(f"  déjà extrait dans {target} (rien à faire)")
        return
    target.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as z:
        members = [m for m in z.namelist() if not m.endswith((".bin",)) and "layoutlm" not in m]
        z.extractall(target, members=members)
    print(f"  {len(members)} fichiers extraits dans {target}")


def main() -> None:
    """Point d'entrée du script : lit les arguments de la ligne de commande et lance le traitement."""
    parser = argparse.ArgumentParser(description="Téléchargement des datasets Kaggle.")
    parser.add_argument("--force", action="store_true", help="re-télécharger les archives")
    args = parser.parse_args()
    ARCHIVES_DIR.mkdir(parents=True, exist_ok=True)
    for name, ref in KAGGLE_DATASETS.items():
        print(f"[{name}] {ref}")
        archive = ARCHIVES_DIR / ARCHIVE_NAMES[name]
        if archive.exists() and zipfile.is_zipfile(archive) and not args.force:
            print(f"  archive présente : {archive.name} ({archive.stat().st_size / 1e6:.0f} Mo)")
        elif not (download_anonymous(ref, archive) or download_with_kaggle_api(ref, archive)):
            print(f"  BLOQUÉ : téléchargez manuellement https://www.kaggle.com/datasets/{ref}\n"
                  f"  et placez l'archive dans {archive}")
            continue
        extract(name, archive)


if __name__ == "__main__":
    main()
