"""
scripts/explore_data.py — Exploration des datasets bruts (statistiques + figures).

Exécution :
    python -m scripts.explore_data

Ne modifie jamais data/raw/. Produit :
    results/tables/dataset_overview.csv        nb de fichiers, formats, documents exploitables
    results/tables/image_dimensions.csv         largeur / hauteur de chaque image
    results/tables/duplicates.csv               groupes d'images identiques (md5)
    results/tables/invalid_files.csv            fichiers illisibles / annotations manquantes
    results/figures/dataset_documents.png, image_dimensions.png  (voir src/visualization.py)
"""

from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from config.settings import INVOICE_IMAGES_DIR, RAW_DIR, SROIE_DIR, TABLES_DIR, ensure_dirs


def image_size(path: Path) -> tuple[int, int] | None:
    """Dimensions (largeur, hauteur) lues dans l'en-tête de l'image (Pillow, rapide)."""
    try:
        from PIL import Image
        with Image.open(path) as im:
            return im.size
    except Exception:
        return None


def main() -> None:
    """Point d'entrée du script : lit les arguments de la ligne de commande et lance le traitement."""
    ensure_dirs()
    if not RAW_DIR.exists():
        print("data/raw absent : lancez python -m scripts.download_data")
        return
    overview, dims, invalid = [], [], []
    hashes: dict[str, list[str]] = defaultdict(list)

    for name, root in (("sroie", SROIE_DIR), ("invoice_images", INVOICE_IMAGES_DIR)):
        files = [p for p in root.rglob("*") if p.is_file()]
        formats = Counter(p.suffix.lower() for p in files)
        images = [p for p in files if p.suffix.lower() in {".jpg", ".jpeg", ".png"}]
        readable = 0
        for p in images:
            size = image_size(p)
            hashes[hashlib.md5(p.read_bytes()).hexdigest()].append(p.relative_to(RAW_DIR).as_posix())
            if size is None:
                invalid.append({"dataset": name, "file": p.relative_to(RAW_DIR).as_posix(), "problem": "image illisible"})
                continue
            readable += 1
            dims.append({"dataset": name, "file": p.name, "width": size[0], "height": size[1]})
        overview.append({"dataset": name, "files": len(files), "images": len(images), "readable_images": readable,
                         "formats": json.dumps(dict(formats))})

    # SROIE : chaque image doit avoir sa transcription et ses entités.
    for split in ("train", "test"):
        base = SROIE_DIR / "SROIE2019" / split
        for img in sorted((base / "img").glob("*.jpg")):
            for sub in ("box", "entities"):
                if not (base / sub / f"{img.stem}.txt").exists():
                    invalid.append({"dataset": "sroie", "file": img.name, "problem": f"{sub} manquant"})

    # Invoice images : images sans ligne CSV (non annotées).
    csv.field_size_limit(2**31 - 1)
    annotated = set()
    for c in (INVOICE_IMAGES_DIR / "batch_1" / "batch_1").glob("*.csv"):
        with c.open(encoding="utf-8", errors="replace") as fh:
            annotated |= {r["File Name"].strip() for r in csv.DictReader(fh)}
    b1 = list((INVOICE_IMAGES_DIR / "batch_1" / "batch_1").rglob("*.jpg"))
    missing = [p.name for p in b1 if p.name not in annotated]
    overview.append({"dataset": "invoice_images (batch_1 annoté)", "files": len(b1), "images": len(b1),
                     "readable_images": len(annotated), "formats": f"{len(missing)} images sans ligne CSV"})

    dup_groups = [v for v in hashes.values() if len(v) > 1]
    with (TABLES_DIR / "duplicates.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["group", "n", "files"])
        for i, g in enumerate(dup_groups):
            w.writerow([i, len(g), " | ".join(g)])
    for path, rows in (("dataset_overview.csv", overview), ("image_dimensions.csv", dims),
                       ("invalid_files.csv", invalid or [{"dataset": "", "file": "", "problem": "aucun"}])):
        with (TABLES_DIR / path).open("w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    print("Vue d'ensemble :")
    for r in overview:
        print("  ", r)
    print(f"Images en double (md5) : {len(dup_groups)} groupes, {sum(len(g) for g in dup_groups)} fichiers")
    print(f"Problèmes détectés : {len(invalid)} (results/tables/invalid_files.csv)")
    from src.visualization import plot_exploration
    plot_exploration()


if __name__ == "__main__":
    main()
