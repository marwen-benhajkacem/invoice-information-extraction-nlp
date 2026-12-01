"""
src/data_loader.py — Chargement des datasets réels (SROIE et High-Quality Invoice Images).

Rôle dans le pipeline :
    fichiers bruts de data/raw/ → objets `RawDocument` homogènes :
        identifiant, dataset, chemin image, texte de référence (transcription),
        boîtes englobantes des lignes, annotations officielles.

Ce module NE MODIFIE JAMAIS les fichiers bruts : il les lit seulement.

Structure réellement observée (voir README.md) :

    SROIE (data/raw/sroie/SROIE2019/{train,test}/)
        img/<id>.jpg        image scannée du ticket
        box/<id>.txt        transcription officielle : une ligne par segment
                            « x1,y1,x2,y2,x3,y3,x4,y4,texte »
        entities/<id>.txt   JSON {"company", "date", "address", "total"}

    High-Quality Invoice Images : voir load_invoice_images() (structure
    documentée après inspection).
"""

from __future__ import annotations

import csv
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator, Optional

from config.settings import INVOICE_IMAGES_DIR, SROIE_DIR

SROIE_ROOT = SROIE_DIR / "SROIE2019"


@dataclass
class RawDocument:
    """Un document réel du corpus, avant tout traitement."""

    document_id: str
    dataset: str                     # "sroie" ou "invoice_images"
    document_type: str               # "receipt" (ticket) ou "invoice" (facture)
    split: str                       # split OFFICIEL du dataset (train/test) ou "unspecified"
    image_path: Optional[Path]
    reference_text: Optional[str]    # transcription fournie par le dataset
    line_bboxes: Optional[list[tuple[int, int, int, int]]] = None
    annotations: dict = field(default_factory=dict)   # annotations OFFICIELLES brutes
    language: str = "en"


def parse_sroie_box_file(path: Path) -> tuple[list[str], list[tuple[int, int, int, int]]]:
    """
    Lit un fichier box SROIE.

    Chaque ligne contient 8 coordonnées (4 coins du quadrilatère) puis le
    texte. Le texte peut lui-même contenir des virgules : on découpe donc
    seulement sur les 8 premières virgules (split(',', 8)).

    Retour : (lignes de texte, boîtes (x_min, y_min, x_max, y_max)).
    """
    texts, boxes = [], []
    raw = path.read_bytes().decode("utf-8", errors="replace")
    for row in raw.splitlines():
        parts = row.split(",", 8)
        if len(parts) < 9 or not parts[8].strip():
            continue
        try:
            coords = [int(p) for p in parts[:8]]
        except ValueError:
            continue
        xs, ys = coords[0::2], coords[1::2]
        texts.append(parts[8].strip())
        boxes.append((min(xs), min(ys), max(xs), max(ys)))
    return texts, boxes


def load_sroie(splits: tuple[str, ...] = ("train", "test")) -> Iterator[RawDocument]:
    """
    Itère sur les tickets SROIE disponibles.

    Les annotations (company, date, address, total) sont renvoyées telles
    quelles ; leur correspondance avec les 5 champs du projet est faite dans
    scripts/prepare_corpus.py (avec les précautions documentées).
    """
    for split in splits:
        entity_dir = SROIE_ROOT / split / "entities"
        if not entity_dir.exists():
            continue
        for ent_path in sorted(entity_dir.glob("*.txt")):
            doc_id = ent_path.stem
            box_path = SROIE_ROOT / split / "box" / f"{doc_id}.txt"
            img_path = SROIE_ROOT / split / "img" / f"{doc_id}.jpg"
            try:
                annotations = json.loads(ent_path.read_text(encoding="utf-8", errors="replace"))
            except json.JSONDecodeError:
                annotations = {"_error": "annotation JSON illisible"}
            texts, boxes = parse_sroie_box_file(box_path) if box_path.exists() else ([], [])
            yield RawDocument(
                document_id=f"sroie_{doc_id}", dataset="sroie", document_type="receipt",
                split=split, image_path=img_path if img_path.exists() else None,
                reference_text="\n".join(texts) if texts else None,
                line_bboxes=boxes or None, annotations=annotations,
            )


def load_invoice_images() -> Iterator[RawDocument]:
    """
    Itère sur les factures ANNOTÉES du dataset « High-Quality Invoice Images for OCR ».

    Structure observée (scripts/explore_data.py) :
        batch_1/batch_1/batch1_{1,2,3}.csv   + dossiers batch1_{1,2,3}/ d'images
        batch_2/batch_2/batch2_{1,2,3}/       images SANS fichier CSV (non annotées)
        batch_3/batch_1, batch_3/batch_2      COPIES identiques (md5) de batch_1 et batch_2
        batch_3/batch_3/batch3_{1..5}/        images SANS fichier CSV (non annotées)

    Chaque ligne CSV : « File Name », « Json Data » (champs structurés fournis
    par l'auteur) et « OCRed Text » (texte OCR fourni par l'auteur, SANS retours
    à la ligne). Ces données sont traitées comme des annotations OFFICIELLES
    NON VÉRIFIÉES (voir README.md). Les factures sont
    synthétiques (générées par l'auteur ou sa source à partir d'un gabarit).
    """
    root = INVOICE_IMAGES_DIR / "batch_1" / "batch_1"
    if not root.exists():
        return
    csv.field_size_limit(min(sys.maxsize, 2**31 - 1))
    seen: set[str] = set()  # batch1_2.csv contient deux fois la ligne de batch1-0575.jpg (identiques)
    for csv_path in sorted(root.glob("*.csv")):
        image_dir = csv_path.with_suffix("")  # batch1_1.csv → dossier batch1_1/
        with csv_path.open(encoding="utf-8", errors="replace", newline="") as fh:
            for row in csv.DictReader(fh):
                name = (row.get("File Name") or "").strip()
                if not name or name in seen:
                    continue  # ligne vide ou doublon exact : un document = un identifiant
                seen.add(name)
                try:
                    data = json.loads(row.get("Json Data") or "{}")
                except json.JSONDecodeError:
                    data = {"_error": "Json Data illisible"}
                stem = Path(name).stem
                img = image_dir / Path(name).name
                yield RawDocument(
                    document_id=f"inv_{stem}", dataset="invoice_images",
                    document_type="invoice", split="unspecified",
                    image_path=img if img.exists() else None,
                    reference_text=row.get("OCRed Text") or None,
                    annotations=data,
                )


def list_unannotated_invoice_images() -> list[Path]:
    """
    Images de factures SANS annotation (batch_2 et batch_3/batch_3) : utilisées
    uniquement pour tester l'application sur de « nouveaux documents »
    (pas d'évaluation chiffrée possible).
    """
    out: list[Path] = []
    for sub in (INVOICE_IMAGES_DIR / "batch_2" / "batch_2", INVOICE_IMAGES_DIR / "batch_3" / "batch_3"):
        if sub.exists():
            out.extend(sorted(sub.rglob("*.jpg")))
    return out


def load_all() -> list[RawDocument]:
    """Charge tous les documents disponibles des deux datasets."""
    return list(load_sroie()) + list(load_invoice_images())
