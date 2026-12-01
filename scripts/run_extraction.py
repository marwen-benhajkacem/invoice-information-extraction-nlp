"""
scripts/run_extraction.py — Applique les méthodes A, B, C au corpus et enregistre les prédictions.

Exécution :
    python -m scripts.run_extraction                       # texte de référence, toutes méthodes
    python -m scripts.run_extraction --source ocr_gray     # texte produit par run_ocr (config "gray")
    python -m scripts.run_extraction --splits dev --limit 50

Entrées  : data/processed/corpus.jsonl (+ data/processed/ocr_<config>.jsonl si --source ocr_*)
Sorties  : results/predictions/<source>__<méthode>.jsonl (une prédiction par ligne)

Sources de texte :
    reference : transcription fournie par le dataset (SROIE : box/ ; invoice
                images : « OCRed Text » de l'auteur). Expérience 1.
    ocr_<cfg> : texte produit par NOTRE OCR Tesseract avec le prétraitement <cfg>.
                Expérience 2 (pipeline complet).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterator, Optional

from config.settings import PREDICTIONS_DIR, PROCESSED_DIR, ensure_dirs
from src.pipeline import METHODS, extract


def iter_corpus(splits: Optional[set[str]] = None, datasets: Optional[set[str]] = None,
                limit: Optional[int] = None) -> Iterator[dict]:
    """Lit data/processed/corpus.jsonl en filtrant par split / dataset."""
    path = PROCESSED_DIR / "corpus.jsonl"
    if not path.exists():
        raise FileNotFoundError("corpus.jsonl absent : lancez python -m scripts.prepare_corpus")
    n = 0
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            rec = json.loads(line)
            if splits and rec["split"] not in splits:
                continue
            if datasets and rec["dataset"] not in datasets:
                continue
            yield rec
            n += 1
            if limit and n >= limit:
                return


def load_texts(source: str) -> dict[str, dict]:
    """Textes OCR enregistrés par scripts/run_ocr.py : {document_id: {text, bboxes}}."""
    path = PROCESSED_DIR / f"{source}.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"{path} absent : lancez python -m scripts.run_ocr")
    out = {}
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            rec = json.loads(line)
            out[rec["document_id"]] = rec
    return out


def run(source: str = "reference", methods: tuple[str, ...] = METHODS,
        splits: Optional[set[str]] = None, datasets: Optional[set[str]] = None,
        limit: Optional[int] = None, threshold: Optional[float] = None,
        use_rows: bool = True, suffix: str = "", write: bool = True) -> dict[str, list[dict]]:
    """Exécute l'extraction et renvoie {méthode: [prédictions]}."""
    ensure_dirs()
    ocr = load_texts(source) if source != "reference" else None
    preds: dict[str, list[dict]] = {m: [] for m in methods}
    for rec in iter_corpus(splits, datasets, limit):
        if ocr is not None:
            o = ocr.get(rec["document_id"])
            if o is None or o.get("error"):
                continue
            text, bboxes = o["text"], o.get("line_bboxes")
        else:
            text, bboxes = rec["reference_text"] or "", rec.get("line_bboxes")
        for m in methods:
            r = extract(text, m, rec["document_id"], bboxes=bboxes, threshold=threshold, use_rows=use_rows)
            r.update({"dataset": rec["dataset"], "split": rec["split"], "source": source})
            preds[m].append(r)
    if write:
        for m, rows in preds.items():
            out = PREDICTIONS_DIR / f"{source}__{m}{suffix}.jsonl"
            with out.open("w", encoding="utf-8") as fh:
                for r in rows:
                    fh.write(json.dumps(r, ensure_ascii=False) + "\n")
            print(f"  {len(rows):5d} prédictions → {out.relative_to(Path.cwd()) if out.is_relative_to(Path.cwd()) else out}")
    return preds


def main() -> None:
    """Point d'entrée du script : lit les arguments de la ligne de commande et lance le traitement."""
    parser = argparse.ArgumentParser(description="Extraction des 5 champs sur le corpus.")
    parser.add_argument("--source", default="reference", help="reference ou ocr_<config>")
    parser.add_argument("--methods", nargs="+", default=list(METHODS), choices=METHODS)
    parser.add_argument("--splits", nargs="+", default=None, help="dev validation test")
    parser.add_argument("--datasets", nargs="+", default=None, help="sroie invoice_images")
    parser.add_argument("--limit", type=int, default=None, help="sous-ensemble (développement)")
    # Options d'ABLATION (on retire une seule composante de la méthode C) :
    parser.add_argument("--no-rows", action="store_true", help="C sans reconstruction des rangées visuelles")
    parser.add_argument("--threshold", type=float, default=None,
                        help="seuil Levenshtein (1.0 = libellés exacts, c.-à-d. sans Levenshtein)")
    parser.add_argument("--suffix", default="", help="suffixe des fichiers de sortie (ex. __norows)")
    args = parser.parse_args()
    print(f"Extraction — source={args.source}, méthodes={args.methods}")
    run(args.source, tuple(args.methods), set(args.splits) if args.splits else None,
        set(args.datasets) if args.datasets else None, args.limit, threshold=args.threshold,
        use_rows=not args.no_rows, suffix=args.suffix)


if __name__ == "__main__":
    main()
