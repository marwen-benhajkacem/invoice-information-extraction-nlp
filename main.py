"""
main.py — Point d'entrée en ligne de commande : analyser UN document.

Exemples :
    python main.py --input data/raw/sroie/SROIE2019/test/img/X51005200931.jpg
    python main.py --input facture.pdf --method regex_lev
    python main.py --text-file ticket.txt --json-out resultat.json
    python main.py --text "TOTAL TTC : 12,50 EUR" --method hybrid

Le traitement est entièrement local (aucun envoi de document).
"""

from __future__ import annotations

import argparse
import json
import sys

from config.settings import FIELD_LABELS_FR, FIELDS
from src.document_reader import DocumentReadError, read_document
from src.image_preprocessing import PREPROCESSING_CONFIGS, preprocess_image
from src.ocr import run_ocr
from src.pipeline import METHODS, extract, strip_debug

STATUS_FR = {"extracted": "extrait", "calculated": "Valeur calculée", "not_found": "Non détecté",
             "ambiguous": "Vérification nécessaire", "invalid": "invalide", "needs_review": "Vérification nécessaire"}


def analyze_path(path: str, method: str, preprocessing: str, lang: str) -> dict:
    """Lit un fichier (image, PDF, texte), fait l'OCR si nécessaire, puis extrait."""
    content = read_document(path)
    if content.kind in ("text", "pdf_text"):
        return extract(content.text or "", method, path)
    texts, boxes = [], []
    for image in content.images:  # documents multipages : concaténation des pages
        ocr = run_ocr(preprocess_image(image, preprocessing), lang=lang, psm=3)
        texts.append(ocr.text)
        boxes.extend(ocr.line_bboxes if len(content.images) == 1 else [])
    return extract("\n".join(texts), method, path, bboxes=boxes or None)


def main() -> int:
    """Point d'entrée du script : lit les arguments de la ligne de commande et lance le traitement."""
    parser = argparse.ArgumentParser(description="Extraction des 5 champs d'une facture.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--input", help="image (png/jpg/tif), PDF ou .txt")
    group.add_argument("--text-file", help="fichier texte UTF-8")
    group.add_argument("--text", help="texte passé directement")
    parser.add_argument("--method", default="hybrid", choices=METHODS)
    parser.add_argument("--preprocessing", default="gray", choices=PREPROCESSING_CONFIGS)
    parser.add_argument("--lang", default="eng", help="langue(s) Tesseract, ex. eng+fra")
    parser.add_argument("--json-out", help="enregistrer le résultat JSON")
    args = parser.parse_args()
    try:
        if args.text is not None:
            result = extract(args.text, args.method, "texte")
        elif args.text_file:
            with open(args.text_file, encoding="utf-8") as fh:
                result = extract(fh.read(), args.method, args.text_file)
        else:
            result = analyze_path(args.input, args.method, args.preprocessing, args.lang)
    except (DocumentReadError, RuntimeError, OSError) as exc:
        print(f"Erreur : {exc}", file=sys.stderr)
        return 1
    result = strip_debug(result)
    print(f"Méthode : {args.method}   temps d'extraction : {result['processing_time'] * 1000:.1f} ms")
    for f in FIELDS:
        v = result[f]
        shown = v["value"] if v["value"] is not None else "—"
        print(f"  {FIELD_LABELS_FR[f]:18s} {shown!s:40s} [{STATUS_FR.get(v['status'], v['status'])}]")
    print(f"  {'Devise':18s} {result['currency'] or '— (non indiquée)'}")
    for w in result["warnings"]:
        print(f"  ⚠ {w}")
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as fh:
            json.dump(result, fh, ensure_ascii=False, indent=2)
        print(f"Résultat JSON → {args.json_out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
