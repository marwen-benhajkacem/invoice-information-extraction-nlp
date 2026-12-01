"""
scripts/prepare_annotations.py — Prépare un fichier d'annotation HUMAINE (protocole README.md).

Exécution :
    python -m scripts.prepare_annotations --n 50          # 50 tickets SROIE du split validation

Pourquoi ? SROIE n'annote ni le numéro de facture/ticket ni le montant HT.
Ce script crée data/annotations/human_annotations_TODO.csv avec, pour chaque
document : l'image à consulter, les annotations officielles existantes et les
SUGGESTIONS de la méthode C (colonnes suggestion_*). Les suggestions NE SONT
PAS une vérité terrain : l'annotateur doit vérifier sur l'image, remplir les
colonnes <champ> et <champ>_status, puis mettre validated_by_human = oui.

Le fichier rempli doit être renommé human_annotations.csv : il est alors lu
par scripts/run_evaluation.py pour compléter UNIQUEMENT les champs non annotés.
"""

from __future__ import annotations

import argparse
import csv
import json

from config.settings import ANNOTATIONS_DIR, FIELDS, PROCESSED_DIR, ensure_dirs
from src.pipeline import extract


def main() -> None:
    """Point d'entrée du script : lit les arguments de la ligne de commande et lance le traitement."""
    parser = argparse.ArgumentParser(description="Prépare un lot d'annotation manuelle.")
    parser.add_argument("--n", type=int, default=50)
    parser.add_argument("--split", default="validation")
    parser.add_argument("--dataset", default="sroie")
    args = parser.parse_args()
    ensure_dirs()
    refs = json.loads((ANNOTATIONS_DIR / "references.json").read_text(encoding="utf-8"))
    rows = []
    with (PROCESSED_DIR / "corpus.jsonl").open(encoding="utf-8") as fh:
        for line in fh:
            rec = json.loads(line)
            if rec["dataset"] != args.dataset or rec["split"] != args.split:
                continue
            pred = extract(rec["reference_text"] or "", "hybrid", rec["document_id"], bboxes=rec["line_bboxes"])
            row = {"document_id": rec["document_id"], "file_path": rec["file_path"],
                   "document_type": rec["document_type"]}
            for f in FIELDS:
                ref = refs[rec["document_id"]][f]
                row[f"official_{f}"] = ref["value"] if ref["status"] == "present" else f"({ref['status']})"
                row[f"suggestion_{f}"] = pred[f]["value"]
                row[f] = ""                 # à remplir par l'annotateur
                row[f"{f}_status"] = ""     # present / absent / illegible / ambiguous
            row.update({"currency": "", "comments": "", "annotator": "", "validated_by_human": "non"})
            rows.append(row)
            if len(rows) >= args.n:
                break
    out = ANNOTATIONS_DIR / "human_annotations_TODO.csv"
    with out.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} documents à annoter → {out}")
    print("Les colonnes suggestion_* sont des PROPOSITIONS automatiques, pas une vérité terrain.")


if __name__ == "__main__":
    main()
