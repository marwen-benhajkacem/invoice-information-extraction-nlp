"""
scripts/run_ocr.py — OCR Tesseract des images du corpus (+ comparaison des prétraitements).

Exécution :
    python -m scripts.run_ocr --compare-configs 30         # compare les 5 prétraitements sur 30 docs DEV / dataset
    python -m scripts.run_ocr --config gray --splits validation test
    python -m scripts.run_ocr --config gray --splits dev --limit-per-dataset 100

Entrées  : data/processed/corpus.jsonl (chemins des images)
Sorties  :
    data/processed/ocr_<config>.jsonl        texte OCR + boîtes des lignes + confiance (cache réutilisé)
    results/tables/ocr_config_comparison.csv  CER / WER / temps par configuration (dev)
    results/figures/preprocessing_*.png       exemples avant / après

CER / WER : calculés uniquement pour SROIE, dont la transcription officielle
sert de référence. Les segments SROIE sont réordonnés en rangées visuelles
(même algorithme que le pipeline) pour comparer des textes lus dans le même
ordre ; le résultat reste une APPROXIMATION (l'ordre de lecture de Tesseract
peut différer). Pour le dataset d'images, le texte fourni par l'auteur est
lui-même un OCR : ce n'est pas une vérité terrain, aucun CER n'est calculé.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import statistics
import time
from concurrent.futures import ProcessPoolExecutor
from typing import Optional

from config.settings import FIGURES_DIR, PROCESSED_DIR, PROJECT_ROOT, TABLES_DIR, ensure_dirs
from src.image_preprocessing import PREPROCESSING_CONFIGS, preprocess_image
from src.ocr import run_ocr, tesseract_available
from src.text_preprocessing import rebuild_rows

# Un seul thread par processus Tesseract : on parallélise par documents.
os.environ.setdefault("OMP_THREAD_LIMIT", "1")


def _ocr_one(args: tuple[str, str, str]) -> dict:
    """OCR d'un document (exécuté dans un processus séparé)."""
    doc_id, rel_path, config = args
    import cv2
    path = PROJECT_ROOT / rel_path
    image = cv2.imread(str(path))
    if image is None:
        return {"document_id": doc_id, "config": config, "error": f"image illisible : {rel_path}"}
    t0 = time.perf_counter()
    prepared = preprocess_image(image, config)
    t_pre = time.perf_counter() - t0
    try:
        res = run_ocr(prepared, lang="eng", psm=4 if doc_id.startswith("sroie") else 3)
    except Exception as exc:  # erreur Tesseract : on l'enregistre sans arrêter le lot
        return {"document_id": doc_id, "config": config, "error": str(exc)}
    return {"document_id": doc_id, "config": config, "text": res.text, "line_bboxes": res.line_bboxes,
            "mean_confidence": res.mean_confidence, "ocr_seconds": round(res.seconds, 3),
            "preprocess_seconds": round(t_pre, 3), "image_shape": list(image.shape)}


def select_docs(splits: set[str], datasets: Optional[set[str]], limit_per_dataset: Optional[int]) -> list[dict]:
    """Sélectionne les documents du corpus à OCRiser (split, dataset, limite)."""
    docs, counts = [], {}
    with (PROCESSED_DIR / "corpus.jsonl").open(encoding="utf-8") as fh:
        for line in fh:
            rec = json.loads(line)
            if rec["split"] not in splits or not rec.get("file_path"):
                continue
            if datasets and rec["dataset"] not in datasets:
                continue
            n = counts.get(rec["dataset"], 0)
            if limit_per_dataset and n >= limit_per_dataset:
                continue
            counts[rec["dataset"]] = n + 1
            docs.append(rec)
    return docs


def run_config(config: str, docs: list[dict], workers: int) -> list[dict]:
    """OCR de `docs` avec une configuration ; réutilise le cache data/processed/ocr_<config>.jsonl."""
    out_path = PROCESSED_DIR / f"ocr_{config}.jsonl"
    cache: dict[str, dict] = {}
    if out_path.exists():
        with out_path.open(encoding="utf-8") as fh:
            for line in fh:
                r = json.loads(line)
                cache[r["document_id"]] = r
    todo = [(d["document_id"], d["file_path"], config) for d in docs if d["document_id"] not in cache]
    print(f"[{config}] {len(docs)} documents, {len(docs) - len(todo)} en cache, {len(todo)} à traiter")
    t0 = time.perf_counter()
    with out_path.open("a", encoding="utf-8") as fh, ProcessPoolExecutor(max_workers=workers) as pool:
        for i, res in enumerate(pool.map(_ocr_one, todo, chunksize=2), 1):
            cache[res["document_id"]] = res
            fh.write(json.dumps(res, ensure_ascii=False) + "\n")
            if i % 25 == 0 or i == len(todo):
                print(f"   {i}/{len(todo)} ({time.perf_counter() - t0:.0f} s)")
    return [cache[d["document_id"]] for d in docs]


def reference_in_rows(rec: dict) -> str:
    """Transcription SROIE réordonnée en rangées visuelles (pour le CER)."""
    text, boxes = rec.get("reference_text") or "", rec.get("line_bboxes")
    segs = text.split("\n")
    if boxes and len(boxes) == len(segs):
        rows, _ = rebuild_rows(segs, [tuple(b) for b in boxes])
        return "\n".join(rows)
    return text


def compare_configs(n_per_dataset: int, workers: int) -> None:
    """Compare les prétraitements sur un sous-ensemble DEV (CER/WER sur SROIE, temps, confiance)."""
    from src.evaluation import cer, wer
    docs = select_docs({"dev"}, None, n_per_dataset)
    rows = []
    for config in PREPROCESSING_CONFIGS:
        results = run_config(config, docs, workers)
        by_id = {r["document_id"]: r for r in results}
        for ds in ("sroie", "invoice_images"):
            subset = [d for d in docs if d["dataset"] == ds]
            ok = [by_id[d["document_id"]] for d in subset if not by_id[d["document_id"]].get("error")]
            if not ok:
                continue
            cers = [cer(reference_in_rows(d), by_id[d["document_id"]]["text"]) for d in subset
                    if ds == "sroie" and not by_id[d["document_id"]].get("error")]
            wers = [wer(reference_in_rows(d), by_id[d["document_id"]]["text"]) for d in subset
                    if ds == "sroie" and not by_id[d["document_id"]].get("error")]
            confs = [r["mean_confidence"] for r in ok if r.get("mean_confidence") is not None]
            rows.append({
                "config": config, "dataset": ds, "n": len(ok), "errors": len(subset) - len(ok),
                "cer": round(statistics.mean(cers), 4) if cers else "",
                "wer": round(statistics.mean(wers), 4) if wers else "",
                "mean_tesseract_conf": round(statistics.mean(confs), 2) if confs else "",
                "mean_seconds": round(statistics.mean(r["ocr_seconds"] + r["preprocess_seconds"] for r in ok), 3),
            })
            print(f"   {config:9s} {ds:15s} CER={rows[-1]['cer']} WER={rows[-1]['wer']} "
                  f"conf={rows[-1]['mean_tesseract_conf']} t={rows[-1]['mean_seconds']}s")
    with (TABLES_DIR / "ocr_config_comparison.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    save_examples(docs)


def save_examples(docs: list[dict]) -> None:
    """Enregistre une figure avant/après pour un document de chaque dataset (documents existants)."""
    import cv2
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for ds in ("sroie", "invoice_images"):
        rec = next((d for d in docs if d["dataset"] == ds), None)
        if rec is None:
            continue
        image = cv2.imread(str(PROJECT_ROOT / rec["file_path"]))
        if image is None:
            continue
        fig, axes = plt.subplots(1, len(PREPROCESSING_CONFIGS), figsize=(4 * len(PREPROCESSING_CONFIGS), 6))
        for ax, config in zip(axes, PREPROCESSING_CONFIGS):
            out = preprocess_image(image, config)
            ax.imshow(out if out.ndim == 2 else cv2.cvtColor(out, cv2.COLOR_BGR2RGB), cmap="gray")
            ax.set_title(config)
            ax.axis("off")
        fig.suptitle(f"Prétraitements OpenCV — {rec['document_id']}")
        fig.tight_layout()
        fig.savefig(FIGURES_DIR / f"preprocessing_{ds}.png", dpi=110)
        plt.close(fig)


def main() -> None:
    """Point d'entrée du script : lit les arguments de la ligne de commande et lance le traitement."""
    parser = argparse.ArgumentParser(description="OCR Tesseract du corpus.")
    parser.add_argument("--config", default="gray", choices=PREPROCESSING_CONFIGS)
    parser.add_argument("--splits", nargs="+", default=["validation", "test"])
    parser.add_argument("--datasets", nargs="+", default=None)
    parser.add_argument("--limit-per-dataset", type=int, default=None)
    parser.add_argument("--compare-configs", type=int, default=0, metavar="N",
                        help="compare les prétraitements sur N documents dev par dataset")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    args = parser.parse_args()
    ensure_dirs()
    if not tesseract_available():
        print("BLOQUÉ : Tesseract n'est pas installé (sudo apt install tesseract-ocr tesseract-ocr-eng).")
        return
    if args.compare_configs:
        compare_configs(args.compare_configs, args.workers)
        return
    docs = select_docs(set(args.splits), set(args.datasets) if args.datasets else None, args.limit_per_dataset)
    run_config(args.config, docs, args.workers)


if __name__ == "__main__":
    main()
