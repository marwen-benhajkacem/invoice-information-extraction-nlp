"""
scripts/run_evaluation.py — Évaluation des prédictions + réglage du seuil Levenshtein.

Exécution :
    python -m scripts.run_evaluation --tune-threshold        # réglage du seuil sur DEV uniquement
    python -m scripts.run_evaluation --split validation      # évaluer sur validation
    python -m scripts.run_evaluation --split test            # évaluation FINALE (une seule fois)
    python -m scripts.run_evaluation --source ocr_gray --split test

Entrées  : results/predictions/<source>__<méthode>.jsonl, data/annotations/references.json
Sorties  (results/tables/, results/errors/) :
    metrics_by_field__<source>__<split>.csv     P / R / F1 / Exact Match par méthode, dataset et champ
    method_comparison__<source>__<split>.csv    micro / macro, temps moyen, documents 100 % corrects
    errors__<source>__<méthode>__<split>.csv    toutes les erreurs (pour l'analyse)
    threshold_tuning_dev.csv                    F1 en fonction du seuil (dev)
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path

from config.settings import ANNOTATIONS_DIR, ERRORS_DIR, FIELDS, PREDICTIONS_DIR, PROJECT_ROOT, TABLES_DIR, ensure_dirs
from src.evaluation import evaluate
from src.pipeline import METHODS


def load_references() -> dict:
    """Charge les références (vérité terrain) de data/annotations/references.json."""
    path = ANNOTATIONS_DIR / "references.json"
    if not path.exists():
        raise FileNotFoundError("references.json absent : lancez python -m scripts.prepare_corpus")
    refs = json.loads(path.read_text(encoding="utf-8"))
    # Annotations HUMAINES validées (protocole d'annotation) : elles complètent
    # les champs non annotés, sans jamais écraser une annotation officielle.
    human = ANNOTATIONS_DIR / "human_annotations.csv"
    if human.exists():
        with human.open(encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                if row.get("validated_by_human", "").strip().lower() not in ("yes", "oui", "1", "true"):
                    continue
                doc = refs.get(row["document_id"])
                if doc is None:
                    continue
                for f in FIELDS:
                    status = (row.get(f"{f}_status") or "").strip()
                    if status in ("present", "absent") and doc[f]["status"] == "not_annotated":
                        doc[f] = {"value": row.get(f) or None, "status": status, "source": "human"}
    return refs


def load_predictions(source: str, method: str, suffix: str = "") -> list[dict]:
    """Lit les prédictions enregistrées par scripts/run_extraction.py."""
    path = PREDICTIONS_DIR / f"{source}__{method}{suffix}.jsonl"
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as fh:
        return [json.loads(l) for l in fh]


def evaluate_predictions(preds: list[dict], refs: dict, split: str) -> dict[str, dict]:
    """Évalue par dataset (les champs annotés diffèrent d'un dataset à l'autre)."""
    out = {}
    for ds in sorted({p["dataset"] for p in preds}):
        subset = [p for p in preds if p["dataset"] == ds and p["split"] == split]
        if not subset:
            continue
        rep = evaluate(subset, refs, FIELDS)
        rep_approx = evaluate(subset, refs, ["supplier"], supplier_approx=True)
        times = [p["processing_time"] for p in subset]
        out[ds] = {"report": rep, "approx": rep_approx, "n_docs": len(subset),
                   "mean_time": statistics.mean(times) if times else 0.0}
    return out


def write_tables(source: str, split: str, methods: list[str], suffix: str = "") -> None:
    """Évalue chaque méthode et écrit les tables par champ, de comparaison et d'erreurs."""
    refs = load_references()
    field_rows, comp_rows = [], []
    for m in methods:
        preds = load_predictions(source, m, suffix)
        if not preds:
            print(f"  (pas de prédictions pour {source}/{m}{suffix})")
            continue
        for ds, res in evaluate_predictions(preds, refs, split).items():
            rep = res["report"]
            for row in rep.to_rows():
                field_rows.append({"method": m + suffix, "dataset": ds, **row})
            a = res["approx"].per_field["supplier"]
            field_rows.append({"method": m + suffix, "dataset": ds, "field": "supplier (approx. ≥0.9)",
                               "evaluated": a.evaluated, "present_refs": a.present_refs, "excluded": a.excluded,
                               "tp": a.tp, "fp": a.fp, "fn": a.fn, "precision": round(a.precision, 4),
                               "recall": round(a.recall, 4), "f1": round(a.f1, 4),
                               "exact_match": round(a.exact_match, 4), "needs_review": a.needs_review})
            mi, ma = rep.micro(), rep.macro()
            comp_rows.append({
                "method": m + suffix, "dataset": ds, "n_docs": res["n_docs"],
                "evaluated_fields": ",".join(f for f, c in rep.per_field.items() if c.evaluated),
                "micro_precision": round(mi["precision"], 4), "micro_recall": round(mi["recall"], 4),
                "micro_f1": round(mi["f1"], 4), "macro_f1": round(ma["f1"], 4),
                "docs_all_correct": rep.documents_all_correct, "docs_evaluated": rep.documents_evaluated,
                "mean_time_ms": round(1000 * res["mean_time"], 3),
            })
            err_path = ERRORS_DIR / f"errors__{source}__{m}{suffix}__{split}__{ds}.csv"
            with err_path.open("w", encoding="utf-8", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=["document_id", "field", "reference", "prediction",
                                                   "error_type", "method", "status", "evidence"])
                w.writeheader()
                for e in rep.errors:
                    w.writerow(e)
    tag = f"{source}__{split}{suffix}"
    _write_csv(TABLES_DIR / f"metrics_by_field__{tag}.csv", field_rows)
    _write_csv(TABLES_DIR / f"method_comparison__{tag}.csv", comp_rows)
    print(f"\n=== {source} / {split}{suffix} ===")
    for r in comp_rows:
        print(f"  {r['dataset']:15s} {r['method']:18s} microF1={r['micro_f1']:.3f} "
              f"P={r['micro_precision']:.3f} R={r['micro_recall']:.3f} "
              f"docs100%={r['docs_all_correct']}/{r['docs_evaluated']}")
    for r in field_rows:
        if r["evaluated"]:
            print(f"    {r['dataset']:15s} {r['method']:18s} {r['field']:25s} n={r['evaluated']:4d} "
                  f"P={r['precision']:.3f} R={r['recall']:.3f} F1={r['f1']:.3f}")


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def tune_threshold(source: str = "reference") -> float:
    """
    Choisit le seuil de similarité sur l'ensemble DEV uniquement.

    Pour chaque seuil, on exécute B et C sur dev et on mesure le micro-F1.
    Le seuil retenu maximise la MOYENNE des micro-F1 de B et C sur les deux
    datasets ; en cas d'égalité on garde le seuil le plus STRICT (le plus
    élevé), pour limiter les faux positifs.

    Historique (déclaré dans README.md) : un premier critère
    « micro-F1 de B seul » choisissait 0.60, valeur qui dégradait fortement C
    sur le dev ; le critère a été changé AVANT toute évaluation sur validation
    ou test.
    """
    from scripts.run_extraction import run

    refs = load_references()
    rows, best = [], (-1.0, 0.0)
    for t in [0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.00]:
        preds = run(source, ("regex_lev", "hybrid"), {"dev"}, threshold=t, write=False)
        for m, p in preds.items():
            for ds, res in evaluate_predictions(p, refs, "dev").items():
                mi = res["report"].micro()
                rows.append({"threshold": t, "method": m, "dataset": ds, "micro_precision": round(mi["precision"], 4),
                             "micro_recall": round(mi["recall"], 4), "micro_f1": round(mi["f1"], 4)})
        f1_mean = statistics.mean(r["micro_f1"] for r in rows if r["threshold"] == t)
        print(f"  seuil {t:.2f} → micro-F1 moyen (B et C, dev) = {f1_mean:.4f}")
        if f1_mean >= best[0]:
            best = (f1_mean, t)
    _write_csv(TABLES_DIR / "threshold_tuning_dev.csv", rows)
    chosen = best[1]
    (PROJECT_ROOT / "config" / "tuned_params.json").write_text(
        json.dumps({"levenshtein_threshold": chosen, "tuned_on": "dev", "source": source,
                    "criterion": "moyenne des micro-F1 de B et C (2 datasets), égalité → seuil le plus strict"}, indent=1),
        encoding="utf-8")
    print(f"Seuil retenu : {chosen} → config/tuned_params.json")
    return chosen


def ocr_config_extraction() -> None:
    """
    Évaluation EXTRINSÈQUE des prétraitements d'image : F1 de la méthode C
    sur les documents dev OCRisés avec chaque configuration (même sous-ensemble).
    """
    from scripts.run_extraction import run
    from src.image_preprocessing import PREPROCESSING_CONFIGS
    from config.settings import PROCESSED_DIR
    refs = load_references()
    ids = None
    for cfg in PREPROCESSING_CONFIGS:
        path = PROCESSED_DIR / f"ocr_{cfg}.jsonl"
        if path.exists():
            cur = {json.loads(l)["document_id"] for l in path.open(encoding="utf-8")}
            ids = cur if ids is None else ids & cur
    rows = []
    for cfg in PREPROCESSING_CONFIGS:
        if not (PROCESSED_DIR / f"ocr_{cfg}.jsonl").exists():
            continue
        preds = run(f"ocr_{cfg}", ("hybrid",), {"dev"}, write=False)["hybrid"]
        preds = [p for p in preds if p["document_id"] in (ids or set())]
        for ds, res in evaluate_predictions(preds, refs, "dev").items():
            mi = res["report"].micro()
            rows.append({"ocr_config": cfg, "dataset": ds, "n_docs": res["n_docs"],
                         "micro_f1_hybrid": round(mi["f1"], 4),
                         **{f"f1_{f}": round(c.f1, 4) for f, c in res["report"].per_field.items() if c.evaluated}})
            print(f"  {cfg:9s} {ds:15s} n={res['n_docs']} micro-F1(C)={mi['f1']:.3f}")
    _write_csv(TABLES_DIR / "ocr_config_extraction_dev.csv", rows)


def error_attribution(split: str = "test") -> None:
    """
    Attribution APPROXIMATIVE des erreurs de la méthode C sur OCR :
        - si le même champ est CORRECT sur le texte de référence, l'erreur est
          « probablement liée à l'OCR » (le texte lu est différent) ;
        - s'il est aussi FAUX sur le texte de référence, l'erreur est
          « liée aux règles / au contexte » (elle existe sans bruit OCR).
    C'est une hypothèse, pas une preuve de causalité.
    """
    import collections
    from src.evaluation import MATCHERS
    refs = load_references()
    ref_preds = {p["document_id"]: p for p in load_predictions("reference", "hybrid") if p["split"] == split}
    ocr_preds = [p for p in load_predictions("ocr_gray", "hybrid") if p["split"] == split]
    counts: collections.Counter = collections.Counter()
    rows = []
    for p in ocr_preds:
        r_doc = refs[p["document_id"]]
        for f in FIELDS:
            ref = r_doc[f]
            if ref["status"] != "present":
                continue
            ok_ocr = p[f]["value"] is not None and MATCHERS[f](p[f]["value"], ref["value"])
            rp = ref_preds.get(p["document_id"], {}).get(f, {})
            ok_ref = rp.get("value") is not None and MATCHERS[f](rp["value"], ref["value"])
            if ok_ocr:
                continue
            cause = "ocr_probable" if ok_ref else "regles_contexte"
            counts[(p["dataset"], f, cause)] += 1
            rows.append({"document_id": p["document_id"], "dataset": p["dataset"], "field": f,
                         "reference": ref["value"], "prediction_ocr": p[f]["value"],
                         "prediction_reference_text": rp.get("value"), "probable_cause": cause})
    _write_csv(ERRORS_DIR / f"error_attribution__{split}.csv", rows)
    table = [{"dataset": ds, "field": f, "ocr_probable": counts[(ds, f, "ocr_probable")],
              "regles_contexte": counts[(ds, f, "regles_contexte")]}
             for ds in ("sroie", "invoice_images") for f in FIELDS
             if counts[(ds, f, "ocr_probable")] + counts[(ds, f, "regles_contexte")]]
    _write_csv(TABLES_DIR / f"error_attribution__{split}.csv", table)
    for t in table:
        print(f"  {t['dataset']:15s} {t['field']:15s} OCR={t['ocr_probable']:4d} règles={t['regles_contexte']:4d}")


def ocr_quality(split: str = "test", config: str = "gray") -> None:
    """CER / WER de l'OCR Tesseract sur SROIE (référence = transcription officielle en rangées)."""
    from config.settings import PROCESSED_DIR
    from scripts.run_ocr import reference_in_rows
    from src.evaluation import cer, wer
    corpus = {json.loads(l)["document_id"]: json.loads(l)
              for l in (PROCESSED_DIR / "corpus.jsonl").open(encoding="utf-8")}
    cers, wers, secs = [], [], []
    for line in (PROCESSED_DIR / f"ocr_{config}.jsonl").open(encoding="utf-8"):
        o = json.loads(line)
        rec = corpus.get(o["document_id"])
        if not rec or rec["dataset"] != "sroie" or rec["split"] != split or o.get("error"):
            continue
        ref = reference_in_rows(rec)
        cers.append(cer(ref, o["text"]))
        wers.append(wer(ref, o["text"]))
        secs.append(o["ocr_seconds"] + o["preprocess_seconds"])
    row = {"config": config, "split": split, "dataset": "sroie", "n": len(cers),
           "cer_mean": round(statistics.mean(cers), 4), "cer_median": round(statistics.median(cers), 4),
           "wer_mean": round(statistics.mean(wers), 4), "wer_median": round(statistics.median(wers), 4),
           "mean_seconds": round(statistics.mean(secs), 3)}
    _write_csv(TABLES_DIR / f"ocr_quality__{split}.csv", [row])
    print(row)


def main() -> None:
    """Point d'entrée du script : lit les arguments de la ligne de commande et lance le traitement."""
    parser = argparse.ArgumentParser(description="Évaluation des méthodes d'extraction.")
    parser.add_argument("--source", default="reference")
    parser.add_argument("--split", default="validation", choices=["dev", "validation", "test"])
    parser.add_argument("--methods", nargs="+", default=list(METHODS))
    parser.add_argument("--suffix", default="", help="suffixe des fichiers de prédictions (ablation)")
    parser.add_argument("--tune-threshold", action="store_true")
    parser.add_argument("--ocr-configs", action="store_true", help="F1 de C selon le prétraitement d'image (dev)")
    parser.add_argument("--error-attribution", action="store_true", help="erreurs OCR vs règles + CER/WER du split")
    args = parser.parse_args()
    ensure_dirs()
    if args.error_attribution:
        error_attribution(args.split)
        ocr_quality(args.split)
        return
    if args.ocr_configs:
        ocr_config_extraction()
        return
    if args.tune_threshold:
        tune_threshold(args.source)
        return
    write_tables(args.source, args.split, args.methods, args.suffix)


if __name__ == "__main__":
    main()
