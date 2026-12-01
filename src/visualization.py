"""
src/visualization.py — Graphiques du projet (matplotlib), générés UNIQUEMENT à partir
des tableaux réellement calculés dans results/tables/.

Rôle : appelé par scripts/explore_data.py (figures d'exploration) et
scripts/run_all.py / scripts/make_figures (figures de résultats). Si un tableau
n'existe pas, la figure correspondante n'est pas produite (aucune donnée inventée).

Choix graphiques : une couleur fixe par méthode (A bleu, B orange, C aqua),
un seul axe des ordonnées par graphique, grille légère, légende systématique,
valeurs affichées sur les barres principales seulement.
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from config.settings import FIELD_LABELS_FR, FIGURES_DIR, TABLES_DIR  # noqa: E402

METHOD_COLORS = {"regex": "#2a78d6", "regex_lev": "#eb6834", "hybrid": "#1baf7a"}
METHOD_NAMES = {"regex": "A — Regex", "regex_lev": "B — Regex + Levenshtein", "hybrid": "C — Hybride"}
DATASET_NAMES = {"sroie": "SROIE (tickets)", "invoice_images": "Invoice images (factures)"}
NEUTRAL = "#8a8a85"


def _read(name: str) -> list[dict]:
    path = TABLES_DIR / name
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _style(ax, title: str, ylabel: str) -> None:
    ax.set_title(title, fontsize=11, loc="left")
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", color="#e6e6e3", linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def _save(fig, name: str) -> Path:
    path = FIGURES_DIR / name
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# Exploration
# ---------------------------------------------------------------------------

def plot_exploration() -> list[Path]:
    """Figures d'exploration : couverture des annotations, dimensions des images, documents."""
    out = []
    corpus = _read("annotation_coverage.csv")
    if corpus:
        fields = list(FIELD_LABELS_FR)
        fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
        statuses = [("present", "#2a78d6", "Annoté (présent)"), ("not_annotated", "#d0d0cb", "Non annoté"),
                    ("illegible", "#eda100", "Illisible / non interprétable"), ("ambiguous", "#e87ba4", "Ambigu")]
        for ax, ds in zip(axes, ("sroie", "invoice_images")):
            rows = {r["field"]: r for r in corpus if r["dataset"] == ds}
            bottom = [0] * len(fields)
            for key, color, label in statuses:
                vals = [int(rows.get(f, {}).get(key, 0) or 0) for f in fields]
                ax.bar([FIELD_LABELS_FR[f] for f in fields], vals, bottom=bottom, color=color, label=label,
                       edgecolor="white", linewidth=1)
                bottom = [b + v for b, v in zip(bottom, vals)]
            _style(ax, f"Couverture des annotations — {DATASET_NAMES[ds]}", "Nombre de documents")
            ax.tick_params(axis="x", rotation=25)
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, fontsize=8)
        fig.tight_layout(rect=(0, 0.08, 1, 1))
        fig.savefig(FIGURES_DIR / "annotation_coverage.png", dpi=130)
        plt.close(fig)
        out.append(FIGURES_DIR / "annotation_coverage.png")

    dims = _read("image_dimensions.csv")
    if dims:
        fig, ax = plt.subplots(figsize=(6, 4))
        for i, ds in enumerate(("sroie", "invoice_images")):
            pts = [(int(r["width"]), int(r["height"])) for r in dims if r["dataset"] == ds]
            if pts:
                ax.scatter([p[0] for p in pts], [p[1] for p in pts], s=10, alpha=0.5,
                           color=["#2a78d6", "#eb6834"][i], label=f"{DATASET_NAMES[ds]} ({len(pts)})")
        _style(ax, "Dimensions des images", "Hauteur (pixels)")
        ax.set_xlabel("Largeur (pixels)")
        ax.legend(frameon=False, fontsize=8)
        out.append(_save(fig, "image_dimensions.png"))

    overview = _read("dataset_overview.csv")
    if overview:
        rows = [r for r in overview if r["dataset"] in DATASET_NAMES]
        fig, ax = plt.subplots(figsize=(6, 3.5))
        names = [DATASET_NAMES[r["dataset"]] for r in rows]
        vals = [int(r["images"]) for r in rows]
        bars = ax.bar(names, vals, color=["#2a78d6", "#eb6834"][:len(rows)], width=0.5)
        ax.bar_label(bars, padding=2, fontsize=9)
        _style(ax, "Images brutes par dataset (doublons inclus)", "Nombre d'images")
        out.append(_save(fig, "dataset_documents.png"))
    return out


# ---------------------------------------------------------------------------
# Résultats
# ---------------------------------------------------------------------------

def plot_f1_by_field(source: str, split: str) -> list[Path]:
    """F1 par champ et par méthode, pour une source de texte et un split."""
    rows = [r for r in _read(f"metrics_by_field__{source}__{split}.csv") if "approx" not in r["field"]]
    out = []
    for ds in ("sroie", "invoice_images"):
        sub = [r for r in rows if r["dataset"] == ds and int(r["evaluated"]) > 0]
        fields = [f for f in FIELD_LABELS_FR if any(r["field"] == f for r in sub)]
        if not fields:
            continue
        fig, ax = plt.subplots(figsize=(8, 3.8))
        width = 0.26
        for i, m in enumerate(("regex", "regex_lev", "hybrid")):
            vals = [next((float(r["f1"]) for r in sub if r["field"] == f and r["method"] == m), 0.0) for f in fields]
            bars = ax.bar([x + (i - 1) * width for x in range(len(fields))], vals, width - 0.02,
                          color=METHOD_COLORS[m], label=METHOD_NAMES[m])
            if m == "hybrid":
                ax.bar_label(bars, fmt="%.2f", padding=2, fontsize=8)
        ns = {f: next(r["evaluated"] for r in sub if r["field"] == f) for f in fields}
        ax.set_xticks(range(len(fields)), [f"{FIELD_LABELS_FR[f]}\n(n={ns[f]})" for f in fields], fontsize=8)
        ax.set_ylim(0, 1.08)
        _style(ax, f"F1 par champ — {DATASET_NAMES[ds]} — texte {source} — split {split}", "F1-score")
        ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper left")
        out.append(_save(fig, f"f1_by_field__{source}__{split}__{ds}.png"))
    return out


def plot_method_comparison(split: str) -> Path | None:
    """Micro-F1 des méthodes A, B, C pour chaque dataset et chaque source de texte."""
    data = {}
    for source in ("reference", "ocr_gray"):
        for r in _read(f"method_comparison__{source}__{split}.csv"):
            data[(source, r["dataset"], r["method"])] = float(r["micro_f1"])
    if not data:
        return None
    groups = [(s, d) for s in ("reference", "ocr_gray") for d in ("sroie", "invoice_images")
              if any(k[:2] == (s, d) for k in data)]
    fig, ax = plt.subplots(figsize=(9, 4))
    width = 0.26
    for i, m in enumerate(("regex", "regex_lev", "hybrid")):
        vals = [data.get((s, d, m), 0.0) for s, d in groups]
        bars = ax.bar([x + (i - 1) * width for x in range(len(groups))], vals, width - 0.02,
                      color=METHOD_COLORS[m], label=METHOD_NAMES[m])
        ax.bar_label(bars, fmt="%.2f", padding=2, fontsize=7)
    labels = [f"{DATASET_NAMES[d].split(' (')[0]}\n{'transcription' if s == 'reference' else 'OCR Tesseract'}"
              for s, d in groups]
    ax.set_xticks(range(len(groups)), labels, fontsize=8)
    ax.set_ylim(0, 1.1)
    _style(ax, f"Comparaison des méthodes (micro-F1) — split {split}", "Micro-F1")
    ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper left")
    return _save(fig, f"method_comparison__{split}.png")


def plot_ablation(split: str) -> Path | None:
    """Micro-F1 de C complète, sans Levenshtein et sans rangées visuelles."""
    variants = [("hybrid", "C complète"), ("hybrid__nolev", "C sans Levenshtein"), ("hybrid__norows", "C sans rangées visuelles")]
    values = {}
    for source in ("reference", "ocr_gray"):
        for suffix in ("", "__norows", "__nolev"):
            for r in _read(f"method_comparison__{source}__{split}{suffix}.csv"):
                if r["method"].startswith("hybrid"):
                    values[(source, r["dataset"], r["method"])] = float(r["micro_f1"])
    if not values:
        return None
    groups = [(s, d) for s in ("reference", "ocr_gray") for d in ("sroie", "invoice_images")]
    fig, ax = plt.subplots(figsize=(9, 4))
    colors = ["#1baf7a", "#eb6834", "#8a8a85"]
    width = 0.26
    for i, (key, label) in enumerate(variants):
        vals = [values.get((s, d, key), 0.0) for s, d in groups]
        bars = ax.bar([x + (i - 1) * width for x in range(len(groups))], vals, width - 0.02, color=colors[i], label=label)
        ax.bar_label(bars, fmt="%.2f", padding=2, fontsize=7)
    ax.set_xticks(range(len(groups)), [f"{DATASET_NAMES[d].split(' (')[0]}\n{'transcription' if s == 'reference' else 'OCR'}"
                                       for s, d in groups], fontsize=8)
    ax.set_ylim(0, 1.1)
    _style(ax, f"Ablation de la méthode C (micro-F1) — split {split}", "Micro-F1")
    ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper left")
    return _save(fig, f"ablation__{split}.png")


def plot_threshold() -> Path | None:
    """Micro-F1 en fonction du seuil de similarité (réglage sur le dev)."""
    rows = _read("threshold_tuning_dev.csv")
    if not rows:
        return None
    fig, ax = plt.subplots(figsize=(7, 4))
    styles = {("regex_lev", "sroie"): ("#eb6834", "-"), ("regex_lev", "invoice_images"): ("#eb6834", "--"),
              ("hybrid", "sroie"): ("#1baf7a", "-"), ("hybrid", "invoice_images"): ("#1baf7a", "--")}
    for (m, ds), (color, ls) in styles.items():
        pts = sorted((float(r["threshold"]), float(r["micro_f1"])) for r in rows if r["method"] == m and r["dataset"] == ds)
        if pts:
            ax.plot([p[0] for p in pts], [p[1] for p in pts], color=color, linestyle=ls, linewidth=2, marker="o",
                    markersize=5, label=f"{METHOD_NAMES[m]} — {DATASET_NAMES[ds].split(' (')[0]}")
    ax.axvline(0.8, color=NEUTRAL, linewidth=1, linestyle=":")
    ax.text(0.805, ax.get_ylim()[0] + 0.02, "seuil retenu 0.80", fontsize=8, color="#555")
    ax.set_xlabel("Seuil de similarité normalisée de Levenshtein")
    _style(ax, "Impact du seuil de similarité (dev, texte OCR)", "Micro-F1")
    ax.legend(frameon=False, fontsize=7)
    return _save(fig, "threshold_impact_dev.png")


def plot_ocr_configs() -> Path | None:
    """CER et F1 selon le prétraitement d'image (dev)."""
    rows = [r for r in _read("ocr_config_comparison.csv") if r["dataset"] == "sroie"]
    ext = {r["ocr_config"]: float(r["micro_f1_hybrid"]) for r in _read("ocr_config_extraction_dev.csv") if r["dataset"] == "sroie"}
    if not rows:
        return None
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    cfgs = [r["config"] for r in rows]
    bars = axes[0].bar(cfgs, [float(r["cer"]) for r in rows], color="#2a78d6", width=0.55)
    axes[0].bar_label(bars, fmt="%.2f", fontsize=8, padding=2)
    _style(axes[0], "CER de Tesseract selon le prétraitement (SROIE, dev)", "CER (plus bas = mieux)")
    if ext:
        bars = axes[1].bar(cfgs, [ext.get(c, 0) for c in cfgs], color="#1baf7a", width=0.55)
        axes[1].bar_label(bars, fmt="%.2f", fontsize=8, padding=2)
        _style(axes[1], "Impact sur l'extraction (méthode C, SROIE, dev)", "Micro-F1 (plus haut = mieux)")
    return _save(fig, "ocr_preprocessing_comparison.png")


def plot_errors(split: str) -> Path | None:
    """Répartition des erreurs sur OCR : probablement OCR vs règles / contexte."""
    rows = _read(f"error_attribution__{split}.csv")
    if not rows:
        return None
    fig, ax = plt.subplots(figsize=(8, 3.8))
    labels = [f"{DATASET_NAMES[r['dataset']].split(' (')[0]}\n{FIELD_LABELS_FR[r['field']]}" for r in rows]
    a = [int(r["ocr_probable"]) for r in rows]
    b = [int(r["regles_contexte"]) for r in rows]
    ax.bar(labels, a, color="#eb6834", label="Correct sur la transcription → erreur probablement due à l'OCR",
           edgecolor="white")
    ax.bar(labels, b, bottom=a, color="#2a78d6", label="Faux aussi sur la transcription → règles / contexte",
           edgecolor="white")
    ax.tick_params(axis="x", labelsize=7)
    _style(ax, f"Origine probable des erreurs de la méthode C sur OCR — split {split}", "Nombre d'erreurs")
    ax.legend(frameon=False, fontsize=7)
    return _save(fig, f"error_attribution__{split}.png")


def plot_times(split: str) -> Path | None:
    """Temps moyen d'extraction par document et par méthode."""
    rows = _read(f"method_comparison__reference__{split}.csv")
    if not rows:
        return None
    fig, ax = plt.subplots(figsize=(7, 3.5))
    labels, vals, colors = [], [], []
    for r in rows:
        labels.append(f"{METHOD_NAMES[r['method']].split(' — ')[0]}\n{DATASET_NAMES[r['dataset']].split(' (')[0]}")
        vals.append(float(r["mean_time_ms"]))
        colors.append(METHOD_COLORS[r["method"]])
    bars = ax.bar(labels, vals, color=colors, width=0.6)
    ax.bar_label(bars, fmt="%.1f", fontsize=8, padding=2)
    ax.tick_params(axis="x", labelsize=7)
    _style(ax, f"Temps moyen d'extraction par document (hors OCR) — {split}", "Millisecondes")
    return _save(fig, f"extraction_time__{split}.png")


def plot_all_results(split: str = "test") -> list[Path]:
    """Génère toutes les figures de résultats d'un split."""
    paths: list = []
    for source in ("reference", "ocr_gray"):
        paths += plot_f1_by_field(source, split)
    paths += [plot_method_comparison(split), plot_ablation(split), plot_threshold(), plot_ocr_configs(),
              plot_errors(split), plot_times(split)]
    return [p for p in paths if p]


if __name__ == "__main__":
    for p in plot_exploration() + plot_all_results("test") + plot_all_results("validation"):
        print(p)
