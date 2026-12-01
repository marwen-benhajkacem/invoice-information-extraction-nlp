"""
interface/charts.py — Graphiques interactifs (Altair) de l'application.

Règles suivies : une couleur FIXE par méthode (A bleu, B orange, C aqua),
un seul axe des ordonnées par graphique, grille discrète, info-bulle au survol
sur chaque barre ou point, valeurs affichées seulement quand c'est utile.
Les données viennent toujours des tableaux réellement calculés (results/tables).
"""

from __future__ import annotations

import altair as alt
import pandas as pd

from interface.theme import INK, METHOD_COLORS, METHOD_SHORT, MUTED

FONT = "IBM Plex Sans"
METHOD_ORDER = ["regex", "regex_lev", "hybrid"]


def _style(chart: alt.Chart, height=300) -> alt.Chart:
    """Apparence commune : police, axes discrets, pas de cadre."""
    return (chart.properties(height=height)
            .configure(font=FONT)
            .configure_view(strokeWidth=0)
            .configure_axis(labelColor=MUTED, titleColor=MUTED, gridColor="#E6EBE8", domainColor="#C9D2CD",
                            labelFontSize=12, titleFontSize=12, tickColor="#C9D2CD")
            .configure_legend(labelColor=INK, titleColor=MUTED, orient="top", labelFontSize=12)
            .configure_title(color=INK, fontSize=14, anchor="start", font="IBM Plex Sans Condensed"))


def method_scale() -> alt.Scale:
    """Échelle de couleurs des méthodes (ordre fixe, jamais recyclé)."""
    return alt.Scale(domain=[METHOD_SHORT[m] for m in METHOD_ORDER],
                     range=[METHOD_COLORS[m] for m in METHOD_ORDER])


def grouped_methods(df: pd.DataFrame, x: str, y: str, x_title: str, y_title: str,
                    tooltip_extra: list | None = None, height: int = 300, order: list | None = None) -> alt.Chart:
    """Barres groupées A / B / C pour chaque catégorie `x` (df contient une colonne `method`) ; `order` fixe l'ordre des catégories."""
    data = df.copy()
    data["Méthode"] = data["method"].map(METHOD_SHORT)
    tooltips = [alt.Tooltip(x, title=x_title), alt.Tooltip("Méthode"), alt.Tooltip(y, title=y_title, format=".3f")]
    tooltips += tooltip_extra or []
    base = alt.Chart(data).encode(
        x=alt.X(f"{x}:N", title=None, sort=order, axis=alt.Axis(labelAngle=0, labelLimit=180)),
        xOffset=alt.XOffset("Méthode:N", sort=[METHOD_SHORT[m] for m in METHOD_ORDER]),
        y=alt.Y(f"{y}:Q", title=y_title, scale=alt.Scale(domain=[0, 1.05])),
        color=alt.Color("Méthode:N", scale=method_scale(), title=None),
        tooltip=tooltips,
    )
    bars = base.mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4, size=26)
    labels = base.mark_text(dy=-7, fontSize=10, color=INK).encode(text=alt.Text(f"{y}:Q", format=".2f"))
    return _style(bars + labels, height)


def simple_bars(df: pd.DataFrame, x: str, y: str, color: str, x_title: str, y_title: str,
                fmt: str = ".2f", height: int = 260, domain: list | None = None) -> alt.Chart:
    """Barres d'une seule série (une couleur), avec valeurs et info-bulles."""
    yscale = alt.Scale(domain=domain) if domain else alt.Undefined
    base = alt.Chart(df).encode(
        x=alt.X(f"{x}:N", title=x_title, sort=None, axis=alt.Axis(labelAngle=0)),
        y=alt.Y(f"{y}:Q", title=y_title, scale=yscale),
        tooltip=[alt.Tooltip(x, title=x_title), alt.Tooltip(y, title=y_title, format=fmt)],
    )
    bars = base.mark_bar(color=color, cornerRadiusTopLeft=4, cornerRadiusTopRight=4, size=34)
    labels = base.mark_text(dy=-7, fontSize=11, color=INK).encode(text=alt.Text(f"{y}:Q", format=fmt))
    return _style(bars + labels, height)


def stacked(df: pd.DataFrame, x: str, y: str, color: str, domain: list, range_: list,
            x_title: str, y_title: str, height: int = 280, horizontal: bool = False,
            order: list | None = None) -> alt.Chart:
    """Barres empilées (ex. répartition des erreurs par type) ; `order` fixe l'ordre des catégories."""
    enc_x = alt.X(f"{x}:N", title=x_title, sort=order, axis=alt.Axis(labelAngle=0, labelOverlap=False))
    enc_y = alt.Y(f"sum({y}):Q", title=y_title)
    if horizontal:
        enc_x = alt.X(f"sum({y}):Q", title=y_title)
        enc_y = alt.Y(f"{x}:N", title=x_title, sort=order, axis=alt.Axis(labelLimit=220, labelOverlap=False))
    chart = alt.Chart(df).mark_bar(stroke="#fff", strokeWidth=1.5).encode(
        x=enc_x, y=enc_y,
        color=alt.Color(f"{color}:N", scale=alt.Scale(domain=domain, range=range_), title=None),
        tooltip=[alt.Tooltip(x, title=x_title), alt.Tooltip(color, title="Catégorie"), alt.Tooltip(y, title=y_title)],
    )
    # En horizontal, une hauteur FIXE PAR BARRE (Step) garantit des barres lisibles et toutes les étiquettes.
    return _style(chart, alt.Step(30) if horizontal else height)


def line_threshold(df: pd.DataFrame, chosen: float, height: int = 300) -> alt.Chart:
    """Micro-F1 en fonction du seuil de Levenshtein (une ligne par méthode × dataset)."""
    data = df.copy()
    data["Méthode"] = data["method"].map(METHOD_SHORT)
    data["Dataset"] = data["dataset"].map({"sroie": "SROIE", "invoice_images": "Factures"})
    base = alt.Chart(data).encode(
        x=alt.X("threshold:Q", title="Seuil de similarité normalisée", scale=alt.Scale(domain=[0.58, 1.02])),
        y=alt.Y("micro_f1:Q", title="Micro-F1 (dev, texte OCR)", scale=alt.Scale(domain=[0.3, 1.0])),
        color=alt.Color("Méthode:N", scale=method_scale(), title=None),
        strokeDash=alt.StrokeDash("Dataset:N", title=None),
        tooltip=["Méthode", "Dataset", alt.Tooltip("threshold", title="Seuil"),
                 alt.Tooltip("micro_f1", title="Micro-F1", format=".3f")],
    )
    lines = base.mark_line(strokeWidth=2) + base.mark_point(size=60, filled=True)
    rule = alt.Chart(pd.DataFrame({"x": [chosen]})).mark_rule(color=MUTED, strokeDash=[3, 3]).encode(x="x:Q")
    return _style(lines + rule, height)


def candidate_scores(df: pd.DataFrame, height: int = 140) -> alt.Chart:
    """Scores des candidats d'un champ (le retenu en violet, les autres en gris)."""
    chart = alt.Chart(df).mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4, size=16).encode(
        x=alt.X("score:Q", title="Score de contexte"),
        y=alt.Y("candidat:N", title=None, sort="-x", axis=alt.Axis(labelLimit=260)),
        color=alt.Color("rôle:N", scale=alt.Scale(domain=["retenu", "alternative"], range=["#4B3BB5", "#B9C4BF"]),
                        title=None),
        tooltip=["candidat", "rôle", alt.Tooltip("score", format=".2f"), "preuve"],
    )
    return _style(chart, height)


def stacked_variants(df: pd.DataFrame, height: int = 300) -> alt.Chart:
    """Barres groupées des variantes d'ablation de la méthode C (C complète, sans Levenshtein, sans rangées)."""
    order = ["C complète", "sans Levenshtein", "sans rangées visuelles"]
    base = alt.Chart(df).encode(
        x=alt.X("groupe:N", title=None, axis=alt.Axis(labelAngle=0)),
        xOffset=alt.XOffset("variante:N", sort=order),
        y=alt.Y("micro_f1:Q", title="Micro-F1", scale=alt.Scale(domain=[0, 1.05])),
        color=alt.Color("variante:N", sort=order, title=None,
                        scale=alt.Scale(domain=order, range=["#1baf7a", "#eb6834", "#8a8a85"])),
        tooltip=["groupe", "variante", alt.Tooltip("micro_f1", title="Micro-F1", format=".3f")],
    )
    bars = base.mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4, size=26)
    labels = base.mark_text(dy=-7, fontSize=10, color=INK).encode(text=alt.Text("micro_f1:Q", format=".2f"))
    return _style(bars + labels, height)
