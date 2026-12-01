"""
interface/components.py — Morceaux d'interface réutilisables, écrits en HTML.

Chaque fonction renvoie (ou affiche) un bloc cohérent avec le thème :
reçu avec preuves surlignées, fiche d'un champ, frise des étapes, encadré
pédagogique, lignes de chiffres « façon ticket », cartes de méthodes.
Tout texte venant d'un document est échappé (html.escape) avant affichage.
"""

from __future__ import annotations

import html
from typing import Optional

import streamlit as st

from config.settings import FIELD_LABELS_FR, FIELDS
from src.evaluation import MATCHERS

# Étiquettes courtes accrochées dans la marge du reçu.
FIELD_TAGS = {"supplier": "Fournisseur", "invoice_date": "Date", "invoice_number": "N°",
              "amount_ht": "HT", "amount_ttc": "TTC"}

STATUS_CHIPS = {
    "extracted": ('<span class="chip ok">Extrait</span>'),
    "calculated": ('<span class="chip calc">Valeur calculée</span>'),
    "ambiguous": ('<span class="chip review">Vérification nécessaire</span>'),
    "needs_review": ('<span class="chip review">Vérification nécessaire</span>'),
    "invalid": ('<span class="chip review">Invalide</span>'),
    "not_found": ('<span class="chip none">Non détecté</span>'),
}

PIPELINE_STEPS = ["Lecture", "Prétraitement", "Regex", "Levenshtein", "Contexte", "Validation", "Résultat"]


def html_block(markup: str) -> None:
    """Affiche du HTML (raccourci)."""
    st.markdown(markup, unsafe_allow_html=True)


def receipt(result: dict, title: str = "") -> str:
    """
    Le texte analysé, présenté comme un ticket de caisse : numéros de ligne,
    lignes-preuves surlignées et étiquette du champ dans la marge.
    """
    doc = result["_debug"]["doc"]
    tags: dict[int, list[str]] = {}
    for f in FIELDS:
        idx = result[f].get("line_index")
        if idx is not None and result[f].get("value") is not None:
            tags.setdefault(idx, []).append(FIELD_TAGS[f])
    rows = []
    for line in doc.lines:
        t = html.escape(line.text)
        tag_html = "".join(f'<span class="tag">{tg}</span>' for tg in tags.get(line.index, []))
        cls = "rl ev" if line.index in tags else "rl"
        rows.append(f'<div class="{cls}"><span class="n">{line.index:02d}</span><span class="t">{t}</span>'
                    f'<span>{tag_html}</span></div>')
    if not rows:
        rows.append('<div class="rl"><span class="n"></span><span class="t">(texte vide)</span><span></span></div>')
    head = f'<div class="head">{html.escape(title)}</div>' if title else ""
    return f'<div class="receipt-wrap"><div class="receipt">{head}{"".join(rows)}</div></div>'


def reference_chip(field: str, data: dict, reference: Optional[dict]) -> str:
    """Comparaison avec l'annotation du dataset, quand elle existe."""
    if not reference:
        return ""
    status = reference.get("status")
    if status != "present":
        label = {"not_annotated": "non annoté dans le dataset", "absent": "absent du document",
                 "illegible": "référence illisible", "ambiguous": "référence ambiguë"}.get(status, status)
        return f'<span class="chip na">{html.escape(str(label)).capitalize()}</span>'
    value = data.get("value")
    if value is not None and MATCHERS[field](value, reference["value"]):
        return '<span class="chip good">✓ conforme</span>'
    return f'<span class="chip bad">✗ attendu : {html.escape(str(reference["value"]))}</span>'


def stub(field: str, data: dict, reference: Optional[dict] = None) -> str:
    """Fiche d'un champ : valeur, statut, ligne-preuve, libellé reconnu, comparaison à la référence."""
    value = data.get("value")
    shown = html.escape(str(value)) if value is not None else "Non détecté"
    cls = "v" if value is not None else "v none"
    chip = STATUS_CHIPS.get(data.get("status"), "")
    evidence = data.get("evidence")
    ev = f'<div class="ev" title="{html.escape(str(evidence))}">{html.escape(str(evidence))}</div>' if evidence else ""
    meta = []
    lab = data.get("label")
    if lab:
        how = "exact" if lab["distance"] == 0 else f"Levenshtein d={lab['distance']}, sim={lab['similarity']:.2f}"
        meta.append(f"libellé « {html.escape(lab['observed'])} » → « {html.escape(lab['expected'])} » ({how})")
    raw = data.get("raw_value")
    if raw and str(raw) != str(value):
        meta.append(f"texte original : {html.escape(str(raw))}")
    ref = reference_chip(field, data, reference)
    return (f'<div class="stub"><div class="k"><span>{FIELD_LABELS_FR[field]}</span>{chip}</div>'
            f'<div class="{cls}">{shown}</div>{ev}<div class="meta">{"<br>".join(meta)}</div>'
            f'<div style="margin-top:.45rem">{ref}</div></div>')


def steps(done: int, labels: list[str] = PIPELINE_STEPS) -> str:
    """Frise des étapes du pipeline ; les `done` premières sont marquées comme réalisées."""
    items = "".join(f'<div class="step{" done" if i < done else ""}"><span class="dot">{i + 1}</span>{lab}</div>'
                    for i, lab in enumerate(labels))
    return f'<div class="steps">{items}</div>'


def explain(title: str, what: str, why: str, notions: str) -> None:
    """Encadré explicatif en trois colonnes : ce qui se passe, pourquoi, notions TALN."""
    html_block(f'<div class="explain"><b class="h">{title}</b><div class="grid">'
               f'<div><span>Ce qui se passe</span>{what}</div>'
               f'<div><span>Pourquoi</span>{why}</div>'
               f'<div><span>Notions TALN</span>{notions}</div></div></div>')


def ledger(rows: list[tuple[str, str]], highlight: Optional[int] = None) -> str:
    """Chiffres-clés présentés comme les lignes d'un ticket (libellé ...... valeur)."""
    out = []
    for k, (label, value) in enumerate(rows):
        cls = "row hl" if k == highlight else "row"
        out.append(f'<div class="{cls}"><span class="l">{html.escape(label)}</span><span class="dots"></span>'
                   f'<span class="r">{html.escape(value)}</span></div>')
    return f'<div class="ledger">{"".join(out)}</div>'


def method_card(color: str, title: str, lines: list[str]) -> str:
    """Carte décrivant une méthode (pastille de couleur = couleur des graphiques)."""
    body = "".join(f"<p>{ln}</p>" for ln in lines)
    return f'<div class="method"><h4><span class="sw" style="background:{color}"></span>{title}</h4>{body}</div>'


def station(num: int, title: str, text: str) -> str:
    """Carte d'une étape du pipeline (page d'accueil)."""
    return f'<div class="station"><div class="num">Étape {num}</div><h4>{title}</h4><p>{text}</p></div>'


def fr(x: float, digits: int = 3) -> str:
    """Nombre au format français (virgule décimale)."""
    return f"{x:.{digits}f}".replace(".", ",")
