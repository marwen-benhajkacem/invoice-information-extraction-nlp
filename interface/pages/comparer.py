"""
interface/pages/comparer.py — Les trois méthodes appliquées au même document.

Objectif : voir concrètement ce qu'ajoute Levenshtein (B − A) et ce
qu'ajoutent le contexte et la validation (C − B).
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from config.settings import FIELD_LABELS_FR, FIELDS
from interface import components as ui
from interface.data import dataset_document, load_references
from interface.theme import METHOD_COLORS, METHOD_SHORT
from src.evaluation import MATCHERS
from src.pipeline import METHODS, extract


def render() -> None:
    """Affiche la comparaison A / B / C."""
    st.title("Comparer les trois méthodes")
    st.markdown('<p class="lead">Les trois méthodes partagent le même prétraitement et les mêmes expressions '
                'régulières. Une seule brique change à chaque fois : on peut donc attribuer chaque différence '
                'à une technique.</p>', unsafe_allow_html=True)
    c = st.columns(3, gap="medium")
    c[0].markdown(ui.method_card(METHOD_COLORS["regex"], "A · Regex", [
        "Libellés reconnus <b>à l'identique</b> (« total ttc » = « total ttc »).",
        "Règle simple : premier libellé du document, valeur sur sa ligne ou la suivante.",
        "Sert de <b>référence</b> (baseline)."]), unsafe_allow_html=True)
    c[1].markdown(ui.method_card(METHOD_COLORS["regex_lev"], "B · Regex + Levenshtein", [
        "Même règle que A, mais un libellé mal lu est accepté si sa similarité ≥ 0,80.",
        "Mesure l'apport de <b>Levenshtein seul</b>.",
        "Limite : il retrouve des libellés… et en invente parfois (« ROC NO » ≈ « DOC NO »)."]), unsafe_allow_html=True)
    c[2].markdown(ui.method_card(METHOD_COLORS["hybrid"], "C · Hybride", [
        "Levenshtein + <b>score de contexte</b> (même ligne, rangée visuelle, libellés à éviter, tableaux).",
        "Puis <b>validation</b> : dates plausibles, HT ≤ TTC, HT + TVA = TTC.",
        "Mesure l'apport du contexte (C − B)."]), unsafe_allow_html=True)
    st.write("")

    a = st.session_state.get("analysis")
    with st.container(border=True):
        if a is not None:
            st.markdown(f"Document comparé : **{a['doc']['id']}** ({a['got']['kind']}). "
                        "Pour en changer, analysez un autre document dans « Analyse guidée ».")
            text, bboxes, doc_id = a["got"]["text"], a["got"]["bboxes"], a["doc"]["id"]
        else:
            st.markdown("Aucun document analysé : comparaison sur une facture synthétique de test.")
            doc = dataset_document("inv_batch1-0494")
            if doc is None:
                st.warning("Corpus absent : lancez `python -m scripts.prepare_corpus`.")
                return
            text, bboxes, doc_id = doc["rec"]["reference_text"], doc["rec"].get("line_bboxes"), doc["id"]

    results = {m: extract(text or "", m, doc_id, bboxes=bboxes) for m in METHODS}
    refs = load_references().get(doc_id, {})
    rows, correct = [], {m: 0 for m in METHODS}
    evaluable = 0
    for f in FIELDS:
        ref = refs.get(f)
        present = bool(ref and ref["status"] == "present")
        evaluable += present
        row = {"Champ": FIELD_LABELS_FR[f],
               "Référence": ref["value"] if present else ("non annoté" if ref else "—")}
        for m in METHODS:
            v = results[m][f]["value"]
            mark = ""
            if present:
                ok = v is not None and MATCHERS[f](v, ref["value"])
                correct[m] += ok
                mark = "  ✓" if ok else "  ✗"
            row[METHOD_SHORT[m]] = ("Non détecté" if v is None else str(v)) + mark
        rows.append(row)
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

    k = st.columns(3)
    for col, m in zip(k, METHODS):
        score = f"{correct[m]} / {evaluable} champs justes" if evaluable else "pas de référence"
        col.metric(METHOD_SHORT[m], score, f"{results[m]['processing_time'] * 1000:.1f} ms", delta_color="off")

    diffs_ab = [FIELD_LABELS_FR[f] for f in FIELDS if results["regex"][f]["value"] != results["regex_lev"][f]["value"]]
    diffs_bc = [FIELD_LABELS_FR[f] for f in FIELDS if results["regex_lev"][f]["value"] != results["hybrid"][f]["value"]]
    st.markdown("#### Ce qui change sur ce document")
    st.markdown(f"- **A → B (Levenshtein)** : {', '.join(diffs_ab) if diffs_ab else 'aucun champ ne change'}.\n"
                f"- **B → C (contexte + validation)** : {', '.join(diffs_bc) if diffs_bc else 'aucun champ ne change'}.")
    for m in METHODS:
        if results[m]["warnings"]:
            st.caption(f"{METHOD_SHORT[m]} — avertissements : " + " ; ".join(results[m]["warnings"]))
    st.caption("✓ / ✗ : comparaison avec l'annotation du dataset. Les champs non annotés ne sont pas jugés.")


render()
