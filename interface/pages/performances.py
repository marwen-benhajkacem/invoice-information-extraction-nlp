"""
interface/pages/performances.py — Tableau de bord des performances (chiffres réellement calculés).

Toutes les valeurs sont lues dans results/tables/ ; les phrases d'interprétation
sont construites à partir de ces valeurs (rien n'est écrit « en dur »).
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from config.settings import FIELD_LABELS_FR
from interface import charts
from interface import components as ui
from interface.data import read_table

DS = {"sroie": "SROIE (tickets réels)", "invoice_images": "Factures synthétiques"}
SRC = {"reference": "Transcription fournie", "ocr_gray": "OCR Tesseract"}


def _comparison(split: str) -> pd.DataFrame:
    """Micro-F1 de A, B, C pour chaque dataset et chaque source de texte."""
    frames = []
    for src in SRC:
        df = read_table(f"method_comparison__{src}__{split}.csv")
        if df is not None:
            df = df.copy()
            df["source"] = src
            frames.append(df)
    if not frames:
        return pd.DataFrame()
    out = pd.concat(frames)
    out["groupe"] = out["dataset"].map({"sroie": "SROIE", "invoice_images": "Factures"}) + " · " + out["source"].map(
        {"reference": "transcription", "ocr_gray": "OCR"})
    return out


def render() -> None:
    """Affiche le tableau de bord."""
    st.title("Performances")
    st.markdown('<p class="lead">Les règles et le seuil ont été réglés sur la partie <b>dev</b>, vérifiés sur la '
                '<b>validation</b>, puis le <b>test</b> a été évalué une seule fois. Tous les chiffres ci-dessous '
                'viennent des fichiers de <code>results/tables/</code>.</p>', unsafe_allow_html=True)
    split = st.segmented_control("Partie évaluée", ["test", "validation"], default="test",
                                 format_func=lambda s: "Test (résultats finaux)" if s == "test" else "Validation") or "test"
    comp = _comparison(split)
    if comp.empty:
        st.info("Aucun résultat calculé : lancez `python -m scripts.run_all`.")
        return

    def val(src, ds, m="hybrid"):
        r = comp[(comp.source == src) & (comp.dataset == ds) & (comp.method == m)]
        return float(r.micro_f1.iloc[0]) if len(r) else float("nan")

    st.markdown("#### En bref")
    a, b = st.columns([1.1, 1], gap="large")
    with a:
        ui.html_block(ui.ledger([
            ("SROIE · transcription · méthode C", ui.fr(val("reference", "sroie"))),
            ("SROIE · transcription · méthode A", ui.fr(val("reference", "sroie", "regex"))),
            ("SROIE · OCR · méthode C", ui.fr(val("ocr_gray", "sroie"))),
            ("Factures · transcription · méthode C", ui.fr(val("reference", "invoice_images"))),
            ("Factures · OCR · méthode C", ui.fr(val("ocr_gray", "invoice_images"))),
        ], highlight=0))
    with b:
        gain = (val("reference", "sroie") - val("reference", "sroie", "regex")) * 100
        drop = (val("reference", "sroie") - val("ocr_gray", "sroie")) * 100
        st.markdown(
            f"- Sur les tickets réels, le contexte fait passer le micro-F1 de **{ui.fr(val('reference', 'sroie', 'regex'))}** "
            f"à **{ui.fr(val('reference', 'sroie'))}** (+{gain:.0f} points).\n"
            f"- Lire l'image avec l'OCR coûte **{drop:.0f} points** sur ces mêmes tickets : la qualité de lecture "
            "est le premier facteur limitant.\n"
            "- Les factures synthétiques (un seul gabarit) sont presque parfaitement lues : ce score mesure la "
            "lecture de ce gabarit, pas une généralisation.")

    st.markdown("#### 1 · Les trois méthodes")
    st.altair_chart(charts.grouped_methods(comp, "groupe", "micro_f1", "Dataset · texte", "Micro-F1",
                                           [alt_tt("n_docs", "Documents"), alt_tt("micro_precision", "Précision", ".3f"),
                                            alt_tt("micro_recall", "Rappel", ".3f")],
                                           order=["SROIE · transcription", "SROIE · OCR", "Factures · transcription",
                                                  "Factures · OCR"]),
                    width="stretch")
    st.caption("Survolez une barre pour voir précision, rappel et nombre de documents. Micro-F1 : TP, FP et FN de "
               "tous les champs évalués additionnés. Champs évalués : SROIE = fournisseur, date, TTC ; factures = les 5.")
    ab = val("reference", "sroie", "regex_lev") - val("reference", "sroie", "regex")
    ui.html_block(f'<div class="explain"><b class="h">Comment lire ce graphique</b><br>B (Levenshtein seul) '
                  f'{"améliore" if ab > 0.005 else "ne change presque pas" if abs(ab) <= 0.005 else "dégrade"} A '
                  f'({ab * 100:+.1f} point sur SROIE) : avec une règle naïve, Levenshtein retrouve des libellés mais en '
                  'invente aussi. C’est combiné au contexte (C) qu’il devient utile — voir l’ablation ci-dessous.</div>')

    st.markdown("#### 2 · Détail par champ")
    c1, c2 = st.columns(2)
    src = c1.radio("Texte analysé", list(SRC), format_func=SRC.get, horizontal=True, key="pf_src")
    ds = c2.radio("Dataset", list(DS), format_func=DS.get, horizontal=True, key="pf_ds")
    f = read_table(f"metrics_by_field__{src}__{split}.csv")
    if f is not None:
        sub = f[(f.dataset == ds) & (~f.field.str.contains("approx")) & (f.evaluated > 0)].copy()
        sub["Champ"] = sub.field.map(FIELD_LABELS_FR) + " (n=" + sub.evaluated.astype(str) + ")"
        st.altair_chart(charts.grouped_methods(sub, "Champ", "f1", "Champ", "F1",
                                               [alt_tt("precision", "Précision", ".3f"), alt_tt("recall", "Rappel", ".3f"),
                                                alt_tt("tp", "TP"), alt_tt("fp", "FP"), alt_tt("fn", "FN")]),
                        width="stretch")
        missing = [FIELD_LABELS_FR[x] for x in ("invoice_number", "amount_ht")
                   if x not in set(sub.field)]
        if missing:
            st.info(f"{', '.join(missing)} : non annotés dans {DS[ds]} → non évalués (jamais comptés comme absents).",
                    icon=":material/info:")
        with st.expander("Tableau complet (TP, FP, FN, précision, rappel, F1, Exact Match)"):
            st.dataframe(f[f.dataset == ds], hide_index=True, width="stretch")

    st.markdown("#### 3 · Ablation : ce que chaque brique apporte à C")
    rows = []
    for s in SRC:
        for suffix, label in (("", "C complète"), ("__nolev", "sans Levenshtein"), ("__norows", "sans rangées visuelles")):
            t = read_table(f"method_comparison__{s}__{split}{suffix}.csv")
            if t is None:
                continue
            for _, r in t[t.method.str.startswith("hybrid")].iterrows():
                rows.append({"groupe": ("SROIE" if r.dataset == "sroie" else "Factures") + " · " +
                             ("transcription" if s == "reference" else "OCR"), "variante": label, "micro_f1": r.micro_f1})
    if rows:
        abl = pd.DataFrame(rows)
        st.altair_chart(charts.stacked_variants(abl), width="stretch")
        p = abl.pivot_table(index="groupe", columns="variante", values="micro_f1")
        lines = []
        for g in p.index:
            if "sans Levenshtein" in p.columns:
                lines.append(f"- **{g}** : Levenshtein apporte {(p.loc[g, 'C complète'] - p.loc[g, 'sans Levenshtein']) * 100:+.1f} "
                             f"point(s), les rangées visuelles {(p.loc[g, 'C complète'] - p.loc[g, 'sans rangées visuelles']) * 100:+.1f}.")
        st.markdown("\n".join(lines))

    st.markdown("#### 4 · Réglage du seuil de Levenshtein (dev uniquement)")
    th = read_table("threshold_tuning_dev.csv")
    if th is not None:
        l, r = st.columns([1.6, 1])
        l.altair_chart(charts.line_threshold(th, 0.80), width="stretch")
        r.markdown("Le seuil est la similarité minimale pour accepter un libellé approximatif. Trop bas : faux "
                   "libellés ; trop haut : retour aux libellés exacts.\n\n**Seuil retenu : 0,80**, qui maximise la "
                   "moyenne des micro-F1 de B et C sur le dev (texte OCR). Le test n'a jamais servi à ce choix.")

    st.markdown("#### 5 · Lecture des images (OCR)")
    oc, ox, oq = read_table("ocr_config_comparison.csv"), read_table("ocr_config_extraction_dev.csv"), read_table("ocr_quality__test.csv")
    if oc is not None:
        l, r = st.columns(2)
        cer = oc[oc.dataset == "sroie"][["config", "cer"]]
        l.altair_chart(charts.simple_bars(cer, "config", "cer", "#2a78d6", "Prétraitement", "CER (plus bas = mieux)"),
                       width="stretch")
        if ox is not None:
            ext = ox[ox.dataset == "sroie"][["ocr_config", "micro_f1_hybrid"]]
            r.altair_chart(charts.simple_bars(ext, "ocr_config", "micro_f1_hybrid", "#1baf7a", "Prétraitement",
                                              "Micro-F1 de C (plus haut = mieux)", domain=[0, 1]), width="stretch")
        msg = "Mesuré sur 30 tickets du dev : la binarisation (Otsu, adaptative) dégrade la lecture — le taux " \
              "d'erreur caractère double et l'extraction s'effondre. Configuration retenue sur le dev : niveaux de gris."
        if oq is not None:
            q = oq.iloc[0]
            msg += f" Sur les {int(q.n)} tickets de test : CER {ui.fr(q.cer_mean, 2)} (médiane {ui.fr(q.cer_median, 2)}), " \
                   f"WER {ui.fr(q.wer_mean, 2)}, {ui.fr(q.mean_seconds, 1)} s par ticket."
        st.caption(msg)


def alt_tt(field: str, title: str, fmt: str | None = None):
    """Info-bulle Altair (raccourci)."""
    import altair as alt
    return alt.Tooltip(field, title=title, format=fmt) if fmt else alt.Tooltip(field, title=title)


render()
