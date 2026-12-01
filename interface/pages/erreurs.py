"""
interface/pages/erreurs.py — Explorateur des erreurs réellement observées.

Filtres (texte, dataset, méthode, champ, type d'erreur), répartition, origine
probable (OCR ou règles), liste détaillée et cas commentés.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from config.settings import FIELD_LABELS_FR, METHOD_LABELS_FR
from interface import charts
from interface import components as ui
from interface.data import read_errors, read_table

TYPES = {"mauvaise_valeur": "Mauvaise valeur", "non_detecte": "Non détecté", "faux_positif_champ_absent": "Faux positif"}

# Cas réellement observés et analysés (README.md).
CASES = [
    ("sroie_X51005444041", "TTC", "TOTAL SAVING 0.00 TOTAL 81.00",
     "Deux libellés sur la même rangée : « total » de « total saving » est relié à 0.00.",
     "Ajouter « total saving » aux libellés à éviter — à évaluer sur un NOUVEAU test."),
    ("sroie_X51005361906", "TTC", "TOTAL : 25.80 1.55",
     "La ligne « TOTAL » donne le HT puis la taxe ; le TTC (27.35) est sur une autre ligne.",
     "Vérifier HT + TVA = TTC entre lignes voisines."),
    ("sroie_X00016469670 (OCR)", "N°", "ROC NO: 538358-H",
     "Faux positif de Levenshtein : « roc no » (n° de société) ≈ « doc no » (d = 1).",
     "Ajouter « roc no » aux libellés à éviter ; nettoyer les guillemets OCR autour de « Invoice No »."),
    ("sroie_X51005200931 (OCR)", "Date", "Date. 09/02/2078",
     "L'OCR lit « 2078 » : la date est marquée « Vérification nécessaire » mais reste fausse.",
     "Rejeter les années improbables (la bonne date n'est alors plus disponible)."),
    ("inv_batch1-0098", "TTC", "Net worth 1,99 · VAT 0,20 · Gross worth 2,19",
     "La référence du dataset vaut le Net worth : c'est l'ANNOTATION qui est incohérente.",
     "Aucune (on ne corrige jamais une référence) : le score est légèrement sous-estimé."),
]


def render() -> None:
    """Affiche l'explorateur d'erreurs."""
    st.title("Analyse des erreurs")
    st.markdown('<p class="lead">Chaque erreur est un cas réel du split choisi. Une valeur fausse compte à la fois '
                'comme faux positif et faux négatif ; un champ non annoté n\'est jamais compté.</p>',
                unsafe_allow_html=True)
    with st.container(border=True):
        c = st.columns(4)
        split = c[0].selectbox("Partie", ["test", "validation"])
        source = c[1].selectbox("Texte analysé", ["reference", "ocr_gray"],
                                format_func=lambda s: "Transcription" if s == "reference" else "OCR Tesseract")
        dataset = c[2].selectbox("Dataset", ["sroie", "invoice_images"],
                                 format_func=lambda d: "SROIE" if d == "sroie" else "Factures")
        method = c[3].selectbox("Méthode", ["hybrid", "regex_lev", "regex"], format_func=lambda m: METHOD_LABELS_FR[m])
    err = read_errors(f"errors__{source}__{method}__{split}__{dataset}.csv")
    if err is None:
        st.info("Fichier d'erreurs absent pour cette combinaison : lancez `python -m scripts.run_evaluation`.")
        return
    err = err.copy()
    err["Champ"] = err.field.map(FIELD_LABELS_FR)
    err["Type"] = err.error_type.map(TYPES).fillna(err.error_type)
    fields = st.multiselect("Champs", sorted(err.Champ.unique()), default=sorted(err.Champ.unique()))
    view = err[err.Champ.isin(fields)]

    k = st.columns(3)
    k[0].metric("Erreurs affichées", len(view))
    k[1].metric("Dont non détectées", int((view.error_type == "non_detecte").sum()))
    k[2].metric("Dont mauvaises valeurs", int((view.error_type == "mauvaise_valeur").sum()))

    left, right = st.columns([1.2, 1], gap="large")
    with left:
        st.markdown("**Répartition par champ et par type**")
        if not view.empty:
            counts = view.groupby(["Champ", "Type"]).size().reset_index(name="n")
            st.altair_chart(charts.stacked(counts, "Champ", "n", "Type", list(TYPES.values()),
                                           ["#4B3BB5", "#B9C4BF", "#B83227"], "Champ", "Nombre d'erreurs",
                                           order=[FIELD_LABELS_FR[f] for f in FIELD_LABELS_FR]),
                            width="stretch")
    with right:
        st.markdown("**Origine probable des erreurs sur OCR (test, méthode C)**")
        att = read_table("error_attribution__test.csv")
        if att is not None:
            long = att.melt(id_vars=["dataset", "field"], value_vars=["ocr_probable", "regles_contexte"],
                            var_name="cause", value_name="n")
            long["cause"] = long.cause.map({"ocr_probable": "OCR (correct sur la transcription)",
                                            "regles_contexte": "Règles / contexte"})
            long["Champ"] = (long.dataset.map({"sroie": "SROIE", "invoice_images": "Factures"}) + " · "
                             + long.field.map(FIELD_LABELS_FR))
            st.altair_chart(charts.stacked(long, "Champ", "n", "cause",
                                           ["OCR (correct sur la transcription)", "Règles / contexte"],
                                           ["#eb6834", "#2a78d6"], "", "Erreurs", horizontal=True, height=230),
                            width="stretch")
            share = att.ocr_probable.sum() / max(att.ocr_probable.sum() + att.regles_contexte.sum(), 1)
            st.caption(f"{share:.0%} des erreurs sur OCR disparaissent quand on part de la transcription : "
                       "hypothèse d'une cause OCR (pas une preuve).")

    st.markdown("**Liste des erreurs**")
    query = st.text_input("Rechercher (document, valeur, preuve)", placeholder="ex. TOTAL, X5100…")
    shown = view
    if query:
        mask = view.apply(lambda r: query.lower() in " ".join(map(str, r.values)).lower(), axis=1)
        shown = view[mask]
    st.dataframe(shown[["document_id", "Champ", "reference", "prediction", "Type", "status", "evidence"]]
                 .rename(columns={"document_id": "Document", "reference": "Référence", "prediction": "Prédiction",
                                  "status": "Statut", "evidence": "Ligne-preuve"}),
                 hide_index=True, width="stretch", height=320)
    docs = shown.document_id.unique().tolist()
    if docs:
        c1, c2 = st.columns([2, 1])
        pick = c1.selectbox("Ouvrir un document de cette liste dans l'analyse guidée", docs)
        if c2.button("Préparer l'analyse", icon=":material/open_in_new:", width="stretch"):
            st.session_state["preset_doc"] = pick
            st.switch_page("interface/pages/analyse.py")

    st.markdown("#### Cas commentés")
    for doc, field, line, cause, fix in CASES:
        with st.container(border=True):
            a, b = st.columns([1, 2])
            a.markdown(f"**{doc}** · {field}")
            a.code(line, language=None)
            b.markdown(f"**Cause probable** — {cause}\n\n**Piste** — {fix}")
    ui.html_block('<p class="muted">Analyse complète : README.md. Les règles n\'ont pas été modifiées '
                  'après le test pour corriger ces cas (sinon le score de test ne serait plus honnête).</p>')


render()
