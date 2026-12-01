"""
interface/pages/donnees.py — Les deux datasets : fiches, couverture des cinq champs, séparation, exemples.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from config.settings import FIELD_LABELS_FR, FIELDS, PROJECT_ROOT
from interface import charts
from interface import components as ui
from interface.data import load_corpus, read_table

STATUS_FR = {"present": "Annoté", "not_annotated": "Non annoté", "illegible": "Illisible", "ambiguous": "Ambigu",
             "absent": "Absent"}


def render() -> None:
    """Affiche la page des données."""
    st.title("Les données")
    st.markdown('<p class="lead">Deux datasets publics Kaggle, inspectés fichier par fichier. Aucune facture n\'a '
                'été inventée pour les expériences.</p>', unsafe_allow_html=True)
    a, b = st.columns(2, gap="large")
    with a, st.container(border=True):
        st.markdown("#### SROIE — tickets réels")
        ui.html_block(ui.ledger([("Documents", "973"), ("Origine", "ICDAR 2019, Malaisie"), ("Langue", "anglais"),
                                 ("Annotés", "fournisseur · date · total"), ("Non annotés", "n° · HT"),
                                 ("Séparation", "501 dev · 125 val · 347 test")]))
        st.caption("Le « total » est le montant payé taxes comprises (assimilé au TTC, avec réserve). "
                   "15 images en double, dont 7 touchent le test : effet mesuré < 0,3 point.")
    with b, st.container(border=True):
        st.markdown("#### High-Quality Invoice Images — factures")
        ui.html_block(ui.ledger([("Documents annotés", "1 413"), ("Origine", "Kaggle, licence ODbL"),
                                 ("Langue", "anglais, dates MM/JJ"), ("Annotés", "les 5 champs"),
                                 ("HT", "dérivé : total − taxe"), ("Séparation", "990 dev · 212 val · 211 test")]))
        st.caption("Documents SYNTHÉTIQUES (noms et adresses fictifs, un seul gabarit). 2 978 images copiées "
                   "(batch_3) et 1 ligne CSV en double ont été écartées.")

    st.markdown("#### Couverture des cinq champs")
    cov = read_table("annotation_coverage.csv")
    if cov is not None:
        long = cov.melt(id_vars=["dataset", "field"], var_name="statut", value_name="n")
        long = long[long.n > 0]
        long["Statut"] = long.statut.map(STATUS_FR)
        long["Champ"] = long.field.map(FIELD_LABELS_FR)
        c1, c2 = st.columns(2)
        for col, ds, title in ((c1, "sroie", "SROIE"), (c2, "invoice_images", "Factures")):
            col.markdown(f"**{title}**")
            col.altair_chart(charts.stacked(long[long.dataset == ds], "Champ", "n", "Statut",
                                            ["Annoté", "Non annoté", "Illisible", "Ambigu"],
                                            ["#1E7F55", "#C9D2CD", "#9A6A12", "#B83227"], "", "Documents",
                                            height=200, horizontal=True,
                                            order=[FIELD_LABELS_FR[f] for f in FIELDS]), width="stretch")
        st.info("Un champ « non annoté » est EXCLU de l'évaluation : il n'est ni juste ni faux. C'est pourquoi le "
                "numéro et le HT ne sont évalués que sur les factures synthétiques.", icon=":material/info:")

    corpus = load_corpus()
    if not corpus.empty:
        st.markdown("#### Séparation dev / validation / test")
        tab = corpus.groupby(["dataset", "split"]).size().unstack(fill_value=0)[["dev", "validation", "test"]]
        tab.index = tab.index.map({"sroie": "SROIE", "invoice_images": "Factures"})
        st.dataframe(tab, width="stretch")
        st.caption("dev : écrire les règles et régler le seuil · validation : vérifier · test : évalué une seule fois.")
        st.markdown("#### Exemples de documents (test)")
        cols = st.columns(4)
        sample = pd.concat([corpus[(corpus.dataset == d) & (corpus.split == "test")].head(2)
                            for d in ("sroie", "invoice_images")])
        for col, (_, rec) in zip(cols, sample.iterrows()):
            path = PROJECT_ROOT / rec["file_path"] if rec["file_path"] else None
            if path and path.exists():
                col.image(str(path), caption=rec["document_id"], width="stretch")
    st.caption("Images issues des datasets publics, affichées localement à des fins d'enseignement. "
               "Détails : README.md.")


render()
