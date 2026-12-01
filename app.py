"""
app.py — Point d'entrée de l'application Streamlit (interface de démonstration, en français).

Lancement :
    python -m streamlit run app.py      → http://localhost:8501   (Ctrl+C pour arrêter)

Rôle : configurer la page, appliquer le thème et déclarer la navigation. Le contenu
des pages est dans interface/pages/ ; toute la logique TALN vient de src/
(l'application n'implémente aucun algorithme elle-même).

Organisation (4 sections) :
    Découvrir   Accueil
    Analyser    Analyse guidée · Comparer les méthodes · Laboratoire TALN
    Résultats   Performances · Analyse des erreurs · Données
    Comprendre  Méthode

Confidentialité : les fichiers chargés restent en mémoire et ne quittent pas l'ordinateur.
"""

from __future__ import annotations

import streamlit as st

from interface import theme
from interface.data import load_corpus, tesseract_available
from src.pipeline import TUNED_THRESHOLD

st.set_page_config(page_title="Factures · Extraction d'informations (TALN)", page_icon=":material/receipt_long:",
                   layout="wide", initial_sidebar_state="expanded")
theme.inject()

pages = {
    "Découvrir": [
        st.Page("interface/pages/accueil.py", title="Accueil", icon=":material/home:", default=True),
    ],
    "Analyser": [
        st.Page("interface/pages/analyse.py", title="Analyse guidée", icon=":material/document_scanner:"),
        st.Page("interface/pages/comparer.py", title="Comparer les méthodes", icon=":material/compare_arrows:"),
        st.Page("interface/pages/laboratoire.py", title="Laboratoire TALN", icon=":material/science:"),
    ],
    "Résultats": [
        st.Page("interface/pages/performances.py", title="Performances", icon=":material/insights:"),
        st.Page("interface/pages/erreurs.py", title="Analyse des erreurs", icon=":material/bug_report:"),
        st.Page("interface/pages/donnees.py", title="Données", icon=":material/dataset:"),
    ],
    "Comprendre": [
        st.Page("interface/pages/methode.py", title="Méthode", icon=":material/tune:"),
    ],
}

with st.sidebar:
    st.markdown("<div class='cond' style='font-size:1.25rem;font-weight:700;color:#fff;margin:.2rem 0 .1rem'>"
                "Lecture de factures</div><div style='color:#C9DAD6;font-size:.82rem'>OCR · TALN · "
                "extraction d'informations</div>", unsafe_allow_html=True)

navigation = st.navigation(pages, position="sidebar", expanded=True)

with st.sidebar:
    st.divider()
    corpus = load_corpus()
    st.caption(f"Corpus : {len(corpus):,} documents".replace(",", " ") if not corpus.empty else "Corpus : non construit")
    st.caption(f"Seuil de Levenshtein : {TUNED_THRESHOLD:.2f} (réglé sur dev)")
    st.caption("OCR Tesseract : " + ("disponible" if tesseract_available() else "non installé"))
    st.caption("Traitement 100 % local")

navigation.run()
