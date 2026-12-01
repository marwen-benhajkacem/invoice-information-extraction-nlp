"""
interface/pages/methode.py — Méthode : protocole, formules, score, choix techniques, limites.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from interface import components as ui


def render() -> None:
    """Affiche la page « Méthode »."""
    st.title("Méthode")
    st.markdown('<p class="lead">Ce qui a été fait, dans quel ordre, avec quelles techniques — et ce que '
                'le projet ne prétend pas faire.</p>', unsafe_allow_html=True)

    t1, t2, t3, t4 = st.tabs(["Protocole expérimental", "Formules", "Choix techniques", "Limites et perspectives"])
    with t1:
        ui.html_block(ui.steps(4, ["dev : écrire les règles", "Seuil réglé (dev)", "Validation : vérifier",
                                   "Test : une seule fois"]))
        st.markdown(
            "- **Deux expériences** : (1) TALN sur la transcription fournie, sans erreur OCR ; (2) pipeline complet "
            "image → OCR → TALN.\n"
            "- **Trois méthodes** qui ne changent qu'une brique à la fois : A (regex, libellés exacts), "
            "B (+ Levenshtein), C (+ contexte et validation).\n"
            "- **Ablations** : C sans Levenshtein, C sans rangées visuelles ; 5 prétraitements d'image comparés.\n"
            "- **Honnêteté** : le critère de choix du seuil a été changé AVANT validation et test (le premier "
            "dégradait C) ; deux corrections génériques ont été faites APRÈS le test (exemple français hors corpus) "
            "et déclarées — test SROIE 0,863 → 0,857.")
        st.markdown("**Le score de contexte de la méthode C** (poids fixés sur le dev, ce n'est pas une probabilité)")
        st.dataframe(pd.DataFrame([
            ("Libellé sur la même ligne, avant la valeur", "3 × poids du libellé × proximité"),
            ("Libellé sur la même rangée visuelle, à gauche", "2,5 × poids du libellé"),
            ("Libellé seul sur la ligne précédente", "2 × poids du libellé"),
            ("Poids du libellé", "similarité + 0,3 × (mots − 1) + 1 si libellé spécifique"),
            ("Libellé à éviter (CHANGE, CASH, DUE DATE…)", "−5"),
            ("Colonne du bon type / d'un autre type dans un tableau", "+4 / −2"),
            ("Date improbable, HT supérieur au TTC", "−3"),
            ("Écart avec le 2ᵉ candidat < 0,25", "statut « Vérification nécessaire »"),
        ], columns=["Critère", "Effet"]), hide_index=True, width="stretch")
    with t2:
        a, b = st.columns(2, gap="large")
        with a:
            st.markdown("**Distance de Levenshtein (programmation dynamique)**")
            st.latex(r"D[i,0]=i,\quad D[0,j]=j")
            st.latex(r"D[i,j]=\min\big(D[i-1,j]+1,\;D[i,j-1]+1,\;D[i-1,j-1]+c\big)")
            st.latex(r"\text{sim}(a,b)=1-\frac{D[|a|,|b|]}{\max(|a|,|b|)}")
            st.markdown("**Qualité de l'OCR**")
            st.latex(r"\text{CER}=\frac{S+D+I}{N_{\text{caractères}}}\qquad \text{WER}=\frac{S+D+I}{N_{\text{mots}}}")
        with b:
            st.markdown("**Évaluation de l'extraction**")
            st.latex(r"P=\frac{TP}{TP+FP}\qquad R=\frac{TP}{TP+FN}\qquad F_1=\frac{2PR}{P+R}")
            st.markdown("- valeur juste → TP · valeur fausse → FP + FN · rien alors qu'attendu → FN\n"
                        "- valeur donnée pour un champ absent → FP · champ **non annoté → exclu**\n"
                        "- **micro** : on additionne TP, FP, FN de tous les champs ; **macro** : moyenne des F1 par champ\n"
                        "- comparaisons : dates en ISO, montants en `Decimal`, numéros en chaînes (zéros conservés)")
    with t3:
        st.dataframe(pd.DataFrame([
            ("Expressions régulières", "Candidats dates, montants, références ; référence arrière", "Principale", "config/field_patterns.py"),
            ("Distance de Levenshtein", "Libellés bruités par l'OCR ; seuil 0,80", "Principale", "src/levenshtein.py"),
            ("Programmation dynamique", "Matrice D, chemin optimal (laboratoire)", "Principale", "src/levenshtein.py"),
            ("Faux positifs / négatifs", "Protocole d'évaluation, analyse des erreurs", "Principale", "src/evaluation.py"),
            ("Segmentation, filtrage", "Lignes, blocs, rangées visuelles ; pas de stop words supprimés", "Prétraitement", "src/text_preprocessing.py"),
            ("Normalisation", "Unicode, casse, accents, dates ISO, montants Decimal", "Prétraitement", "src/normalization.py"),
            ("Tokenisation", "Regex qui garde dates, montants, références entiers", "Prétraitement", "src/tokenization.py"),
            ("Hamming, Damerau", "Implémentées, comparées dans le laboratoire", "Complémentaire", "src/levenshtein.py"),
            ("N-grammes", "Fenêtres de 1 à 4 mots comparées aux libellés (énumération)", "Complémentaire", "src/fuzzy_matching.py"),
            ("Modèle de langue, lissage, perplexité", "Non retenus : pas de tâche de prédiction de mot ici", "Non utilisé", "—"),
            ("BPE, stemming, lemmatisation", "Exclus : ils casseraient références et noms", "Non utilisé", "—"),
            ("WordNet, Wu-Palmer, TF-IDF, Word2Vec", "Non retenus : nos erreurs sont orthographiques", "Non utilisé", "—"),
        ], columns=["Technique", "Utilisation dans le projet", "Rôle", "Fichier"]),
            hide_index=True, width="stretch")
    with t4:
        a, b = st.columns(2, gap="large")
        a.markdown("**Limites**\n\n"
                   "- Factures synthétiques à gabarit unique : scores optimistes.\n"
                   "- Numéro et HT non évalués sur des documents réels (non annotés).\n"
                   "- L'OCR des tickets reste la première source d'erreur (CER 0,18).\n"
                   "- Règles surtout anglaises ; poids du score fixés à la main.")
        b.markdown("**Perspectives**\n\n"
                   "- Annotation humaine du numéro et du HT de SROIE (protocole et fichier prêts).\n"
                   "- Nouveaux libellés à éviter (« total saving », « roc no »), évalués sur un nouveau test.\n"
                   "- Correction OCR guidée par un modèle de langue de caractères.\n"
                   "- Comparaison avec un modèle de mise en page (LayoutLM).")


render()
