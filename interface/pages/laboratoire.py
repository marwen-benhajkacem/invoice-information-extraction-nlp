"""
interface/pages/laboratoire.py — Laboratoire TALN : manipuler les techniques du projet.

    Levenshtein  : matrice de programmation dynamique, chemin optimal, opérations, décision du système
    Regex        : tester les motifs du projet sur un texte, voir les correspondances surlignées
    Normalisation: dates, montants, libellés, tokens
Toutes les fonctions appelées viennent de src/ et config/.
"""

from __future__ import annotations

import html

import pandas as pd
import streamlit as st

from config.field_patterns import (AMOUNT_PATTERN, DATE_PATTERNS, DISCRIMINANT_TERMS, INVOICE_NUMBER_PATTERN,
                                   VALUE_AFTER_LABEL)
from interface import components as ui
from interface.theme import MARKER
from src.fuzzy_matching import MIN_FUZZY_LENGTH, compare_label
from src.levenshtein import (damerau_levenshtein_distance, hamming_distance, levenshtein_alignment,
                             levenshtein_matrix, normalized_similarity)
from src.normalization import normalize_date, normalize_label, parse_amount
from src.pipeline import TUNED_THRESHOLD
from src.tokenization import tokenize, whitespace_tokenize

# Paires réellement rencontrées dans le projet (OCR, transcriptions).
PRESETS = {
    "TOTAI → TOTAL": ("totai incl gst", "total incl gst"),
    "lnvoice → invoice": ("lnvoice no", "invoice no"),
    "mots collés": ("round d total", "rounded total"),
    "faux positif": ("roc no", "doc no"),
    "HT ≠ TTC": ("total ht", "total ttc"),
}
OP_FR = {"correspondance": "=", "substitution": "substitution", "insertion": "insertion", "suppression": "suppression"}


def _levenshtein() -> None:
    ui.explain("Distance de Levenshtein",
               "D[i][j] = coût minimal pour transformer les i premiers caractères du mot observé en les j premiers du "
               "libellé. On remplit la matrice ligne par ligne ; la distance est la case en bas à droite. Le chemin "
               "surligné est une suite d'opérations de coût minimal.",
               "L'OCR remplace, ajoute ou oublie des lettres ; la distance mesure cet écart et le seuil décide.",
               "Distance d'édition, programmation dynamique ; Hamming et Damerau en comparaison.")
    choice = st.pills("Exemples réels", list(PRESETS), default="TOTAI → TOTAL")
    obs0, exp0 = PRESETS.get(choice or "TOTAI → TOTAL")
    c1, c2, c3 = st.columns([1, 1, 0.9])
    obs = c1.text_input("Texte observé (après OCR)", obs0, key=f"obs_{choice}")
    exp = c2.text_input("Libellé attendu (dictionnaire)", exp0, key=f"exp_{choice}")
    thr = c3.slider("Seuil de similarité", 0.50, 1.00, float(TUNED_THRESHOLD), 0.05,
                    help="Valeur retenue sur le dev : 0,80")
    path, ops = levenshtein_alignment(obs, exp)
    dist = sum(op != "correspondance" for op, _, _ in ops)
    sim = normalized_similarity(obs, exp)
    accepted, _, _ = compare_label(obs, exp, thr)
    m = st.columns(4)
    m[0].metric("Distance de Levenshtein", dist)
    m[1].metric("Similarité 1 − d / max", ui.fr(sim, 3))
    m[2].metric("Damerau (transposition)", damerau_levenshtein_distance(obs, exp))
    try:
        m[3].metric("Hamming", hamming_distance(obs, exp))
    except ValueError:
        m[3].metric("Hamming", "—", help="Seulement pour deux chaînes de même longueur.")
    if accepted:
        st.success(f"Le système ACCEPTE « {obs} » comme « {exp} ».", icon=":material/check_circle:")
    else:
        why = []
        if sim < thr:
            why.append(f"similarité {ui.fr(sim, 2)} < seuil {ui.fr(thr, 2)}")
        if len(exp) < MIN_FUZZY_LENGTH and obs != exp:
            why.append(f"libellé de moins de {MIN_FUZZY_LENGTH} caractères : égalité exacte exigée")
        if any(ch.isdigit() for ch in obs + exp) and obs != exp:
            why.append("présence de chiffres : égalité exacte exigée")
        disc = sorted({w for w in (obs.split() + exp.split()) if w in DISCRIMINANT_TERMS}
                      - (set(obs.split()) & set(exp.split())))
        if disc:
            why.append(f"mot discriminant différent ({', '.join(disc)}) : refusé quel que soit le seuil")
        if not why:
            why.append("un mot discriminant (ht/ttc, incl/excl…) diffère, ou un mot court n'est pas identique")
        st.error(f"Le système REFUSE : {'; '.join(why)}.", icon=":material/block:")

    if len(obs) <= 24 and len(exp) <= 24:
        D = levenshtein_matrix(obs, exp)
        df = pd.DataFrame(D, index=[f"{i}·{c}" for i, c in enumerate("ε" + obs)],
                          columns=[f"{j}·{c}" for j, c in enumerate("ε" + exp)])
        on_path = set(path)

        def color(data: pd.DataFrame) -> pd.DataFrame:
            styles = pd.DataFrame("", index=data.index, columns=data.columns)
            for i, j in on_path:
                styles.iat[i, j] = f"background-color:{MARKER}; font-weight:600"
            styles.iat[len(obs), len(exp)] += "; outline:2px solid #4B3BB5"
            return styles

        left, right = st.columns([1.6, 1])
        left.markdown("**Matrice D** (chemin optimal surligné)")
        left.dataframe(df.style.apply(color, axis=None), width="stretch")
        right.markdown("**Opérations du chemin**")
        right.dataframe(pd.DataFrame([{"opération": OP_FR[o], "observé": a or "∅", "attendu": b or "∅"}
                                      for o, a, b in ops if o != "correspondance"] or
                                     [{"opération": "aucune", "observé": "", "attendu": ""}]),
                        hide_index=True, width="stretch")
        right.latex(r"D[i,j]=\min\begin{cases}D[i-1,j]+1\\D[i,j-1]+1\\D[i-1,j-1]+c\end{cases}")
    else:
        st.caption("Matrice affichée pour des chaînes de 24 caractères au plus.")


PATTERNS = {
    "Date numérique (même séparateur)": DATE_PATTERNS["numeric"],
    "Date ISO (AAAA-MM-JJ)": DATE_PATTERNS["iso"],
    "Date avec mois en lettres": DATE_PATTERNS["textual_dmy"],
    "Montant (2 ou 3 décimales)": AMOUNT_PATTERN,
    "N° de facture (baseline)": INVOICE_NUMBER_PATTERN,
}
SAMPLE = ("INVOICE NO : INV-0012   DATE : 25/12/2018   DUE : 2019-01-24\n"
          "ITEM FZ02 - 6/54  QTY 2   4.00   8.00\nGST 6.00% 0.48\nTOTAL INCL GST : RM 1,208.48\nCHANGE 1.52")


def _regex() -> None:
    ui.explain("Expressions régulières",
               "Un motif décrit un ensemble de chaînes (un langage régulier). Le moteur `re` parcourt le texte et "
               "renvoie chaque correspondance avec sa position (`re.finditer`).",
               "Les regex trouvent tous les candidats ; « FZ02 - 6/54 » n'est pas une date grâce à la référence arrière.",
               "Syntaxe, groupes, `?` `+` `{n,m}`, `\\b`, `\\d`, référence arrière `\\1`.")
    name = st.selectbox("Motif du projet (config/field_patterns.py)", list(PATTERNS))
    pattern = PATTERNS[name]
    st.code(pattern.pattern, language="regex")
    text = st.text_area("Texte à analyser", SAMPLE, height=140)
    spans, rows = [], []
    for m in pattern.finditer(text):
        key = "date" if "date" in m.groupdict() else ("amount" if "amount" in m.groupdict() else "ref")
        s, e = m.span(key) if m.groupdict().get(key) is not None else m.span()
        spans.append((s, e))
        rows.append({"correspondance": text[s:e], "début": s, "fin": e, "groupes": {k: v for k, v in m.groupdict().items() if v}})
    out, last = [], 0
    for s, e in spans:
        out.append(html.escape(text[last:s]) + f'<mark class="rx">{html.escape(text[s:e])}</mark>')
        last = e
    out.append(html.escape(text[last:]))
    ui.html_block(f'<div class="receipt-wrap"><div class="receipt">{"".join(out)}</div></div>')
    st.write("")
    st.dataframe(pd.DataFrame(rows) if rows else pd.DataFrame([{"correspondance": "aucune"}]),
                 hide_index=True, width="stretch")
    with st.expander("Le motif « valeur après un libellé » (numéro de facture)"):
        st.code(VALUE_AFTER_LABEL.pattern, language="regex")
        st.markdown("Utilisé juste après la position d'un libellé reconnu (« Invoice No ») : séparateurs optionnels "
                    "(`:`, `#`, `°`, `No.`) puis une référence contenant au moins un chiffre.")


def _normalisation() -> None:
    ui.explain("Normalisation et tokenisation",
               "Les dates vont au format ISO, les montants en `Decimal`, les libellés en minuscules sans accents. "
               "La tokenisation par regex garde « 1,205.50 » ou « FAC-2026/045 » entiers.",
               "« 03/04/2019 » peut être le 3 avril ou le 4 mars ; « 1,205 » peut valoir 1,205 ou 1205.",
               "Normalisation (dates, nombres, casse, diacritiques), tokenisation.")
    a, b = st.columns(2, gap="large")
    with a:
        st.markdown("**Date**")
        raw = st.text_input("Date telle qu'écrite", "03/04/2019")
        conv = st.radio("Convention", ["JJ/MM (Europe, Malaisie)", "MM/JJ (États-Unis)", "Inconnue"], horizontal=True)
        nd = normalize_date(raw, day_first={"JJ/MM (Europe, Malaisie)": True, "MM/JJ (États-Unis)": False}.get(conv))
        st.markdown(f"→ `{nd.iso}` · statut **{nd.status}**" + (f" · {nd.note}" if nd.note else ""))
        st.markdown("**Montant**")
        amt = st.text_input("Montant tel qu'écrit", "1 205,000 TND")
        na = parse_amount(amt)
        st.markdown(f"→ `Decimal('{na.value}')` · devise **{na.currency or 'non indiquée'}**"
                    + (f" · {na.note}" if na.note else ""))
    with b:
        st.markdown("**Libellé**")
        lab = st.text_input("Libellé", "Montant T.T.C. :")
        st.markdown(f"→ `{normalize_label(lab)}`")
        st.markdown("**Tokenisation**")
        tx = st.text_input("Ligne", "TOTAL:RM1,205.50 FAC-2026/045 25/12/2018")
        st.markdown("Naïve (espaces) : " + " · ".join(f"`{t}`" for t in whitespace_tokenize(tx)))
        st.dataframe(pd.DataFrame([{"token": t.text, "type": t.kind} for t in tokenize(tx)]),
                     hide_index=True, width="stretch")


def render() -> None:
    """Affiche le laboratoire."""
    st.title("Laboratoire TALN")
    st.markdown('<p class="lead">Manipulez les techniques TALN avec les vraies fonctions du projet : '
                'distance d\'édition, expressions régulières, normalisation.</p>', unsafe_allow_html=True)
    t1, t2, t3 = st.tabs(["Distance de Levenshtein", "Expressions régulières", "Normalisation et tokens"])
    with t1:
        _levenshtein()
    with t2:
        _regex()
    with t3:
        _normalisation()


render()
