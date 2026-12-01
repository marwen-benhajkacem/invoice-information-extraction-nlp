"""
interface/pages/accueil.py — Page d'accueil : le sujet, un vrai ticket analysé, le parcours, le mode d'emploi.
"""

from __future__ import annotations

import streamlit as st

from config.settings import FIELD_LABELS_FR, FIELDS
from interface import components as ui
from interface.data import demo_analysis, read_table


def _score(source: str, dataset: str, method: str = "hybrid") -> str:
    """Micro-F1 test lu dans les tables (ou « — » si non calculé)."""
    df = read_table(f"method_comparison__{source}__test.csv")
    if df is None:
        return "—"
    row = df[(df.dataset == dataset) & (df.method == method)]
    return ui.fr(float(row.micro_f1.iloc[0])) if len(row) else "—"


def render() -> None:
    """Affiche la page d'accueil."""
    left, right = st.columns([1.25, 1], gap="large")
    with left:
        st.title("Lire une facture comme un comptable")
        ui.html_block('<p class="lead">Ce système de TALN retrouve automatiquement cinq informations dans un '
                      'ticket ou une facture — <b>fournisseur, date, numéro, montant HT, montant TTC</b> — et '
                      'montre pour chacune la ligne du document qui la justifie. Le texte vient d\'une '
                      'transcription ou de l\'OCR Tesseract ; l\'extraction repose sur deux techniques principales : '
                      'les <b>expressions régulières</b> et la <b>distance de Levenshtein</b>.</p>')
        st.markdown("#### Résultats sur les documents de test")
        ui.html_block(ui.ledger([
            ("Tickets réels SROIE · transcription", _score("reference", "sroie")),
            ("Tickets réels SROIE · OCR Tesseract", _score("ocr_gray", "sroie")),
            ("Factures synthétiques · transcription", _score("reference", "invoice_images")),
            ("Factures synthétiques · OCR Tesseract", _score("ocr_gray", "invoice_images")),
            ("Même tickets, regex seules (méthode A)", _score("reference", "sroie", "regex")),
        ], highlight=0))
        ui.html_block('<p class="muted">Micro-F1 de la méthode C (hybride) sur 347 tickets et 211 factures jamais '
                      'utilisés pour régler les règles. Détails dans la page « Performances ».</p>')
        c1, c2, _ = st.columns([1, 1, 0.6])
        c1.page_link("interface/pages/analyse.py", label="Analyser un document", icon=":material/document_scanner:")
        c2.page_link("interface/pages/performances.py", label="Voir les performances", icon=":material/insights:")
    with right:
        demo = demo_analysis()
        if demo is not None:
            ui.html_block(ui.receipt(demo["result"], f"Ticket de test {demo['id']} — preuves surlignées"))
        else:
            st.info("Le corpus n'est pas encore construit : lancez `python -m scripts.prepare_corpus`.")

    st.divider()
    st.subheader("Le parcours d'un document")
    st.markdown("Chaque document traverse les mêmes étapes, dans cet ordre. La page « Analyse guidée » les montre une à une.")
    stations = [
        ("Lecture", "Image, PDF ou texte. Une image passe par OpenCV (niveaux de gris) puis par l'OCR Tesseract."),
        ("Prétraitement", "Nettoyage Unicode, découpage en lignes, version normalisée pour la recherche, tokens."),
        ("Expressions régulières", "Toutes les dates, tous les montants, toutes les références : ce sont des candidats."),
        ("Distance de Levenshtein", "Les libellés mal lus (« TOTAI ») sont reconnus s'ils restent assez proches."),
        ("Contexte", "Chaque candidat reçoit un score lisible : libellé voisin, position, libellés à éviter."),
        ("Validation", "Date plausible ? HT ≤ TTC ? HT + TVA = TTC ? Le système signale, il ne corrige pas."),
        ("Résultat", "Cinq champs, leur statut et leur preuve ; exports CSV, JSON, Excel."),
    ]
    for row in (stations[:4], stations[4:]):
        cols = st.columns(4)
        for col, (title, text) in zip(cols, row):
            k = stations.index((title, text)) + 1
            col.markdown(ui.station(k, title, text), unsafe_allow_html=True)
        st.write("")

    st.divider()
    a, b = st.columns(2, gap="large")
    with a:
        st.subheader("Les cinq champs")
        st.markdown("\n".join([
            f"- **{FIELD_LABELS_FR['supplier']}** — l'entreprise qui émet le document (pas le client).",
            f"- **{FIELD_LABELS_FR['invoice_date']}** — au format AAAA-MM-JJ ; jamais la date d'échéance.",
            f"- **{FIELD_LABELS_FR['invoice_number']}** — une chaîne : les zéros initiaux comptent.",
            f"- **{FIELD_LABELS_FR['amount_ht']}** — hors taxes ; s'il est calculé (TTC − TVA), c'est indiqué.",
            f"- **{FIELD_LABELS_FR['amount_ttc']}** — toutes taxes comprises ; pas l'argent remis ni la monnaie.",
        ]))
        st.caption(f"{len(FIELDS)} champs · statuts possibles : extrait, valeur calculée, vérification nécessaire, non détecté.")
    with b:
        st.subheader("Comment utiliser l'application")
        st.markdown(
            "1. **Analyse guidée** : choisissez un ticket du dataset (ou chargez le vôtre) et suivez les 7 étapes.\n"
            "2. **Comparer les méthodes** : voyez ce que change chaque technique sur le même document.\n"
            "3. **Laboratoire TALN** : jouez avec la matrice de Levenshtein et les motifs regex.\n"
            "4. **Performances** et **Analyse des erreurs** : les résultats chiffrés et leurs limites.")
        st.caption("Tout est traité localement : aucun document n'est envoyé à un service extérieur.")


render()
