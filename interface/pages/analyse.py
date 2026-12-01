"""
interface/pages/analyse.py — Analyse guidée d'un document, étape par étape.

1. On choisit un document (dataset, fichier chargé ou texte collé) et une méthode.
2. On voit les cinq fiches de résultat et le ticket avec ses preuves surlignées.
3. Sept onglets montrent ce qu'a fait chaque étape du pipeline, avec une explication.
"""

from __future__ import annotations

import io
import json
from decimal import Decimal

import pandas as pd
import streamlit as st

from config.settings import FIELD_LABELS_FR, FIELDS, METHOD_LABELS_FR
from interface import charts
from interface import components as ui
from interface.data import DocumentReadError, analyse, dataset_document, load_corpus, load_references
from src.image_preprocessing import PREPROCESSING_CONFIGS, to_grayscale
from src.pipeline import METHODS, TUNED_THRESHOLD, strip_debug

METHOD_HELP = {
    "regex": "Libellés reconnus à l'identique ; premier libellé trouvé.",
    "regex_lev": "Comme A, mais les libellés mal lus sont reconnus par Levenshtein.",
    "hybrid": "Levenshtein + score de contexte + validation financière (méthode recommandée).",
}


# ---------------------------------------------------------------------------
# Choix du document
# ---------------------------------------------------------------------------

def _choose_document() -> tuple[dict | None, str, str, str]:
    """Formulaire de sélection ; renvoie (document, méthode, prétraitement, langue)."""
    corpus = load_corpus()
    with st.container(border=True):
        st.markdown("##### 1 · Choisir le document et la méthode")
        source = st.segmented_control("Source", ["Ticket ou facture du dataset", "Charger un fichier", "Coller un texte"],
                                      default="Ticket ou facture du dataset", label_visibility="collapsed")
        doc = None
        if source == "Ticket ou facture du dataset":
            if corpus.empty:
                st.warning("Corpus absent : lancez `python -m scripts.prepare_corpus`.")
            else:
                # Document envoyé par la page « Analyse des erreurs » : on présélectionne son dataset et sa partie.
                preset = st.session_state.pop("preset_doc", None)
                rec = corpus[corpus.document_id == preset]
                ds0 = rec.dataset.iloc[0] if len(rec) else "sroie"
                sp0 = rec.split.iloc[0] if len(rec) else "test"
                c1, c2, c3 = st.columns([1.1, 0.8, 1.6])
                ds = c1.selectbox("Dataset", ["sroie", "invoice_images"], index=["sroie", "invoice_images"].index(ds0),
                                  format_func=lambda d: "SROIE — tickets réels" if d == "sroie" else "Factures synthétiques")
                split = c2.selectbox("Partie", ["test", "validation", "dev"], index=["test", "validation", "dev"].index(sp0),
                                     help="test = jamais utilisé pour régler les règles")
                ids = corpus[(corpus.dataset == ds) & (corpus.split == split)].document_id.tolist()
                index = ids.index(preset) if preset in ids else 0
                doc_id = c3.selectbox("Document", ids, index=index)
                use_ocr = st.toggle("Lire l'image avec l'OCR Tesseract (sinon : transcription fournie par le dataset)",
                                    value=False)
                doc = dataset_document(doc_id, use_ocr)
        elif source == "Charger un fichier":
            up = st.file_uploader("Image (PNG, JPG, TIFF), PDF ou .txt — 20 Mo maximum",
                                  type=["png", "jpg", "jpeg", "tif", "tiff", "pdf", "txt"])
            if up is not None:
                doc = {"id": up.name, "kind": "upload", "name": up.name, "image_bytes": up.getvalue(), "use_ocr": True}
        else:
            txt = st.text_area("Texte de la facture (une ligne du document par ligne)", height=180,
                               placeholder="SOCIETE EXEMPLE SARL\nFacture N° FAC-2026/045\nDate de facture : 01/10/2026\n...")
            if txt.strip():
                doc = {"id": "texte_colle", "kind": "text", "text": txt, "use_ocr": False}
        m1, m2 = st.columns([1.6, 1])
        method = m1.segmented_control("Méthode", METHODS, default="hybrid",
                                      format_func=lambda m: METHOD_LABELS_FR[m].split(" (")[0])
        m1.caption(METHOD_HELP.get(method or "hybrid", ""))
        with m2.popover("Options de lecture (OCR)", width="stretch"):
            config = st.selectbox("Prétraitement de l'image", PREPROCESSING_CONFIGS, index=1,
                                  help="« gray » : meilleur CER sur le dev ; la binarisation dégrade les tickets.")
            lang = st.selectbox("Langue Tesseract", ["eng", "eng+fra", "fra"])
    return doc, method or "hybrid", config, lang


# ---------------------------------------------------------------------------
# Onglets des étapes
# ---------------------------------------------------------------------------

def _tab_lecture(got: dict) -> None:
    ui.explain("Étape 1 — Lecture du document",
               "Un texte ou un PDF numérique est lu directement. Une image est convertie en niveaux de gris "
               "(OpenCV) puis lue par Tesseract, qui renvoie des lignes, leurs boîtes et une confiance.",
               "Le TALN travaille sur du texte : il faut d'abord l'obtenir, et le moins bruité possible.",
               "Outil complémentaire (OCR) — ce n'est pas encore du TALN.")
    st.markdown(f"**Source du texte :** {got['kind']}")
    if got["image"] is not None:
        cols = st.columns(3)
        cols[0].image(got["image"][:, :, ::-1], caption="Image originale", width="stretch")
        cols[1].image(to_grayscale(got["image"]), caption="Niveaux de gris", width="stretch")
        if got["prepared"] is not None:
            cols[2].image(got["prepared"], caption="Image envoyée à Tesseract", width="stretch")
    if got["ocr"] is not None:
        o = got["ocr"]
        c = st.columns(3)
        c[0].metric("Lignes lues", len(o.lines))
        c[1].metric("Confiance moyenne de Tesseract", f"{o.mean_confidence:.1f} / 100" if o.mean_confidence else "—",
                    help="Confiance de LECTURE des mots, pas de l'extraction des champs.")
        c[2].metric("Durée de l'OCR", f"{o.seconds:.2f} s")


def _tab_pretraitement(result: dict) -> None:
    doc = result["_debug"]["doc"]
    ui.explain("Étape 2 — Prétraitement",
               "Nettoyage Unicode (NFKC), retours à la ligne, espaces ; découpage en lignes ; pour chaque ligne une "
               "copie normalisée (minuscules, sans accents, « T.T.C. » → « ttc ») ; tokens ; bloc estimé.",
               "Rendre comparables les écritures d'une même information, sans détruire l'original : les "
               "chiffres, la ponctuation et les mots courts (HT, N°) sont gardés.",
               "Segmentation, filtrage, normalisation, tokenisation.")
    c1, c2 = st.columns(2)
    c1.markdown("**Texte original**")
    c1.code(doc.original_text[:4000] or "(vide)", language=None)
    c2.markdown("**Texte nettoyé**")
    c2.code(doc.cleaned_text[:4000] or "(vide)", language=None)
    lines = pd.DataFrame([{"ligne": l.index, "texte nettoyé": l.text, "forme normalisée (recherche)": l.norm,
                           "bloc estimé": l.block} for l in doc.lines])
    st.markdown("**Lignes, forme normalisée et bloc**")
    st.dataframe(lines, hide_index=True, width="stretch", height=260)
    tokens = pd.DataFrame([{"ligne": l.index, "token": t.text, "type": t.kind} for l in doc.lines for t in l.tokens])
    if not tokens.empty:
        a, b = st.columns([1, 1.4])
        counts = tokens.groupby("type").size().reset_index(name="nombre").sort_values("nombre", ascending=False)
        a.markdown("**Types de tokens**")
        a.altair_chart(charts.simple_bars(counts, "type", "nombre", "#2F5D5E", "Type", "Nombre", fmt="d"),
                       width="stretch")
        b.markdown("**Tokens (les dates, montants et références restent entiers)**")
        b.dataframe(tokens, hide_index=True, width="stretch", height=300)


def _tab_regex(result: dict) -> None:
    dbg = result["_debug"]
    ui.explain("Étape 3 — Expressions régulières : les candidats",
               "Des motifs repèrent TOUTES les dates, tous les montants (2 ou 3 décimales) et les références qui "
               "suivent un libellé « N° ». Chaque candidat garde sa position dans la ligne.",
               "Une facture contient plusieurs dates et plusieurs montants : la regex propose, elle ne choisit pas.",
               "Expressions régulières, langage régulier, référence arrière (même séparateur dans une date).")
    dates, amounts, refs = dbg["dates"], dbg["amounts"], dbg["references"]
    c = st.columns(3)
    c[0].metric("Dates candidates", len(dates))
    c[1].metric("Montants candidats", len(amounts))
    c[2].metric("Références candidates", len(refs))
    a, b = st.columns(2)
    a.markdown("**Dates**")
    a.dataframe(pd.DataFrame([{"ligne": d.line_index, "texte": d.raw, "ISO": d.value, "motif": d.pattern,
                               "statut": d.info.get("status")} for d in dates]), hide_index=True, width="stretch")
    b.markdown("**Références (n° de facture possibles)**")
    b.dataframe(pd.DataFrame([{"ligne": c_.line_index, "valeur": c_.raw, "libellé": lab.label, "position": rel}
                              for c_, lab, rel in refs]), hide_index=True, width="stretch")
    st.markdown("**Montants**")
    st.dataframe(pd.DataFrame([{"ligne": m.line_index, "texte": m.raw, "valeur (Decimal)": str(m.value),
                                "devise": m.info.get("currency"), "remarque": m.info.get("note")} for m in amounts]),
                 hide_index=True, width="stretch", height=240)


def _tab_levenshtein(result: dict) -> None:
    dbg = result["_debug"]
    ui.explain("Étape 4 — Libellés et distance de Levenshtein",
               f"Chaque ligne normalisée est découpée en groupes de 1 à 4 mots comparés au dictionnaire de libellés. "
               f"En méthode A seule l'égalité compte ; en B et C une similarité ≥ {TUNED_THRESHOLD:.2f} suffit, avec "
               "des garde-fous (« ht » ≠ « ttc », chiffres exacts, mots courts exacts).",
               "L'OCR écrit « TOTAI » ou « lnvoice » : sans tolérance, ces libellés seraient perdus.",
               "Distance d'édition, programmation dynamique, similarité normalisée.")
    rows = [{"ligne": i, "observé": m.observed, "libellé attendu": m.label, "champ": m.field.replace("neg:", "⊘ "),
             "distance": m.distance, "similarité": round(m.similarity, 3),
             "type": "exact" if m.distance == 0 else "approximatif (Levenshtein)"}
            for i, ms in dbg["labels_by_line"].items() for m in ms]
    df = pd.DataFrame(rows)
    if df.empty:
        st.info("Aucun libellé reconnu dans ce document.")
        return
    c = st.columns(3)
    c[0].metric("Libellés reconnus", len(df))
    c[1].metric("Dont approximatifs", int((df.distance > 0).sum()))
    c[2].metric("Libellés « à éviter » (⊘)", int(df.champ.str.startswith("⊘").sum()),
                help="Ex. CHANGE, CASH, DUE DATE : ils signalent une valeur à NE PAS prendre.")
    fuzzy = df[df.distance > 0]
    if not fuzzy.empty:
        st.markdown("**Libellés retrouvés grâce à Levenshtein**")
        st.dataframe(fuzzy, hide_index=True, width="stretch")
    with st.expander(f"Tous les libellés reconnus ({len(df)})"):
        st.dataframe(df, hide_index=True, width="stretch")


def _tab_contexte(result: dict, method: str) -> None:
    ui.explain("Étape 5 — Analyse du contexte et choix",
               "Méthode C : chaque candidat reçoit un score lisible (libellé sur la même ligne ×3, même rangée ×2,5, "
               "ligne précédente ×2 ; libellé à éviter −5 ; colonne d'un tableau +4 ; position…). Le meilleur "
               "gagne ; si le second est trop proche, le champ est « à vérifier ». Méthodes A et B : premier libellé trouvé.",
               "C'est le contexte qui distingue le TTC du montant payé en espèces, ou la date de facture de l'échéance.",
               "Faux positifs / faux négatifs ; N-grammes de mots pour les libellés composés.")
    if method != "hybrid":
        st.info("Cette analyse a été faite avec une méthode simple (A ou B) : pas de score de contexte. "
                "Relancez avec la méthode C pour voir les scores.")
    for f in FIELDS:
        d = result[f]
        with st.container(border=True):
            st.markdown(f"**{FIELD_LABELS_FR[f]}** — {d['value'] if d['value'] is not None else 'non détecté'}"
                        f"  ·  statut `{d['status']}`" + (f"  ·  score {d['score']}" if d.get("score") is not None else ""))
            left, right = st.columns([1, 1.2])
            reasons = d.get("reasons") or []
            left.markdown("\n".join(f"- {r}" for r in reasons) if reasons else "_Aucune justification détaillée._")
            if d.get("score") is not None and d["value"] is not None:
                data = [{"candidat": str(d["value"]), "score": d["score"], "rôle": "retenu", "preuve": d.get("evidence")}]
                data += [{"candidat": str(alt["value"]), "score": alt["score"], "rôle": "alternative",
                          "preuve": alt.get("evidence")} for alt in d.get("alternatives", [])]
                right.altair_chart(charts.candidate_scores(pd.DataFrame(data), height=36 * len(data) + 30),
                                   width="stretch")


def _tab_validation(result: dict) -> None:
    ui.explain("Étape 6 — Validation",
               "On vérifie que la date existe et est plausible, que les montants sont positifs, que HT ≤ TTC et, si la "
               "TVA est connue, que HT + TVA ≈ TTC (tolérance 0,05).",
               "Une incohérence signale une erreur probable. Le système AVERTIT, il ne corrige jamais en silence.",
               "Évaluation de la cohérence ; distinction valeur extraite / valeur calculée.")
    ht, ttc, tax = result["amount_ht"]["value"], result["amount_ttc"]["value"], result.get("tax_amount")
    c = st.columns(4)
    c[0].metric("HT", ht or "—", help="« calculé » si HT = TTC − TVA" if result["amount_ht"]["status"] == "calculated" else None)
    c[1].metric("TVA détectée", tax or "—")
    c[2].metric("TTC", ttc or "—")
    if ht and ttc and tax:
        gap = Decimal(ht) + Decimal(tax) - Decimal(ttc)
        c[3].metric("HT + TVA − TTC", f"{gap:+.2f}", help="proche de 0 = cohérent")
    else:
        c[3].metric("HT + TVA − TTC", "non vérifiable")
    if result["warnings"]:
        for w in result["warnings"]:
            st.warning(w, icon=":material/rule:")
    else:
        st.success("Aucun avertissement : les valeurs extraites sont cohérentes entre elles.", icon=":material/check_circle:")
    st.caption(f"Devise : {result['currency'] or 'non écrite dans le document (jamais devinée)'}")


def _flat(results: list[dict]) -> pd.DataFrame:
    rows = []
    for r in results:
        row = {"document_id": r["document_id"], "méthode": r["method"], "devise": r.get("currency"),
               "avertissements": " | ".join(r.get("warnings", [])), "temps_s": r.get("processing_time")}
        for f in FIELDS:
            row[f] = r[f]["value"]
            row[f + "_statut"] = r[f]["status"]
        rows.append(row)
    return pd.DataFrame(rows).astype({"invoice_number": "string"})


def export_buttons(results: list[dict], key: str) -> None:
    """Exports CSV, JSON, Excel (valeur manquante = vide, numéro de facture = texte)."""
    df = _flat(results)
    c = st.columns(3)
    c[0].download_button("Télécharger CSV", df.to_csv(index=False).encode("utf-8"), "extraction.csv", "text/csv",
                         key=key + "c", icon=":material/table:", width="stretch")
    c[1].download_button("Télécharger JSON", json.dumps([strip_debug(r) for r in results], ensure_ascii=False,
                                                        indent=2).encode("utf-8"),
                         "extraction.json", "application/json", key=key + "j", icon=":material/data_object:",
                         width="stretch")
    buf = io.BytesIO()
    df.to_excel(buf, index=False)
    c[2].download_button("Télécharger Excel", buf.getvalue(), "extraction.xlsx",
                         "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", key=key + "x",
                         icon=":material/grid_on:", width="stretch")


def _tab_resultat(result: dict) -> None:
    ui.explain("Étape 7 — Résultat structuré",
               "Pour chaque champ : valeur normalisée, texte original, statut, méthode, ligne-preuve, libellé reconnu "
               "et alternatives. Une valeur absente reste vide (jamais 0).",
               "Un résultat exploitable doit être vérifiable : la preuve permet de contrôler chaque valeur.",
               "Extraction d'informations structurées.")
    export_buttons([result], "one")
    st.json(strip_debug(result), expanded=False)


def _batch(method: str, config: str, lang: str) -> None:
    with st.expander("Analyser plusieurs fichiers d'un coup", icon=":material/library_add:"):
        files = st.file_uploader("Images, PDF ou .txt", accept_multiple_files=True,
                                 type=["png", "jpg", "jpeg", "tif", "tiff", "pdf", "txt"], key="batch")
        if files and st.button("Analyser le lot", icon=":material/play_arrow:"):
            results, bar = [], st.progress(0.0, text="Analyse…")
            for i, up in enumerate(files, 1):
                try:
                    a = analyse({"id": up.name, "kind": "upload", "name": up.name, "image_bytes": up.getvalue(),
                                 "use_ocr": True}, method, config, lang)
                    results.append(strip_debug(a["result"]))
                except (DocumentReadError, RuntimeError) as exc:
                    st.error(f"{up.name} : {exc}")
                bar.progress(i / len(files), text=f"{i}/{len(files)} documents")
            if results:
                st.dataframe(_flat(results), hide_index=True, width="stretch")
                export_buttons(results, "batch")


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------

def render() -> None:
    """Affiche la page d'analyse guidée."""
    st.title("Analyse guidée")
    st.markdown('<p class="lead">Choisissez un document, lancez l\'analyse, puis suivez les sept étapes du '
                'pipeline : chaque onglet montre ce que l\'étape a produit et pourquoi.</p>', unsafe_allow_html=True)
    doc, method, config, lang = _choose_document()
    if st.button("Analyser le document", type="primary", disabled=doc is None, icon=":material/document_scanner:"):
        try:
            with st.spinner("Analyse en cours…"):
                st.session_state["analysis"] = analyse(doc, method, config, lang)
        except (DocumentReadError, RuntimeError) as exc:
            st.error(str(exc))
            return

    a = st.session_state.get("analysis")
    if a is None:
        ui.html_block(ui.steps(0))
        st.info("Aucun document analysé pour l'instant. Astuce : la partie « test » de SROIE contient de vrais tickets.",
                icon=":material/arrow_upward:")
        return

    result, got, doc = a["result"], a["got"], a["doc"]
    refs = load_references().get(doc["id"], {})
    st.markdown("##### 2 · Résultat")
    st.caption(f"Document **{doc['id']}** · {got['kind']} · {METHOD_LABELS_FR[a['method']]} · "
               f"extraction en {result['processing_time'] * 1000:.0f} ms"
               + (" · comparé aux annotations du dataset" if refs else ""))
    cols = st.columns(5, gap="small")
    for col, f in zip(cols, FIELDS):
        col.markdown(ui.stub(f, result[f], refs.get(f)), unsafe_allow_html=True)
    for w in result["warnings"]:
        st.warning(w, icon=":material/flag:")

    left, right = st.columns([1, 1], gap="large")
    with left:
        ui.html_block(ui.receipt(result, "Texte analysé — lignes-preuves surlignées"))
    with right:
        if got["image"] is not None:
            st.image(got["image"][:, :, ::-1], caption="Document original", width="stretch")
        else:
            st.caption("Pas d'image pour ce document (texte seul).")

    st.markdown("##### 3 · Le parcours, étape par étape")
    ui.html_block(ui.steps(7))
    tabs = st.tabs(["① Lecture", "② Prétraitement", "③ Regex", "④ Levenshtein", "⑤ Contexte", "⑥ Validation",
                    "⑦ Résultat"])
    with tabs[0]:
        _tab_lecture(got)
    with tabs[1]:
        _tab_pretraitement(result)
    with tabs[2]:
        _tab_regex(result)
    with tabs[3]:
        _tab_levenshtein(result)
    with tabs[4]:
        _tab_contexte(result, a["method"])
    with tabs[5]:
        _tab_validation(result)
    with tabs[6]:
        _tab_resultat(result)
    st.divider()
    _batch(method, config, lang)


render()
