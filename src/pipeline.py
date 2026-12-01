"""
src/pipeline.py — Pipeline principal d'extraction des 5 champs (point central du projet).

C'est la SEULE implémentation de l'extraction : elle est appelée par
main.py, scripts/run_extraction.py, l'application Streamlit et les tests.

    Document → (lecture / OCR) → texte brut → nettoyage → segmentation en lignes
    → tokenisation → normalisation → candidats regex → libellés (exacts ou
    Levenshtein) → contexte → classement → validation → résultat structuré

Trois méthodes, conçues pour une comparaison scientifique (une seule
composante change entre deux méthodes successives) :

    A  "regex"      : regex + libellés EXACTS + règle simple
                      (premier libellé trouvé, valeur sur la même ligne ou la suivante)
    B  "regex_lev"  : IDENTIQUE à A, mais libellés reconnus par Levenshtein
                      (seuil réglé sur le dev) → mesure l'apport de Levenshtein
    C  "hybrid"     : libellés Levenshtein + analyse du contexte (libellés
                      négatifs, rangées visuelles, position, score) +
                      validation financière → mesure l'apport du contexte

Format de sortie (dictionnaire JSON-sérialisable) : voir `empty_field()` et
`extract()`. Statuts possibles : extracted, calculated, not_found,
ambiguous, invalid, needs_review.
"""

from __future__ import annotations

import json
import re
import time
from decimal import Decimal
from typing import Any, Optional

from config.settings import FIELDS, PROJECT_ROOT
from src import context_analysis as ctx
from src.fuzzy_matching import DEFAULT_THRESHOLD, LabelMatch, best_label_per_field, find_labels
from src.normalization import detect_currency
from config.field_patterns import BUSINESS_WORD_PATTERN, COMPANY_NAME_PATTERN
from src.regex_extractor import (Candidate, clean_supplier_name, find_amounts, find_dates,
                                 is_continuation_line, reference_after, supplier_line_features)
from src.validation import validate_date_iso
from src.text_preprocessing import Line, PreprocessedDocument, preprocess
from src.validation import validate_result

METHODS = ("regex", "regex_lev", "hybrid")
CLIENT_LABEL = re.compile(r"(?i)^\s*(?:client|bill\s+to|buyer|customer)\s*:\s*")

def _load_tuned_threshold() -> float:
    """
    Seuil de similarité Levenshtein retenu après réglage sur l'ensemble de
    DÉVELOPPEMENT (scripts/run_evaluation.py --tune-threshold), enregistré dans
    config/tuned_params.json. À défaut, valeur par défaut documentée.
    """
    path = PROJECT_ROOT / "config" / "tuned_params.json"
    try:
        return float(json.loads(path.read_text(encoding="utf-8"))["levenshtein_threshold"])
    except (FileNotFoundError, KeyError, ValueError, json.JSONDecodeError):
        return DEFAULT_THRESHOLD


TUNED_THRESHOLD = _load_tuned_threshold()


# ---------------------------------------------------------------------------
# Format des champs
# ---------------------------------------------------------------------------

def empty_field() -> dict:
    """Champ non trouvé : aucune valeur n'est inventée."""
    return {"value": None, "raw_value": None, "status": "not_found", "method": None,
            "evidence": None, "line_index": None, "score": None, "label": None,
            "alternatives": []}


def _to_json(value: Any) -> Any:
    return str(value) if isinstance(value, Decimal) else value


def make_field(cand: Candidate, method: str, lines: list[Line], status: str = "extracted",
               score: Optional[float] = None, label: Optional[LabelMatch] = None,
               alternatives: Optional[list[dict]] = None, reasons: Optional[list[str]] = None) -> dict:
    """Construit le dictionnaire d'un champ extrait, avec sa preuve textuelle."""
    return {
        "value": _to_json(cand.value), "raw_value": cand.raw, "status": status, "method": method,
        "evidence": lines[cand.line_index].text, "line_index": cand.line_index,
        "score": None if score is None else round(score, 3),
        "label": None if label is None else {"expected": label.label, "observed": label.observed,
                                             "distance": label.distance,
                                             "similarity": round(label.similarity, 3)},
        "alternatives": alternatives or [], "reasons": reasons or [],
    }


# ---------------------------------------------------------------------------
# Méthodes A et B : règle simple (même code, seul le mode de libellé change)
# ---------------------------------------------------------------------------

def _simple_select(field_name: str, lines: list[Line], labels_by_line: dict[int, list[LabelMatch]],
                   candidates: list[Candidate]) -> tuple[Optional[Candidate], Optional[LabelMatch]]:
    """
    Règle simple : on parcourt les lignes dans l'ordre ; à la PREMIÈRE ligne
    contenant un libellé du champ, on prend le premier candidat situé après
    le libellé sur la même ligne, sinon le premier candidat de la ligne
    suivante. Aucun libellé négatif, aucune position, aucun score.
    """
    by_line: dict[int, list[Candidate]] = {}
    for c in candidates:
        by_line.setdefault(c.line_index, []).append(c)
    for line in lines:
        best = best_label_per_field(labels_by_line.get(line.index, [])).get(field_name)
        if best is None:
            continue
        end = ctx.label_char_end(line, best)
        same = [c for c in by_line.get(line.index, []) if c.start >= end]
        if same:
            return same[0], best
        nxt = by_line.get(line.index + 1, [])
        if nxt:
            return nxt[0], best
    return None, None


def _reference_candidates(lines: list[Line], labels_by_line: dict[int, list[LabelMatch]]) -> list[tuple[Candidate, LabelMatch, str]]:
    """
    Candidats « numéro de facture » : la référence qui suit un libellé de
    numéro, sur la même ligne ou au début de la ligne suivante.
    """
    out = []
    for line in lines:
        for m in labels_by_line.get(line.index, []):
            if m.field != "invoice_number":
                continue
            end = ctx.label_char_end(line, m)
            found = reference_after(line.text, end)
            if found:
                ref, s, e = found
                out.append((Candidate("reference", ref, ref, line.index, s, e, "value_after_label"), m, "same_line"))
            elif line.index + 1 < len(lines) and ctx._label_only(line, m):
                nxt = lines[line.index + 1]
                found = reference_after(nxt.text, 0)
                if found:
                    ref, s, e = found
                    out.append((Candidate("reference", ref, ref, nxt.index, s, e, "value_next_line"), m, "previous_line"))
    return out


def _supplier_label(line: Line, labels_by_line: dict[int, list[LabelMatch]]) -> Optional[LabelMatch]:
    """Libellé fournisseur, accepté seulement en DÉBUT de ligne (« Seller: », « From: »)."""
    best = best_label_per_field(labels_by_line.get(line.index, [])).get("supplier")
    return best if best is not None and best.word_start == 0 else None


def _supplier_simple(lines: list[Line], labels_by_line: dict[int, list[LabelMatch]]) -> Optional[Candidate]:
    """
    Règle simple : valeur après un libellé « Supplier / Vendor / Fournisseur… »
    s'il existe ; sinon la PREMIÈRE ligne non exclue du document.
    """
    for line in lines:
        best = _supplier_label(line, labels_by_line)
        if best:
            end = ctx.label_char_end(line, best)
            rest = line.text[end:].strip(" :-")
            if len(rest) >= 3:
                return Candidate("supplier", rest, rest, line.index, end, len(line.text), "label")
            if line.index + 1 < len(lines):
                nxt = lines[line.index + 1]
                return Candidate("supplier", nxt.text, nxt.text, nxt.index, 0, len(nxt.text), "label_next_line")
    for line in lines[:10]:
        if not supplier_line_features(line)["excluded"]:
            return Candidate("supplier", line.text, line.text, line.index, 0, len(line.text), "first_line")
    return None


# ---------------------------------------------------------------------------
# Méthode C : contexte + classement + validation
# ---------------------------------------------------------------------------

def _rank_field(field_name: str, candidates: list[Candidate], lines: list[Line],
                labels_by_line: dict[int, list[LabelMatch]], use_rows: bool,
                extra=None) -> tuple[Optional[ctx.ScoredCandidate], list[ctx.ScoredCandidate], bool]:
    scored = []
    for c in candidates:
        links = ctx.find_links(c, field_name, lines, labels_by_line, use_rows)
        sc = ctx.score_with_links(c, field_name, links)
        if extra:
            extra(sc)
        scored.append(sc)
    return ctx.rank(scored)


def _alternatives(ranked: list[ctx.ScoredCandidate], lines: list[Line], best_value: Any) -> list[dict]:
    seen, out = {best_value}, []
    for s in ranked:
        if s.candidate.value in seen:
            continue
        seen.add(s.candidate.value)
        out.append({"value": _to_json(s.candidate.value), "score": round(s.score, 3),
                    "evidence": lines[s.candidate.line_index].text})
        if len(out) == 3:
            break
    return out


def _field_from_rank(best, ranked, ambiguous, lines, method) -> dict:
    if best is None:
        return empty_field()
    status = "ambiguous" if ambiguous else "extracted"
    return make_field(best.candidate, method, lines, status, best.score,
                      best.link.label if best.link else None,
                      _alternatives(ranked, lines, best.candidate.value), best.reasons)


def _supplier_hybrid(lines: list[Line], labels_by_line: dict[int, list[LabelMatch]]) -> dict:
    """
    Fournisseur (méthode C).

    1. Libellé explicite en début de ligne (« Seller: », « Fournisseur : »).
       Cas particulier observé : « Seller: » seul puis « Client: A B » →
       les deux colonnes sont ENTRELACÉES par l'OCR ; le premier nom de société
       reconnu par la grammaire COMPANY_NAME_PATTERN après « Client: » est
       celui du vendeur (colonne de gauche).
    2. Sinon, score des 8 premières lignes :
        forme juridique (+3) ; mot de commerce (+1) ; position haute
        (+2 × (1 - i/8)) ; majuscules (+0.5) ; beaucoup de chiffres (-2) ;
        lignes exclues (téléphone, « TAX INVOICE », adresse…) ignorées.
       La ligne retenue est prolongée par les lignes de continuation
       (« TRADING », « SDN BHD ») avant ou après elle.
    """
    for line in lines:
        lab = _supplier_label(line, labels_by_line)
        if lab is None:
            continue
        end = ctx.label_char_end(line, lab)
        rest = line.text[end:].strip(" :-")
        nxt = lines[line.index + 1] if line.index + 1 < len(lines) else None
        same_row_client = bool(rest) and CLIENT_LABEL.fullmatch(rest + ":") is not None
        if nxt is not None and (same_row_client or (not rest and CLIENT_LABEL.match(nxt.text))):
            # Trois dispositions observées (dev) :
            #   « Seller: Client: A B »              (texte à plat re-segmenté)
            #   « Seller: » / « Client: A B »        (lignes séparées)
            #   « Seller: Client: » / « A B »        (OCR Tesseract, même rangée)
            after = "" if same_row_client else CLIENT_LABEL.sub("", nxt.text, count=1).strip()
            if not after:
                if not same_row_client:
                    nxt = lines[nxt.index + 1] if nxt.index + 1 < len(lines) else nxt
                after = nxt.text
            m = COMPANY_NAME_PATTERN.match(after)
            if m:
                cand = Candidate("supplier", m.group("name"), m.group("name"), nxt.index, 0, len(nxt.text), "interleaved")
                return make_field(cand, "hybrid", lines, "extracted", 4.0, lab, [],
                                  ["libellé « seller » suivi de « client » : colonnes entrelacées",
                                   "1er nom de société reconnu par la grammaire COMPANY_NAME_PATTERN"])
            cand = Candidate("supplier", after, after, nxt.index, 0, len(nxt.text), "interleaved")
            return make_field(cand, "hybrid", lines, "ambiguous", 1.0, lab, [],
                              ["colonnes entrelacées, nom non séparable"])
        simple = _supplier_simple(lines, labels_by_line)
        if simple is not None:
            return make_field(simple, "hybrid", lines, "extracted", 5.0, lab, [], ["libellé fournisseur explicite"])

    scored: list[tuple[float, Line, list[str]]] = []
    for i, line in enumerate(lines[:8]):
        f = supplier_line_features(line)
        if f["excluded"]:
            continue
        score, reasons = 0.0, []
        if f["legal_form"]:
            score += 3.0
            reasons.append("forme juridique : +3")
        if BUSINESS_WORD_PATTERN.search(line.text):
            score += 1.0
            reasons.append("mot de commerce : +1")
        pos = 2.0 * (1 - i / 8)
        score += pos
        reasons.append(f"position {i} : +{pos:.2f}")
        if f["upper_ratio"] > 0.8:
            score += 0.5
            reasons.append("majuscules : +0.5")
        if f["digit_ratio"] > 0.2:
            score -= 2.0
            reasons.append("beaucoup de chiffres : -2")
        scored.append((score, line, reasons))
    if not scored:
        return empty_field()
    scored.sort(key=lambda t: t[0], reverse=True)
    score, line, reasons = scored[0]
    parts = [line.text]
    first_index = line.index
    # Prolongation (« PASARAYA BORONG PINTAR » + « SDN BHD », « TSH POWER HARDWARE » + « TRADING »).
    if (is_continuation_line(line.text) and line.index > 0
            and not supplier_line_features(lines[line.index - 1])["excluded"]):
        parts.insert(0, lines[line.index - 1].text)
        first_index = line.index - 1
        reasons.append("ligne précédente = début du nom")
    elif line.index + 1 < len(lines) and is_continuation_line(lines[line.index + 1].text):
        parts.append(lines[line.index + 1].text)
        reasons.append("ligne suivante = continuation du nom")
    raw = " ".join(parts)
    name = clean_supplier_name(raw)
    cand = Candidate("supplier", raw, name, first_index, 0, len(line.text), "header_score")
    alternatives = [{"value": l.text, "score": round(s, 3), "evidence": l.text} for s, l, _ in scored[1:4]]
    ambiguous = len(scored) > 1 and score - scored[1][0] < ctx.AMBIGUITY_MARGIN
    return make_field(cand, "hybrid", lines, "ambiguous" if ambiguous else "extracted", score, None,
                      alternatives, reasons)


def _infer_day_first(dates: list[Candidate], default: Optional[bool], currency: Optional[str]) -> Optional[bool]:
    """
    Déduit la convention JJ/MM ou MM/JJ du document :
        1. une date numérique dont le 1er nombre est > 12 → JJ/MM ;
           dont le 2e nombre est > 12 → MM/JJ ;
        2. sinon, indice de la devise : USD ($) → MM/JJ (usage américain),
           MYR / EUR / GBP / TND → JJ/MM ;
        3. sinon, convention par défaut (paramètre).
    Limite : l'indice « $ » est une heuristique (le dollar existe hors des États-Unis).
    """
    for c in dates:
        if c.pattern != "numeric":
            continue
        m = re.match(r"\s*(\d{1,2})\s?[/.\-]\s?(\d{1,2})", c.raw)
        if m:
            a, b = int(m.group(1)), int(m.group(2))
            if a > 12 >= b:
                return True
            if b > 12 >= a:
                return False
    if currency == "USD":
        return False
    if currency in ("MYR", "EUR", "GBP", "TND", "SGD"):
        return True
    return default


def _table_columns(lines: list[Line], labels_by_line: dict[int, list[LabelMatch]],
                   amounts: list[Candidate]) -> dict[int, tuple[str, str]]:
    """
    Lecture d'un TABLEAU récapitulatif : une ligne d'en-tête contenant des
    libellés de colonnes (« Net worth  VAT  Gross worth ») suivie (ou
    terminée) par une ligne de montants. Les k derniers en-têtes sont associés,
    dans l'ordre, aux k montants de la ligne de valeurs.

    Retour : {id(candidat): (champ, libellé de colonne)}.
    """
    by_line: dict[int, list[Candidate]] = {}
    for c in amounts:
        by_line.setdefault(c.line_index, []).append(c)
    mapping: dict[int, tuple[str, str]] = {}
    for line in lines:
        cols = [m for m in labels_by_line.get(line.index, []) if m.field in ("amount_ht", "amount_ttc", "tax")]
        # Pour chaque position, le libellé le plus long, sans chevauchement.
        cols.sort(key=lambda m: (m.word_start, -(m.word_end - m.word_start)))
        header, last_end = [], -1
        for m in cols:
            if m.word_start >= last_end:
                header.append(m)
                last_end = m.word_end
        if not ({"amount_ht", "amount_ttc"} <= {m.field for m in header}):
            continue
        for target in (line.index, line.index + 1, line.index + 2):
            values = by_line.get(target, [])
            if target == line.index:
                cut = ctx.label_char_end(line, header[-1])
                values = [c for c in values if c.start >= cut]
            if 2 <= len(values) <= len(header):
                for col, cand in zip(header[-len(values):], values):
                    mapping.setdefault(id(cand), (col.field, col.label))
    return mapping


# ---------------------------------------------------------------------------
# Point d'entrée
# ---------------------------------------------------------------------------

def extract(text: str, method: str = "hybrid", document_id: str = "document",
            bboxes: Optional[list] = None, day_first: Optional[bool] = True,
            threshold: Optional[float] = None, use_rows: bool = True,
            return_debug: bool = False) -> dict:
    """
    Extrait les 5 champs d'un texte (transcription, OCR, texte collé…).

    Paramètres :
        text        : texte du document.
        method      : "regex" (A), "regex_lev" (B) ou "hybrid" (C).
        bboxes      : coordonnées des lignes (facultatif, utilisées par C).
        day_first   : convention par défaut des dates numériques (True = JJ/MM).
                      Si None, les dates du type 03/04/2019 sont déclarées ambiguës.
        threshold   : seuil de similarité Levenshtein (par défaut TUNED_THRESHOLD).
        use_rows    : C utilise les rangées visuelles si des coordonnées existent.
        return_debug: ajoute la clé "_debug" (candidats, libellés) pour l'application.
    """
    if method not in METHODS:
        raise ValueError(f"Méthode inconnue : {method!r}. Choix : {METHODS}")
    start = time.perf_counter()
    threshold = TUNED_THRESHOLD if threshold is None else threshold
    # Seule la méthode C reconstruit les rangées visuelles (information de position).
    doc: PreprocessedDocument = preprocess(text, bboxes, use_rows=(method == "hybrid" and use_rows))
    lines = doc.lines
    mode = "exact" if method == "regex" else "fuzzy"
    labels_by_line = {l.index: find_labels(l.norm, mode, threshold) for l in lines}

    raw_dates = find_dates(lines, day_first=day_first)
    if method == "hybrid":
        inferred = _infer_day_first(raw_dates, day_first, detect_currency(doc.cleaned_text))
        if inferred != day_first:
            raw_dates = find_dates(lines, day_first=inferred)
    # Seules les dates VALIDES sont candidates ; les dates ambiguës (jour/mois
    # inversables) sont traitées à part (statut « ambiguous », valeur non inventée).
    dates = [d for d in raw_dates if d.info.get("status") == "valid"]
    amounts = find_amounts(lines)
    references = _reference_candidates(lines, labels_by_line)

    result: dict[str, Any] = {"document_id": document_id, "method": method}
    warnings: list[str] = []

    if method in ("regex", "regex_lev"):
        sup = _supplier_simple(lines, labels_by_line)
        result["supplier"] = make_field(sup, method, lines) if sup else empty_field()

        c, lab = _simple_select("invoice_date", lines, labels_by_line, dates)
        if c is None and dates:
            c, lab = dates[0], None  # règle simple : première date du document
        result["invoice_date"] = make_field(c, method, lines, label=lab) if c else empty_field()

        ref = references[0] if references else None
        result["invoice_number"] = make_field(ref[0], method, lines, label=ref[1]) if ref else empty_field()

        for f in ("amount_ht", "amount_ttc"):
            c, lab = _simple_select(f, lines, labels_by_line, amounts)
            result[f] = make_field(c, method, lines, label=lab) if c else empty_field()
        result["tax_amount"] = None
    else:
        result["supplier"] = _supplier_hybrid(lines, labels_by_line)

        # Date : libellé, absence de libellé négatif, position haute.
        def date_extra(sc: ctx.ScoredCandidate) -> None:
            """Ajuste le score d'une date : absence de libellé, position haute, validité, plausibilité."""
            if sc.link is None and sc.score >= 0:
                sc.score += 1.0
                sc.reasons.append("date sans libellé : +1")
            rel = lines[sc.candidate.line_index].relative_position
            sc.score += 0.5 * (1 - rel)
            if sc.candidate.info.get("status") == "valid":
                sc.score += 0.5
            problem = validate_date_iso(sc.candidate.value)
            if problem:
                sc.score -= 3.0
                sc.reasons.append(f"{problem} : -3")
        best, ranked, amb = _rank_field("invoice_date", dates, lines, labels_by_line, use_rows, date_extra)
        result["invoice_date"] = _field_from_rank(best, ranked, amb, lines, method)
        ambiguous_dates = [d for d in raw_dates if d.info.get("status") == "ambiguous"]
        if result["invoice_date"]["status"] == "not_found" and ambiguous_dates:
            d = ambiguous_dates[0]
            result["invoice_date"] = make_field(d, method, lines, "ambiguous",
                                                reasons=["jour/mois inversables : vérification nécessaire"])

        # Numéro de facture : spécificité du libellé + exclusion des libellés négatifs.
        scored_refs = []
        for cand, lab, relation in references:
            label_line = cand.line_index if relation == "same_line" else cand.line_index - 1
            # Libellé négatif qui chevauche le libellé positif (ex. « order no »).
            neg = [m for m in labels_by_line.get(label_line, [])
                   if m.field == "neg:invoice_number"
                   and m.word_start < lab.word_end and m.word_end > lab.word_start]
            score = ctx.RELATION_WEIGHTS[relation] * ctx.label_weight("invoice_number", lab)
            reasons = [f"libellé « {lab.label} » ({relation}) : +{score:.2f}"]
            if neg:
                score += ctx.NEGATIVE_PENALTY
                reasons.append(f"libellé négatif « {neg[0].label} »")
            if any(d.line_index == cand.line_index and d.start <= cand.start < d.end for d in raw_dates):
                score += ctx.NEGATIVE_PENALTY
                reasons.append("la valeur est une date")
            sc = ctx.ScoredCandidate(cand, score, reasons, ctx.LabelLink(relation, lab, cand.line_index))
            scored_refs.append(sc)
        best, ranked, amb = ctx.rank(scored_refs)
        result["invoice_number"] = _field_from_rank(best, ranked, amb, lines, method)

        # Montants : colonnes d'un tableau récapitulatif (« Net worth | VAT | Gross worth »).
        columns = _table_columns(lines, labels_by_line, amounts)

        def column_bonus(field_name: str):
            """Fabrique une fonction qui récompense un montant situé dans la bonne colonne d'un tableau."""
            def apply(sc: ctx.ScoredCandidate) -> None:
                """Applique le bonus (+4) ou la pénalité (−2) de colonne au candidat."""
                col = columns.get(id(sc.candidate))
                if col and col[0] == field_name:
                    sc.score += 4.0
                    sc.reasons.append(f"colonne « {col[1]} » du tableau : +4")
                elif col:
                    sc.score -= 2.0
                    sc.reasons.append(f"appartient à la colonne « {col[1]} » : -2")
            return apply

        def ttc_extra(sc: ctx.ScoredCandidate) -> None:
            """Ajuste le score d'un TTC : colonne de tableau et position basse dans le document."""
            column_bonus("amount_ttc")(sc)
            if sc.score > 0:
                sc.score += 0.5 * lines[sc.candidate.line_index].relative_position
        best_ttc, ranked_ttc, amb_ttc = _rank_field("amount_ttc", amounts, lines, labels_by_line, use_rows, ttc_extra)
        result["amount_ttc"] = _field_from_rank(best_ttc, ranked_ttc, amb_ttc, lines, method)
        ttc_value = best_ttc.candidate.value if best_ttc else None

        def ht_extra(sc: ctx.ScoredCandidate) -> None:
            """Ajuste le score d'un HT : colonne de tableau, pénalité s'il dépasse le TTC."""
            column_bonus("amount_ht")(sc)
            if ttc_value is not None and sc.candidate.value > ttc_value:
                sc.score -= 3.0
                sc.reasons.append("supérieur au TTC : -3")
        best_ht, ranked_ht, amb_ht = _rank_field("amount_ht", amounts, lines, labels_by_line, use_rows, ht_extra)
        result["amount_ht"] = _field_from_rank(best_ht, ranked_ht, amb_ht, lines, method)

        # TVA (utilisée pour la validation et le calcul éventuel du HT).
        best_tax, _, _ = _rank_field("tax", amounts, lines, labels_by_line, use_rows, column_bonus("tax"))
        tax_value = best_tax.candidate.value if best_tax else None
        result["tax_amount"] = _to_json(tax_value)
        if (result["amount_ht"]["status"] == "not_found" and ttc_value is not None
                and tax_value is not None and Decimal(0) < tax_value < ttc_value):
            calc = ttc_value - tax_value
            result["amount_ht"] = {**empty_field(), "value": str(calc), "status": "calculated",
                                   "method": "hybrid", "evidence": f"TTC {ttc_value} − TVA {tax_value}",
                                   "reasons": ["valeur CALCULÉE (HT = TTC − TVA), non lue dans le document"]}
        warnings.extend(validate_result(result))

    ttc_field = result.get("amount_ttc") or {}
    currency = None
    if ttc_field.get("line_index") is not None:
        currency = detect_currency(lines[ttc_field["line_index"]].text)
    result["currency"] = currency or detect_currency(doc.cleaned_text)
    for f in FIELDS:
        if result[f]["status"] in ("ambiguous", "needs_review"):
            warnings.append(f"{f} : vérification nécessaire")
    result["warnings"] = warnings
    result["processing_time"] = round(time.perf_counter() - start, 5)
    if return_debug:
        result["_debug"] = {"doc": doc, "labels_by_line": labels_by_line, "dates": raw_dates,
                            "amounts": amounts, "references": references}
    return result


def strip_debug(result: dict) -> dict:
    """Version sérialisable (sans objets de débogage)."""
    return {k: v for k, v in result.items() if k != "_debug"}
