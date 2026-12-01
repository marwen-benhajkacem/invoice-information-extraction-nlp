"""
src/evaluation.py — Évaluation des extractions (précision, rappel, F1) et de l'OCR (CER, WER).

Rôle dans le pipeline :
    prédictions (sortie de pipeline.extract) + références (annotations) →
    comptes TP / FP / FN par champ → métriques par champ, micro et macro.

Protocole (documenté dans README.md) — pour chaque document et champ :

    statut de la référence   prédiction        compte
    ----------------------   ---------------   ---------------------------
    "present" (valeur v)     = v               TP
    "present" (valeur v)     ≠ v (non nulle)   FP + FN  (mauvaise valeur)
    "present" (valeur v)     nulle             FN
    "absent"                 non nulle         FP
    "absent"                 nulle             (vrai négatif, non compté)
    "not_annotated",
    "illegible", "ambiguous" —                 EXCLU (non évaluable)

    Precision = TP / (TP + FP)      Recall = TP / (TP + FN)
    F1 = 2·P·R / (P + R)            (0 si dénominateur nul)

Un champ NON ANNOTÉ n'est JAMAIS considéré comme absent : il est exclu, et le
nombre de références évaluées est toujours publié à côté des scores.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from typing import Any, Callable, Optional

from src.levenshtein import error_rate, normalized_similarity
from src.normalization import normalize_company_name

EVALUABLE_STATUS = "present"
ABSENT_STATUS = "absent"


def safe_div(num: float, den: float) -> float:
    """Division qui renvoie 0.0 si le dénominateur est nul."""
    return num / den if den else 0.0


def f1_score(precision: float, recall: float) -> float:
    """Moyenne harmonique de la précision et du rappel."""
    return safe_div(2 * precision * recall, precision + recall)


# ---------------------------------------------------------------------------
# Comparaison prédiction / référence, champ par champ
# ---------------------------------------------------------------------------

def _to_decimal(x: Any) -> Optional[Decimal]:
    if x is None or x == "":
        return None
    try:
        return Decimal(str(x).replace(",", ""))
    except InvalidOperation:
        return None


def match_supplier(pred: str, ref: str) -> bool:
    """Correspondance normalisée : majuscules, espaces et ponctuation de bord."""
    return normalize_company_name(pred) == normalize_company_name(ref)


def match_supplier_approx(pred: str, ref: str, threshold: float = 0.9) -> bool:
    """
    Correspondance APPROXIMATIVE (complémentaire, rapportée séparément) :
    similarité de Levenshtein normalisée ≥ threshold (0.9 = au plus 1 erreur
    pour 10 caractères). Seuil volontairement strict.
    """
    return normalized_similarity(normalize_company_name(pred), normalize_company_name(ref)) >= threshold


def match_date(pred: str, ref: str) -> bool:
    """Les dates sont comparées au format ISO YYYY-MM-DD."""
    return str(pred).strip() == str(ref).strip()


def match_invoice_number(pred: str, ref: str) -> bool:
    """
    Numéro de facture : comparaison de chaînes (PAS d'entiers : les zéros
    initiaux comptent). On ignore seulement les espaces et la casse.
    """
    return "".join(str(pred).split()).upper() == "".join(str(ref).split()).upper()


def match_amount(pred: Any, ref: Any) -> bool:
    """Montants comparés en Decimal : « 9.00 » == « 9 » == « 9.0 »."""
    p, r = _to_decimal(pred), _to_decimal(ref)
    return p is not None and r is not None and p == r


MATCHERS: dict[str, Callable[[Any, Any], bool]] = {
    "supplier": match_supplier,
    "invoice_date": match_date,
    "invoice_number": match_invoice_number,
    "amount_ht": match_amount,
    "amount_ttc": match_amount,
}


# ---------------------------------------------------------------------------
# Agrégation
# ---------------------------------------------------------------------------

@dataclass
class FieldCounts:
    """Comptes pour un champ."""

    tp: int = 0
    fp: int = 0
    fn: int = 0
    evaluated: int = 0          # nb de références "present" ou "absent" utilisées
    present_refs: int = 0       # nb de références "present"
    excluded: int = 0           # non annoté / illisible / ambigu
    needs_review: int = 0       # prédictions marquées ambiguous / needs_review
    exact: int = 0              # nb de références "present" correctement extraites

    @property
    def precision(self) -> float:
        """Précision = TP / (TP + FP)."""
        return safe_div(self.tp, self.tp + self.fp)

    @property
    def recall(self) -> float:
        """Rappel = TP / (TP + FN)."""
        return safe_div(self.tp, self.tp + self.fn)

    @property
    def f1(self) -> float:
        """F1 = moyenne harmonique de la précision et du rappel."""
        return f1_score(self.precision, self.recall)

    @property
    def exact_match(self) -> float:
        """Exact Match = valeurs correctes / références présentes."""
        return safe_div(self.exact, self.present_refs)


@dataclass
class EvaluationReport:
    """Résultat complet d'une évaluation."""

    per_field: dict[str, FieldCounts]
    errors: list[dict] = field(default_factory=list)
    documents_all_correct: int = 0
    documents_evaluated: int = 0

    def micro(self) -> dict[str, float]:
        """Micro-moyenne : on additionne les TP/FP/FN de tous les champs évalués."""
        tp = sum(c.tp for c in self.per_field.values())
        fp = sum(c.fp for c in self.per_field.values())
        fn = sum(c.fn for c in self.per_field.values())
        p, r = safe_div(tp, tp + fp), safe_div(tp, tp + fn)
        return {"precision": p, "recall": r, "f1": f1_score(p, r)}

    def macro(self) -> dict[str, float]:
        """Macro-moyenne : moyenne simple des scores des champs AYANT des références."""
        fields = [c for c in self.per_field.values() if c.evaluated > 0]
        if not fields:
            return {"precision": 0.0, "recall": 0.0, "f1": 0.0}
        return {k: sum(getattr(c, k) for c in fields) / len(fields)
                for k in ("precision", "recall", "f1")}

    def to_rows(self) -> list[dict]:
        """Tableau par champ (pour CSV / affichage)."""
        rows = []
        for name, c in self.per_field.items():
            rows.append({
                "field": name, "evaluated": c.evaluated, "present_refs": c.present_refs,
                "excluded": c.excluded, "tp": c.tp, "fp": c.fp, "fn": c.fn,
                "precision": round(c.precision, 4), "recall": round(c.recall, 4),
                "f1": round(c.f1, 4), "exact_match": round(c.exact_match, 4),
                "needs_review": c.needs_review,
            })
        return rows


def _pred_value(pred_field: Optional[dict]) -> Any:
    if not pred_field:
        return None
    return pred_field.get("value")


def evaluate(predictions: list[dict], references: dict[str, dict],
             fields: list[str], supplier_approx: bool = False) -> EvaluationReport:
    """
    Évalue une liste de prédictions contre des références.

    Paramètres :
        predictions : sorties de pipeline (dict avec "document_id" et un dict par champ).
        references  : {document_id: {champ: {"value": ..., "status": ...}}}.
        fields      : champs à évaluer.
        supplier_approx : utilise la correspondance approximative pour le fournisseur.
    """
    counts = {f: FieldCounts() for f in fields}
    errors: list[dict] = []
    all_correct = 0
    docs_eval = 0

    for pred in predictions:
        doc_id = pred["document_id"]
        ref_doc = references.get(doc_id)
        if ref_doc is None:
            continue
        doc_ok, doc_has_eval = True, False
        for f in fields:
            ref = ref_doc.get(f, {"status": "not_annotated"})
            status = ref.get("status", "not_annotated")
            c = counts[f]
            p_field = pred.get(f) or {}
            p_val = _pred_value(p_field)
            if p_field.get("status") in ("ambiguous", "needs_review"):
                c.needs_review += 1
            if status not in (EVALUABLE_STATUS, ABSENT_STATUS):
                c.excluded += 1
                continue
            c.evaluated += 1
            doc_has_eval = True
            if status == ABSENT_STATUS:
                if p_val is not None:
                    c.fp += 1
                    doc_ok = False
                    errors.append(_error(doc_id, f, None, p_val, "faux_positif_champ_absent", p_field))
                continue
            c.present_refs += 1
            r_val = ref.get("value")
            if p_val is None:
                c.fn += 1
                doc_ok = False
                errors.append(_error(doc_id, f, r_val, None, "non_detecte", p_field))
                continue
            matcher = match_supplier_approx if (f == "supplier" and supplier_approx) else MATCHERS[f]
            if matcher(p_val, r_val):
                c.tp += 1
                c.exact += 1
            else:
                c.fp += 1
                c.fn += 1
                doc_ok = False
                errors.append(_error(doc_id, f, r_val, p_val, "mauvaise_valeur", p_field))
        if doc_has_eval:
            docs_eval += 1
            all_correct += int(doc_ok)
    return EvaluationReport(counts, errors, all_correct, docs_eval)


def _error(doc_id: str, f: str, ref: Any, pred: Any, kind: str, p_field: dict) -> dict:
    return {"document_id": doc_id, "field": f, "reference": None if ref is None else str(ref),
            "prediction": None if pred is None else str(pred), "error_type": kind,
            "method": p_field.get("method"), "evidence": p_field.get("evidence"),
            "status": p_field.get("status")}


# ---------------------------------------------------------------------------
# Évaluation de l'OCR
# ---------------------------------------------------------------------------

def _ocr_normalize(text: str) -> str:
    """Normalisation minimale avant CER/WER : espaces et casse (documentée)."""
    return " ".join(text.split()).upper()


def cer(reference: str, hypothesis: str) -> float:
    """Character Error Rate = (S + D + I) / N caractères de référence."""
    return error_rate(_ocr_normalize(reference), _ocr_normalize(hypothesis))


def wer(reference: str, hypothesis: str) -> float:
    """Word Error Rate = (S + D + I) / N mots de référence."""
    return error_rate(_ocr_normalize(reference).split(), _ocr_normalize(hypothesis).split())
