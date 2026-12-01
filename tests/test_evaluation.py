"""Tests des métriques (protocole TP / FP / FN, champs non annotés, micro / macro)."""

import pytest

from src.evaluation import cer, evaluate, f1_score, match_amount, match_invoice_number, safe_div, wer


def pred(doc_id, **fields):
    out = {"document_id": doc_id, "processing_time": 0.0}
    for k, v in fields.items():
        out[k] = {"value": v, "status": "extracted" if v is not None else "not_found"}
    return out


def test_safe_div_and_f1():
    assert safe_div(1, 0) == 0.0
    assert f1_score(0, 0) == 0.0
    assert f1_score(1, 0.5) == pytest.approx(2 / 3)


def test_protocol_counts():
    refs = {
        "d1": {"amount_ttc": {"value": "9.00", "status": "present"}},
        "d2": {"amount_ttc": {"value": "5.00", "status": "present"}},
        "d3": {"amount_ttc": {"value": "7.00", "status": "present"}},
        "d4": {"amount_ttc": {"value": None, "status": "absent"}},
        "d5": {"amount_ttc": {"value": None, "status": "not_annotated"}},
    }
    preds = [pred("d1", amount_ttc="9"),      # TP (9 == 9.00 en Decimal)
             pred("d2", amount_ttc="6.00"),   # mauvaise valeur → FP + FN
             pred("d3", amount_ttc=None),     # FN
             pred("d4", amount_ttc="1.00"),   # FP (champ absent)
             pred("d5", amount_ttc="3.00")]   # exclu (non annoté)
    rep = evaluate(preds, refs, ["amount_ttc"])
    c = rep.per_field["amount_ttc"]
    assert (c.tp, c.fp, c.fn) == (1, 2, 2)
    assert c.excluded == 1 and c.evaluated == 4 and c.present_refs == 3
    assert c.precision == pytest.approx(1 / 3)
    assert c.recall == pytest.approx(1 / 3)
    assert c.exact_match == pytest.approx(1 / 3)


def test_unannotated_field_is_never_counted_as_absent():
    refs = {"d1": {"invoice_number": {"value": None, "status": "not_annotated"}}}
    rep = evaluate([pred("d1", invoice_number="123")], refs, ["invoice_number"])
    c = rep.per_field["invoice_number"]
    assert c.fp == 0 and c.evaluated == 0 and c.excluded == 1


def test_micro_and_macro():
    refs = {"d1": {"supplier": {"value": "ABC SDN BHD", "status": "present"},
                   "amount_ttc": {"value": "1.00", "status": "present"}}}
    rep = evaluate([pred("d1", supplier="abc sdn bhd", amount_ttc="2.00")], refs, ["supplier", "amount_ttc"])
    assert rep.micro()["precision"] == pytest.approx(0.5)
    assert rep.macro()["f1"] == pytest.approx(0.5)
    assert rep.documents_all_correct == 0


def test_matchers():
    assert match_amount("9", "9.00")
    assert not match_amount(None, "9.00")
    assert match_invoice_number("inv 0012", "INV0012")
    assert not match_invoice_number("12", "0012")    # zéros initiaux significatifs


def test_cer_wer():
    assert cer("TOTAL", "TOTAI") == pytest.approx(0.2)
    assert wer("TOTAL AMOUNT", "TOTAL AMOUNT") == 0.0
