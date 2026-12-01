"""Tests de src/validation.py."""

from decimal import Decimal

from src.validation import (check_financial_consistency, validate_amount, validate_date_iso,
                            validate_invoice_number, validate_result)


def test_date_checks():
    assert validate_date_iso("2019-03-01") is None
    assert "improbable" in validate_date_iso("1972-06-21")
    assert validate_date_iso(None) is None


def test_invoice_number_checks():
    assert validate_invoice_number("INV-0012") is None
    assert validate_invoice_number("CASH") is not None


def test_amount_checks():
    assert validate_amount(Decimal("9.00"), "TTC") is None
    assert "négatif" in validate_amount(Decimal("-1.00"), "TTC")


def test_financial_consistency():
    assert check_financial_consistency(Decimal("211.77"), Decimal("21.18"), Decimal("232.95")) is None
    assert "Incohérence" in check_financial_consistency(Decimal("200"), Decimal("21.18"), Decimal("232.95"))
    assert "supérieur" in check_financial_consistency(Decimal("300"), None, Decimal("232.95"))
    assert check_financial_consistency(None, None, Decimal("10")) is None   # rien à vérifier


def test_validate_result_flags_without_changing_value():
    result = {"invoice_date": {"value": "1972-01-01", "status": "extracted"},
              "invoice_number": {"value": None, "status": "not_found"},
              "amount_ht": {"value": "300", "status": "extracted"},
              "amount_ttc": {"value": "100", "status": "extracted"}, "tax_amount": None}
    warnings = validate_result(result)
    assert len(warnings) == 2
    assert result["invoice_date"]["status"] == "needs_review"
    assert result["invoice_date"]["value"] == "1972-01-01"      # jamais corrigé silencieusement
