"""Tests de src/normalization.py : libellés, dates, montants, devises."""

from decimal import Decimal

import pytest

from src.normalization import (amounts_equal, detect_currency, normalize_company_name, normalize_date,
                               normalize_label, normalize_with_spans, parse_amount, strip_accents)


@pytest.mark.parametrize("raw, expected", [
    ("TOTAL TTC", "total ttc"),
    ("T.T.C.", "ttc"),
    ("Montant H.T. :", "montant ht"),
    ("Date d'émission", "date d emission"),
    ("Invoice #", "invoice #"),
    ("  SUB-TOTAL:  ", "sub total"),
])
def test_normalize_label(raw, expected):
    assert normalize_label(raw) == expected


def test_spans_point_to_original_text():
    text = "TOTAL ROUNDED: RM 30.90"
    words, spans = normalize_with_spans(text)
    assert words[:2] == ["total", "rounded"]
    assert text[spans[1][0]:spans[1][1]] == "ROUNDED"


def test_strip_accents():
    assert strip_accents("échéance reçue") == "echeance recue"


@pytest.mark.parametrize("raw, day_first, iso, status", [
    ("25/12/2018", True, "2018-12-25", "valid"),
    ("18-11-18", True, "2018-11-18", "valid"),
    ("2018-03-25", True, "2018-03-25", "valid"),
    ("12/28/2017", True, "2017-12-28", "valid"),      # une seule lecture possible (MM/JJ)
    ("03/04/2019", True, "2019-04-03", "valid"),      # convention JJ/MM
    ("03/04/2019", False, "2019-03-04", "valid"),     # convention MM/JJ
    ("03/04/2019", None, None, "ambiguous"),          # convention inconnue → ambiguë
    ("31/02/2019", True, None, "invalid"),            # date inexistante
    ("25 Dec 2018", True, "2018-12-25", "valid"),
    ("1er octobre 2026", True, "2026-10-01", "valid"),
    ("March 12, 2019", True, "2019-03-12", "valid"),
    ("20180304", True, "2018-03-04", "valid"),        # format compact
    ("bonjour", True, None, "invalid"),
])
def test_normalize_date(raw, day_first, iso, status):
    nd = normalize_date(raw, day_first=day_first)
    assert nd.iso == iso
    assert nd.status == status


@pytest.mark.parametrize("raw, value, currency", [
    ("RM 9.00", Decimal("9.00"), "MYR"),
    ("1 205,000 TND", Decimal("1205.000"), "TND"),   # 3 décimales (dinar tunisien)
    ("1.205,50 EUR", Decimal("1205.50"), "EUR"),
    ("1,205.50 USD", Decimal("1205.50"), "USD"),
    ("$ 232,95", Decimal("232.95"), "USD"),
    ("1205.50", Decimal("1205.50"), None),
    ("1 205,50 €", Decimal("1205.50"), "EUR"),
    ("1,205,000", Decimal("1205000"), None),
])
def test_parse_amount(raw, value, currency):
    na = parse_amount(raw)
    assert na.value == value
    assert na.currency == currency


def test_parse_amount_ambiguous_three_decimals_uses_hint():
    assert parse_amount("1,205").value == Decimal("1.205")
    assert "ambigu" in parse_amount("1,205").note
    assert parse_amount("1,205", decimal_hint=".").value == Decimal("1205")


def test_parse_amount_invalid():
    assert parse_amount("RM").value is None


def test_currency_not_invented():
    assert detect_currency("TOTAL 9.00") is None
    assert detect_currency("FORM 9.00") is None   # « rm » à l'intérieur d'un mot


def test_amounts_equal_tolerance():
    assert amounts_equal(Decimal("10.00"), Decimal("10.01"))
    assert not amounts_equal(Decimal("10.00"), Decimal("10.05"))
    assert not amounts_equal(None, Decimal("1"))


def test_company_name_normalization_keeps_accents():
    assert normalize_company_name("  Société   Générale. ") == "SOCIÉTÉ GÉNÉRALE"
