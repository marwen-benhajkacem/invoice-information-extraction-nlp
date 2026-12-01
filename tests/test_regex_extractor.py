"""Tests des motifs regex et de la détection de candidats (exemples artificiels)."""

from decimal import Decimal

from config.field_patterns import AMOUNT_PATTERN, COMPANY_NAME_PATTERN, DATE_PATTERNS, INVOICE_NUMBER_PATTERN
from src.regex_extractor import (clean_supplier_name, find_amounts, find_dates, is_continuation_line,
                                 reference_after)
from src.text_preprocessing import preprocess


def lines_of(text):
    return preprocess(text).lines


def test_numeric_date_requires_same_separator():
    # Le motif utilise une référence arrière : les deux séparateurs doivent être identiques.
    assert DATE_PATTERNS["numeric"].search("25/12/2018")
    assert not DATE_PATTERNS["numeric"].search("FZ02 - 6/54")


def test_find_dates_multiple_candidates_with_positions():
    cands = find_dates(lines_of("Invoice date: 01/03/2019\nDue date: 31/03/2019"))
    assert [c.value for c in cands] == ["2019-03-01", "2019-03-31"]
    assert cands[1].line_index == 1


def test_find_dates_textual():
    assert find_dates(lines_of("Date: 12 Mar 2019"))[0].value == "2019-03-12"


def test_invalid_date_is_kept_with_status():
    c = find_dates(lines_of("31/02/2019"))[0]
    assert c.value is None and c.info["status"] == "invalid"


def test_amount_pattern_requires_decimals():
    assert AMOUNT_PATTERN.search("TOTAL 9.00")
    assert not AMOUNT_PATTERN.search("QTY 2")


def test_find_amounts_excludes_percentages_and_dates():
    values = [c.value for c in find_amounts(lines_of("GST 6.00% 0.45\nDate 25.12.2018\nTOTAL RM 1,205.50"))]
    assert values == [Decimal("0.45"), Decimal("1205.50")]


def test_find_amounts_three_decimals():
    assert find_amounts(lines_of("Total 1 205,000 TND"))[0].value == Decimal("1205.000")


def test_invoice_number_pattern_keeps_string_and_zeros():
    m = INVOICE_NUMBER_PATTERN.search("Invoice No: 0012-A/2026")
    assert m.group("ref") == "0012-A/2026"


def test_reference_after_label():
    assert reference_after("INVOICE NO : 01-145995", 10)[0] == "01-145995"
    assert reference_after("INVOICE NO : CASH", 10) is None   # pas de chiffre → pas une référence


def test_company_grammar():
    assert COMPANY_NAME_PATTERN.match("Stone, Kramer and Diaz 089 Anthony").group("name") == "Stone, Kramer and Diaz"
    assert COMPANY_NAME_PATTERN.match("Nguyen-Roach Clark-Foster").group("name") == "Nguyen-Roach"


def test_continuation_and_cleaning():
    assert is_continuation_line("SDN BHD")
    assert not is_continuation_line("PASARAYA BORONG PINTAR SDN BHD")
    assert clean_supplier_name("AEON CO. (M) BHD (126926-H)") == "AEON CO. (M) BHD"
