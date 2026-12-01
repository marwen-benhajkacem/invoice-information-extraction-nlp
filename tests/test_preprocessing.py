"""Tests du nettoyage, de la tokenisation et de la segmentation (exemples artificiels)."""

from src.text_preprocessing import clean_text, preprocess, rebuild_rows, segment_flat_text
from src.tokenization import tokenize, tokenize_words, whitespace_tokenize, word_ngrams


def test_clean_text_unicode_control_and_spaces():
    raw = "Total TTC\t:  12,50 €\r\n\x07\n  ﬁn  "
    cleaned = clean_text(raw)
    assert cleaned == "Total TTC : 12,50 €\nfin"   # NFKC : espace insécable et ligature « ﬁ »


def test_clean_text_keeps_punctuation_digits_and_case():
    assert clean_text("N° FAC-2026/045 : 0012") == "N° FAC-2026/045 : 0012"


def test_clean_text_empty():
    assert clean_text("") == ""


def test_clean_text_removes_html_tags():
    assert clean_text("<b>TOTAL</b> 9.00") == "TOTAL 9.00"


def test_tokenize_preserves_structured_strings():
    kinds = {t.text: t.kind for t in tokenize("Date 01/02/2026 FAC-2026/045 total 1,205.50 contact@entreprise.com T.T.C.")}
    assert kinds["01/02/2026"] == "DATE"
    assert kinds["FAC-2026/045"] == "ID"
    assert kinds["1,205.50"] == "AMOUNT"
    assert kinds["contact@entreprise.com"] == "EMAIL"
    assert kinds["T.T.C."] == "ABBR"


def test_tokenize_french_thousands_amount():
    assert "1 205,000" in tokenize_words("Montant 1 205,000 TND")


def test_whitespace_tokenizer_is_naive():
    assert whitespace_tokenize("TOTAL:9.00") == ["TOTAL:9.00"]


def test_leading_zeros_kept():
    assert "0012" in tokenize_words("No 0012")


def test_ngrams():
    grams = [g for _, _, g in word_ngrams(["total", "amount", "due"], 1, 3)]
    assert "total amount" in grams and "total amount due" in grams and len(grams) == 6


def test_preprocess_keeps_representations():
    doc = preprocess("SHOP SDN BHD\nTOTAL T.T.C. : 9.00")
    assert doc.original_text.startswith("SHOP")
    assert doc.lines[1].norm == "total ttc 9 00"
    assert doc.lines[1].block == "totals"


def test_segment_flat_text():
    flat = "Invoice no: 123 Date of issue: 01/02/2020 Seller: Client: A-B C-D " + "x " * 100 + "Total $ 1,00"
    lines = segment_flat_text(flat).split("\n")
    assert lines[0] == "Invoice no: 123"
    assert lines[1].startswith("Date of issue")
    assert lines[-1].startswith("Total")


def test_rebuild_rows_groups_label_and_value():
    texts = ["TOTAL", "ITEM A", "9.00"]
    boxes = [(10, 100, 60, 120), (10, 50, 80, 70), (200, 101, 240, 119)]
    rows, _ = rebuild_rows(texts, boxes)
    assert rows == ["ITEM A", "TOTAL 9.00"]
