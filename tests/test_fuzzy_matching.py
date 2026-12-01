"""Tests de la reconnaissance des libellés (exacte et Levenshtein)."""

from src.fuzzy_matching import best_label_per_field, compare_label, find_labels


def fields(norm_line, mode="fuzzy", threshold=0.8):
    return {m.field: m for m in find_labels(norm_line, mode, threshold)}


def test_exact_mode_misses_ocr_error_but_fuzzy_finds_it():
    assert "amount_ttc" not in {m.field for m in find_labels("grand totai", "exact")}
    found = best_label_per_field(find_labels("grand totai", "fuzzy", 0.8))["amount_ttc"]
    assert found.label == "grand total" and found.distance == 1


def test_short_labels_are_exact_only():
    ok, _, _ = compare_label("fax", "tax")
    assert not ok


def test_ht_and_ttc_are_never_confused():
    ok, dist, _ = compare_label("total ht", "total ttc", threshold=0.5)
    assert not ok
    assert "amount_ttc" not in fields("total ht", threshold=0.5) or \
        fields("total ht", threshold=0.5)["amount_ttc"].label != "total ttc"


def test_incl_excl_discriminant():
    ok, _, _ = compare_label("total excl gst", "total incl gst", threshold=0.5)
    assert not ok


def test_merged_words_ocr():
    # « ROUND D TOTAL » (OCR) ≈ « rounded total » : 3 mots observés pour 2 attendus.
    m = best_label_per_field(find_labels("round d total", "fuzzy", 0.8)).get("amount_ttc")
    assert m is not None and m.label in ("rounded total", "total")


def test_window_with_digit_never_absorbed():
    matches = find_labels("total amount 8 20", "fuzzy", 0.8)
    assert all("8" not in m.observed for m in matches)


def test_negative_labels_detected():
    assert "neg:amount_ttc" in fields("change")


def test_threshold_effect():
    assert "invoice_number" in fields("lnvoice no", threshold=0.8)
    assert "invoice_number" not in {m.field for m in find_labels("lnvoice no", "fuzzy", 0.95)} or \
        all(m.label != "invoice no" for m in find_labels("lnvoice no", "fuzzy", 0.95))
