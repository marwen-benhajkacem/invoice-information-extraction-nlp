"""Tests unitaires de src/levenshtein.py (exemples pédagogiques artificiels)."""

import pytest

from src.levenshtein import (damerau_levenshtein_distance, error_rate, format_matrix, hamming_distance,
                             levenshtein_distance, levenshtein_fast, levenshtein_matrix,
                             normalized_similarity)


@pytest.mark.parametrize("a, b, expected", [
    ("", "", 0),
    ("", "abc", 3),          # 3 insertions
    ("abc", "", 3),          # 3 suppressions
    ("total", "total", 0),
    ("totai", "total", 1),   # substitution i → l (erreur OCR typique)
    ("lnvoice", "invoice", 1),
    ("kitten", "sitting", 3),
    ("tota1 ht", "total ht", 1),
])
def test_levenshtein_known_values(a, b, expected):
    assert levenshtein_distance(a, b) == expected


def test_matrix_initialisation_and_final_cell():
    D = levenshtein_matrix("chat", "chats")
    assert [row[0] for row in D] == [0, 1, 2, 3, 4]   # D[i][0] = i
    assert D[0] == [0, 1, 2, 3, 4, 5]                 # D[0][j] = j
    assert D[-1][-1] == 1


def test_symmetry():
    assert levenshtein_distance("montant", "montanl") == levenshtein_distance("montanl", "montant")


def test_fast_version_equals_pedagogical_version():
    pairs = [("total ttc", "totai ttc"), ("facture", "factvre"), ("", "x"), ("grand total", "grnd totl")]
    for a, b in pairs:
        assert levenshtein_fast(a, b) == levenshtein_distance(a, b)


def test_hamming():
    assert hamming_distance("totai", "total") == 1
    with pytest.raises(ValueError):
        hamming_distance("abc", "ab")


def test_damerau_transposition():
    assert levenshtein_distance("totla", "total") == 2
    assert damerau_levenshtein_distance("totla", "total") == 1


def test_normalized_similarity_bounds_and_empty():
    assert normalized_similarity("", "") == 1.0
    assert normalized_similarity("abc", "") == 0.0
    assert normalized_similarity("totai", "total") == pytest.approx(0.8)


def test_error_rate_cer_wer():
    assert error_rate("abcd", "abxd") == pytest.approx(0.25)
    assert error_rate("total amount due".split(), "total amont due".split()) == pytest.approx(1 / 3)
    assert error_rate("", "") == 0.0
    assert error_rate("", "x") == 1.0


def test_format_matrix_contains_distance():
    text = format_matrix("ab", "ac")
    assert text.splitlines()[-1].strip().endswith("1")


def test_alignment_explains_distance():
    from src.levenshtein import levenshtein_alignment
    for a, b in [("totai", "total"), ("kitten", "sitting"), ("", "abc"), ("abc", ""), ("round d total", "rounded total")]:
        path, ops = levenshtein_alignment(a, b)
        assert path[0] == (0, 0) and path[-1] == (len(a), len(b))
        assert sum(op != "correspondance" for op, _, _ in ops) == levenshtein_distance(a, b)
    _, ops = levenshtein_alignment("totai", "total")
    assert ("substitution", "i", "l") in ops
