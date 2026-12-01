"""
Tests d'intégration du pipeline.

1. Exemples artificiels courts (autorisés pour tester des fonctions isolées) :
   ils vérifient le comportement des méthodes A / B / C.
2. Documents RÉELS des datasets (si data/raw est présent) : lecture, extraction,
   export JSON — ces tests sont ignorés (skip) si les données n'ont pas été téléchargées.
"""

import json

import pytest

from config.settings import FIELDS
from src.document_reader import DocumentReadError, read_bytes
from src.pipeline import METHODS, extract, strip_debug

TEXT = """SHOP EXAMPLE SDN BHD
TAX INVOICE
INVOICE NO : INV-0012
DATE : 25/12/2018
ITEM A 2 4.00 8.00
SUB TOTAL : 8.00
GST 6% : 0.48
TOTAI INCL GST : 8.48
CASH : 10.00
CHANGE : 1.52"""


@pytest.mark.parametrize("method", METHODS)
def test_output_schema(method):
    r = extract(TEXT, method)
    for f in FIELDS:
        assert set(r[f]) >= {"value", "raw_value", "status", "method", "evidence"}
    assert isinstance(r["warnings"], list) and r["processing_time"] >= 0
    json.dumps(strip_debug(r))  # sérialisable


def test_hybrid_extracts_all_fields():
    r = extract(TEXT, "hybrid")
    assert r["supplier"]["value"] == "SHOP EXAMPLE SDN BHD"
    assert r["invoice_date"]["value"] == "2018-12-25"
    assert r["invoice_number"]["value"] == "INV-0012"     # chaîne, zéros conservés
    assert r["amount_ht"]["value"] == "8.00"
    assert r["amount_ttc"]["value"] == "8.48"            # pas le CASH (10.00), pas le CHANGE
    assert r["currency"] is None                         # aucune devise écrite → non inventée


def test_levenshtein_recovers_ocr_label():
    # « TOTAI INCL GST » (erreur OCR) : la méthode A (libellés exacts) ne le
    # reconnaît pas, la méthode B (Levenshtein, distance 1) oui.
    text = "SHOP EXAMPLE SDN BHD\nTOTAI INCL GST : 8.48\nCASH : 10.00"
    assert extract(text, "regex")["amount_ttc"]["value"] is None
    assert extract(text, "regex_lev")["amount_ttc"]["value"] == "8.48"


def test_simple_rule_weakness_sub_total():
    # Limite documentée de la règle simple : « SUB TOTAL » contient « total ».
    assert extract(TEXT, "regex")["amount_ttc"]["value"] == "8.00"
    assert extract(TEXT, "hybrid")["amount_ttc"]["value"] == "8.48"


def test_missing_values_are_not_invented():
    r = extract("Bonjour, ceci n'est pas une facture.", "hybrid")
    for f in FIELDS:
        if f != "supplier":
            assert r[f]["value"] is None and r[f]["status"] == "not_found"


def test_empty_text():
    r = extract("", "hybrid")
    assert all(r[f]["status"] == "not_found" for f in FIELDS)


def test_calculated_ht_is_flagged():
    r = extract("ACME LTD\nGST : 0.60\nGRAND TOTAL : 10.60", "hybrid")
    assert r["amount_ht"]["status"] == "calculated"
    assert r["amount_ht"]["value"] == "10.00"


def test_ambiguous_date_flagged():
    r = extract("ACME LTD\nDATE : 03/04/2019\nTOTAL : 1.00", "hybrid", day_first=None)
    assert r["invoice_date"]["status"] == "ambiguous"
    assert r["invoice_date"]["value"] is None


def test_unknown_method():
    with pytest.raises(ValueError):
        extract(TEXT, "deep_learning")


def test_reader_errors():
    with pytest.raises(DocumentReadError):
        read_bytes(b"", "x.png")
    with pytest.raises(DocumentReadError):
        read_bytes(b"not an image", "x.png")
    with pytest.raises(DocumentReadError):
        read_bytes(b"abc", "x.docx")
    assert read_bytes("TOTAL 9.00".encode(), "x.txt").text == "TOTAL 9.00"


# ---------------------------------------------------------------------------
# Documents réels (tests d'intégration sur les datasets)
# ---------------------------------------------------------------------------

def _first_real_docs():
    from src.data_loader import load_invoice_images, load_sroie
    sroie = next(iter(load_sroie(("train",))), None)
    inv = next(iter(load_invoice_images()), None)
    return sroie, inv


@pytest.mark.integration
def test_real_documents_pipeline():
    sroie, inv = _first_real_docs()
    if sroie is None and inv is None:
        pytest.skip("datasets non téléchargés")
    for doc in (sroie, inv):
        if doc is None:
            continue
        r = extract(doc.reference_text, "hybrid", doc.document_id, bboxes=doc.line_bboxes)
        assert r["document_id"] == doc.document_id
        assert any(r[f]["value"] is not None for f in FIELDS)


@pytest.mark.integration
def test_real_image_ocr_end_to_end():
    from src.document_reader import read_document
    from src.image_preprocessing import preprocess_image
    from src.ocr import run_ocr, tesseract_available
    sroie, _ = _first_real_docs()
    if sroie is None or sroie.image_path is None or not tesseract_available():
        pytest.skip("image ou Tesseract indisponible")
    content = read_document(sroie.image_path)
    assert content.kind == "image"
    ocr = run_ocr(preprocess_image(content.images[0], "gray"), psm=4)
    assert len(ocr.lines) > 5 and len(ocr.lines) == len(ocr.line_bboxes)
    r = extract(ocr.text, "hybrid", bboxes=ocr.line_bboxes)
    assert set(FIELDS) <= set(r)


def test_french_labels_and_degree_sign():
    # Exemple pédagogique artificiel en français (libellés « N° », « Date de facture », TND à 3 décimales).
    text = ("SOCIETE EXEMPLE SARL\nFacture N° FAC-2026/045\nDate de facture : 01/10/2026\n"
            "Date d echeance : 31/10/2026\nTotal HT : 1 000,000 TND\nTVA 19% : 190,000\nTotal TTC : 1 190,000 TND")
    r = extract(text, "hybrid")
    assert r["invoice_number"]["value"] == "FAC-2026/045"
    assert r["invoice_date"]["value"] == "2026-10-01"          # pas la date d'échéance
    assert r["amount_ht"]["value"] == "1000.000"
    assert r["amount_ttc"]["value"] == "1190.000"
    assert r["currency"] == "TND"
