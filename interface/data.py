"""
interface/data.py — Accès aux données et aux résultats pour l'application.

- Lecture (avec cache Streamlit) du corpus, des références et des tableaux de results/.
- Obtention du texte d'un document : transcription, fichier texte, PDF numérique ou OCR.
- Lancement d'une analyse : appelle UNIQUEMENT src.pipeline.extract (aucun algorithme ici).

Les fichiers chargés par l'utilisateur restent en mémoire : rien n'est écrit sur le disque.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import pandas as pd
import streamlit as st

from config.settings import ERRORS_DIR, PROCESSED_DIR, PROJECT_ROOT, TABLES_DIR
from src.document_reader import DocumentReadError, read_bytes
from src.image_preprocessing import preprocess_image
from src.ocr import run_ocr, tesseract_available
from src.pipeline import extract

IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".tif", ".tiff")
DEMO_DOCUMENT = "sroie_X00016469670"   # ticket de test utilisé comme exemple (page d'accueil)


@st.cache_data(show_spinner=False)
def load_corpus() -> pd.DataFrame:
    """Corpus (data/processed/corpus.jsonl) ; DataFrame vide s'il n'a pas été construit."""
    path = PROCESSED_DIR / "corpus.jsonl"
    if not path.exists():
        return pd.DataFrame()
    with path.open(encoding="utf-8") as fh:
        return pd.DataFrame([json.loads(line) for line in fh])


@st.cache_data(show_spinner=False)
def load_references() -> dict:
    """Vérité terrain {document_id: {champ: {value, status, source}}}."""
    path = PROJECT_ROOT / "data" / "annotations" / "references.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


@st.cache_data(show_spinner=False)
def read_table(name: str) -> Optional[pd.DataFrame]:
    """Tableau de results/tables/ (None s'il n'a pas encore été calculé)."""
    path = TABLES_DIR / name
    return pd.read_csv(path) if path.exists() else None


@st.cache_data(show_spinner=False)
def read_errors(name: str) -> Optional[pd.DataFrame]:
    """Fichier d'erreurs de results/errors/ (None s'il n'existe pas)."""
    path = ERRORS_DIR / name
    return pd.read_csv(path, dtype=str, keep_default_na=False) if path.exists() else None


@st.cache_data(show_spinner="Lecture de l'image par Tesseract…")
def cached_ocr(image_bytes: bytes, name: str, config: str, lang: str, psm: int):
    """Prétraitement OpenCV + OCR Tesseract, mis en cache pour ne pas relire deux fois la même image."""
    image = read_bytes(image_bytes, name).images[0]
    prepared = preprocess_image(image, config)
    return image, prepared, run_ocr(prepared, lang=lang, psm=psm)


def resolve_text(doc: dict, config: str, lang: str) -> dict:
    """
    Renvoie le texte à analyser et ce qui l'accompagne (image, image prétraitée,
    résultat OCR, coordonnées des lignes, description de la source).
    """
    out = {"image": None, "prepared": None, "ocr": None, "text": "", "bboxes": None, "kind": ""}
    if doc["kind"] == "text":
        out.update(text=doc["text"], kind="texte collé")
        return out
    if doc["kind"] == "dataset" and not doc["use_ocr"]:
        out.update(text=doc["rec"]["reference_text"] or "", bboxes=doc["rec"].get("line_bboxes"),
                   kind="transcription fournie par le dataset")
        if doc.get("image_bytes"):
            out["image"] = read_bytes(doc["image_bytes"], doc["name"]).images[0]
        return out
    content = read_bytes(doc["image_bytes"], doc["name"])
    if content.kind in ("text", "pdf_text"):
        out.update(text=content.text or "", kind="fichier texte" if content.kind == "text" else "PDF numérique (texte lu directement, sans OCR)")
        return out
    if not tesseract_available():
        raise RuntimeError("Tesseract n'est pas installé : impossible de lire une image "
                           "(sudo apt install tesseract-ocr tesseract-ocr-eng).")
    data, name = doc["image_bytes"], doc["name"]
    if not name.lower().endswith(IMAGE_SUFFIXES):          # PDF scanné : 1re page ré-encodée en PNG
        import cv2
        data, name = cv2.imencode(".png", content.images[0])[1].tobytes(), "page.png"
    psm = 4 if doc["id"].startswith("sroie") else 3
    image, prepared, res = cached_ocr(data, name, config, lang, psm)
    out.update(image=image, prepared=prepared, ocr=res, text=res.text, bboxes=res.line_bboxes,
               kind=f"OCR Tesseract (prétraitement « {config} », {res.config})")
    if content.pages > 1:
        out["kind"] += f" — 1re page sur {content.pages}"
    return out


def dataset_document(doc_id: str, use_ocr: bool = False) -> Optional[dict]:
    """Construit la description d'un document du corpus (pour l'analyse)."""
    corpus = load_corpus()
    if corpus.empty or doc_id not in set(corpus.document_id):
        return None
    rec = corpus[corpus.document_id == doc_id].iloc[0].to_dict()
    doc = {"id": doc_id, "rec": rec, "kind": "dataset", "use_ocr": use_ocr}
    if rec.get("file_path") and (PROJECT_ROOT / rec["file_path"]).exists():
        doc["image_bytes"] = (PROJECT_ROOT / rec["file_path"]).read_bytes()
        doc["name"] = Path(rec["file_path"]).name
    elif use_ocr:
        return None
    return doc


def analyse(doc: dict, method: str, config: str = "gray", lang: str = "eng") -> dict:
    """Obtient le texte puis lance l'extraction ; renvoie tout ce que les pages affichent."""
    got = resolve_text(doc, config, lang)
    result = extract(got["text"], method, doc["id"], bboxes=got["bboxes"], return_debug=True)
    return {"doc": doc, "got": got, "result": result, "method": method}


@st.cache_data(show_spinner=False)
def demo_analysis() -> Optional[dict]:
    """Analyse (transcription, méthode C) du ticket d'exemple, pour la page d'accueil."""
    doc = dataset_document(DEMO_DOCUMENT)
    if doc is None:
        return None
    a = analyse(doc, "hybrid")
    return {"result": a["result"], "id": DEMO_DOCUMENT}


__all__ = ["load_corpus", "load_references", "read_table", "read_errors", "resolve_text",
           "dataset_document", "analyse", "demo_analysis", "DocumentReadError", "tesseract_available"]
