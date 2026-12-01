"""
src/document_reader.py — Lecture des documents (image, PDF, texte).

Rôle dans le pipeline (première étape) :
    chemin ou octets d'un fichier → `DocumentContent` :
        - kind = "text"       : fichier .txt, le texte est déjà exploitable
        - kind = "pdf_text"   : PDF numérique, texte extrait directement (pas d'OCR)
        - kind = "image"      : image (PNG/JPG/TIFF) ou PDF scanné → OCR nécessaire

Pourquoi distinguer PDF numérique et PDF scanné ?
    Un PDF « numérique » contient déjà les caractères : les extraire avec
    PyMuPDF est exact et instantané. Faire de l'OCR dessus ajouterait des
    erreurs inutilement. Un PDF scanné ne contient que des images de pages :
    on convertit chaque page en image (rendu à 200 dpi) puis on fait l'OCR.

Gestion des erreurs : toute erreur de lecture lève `DocumentReadError` avec un
message en français, que l'application et les scripts affichent proprement.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
TEXT_EXTENSIONS = {".txt"}
PDF_EXTENSIONS = {".pdf"}
MAX_FILE_BYTES = 20 * 1024 * 1024  # 20 Mo : limite raisonnable pour l'application


class DocumentReadError(Exception):
    """Erreur de lecture d'un document (format invalide, fichier corrompu…)."""


@dataclass
class DocumentContent:
    """Contenu lu d'un document, avant OCR / TALN."""

    kind: str                                   # "text", "pdf_text" ou "image"
    text: Optional[str] = None                  # texte si directement disponible
    images: list[np.ndarray] = field(default_factory=list)  # une image BGR par page
    pages: int = 1
    source: str = ""


def _decode_image(data: bytes, name: str) -> np.ndarray:
    import cv2
    array = np.frombuffer(data, dtype=np.uint8)
    image = cv2.imdecode(array, cv2.IMREAD_COLOR)
    if image is None:
        raise DocumentReadError(f"Image illisible ou corrompue : {name}")
    return image


def _read_pdf(data: bytes, name: str, min_chars: int = 30, dpi: int = 200) -> DocumentContent:
    try:
        import pymupdf as fitz  # PyMuPDF (le nom historique « fitz » est déprécié)
    except ImportError as exc:  # pragma: no cover
        raise DocumentReadError("PyMuPDF n'est pas installé : pip install PyMuPDF") from exc
    try:
        pdf = fitz.open(stream=data, filetype="pdf")
    except Exception as exc:
        raise DocumentReadError(f"PDF illisible : {name} ({exc})") from exc
    texts = [page.get_text("text") for page in pdf]
    full = "\n".join(texts)
    if len(full.strip()) >= min_chars:
        return DocumentContent("pdf_text", text=full, pages=len(pdf), source=name)
    # PDF scanné : rendu des pages en images.
    images = []
    for page in pdf:
        pix = page.get_pixmap(dpi=dpi)
        img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
        images.append(img[:, :, :3][:, :, ::-1].copy())  # RGB → BGR (convention OpenCV)
    return DocumentContent("image", images=images, pages=len(pdf), source=name)


def read_bytes(data: bytes, name: str) -> DocumentContent:
    """
    Lit un document à partir de ses octets (utilisé par Streamlit, où le
    fichier chargé n'est jamais écrit sur le disque).
    """
    if len(data) == 0:
        raise DocumentReadError(f"Fichier vide : {name}")
    if len(data) > MAX_FILE_BYTES:
        raise DocumentReadError(f"Fichier trop volumineux (> 20 Mo) : {name}")
    ext = Path(name).suffix.lower()
    if ext in TEXT_EXTENSIONS:
        try:
            return DocumentContent("text", text=data.decode("utf-8"), source=name)
        except UnicodeDecodeError:
            # Repli : latin-1 décode tout octet, on le signale par la source.
            return DocumentContent("text", text=data.decode("latin-1"), source=name + " (latin-1)")
    if ext in IMAGE_EXTENSIONS:
        return DocumentContent("image", images=[_decode_image(data, name)], source=name)
    if ext in PDF_EXTENSIONS:
        return _read_pdf(data, name)
    raise DocumentReadError(f"Format non pris en charge : {ext or '(sans extension)'}")


def read_document(path: str | Path) -> DocumentContent:
    """Lit un document depuis le disque (scripts, ligne de commande)."""
    path = Path(path)
    if not path.exists():
        raise DocumentReadError(f"Fichier introuvable : {path}")
    try:
        data = path.read_bytes()
    except PermissionError as exc:
        raise DocumentReadError(f"Permission refusée : {path}") from exc
    return read_bytes(data, str(path))
