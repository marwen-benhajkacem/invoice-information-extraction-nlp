"""
src/image_preprocessing.py — Prétraitement des images avant l'OCR (OpenCV).

Rôle dans le pipeline :
    Image de facture (numpy array) → image « plus lisible » pour Tesseract.
    Ce module est un OUTIL TECHNIQUE complémentaire : il n'est pas une
    technique TALN, mais il conditionne la qualité du texte que le TALN reçoit.

Notions de base :
    - Une image numérique est une matrice de pixels.
    - Image RGB : chaque pixel = 3 valeurs (rouge, vert, bleu) entre 0 et 255.
      (OpenCV stocke l'ordre BGR.)
    - Niveaux de gris : 1 valeur par pixel (0 = noir, 255 = blanc).
    - Binarisation : chaque pixel devient noir OU blanc selon un seuil.
    - Tesseract fonctionne mieux sur du texte noir net sur fond blanc uniforme,
      avec des caractères d'environ 20-30 pixels de haut.

Configurations disponibles (comparées dans scripts/run_ocr.py) :
    "none"     : aucune transformation (image originale)
    "gray"     : niveaux de gris seulement
    "otsu"     : gris + débruitage léger + seuillage global d'Otsu
    "adaptive" : gris + débruitage + seuillage adaptatif (éclairage non uniforme)
    "full"     : gris + agrandissement si petite image + correction d'inclinaison
                 + Otsu

Toutes les fonctions renvoient une NOUVELLE image : l'original est préservé.
"""

from __future__ import annotations

import numpy as np

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None


def _require_cv2() -> None:
    if cv2 is None:
        raise ImportError("OpenCV n'est pas installé : pip install opencv-python-headless")


def to_grayscale(image: np.ndarray) -> np.ndarray:
    """Convertit BGR/BGRA → niveaux de gris (une image déjà grise est copiée)."""
    _require_cv2()
    if image.ndim == 2:
        return image.copy()
    if image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def upscale_if_small(gray: np.ndarray, min_width: int = 1000) -> np.ndarray:
    """
    Agrandit l'image si sa largeur est inférieure à `min_width` pixels.
    Interpolation cubique : lisse les contours des lettres agrandies.
    """
    _require_cv2()
    h, w = gray.shape[:2]
    if w >= min_width:
        return gray.copy()
    factor = min_width / w
    return cv2.resize(gray, (int(w * factor), int(h * factor)), interpolation=cv2.INTER_CUBIC)


def denoise(gray: np.ndarray) -> np.ndarray:
    """
    Réduction du bruit par filtre médian 3×3 : chaque pixel est remplacé par
    la médiane de ses voisins → supprime les points isolés (« poivre et sel »)
    sans trop flouter les bords des caractères.
    """
    _require_cv2()
    return cv2.medianBlur(gray, 3)


def otsu_threshold(gray: np.ndarray) -> np.ndarray:
    """
    Binarisation par la méthode d'Otsu : le seuil est choisi automatiquement
    pour séparer au mieux les deux « classes » de l'histogramme (encre / fond).
    """
    _require_cv2()
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return binary


def adaptive_threshold(gray: np.ndarray, block_size: int = 31, c: int = 15) -> np.ndarray:
    """
    Seuillage adaptatif : un seuil différent est calculé pour chaque voisinage
    (block_size × block_size) → utile si l'éclairage varie (photo de ticket).
    """
    _require_cv2()
    return cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                 cv2.THRESH_BINARY, block_size, c)


def estimate_skew_angle(gray: np.ndarray) -> float:
    """
    Estime l'angle d'inclinaison du texte (en degrés).

    Méthode : on binarise en inversé (texte blanc), on prend les coordonnées
    des pixels de texte et on calcule le rectangle d'aire minimale qui les
    contient (cv2.minAreaRect). Son angle approxime l'inclinaison globale.
    On ignore les angles > 15° (souvent dus à des éléments graphiques).
    """
    _require_cv2()
    inv = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
    coords = np.column_stack(np.where(inv > 0))
    if len(coords) < 100:
        return 0.0
    angle = cv2.minAreaRect(coords.astype(np.float32))[-1]
    # Convention d'OpenCV ≥ 4.5 : angle dans [0, 90).
    if angle > 45:
        angle -= 90
    return float(angle) if abs(angle) <= 15 else 0.0


def deskew(gray: np.ndarray) -> np.ndarray:
    """Corrige l'inclinaison estimée par rotation autour du centre (fond blanc)."""
    _require_cv2()
    angle = estimate_skew_angle(gray)
    if abs(angle) < 0.3:
        return gray.copy()
    h, w = gray.shape[:2]
    matrix = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(gray, matrix, (w, h), flags=cv2.INTER_CUBIC,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=255)


PREPROCESSING_CONFIGS = ("none", "gray", "otsu", "adaptive", "full")


def preprocess_image(image: np.ndarray, config: str = "gray") -> np.ndarray:
    """
    Applique une configuration de prétraitement nommée.

    On ne force pas toutes les transformations : une image déjà propre peut
    être dégradée par une binarisation. Le choix de la configuration par
    défaut est fait sur l'ensemble de développement (voir results/tables/ocr_*.csv).
    """
    if config == "none":
        return image.copy()
    gray = to_grayscale(image)
    if config == "gray":
        return gray
    if config == "otsu":
        return otsu_threshold(denoise(gray))
    if config == "adaptive":
        return adaptive_threshold(denoise(gray))
    if config == "full":
        return otsu_threshold(deskew(upscale_if_small(gray)))
    raise ValueError(f"Configuration inconnue : {config!r} (choix : {PREPROCESSING_CONFIGS})")
