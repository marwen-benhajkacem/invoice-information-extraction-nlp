"""
src/ocr.py — Reconnaissance optique de caractères avec Tesseract.

Rôle dans le pipeline :
    image prétraitée → texte (lignes) + mots + coordonnées + confiance OCR.

OCR ≠ extraction d'informations :
    L'OCR (Optical Character Recognition) transforme des pixels en caractères.
    Il ne sait pas ce qu'est un « montant TTC ». Le TALN intervient APRÈS :
    regex, Levenshtein, contexte (voir src/pipeline.py).

Deux composants à ne pas confondre :
    - Tesseract : le moteur OCR (programme système, `sudo apt install tesseract-ocr`).
    - pytesseract : un simple « wrapper » Python qui appelle ce programme.

Paramètres importants :
    lang : modèles de langue Tesseract (« eng », « fra », « eng+fra »).
    psm  : Page Segmentation Mode. 3 = segmentation automatique (défaut),
           4 = une colonne de texte de tailles variables (adapté aux tickets),
           6 = un bloc de texte uniforme.
    oem  : OCR Engine Mode. 1 = réseau LSTM uniquement (moteur moderne).

Confiance OCR ≠ confiance d'extraction :
    Le score `conf` de Tesseract (0-100) dit à quel point le moteur est sûr
    d'avoir bien lu un MOT. Il ne dit rien sur le fait que ce mot soit le bon
    montant TTC. Notre score d'extraction (context_analysis) est distinct.
"""

from __future__ import annotations

import shutil
import time
from dataclasses import dataclass, field
from typing import Optional

import numpy as np


@dataclass
class OcrResult:
    """Résultat structuré de l'OCR d'une image."""

    text: str                                   # texte complet, une ligne OCR par ligne
    lines: list[str] = field(default_factory=list)
    line_bboxes: list[tuple[int, int, int, int]] = field(default_factory=list)
    words: list[dict] = field(default_factory=list)  # {text, conf, left, top, width, height, line_id}
    mean_confidence: Optional[float] = None
    seconds: float = 0.0
    config: str = ""


def tesseract_available() -> bool:
    """Vrai si le programme `tesseract` est trouvé ET utilisable par pytesseract."""
    if shutil.which("tesseract") is None:
        return False
    try:
        import pytesseract
        pytesseract.get_tesseract_version()
        return True
    except Exception:
        return False


def available_languages() -> list[str]:
    """Langues Tesseract installées (liste vide si Tesseract absent)."""
    if not tesseract_available():
        return []
    import pytesseract
    return sorted(pytesseract.get_languages(config=""))


def run_ocr(image: np.ndarray, lang: str = "eng", psm: int = 4, oem: int = 1) -> OcrResult:
    """
    Exécute Tesseract et reconstruit les lignes à partir de image_to_data.

    image_to_data renvoie un tableau où chaque mot a : block_num, par_num,
    line_num (sa ligne), left/top/width/height (sa boîte) et conf (sa confiance).
    On regroupe les mots par (block, par, line) pour reconstruire les lignes en
    gardant leurs coordonnées : on pourra ainsi utiliser la position dans
    l'analyse du contexte.

    Lève :
        RuntimeError si Tesseract n'est pas installé.
    """
    if not tesseract_available():
        raise RuntimeError(
            "Tesseract n'est pas installé. Sous Ubuntu/WSL : "
            "sudo apt install tesseract-ocr tesseract-ocr-eng"
        )
    import pytesseract

    config = f"--oem {oem} --psm {psm}"
    start = time.perf_counter()
    data = pytesseract.image_to_data(image, lang=lang, config=config,
                                     output_type=pytesseract.Output.DICT)
    elapsed = time.perf_counter() - start

    groups: dict[tuple[int, int, int], list[int]] = {}
    words: list[dict] = []
    for i, word in enumerate(data["text"]):
        if not word or not word.strip():
            continue
        key = (data["block_num"][i], data["par_num"][i], data["line_num"][i])
        groups.setdefault(key, []).append(i)
        conf = float(data["conf"][i])
        words.append({"text": word, "conf": conf, "left": data["left"][i],
                      "top": data["top"][i], "width": data["width"][i],
                      "height": data["height"][i], "line_id": key})

    lines, bboxes = [], []
    # Tri des lignes de haut en bas (puis gauche à droite).
    for key in sorted(groups, key=lambda k: (min(data["top"][i] for i in groups[k]),
                                             min(data["left"][i] for i in groups[k]))):
        idx = sorted(groups[key], key=lambda i: data["left"][i])
        lines.append(" ".join(data["text"][i] for i in idx))
        x0 = min(data["left"][i] for i in idx)
        y0 = min(data["top"][i] for i in idx)
        x1 = max(data["left"][i] + data["width"][i] for i in idx)
        y1 = max(data["top"][i] + data["height"][i] for i in idx)
        bboxes.append((x0, y0, x1, y1))

    confs = [w["conf"] for w in words if w["conf"] >= 0]
    return OcrResult(
        text="\n".join(lines), lines=lines, line_bboxes=bboxes, words=words,
        mean_confidence=(sum(confs) / len(confs)) if confs else None,
        seconds=elapsed, config=f"lang={lang} {config}",
    )
