"""
src/text_preprocessing.py — Nettoyage, filtrage et segmentation du texte.

Rôle dans le pipeline :
    Texte brut (OCR ou transcription) → objet `PreprocessedDocument` contenant
    PLUSIEURS représentations, sans jamais perdre l'original :
        1. original_text   : texte tel que reçu
        2. cleaned_text    : Unicode normalisé, caractères de contrôle retirés,
                             espaces réduits — mais casse, ponctuation et
                             chiffres conservés
        3. lines           : liste de `Line` (texte nettoyé + texte normalisé
                             pour la recherche + tokens + position + bloc)
        4. blocks          : regroupement des lignes en zones de la facture
                             (en-tête, références, articles, totaux, pied)

Choix de prétraitement :
    - segmentation (en lignes plutôt qu'en phrases : une facture n'est pas
      de la prose),
    - filtrage (caractères non imprimables, balises ; PAS les stop words,
      ni les nombres, ni les symboles : « HT », « N° », « $ » sont essentiels),
    - normalisation (Unicode NFKC, casse et accents pour la copie de recherche).

Ce qui n'est volontairement PAS fait :
    - pas de stemming / lemmatisation (« Total » ou un nom de société
      ne doivent pas être modifiés),
    - pas de remplacement global O→0 ou I→1 (les corrections OCR sont
      contextuelles et faites dans normalization.parse_amount / regex).
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from typing import Optional

from config.field_patterns import FLAT_TEXT_SEGMENT_PATTERN
from src.normalization import normalize_with_spans
from src.tokenization import Token, tokenize

# Caractères de contrôle Unicode (catégorie « Cc ») sauf \n et \t.
_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]")
_HTML_TAGS = re.compile(r"<[^>]{1,100}>")


@dataclass
class Line:
    """Une ligne du document, avec ses différentes représentations."""

    index: int                         # ordre dans le document (0 = première ligne)
    text: str                          # texte nettoyé (casse et ponctuation conservées)
    norm: str                          # texte normalisé pour la recherche de libellés
    norm_spans: list[tuple[int, int]] = field(default_factory=list)  # position de chaque mot normalisé dans `text`
    tokens: list[Token] = field(default_factory=list)
    bbox: Optional[tuple[int, int, int, int]] = None  # (x_min, y_min, x_max, y_max) si connu
    block: str = "body"                # zone estimée : header / references / items / totals / footer
    relative_position: float = 0.0     # index / nombre de lignes (0 = haut, 1 = bas)


@dataclass
class PreprocessedDocument:
    """Toutes les représentations d'un document après prétraitement."""

    original_text: str
    cleaned_text: str
    lines: list[Line]

    def blocks(self) -> dict[str, list[Line]]:
        """Regroupe les lignes par bloc estimé."""
        out: dict[str, list[Line]] = {}
        for line in self.lines:
            out.setdefault(line.block, []).append(line)
        return out


def clean_text(text: str) -> str:
    """
    Nettoyage « conservateur » d'un texte de facture.

    1. Normalisation Unicode NFKC : unifie les formes équivalentes
       (ligature « ﬁ » → « fi », espace insécable → espace, chiffres pleine
       chasse → chiffres ASCII). On n'enlève PAS les accents ici.
    2. Retours à la ligne Windows/Mac (\\r\\n, \\r) → \\n.
    3. Suppression des caractères de contrôle et des balises HTML/XML.
    4. Tabulations et espaces multiples → un seul espace (par ligne).
    5. Lignes vides supprimées, espaces de bord retirés.
    """
    if not text:
        return ""
    s = unicodedata.normalize("NFKC", text)
    s = s.replace("\r\n", "\n").replace("\r", "\n")
    s = _CONTROL_CHARS.sub("", s)
    s = _HTML_TAGS.sub(" ", s)
    lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in s.split("\n")]
    return "\n".join(ln for ln in lines if ln)


# Indices lexicaux (après normalize_label) pour estimer le bloc d'une ligne.
_TOTAL_HINTS = re.compile(r"\b(total|subtotal|sub total|amount|tax|gst|vat|tva|ht|ttc|rounding|"
                          r"round|change|cash|balance|due|net|paid|tender)\b")
_REF_HINTS = re.compile(r"\b(invoice|inv|receipt|bill|no|date|cashier|facture|ref|order|"
                        r"table|doc|document|tel|fax)\b")
_FOOTER_HINTS = re.compile(r"\b(thank|thanks|merci|goods sold|welcome|please come|visit)\b")


def _estimate_block(norm: str, rel: float, seen_total: bool) -> str:
    """
    Heuristique simple et interprétable pour situer une ligne dans la facture.

    - en haut (25 % premières lignes) et sans indice → en-tête (fournisseur…)
    - lignes avec libellés de totaux → bloc des totaux
    - après le premier total, lignes de remerciement → pied de page
    - lignes avec libellés de référence → références
    - le reste → articles / corps
    """
    if _FOOTER_HINTS.search(norm) and rel > 0.5:
        return "footer"
    if _TOTAL_HINTS.search(norm):
        return "totals"
    if _REF_HINTS.search(norm):
        return "references"
    if rel <= 0.25 and not seen_total:
        return "header"
    return "footer" if seen_total and rel > 0.85 else "items"


def segment_lines(cleaned_text: str,
                  bboxes: Optional[list[Optional[tuple[int, int, int, int]]]] = None) -> list[Line]:
    """
    Segmente le texte nettoyé en lignes enrichies (tokens, version normalisée,
    position relative et bloc estimé).

    Paramètres :
        cleaned_text : sortie de clean_text().
        bboxes       : coordonnées de chaque ligne si l'OCR ou l'annotation les
                       fournit (même longueur que le nombre de lignes).
    """
    raw_lines = cleaned_text.split("\n") if cleaned_text else []
    n = max(len(raw_lines), 1)
    lines: list[Line] = []
    seen_total = False
    for i, txt in enumerate(raw_lines):
        words, spans = normalize_with_spans(txt)
        norm = " ".join(words)
        rel = i / n
        block = _estimate_block(norm, rel, seen_total)
        seen_total = seen_total or block == "totals"
        bbox = bboxes[i] if bboxes and i < len(bboxes) else None
        lines.append(Line(i, txt, norm, spans, tokenize(txt), bbox, block, rel))
    return lines


def segment_flat_text(text: str, min_length: int = 200) -> str:
    """
    Re-segmente un texte « à plat » (une seule longue ligne, comme le texte OCR
    fourni avec le dataset d'images) en pseudo-lignes, en insérant un retour à
    la ligne AVANT chaque mot-clé de section (FLAT_TEXT_SEGMENT_PATTERN).

    N'agit que si le texte a au plus 2 lignes et plus de `min_length`
    caractères : un texte déjà structuré en lignes n'est pas modifié.
    """
    if text.count("\n") > 1 or len(text) < min_length:
        return text
    return "\n".join(part.strip() for part in FLAT_TEXT_SEGMENT_PATTERN.split(text) if part.strip())


def rebuild_rows(texts: list[str], bboxes: list[tuple[int, int, int, int]]) -> tuple[list[str], list[tuple[int, int, int, int]]]:
    """
    Reconstruit les RANGÉES VISUELLES d'un document à partir des segments et
    de leurs coordonnées (transcription SROIE : un segment par zone de texte,
    pas toujours dans l'ordre de lecture).

    Algorithme (simple et explicable) :
        1. trier les segments par ordonnée du centre (haut → bas) ;
        2. un segment rejoint la rangée courante si son recouvrement vertical
           avec le dernier segment ajouté dépasse 50 % de la plus petite hauteur ;
        3. dans chaque rangée, trier les segments de gauche à droite et les
           joindre par un espace.

    Exemple : « TOTAL ROUNDED » (x=40) et « 26.60 » (x=300) à la même hauteur
    deviennent une seule ligne « TOTAL ROUNDED 26.60 ».
    """
    items = sorted(zip(texts, bboxes), key=lambda t: (t[1][1] + t[1][3]) / 2)
    rows: list[list[tuple[str, tuple[int, int, int, int]]]] = []
    for txt, box in items:
        if rows:
            last = rows[-1][-1][1]
            overlap = min(last[3], box[3]) - max(last[1], box[1])
            min_h = min(last[3] - last[1], box[3] - box[1])
            if min_h > 0 and overlap >= 0.5 * min_h:
                rows[-1].append((txt, box))
                continue
        rows.append([(txt, box)])
    out_texts, out_boxes = [], []
    for row in rows:
        row.sort(key=lambda t: t[1][0])
        out_texts.append(" ".join(t for t, _ in row))
        out_boxes.append((min(b[0] for _, b in row), min(b[1] for _, b in row),
                          max(b[2] for _, b in row), max(b[3] for _, b in row)))
    return out_texts, out_boxes


def preprocess(text: str,
               bboxes: Optional[list[Optional[tuple[int, int, int, int]]]] = None,
               use_rows: bool = False) -> PreprocessedDocument:
    """
    Point d'entrée du prétraitement TALN : texte brut → PreprocessedDocument.

    Étapes : segmentation d'un texte à plat → (option) reconstruction des
    rangées visuelles → nettoyage → segmentation en lignes enrichies.

    Les coordonnées (bboxes) ne sont utilisables que si le nettoyage ne
    supprime aucune ligne ; sinon elles sont ignorées pour éviter un décalage.
    """
    text = text or ""
    original = text
    if bboxes and use_rows:
        segments = text.split("\n")
        if len(segments) == len(bboxes) and all(b is not None for b in bboxes):
            rows, row_boxes = rebuild_rows(segments, bboxes)  # type: ignore[arg-type]
            text, bboxes = "\n".join(rows), row_boxes
    text = segment_flat_text(text)
    cleaned = clean_text(text)
    if bboxes is not None:
        non_empty = [ln for ln in text.split("\n") if ln.strip()]
        if len(non_empty) != len(cleaned.split("\n")) or len(non_empty) != len(bboxes):
            bboxes = None
    return PreprocessedDocument(original, cleaned, segment_lines(cleaned, bboxes))
