"""
src/context_analysis.py — Lien libellé ↔ valeur et classement des candidats.

Rôle dans le pipeline :
    Les regex ont produit des candidats ; fuzzy_matching a trouvé des libellés.
    Ce module répond à la question : « ce montant est-il LE montant TTC ? »
    en regardant le CONTEXTE de chaque candidat :

        relation au libellé  — même ligne avant la valeur (« TOTAL : 9.00 »),
                               même rangée visuelle à gauche (coordonnées),
                               ligne précédente (« TOTAL » puis « 9.00 ») ;
        libellés négatifs    — « CHANGE », « CASH », « TOTAL QTY », « DUE DATE »…
        position             — haut / bas du document, bloc estimé ;
        cohérence            — HT + TVA ≈ TTC, valeur répétée.

Le score est une SOMME PONDÉRÉE INTERPRÉTABLE (poids ci-dessous, documentés
dans README.md). Ce n'est PAS une probabilité : un score de 4 ne
signifie pas « 4 fois plus sûr » qu'un score de 1, il sert uniquement à
CLASSER les candidats d'un même document.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Optional

from config.field_patterns import AMOUNT_PATTERN
from src.fuzzy_matching import LabelMatch
from src.regex_extractor import Candidate
from src.text_preprocessing import Line

# Poids des relations libellé → valeur.
RELATION_WEIGHTS = {"same_line": 3.0, "same_row": 2.5, "previous_line": 2.0}
NEGATIVE_PENALTY = -5.0
AMBIGUITY_MARGIN = 0.25

# Libellés très spécifiques : bonus de spécificité.
STRONG_LABELS = {
    "amount_ttc": {"total ttc", "montant ttc", "grand total", "total including tax", "total including gst",
                   "total incl gst", "total inclusive gst", "total sales inclusive gst", "total rounded",
                   "rounded total", "nett total", "net total", "total amount payable", "amount due",
                   "toutes taxes comprises", "total amount"},
    "amount_ht": {"total ht", "montant ht", "total hors taxes", "total excluding tax",
                  "total excl gst", "total excluding gst", "total sales excluding gst"},
    "invoice_number": {"invoice number", "invoice no", "numero de facture", "invoice #", "invoice id",
                       "tax invoice no", "n facture", "facture n"},
    "invoice_date": {"invoice date", "date de facture", "date of invoice", "date d emission"},
}


@dataclass
class LabelLink:
    """Relation entre un candidat et un libellé."""

    relation: str
    label: LabelMatch
    line_index: int
    distance_factor: float = 1.0   # < 1 si la valeur est loin du libellé sur la même ligne


@dataclass
class ScoredCandidate:
    """Candidat + score + justification (affichée dans l'application)."""

    candidate: Candidate
    score: float
    reasons: list[str] = field(default_factory=list)
    link: Optional[LabelLink] = None


def label_char_end(line: Line, match: LabelMatch) -> int:
    """Position (dans le texte original) de la fin du libellé reconnu."""
    if not line.norm_spans or match.word_end - 1 >= len(line.norm_spans):
        return 0
    return line.norm_spans[match.word_end - 1][1]


def label_char_start(line: Line, match: LabelMatch) -> int:
    """Position (dans le texte original) du début du libellé reconnu."""
    if not line.norm_spans or match.word_start >= len(line.norm_spans):
        return 0
    return line.norm_spans[match.word_start][0]


def same_row(a: Line, b: Line) -> bool:
    """
    Deux segments sont sur la même rangée visuelle si leurs boîtes se
    recouvrent verticalement d'au moins 50 % de la plus petite hauteur.
    (Nécessite des coordonnées : transcriptions SROIE ou OCR Tesseract.)
    """
    if a.bbox is None or b.bbox is None:
        return False
    top, bottom = max(a.bbox[1], b.bbox[1]), min(a.bbox[3], b.bbox[3])
    overlap = bottom - top
    min_h = min(a.bbox[3] - a.bbox[1], b.bbox[3] - b.bbox[1])
    return min_h > 0 and overlap >= 0.5 * min_h


def _label_only(line: Line, match: LabelMatch) -> bool:
    """Vrai si rien d'alphanumérique significatif ne suit le libellé sur sa ligne."""
    rest = line.text[label_char_end(line, match):]
    return not any(ch.isalnum() for ch in rest)


def find_links(cand: Candidate, field_name: str, lines: list[Line],
               labels_by_line: dict[int, list[LabelMatch]], use_rows: bool) -> list[LabelLink]:
    """
    Tous les libellés (positifs « champ » ou négatifs « neg:champ ») liés au candidat.

    Les libellés négatifs sont cherchés exactement comme les positifs, ce qui
    permet de détecter « CHANGE  20.10 » (montant lié à un libellé négatif).
    """
    wanted = {field_name, "neg:" + field_name}
    links: list[LabelLink] = []
    line = lines[cand.line_index]
    for m in labels_by_line.get(cand.line_index, []):
        end = label_char_end(line, m)
        if m.field in wanted and end <= cand.start:
            # Proximité : chaque montant intercalé et chaque groupe de plus de
            # 2 mots entre le libellé et la valeur réduit le poids de la relation.
            gap = line.text[end:cand.start]
            k_amounts = len(AMOUNT_PATTERN.findall(gap))
            k_words = len(re.findall(r"[^\W\d_]{2,}", gap))
            factor = 1.0 / (1 + k_amounts)
            if k_words > 2:
                factor *= 0.3
            links.append(LabelLink("same_line", m, line.index, factor))
    if use_rows and line.bbox is not None:
        for other in lines[max(0, cand.line_index - 4): cand.line_index + 4]:
            if other.index == cand.line_index or not same_row(other, line):
                continue
            if other.bbox[2] > line.bbox[0] + 5:  # le libellé doit être À GAUCHE
                continue
            for m in labels_by_line.get(other.index, []):
                if m.field in wanted:
                    links.append(LabelLink("same_row", m, other.index))
    if cand.line_index > 0:
        prev = lines[cand.line_index - 1]
        # La valeur doit être en début de ligne (pas d'autre libellé avant elle).
        before = line.text[:cand.start]
        if not any(ch.isalpha() for ch in before.replace("RM", "").replace("rm", "")):
            for m in labels_by_line.get(prev.index, []):
                if m.field in wanted and _label_only(prev, m):
                    links.append(LabelLink("previous_line", m, prev.index))
    return links


def label_weight(field_name: str, match: LabelMatch) -> float:
    """Poids d'un libellé : similarité + bonus de longueur + bonus « libellé spécifique »."""
    n_words = match.word_end - match.word_start
    w = match.similarity + 0.3 * (n_words - 1)
    if match.label in STRONG_LABELS.get(field_name, set()):
        w += 1.0
    return w


def score_with_links(cand: Candidate, field_name: str, links: list[LabelLink]) -> ScoredCandidate:
    """
    Score d'un candidat à partir de ses libellés liés.

    Règle importante : si un libellé NÉGATIF lié au candidat est au moins
    aussi long que le meilleur libellé positif (« total qty » contient
    « total »), le négatif l'emporte et le candidat est pénalisé.
    """
    positives = [l for l in links if l.label.field == field_name]
    negatives = [l for l in links if l.label.field.startswith("neg:")]
    sc = ScoredCandidate(cand, 0.0)
    if positives:
        def value(l: LabelLink) -> float:
            """Score d'un lien libellé → valeur : relation × poids du libellé × proximité."""
            return RELATION_WEIGHTS[l.relation] * label_weight(field_name, l.label) * l.distance_factor
        best = max(positives, key=value)
        sc.score = value(best)
        sc.link = best
        kind = "exact" if best.label.exact else f"Levenshtein d={best.label.distance}"
        sc.reasons.append(f"libellé « {best.label.label} » ({kind}, {best.relation}) : +{sc.score:.2f}")
    for neg in negatives:
        # Un libellé négatif CONTENU dans un libellé positif plus long ne compte pas :
        # « gst » (négatif pour le TTC) à l'intérieur de « total incl gst ».
        if any(p.line_index == neg.line_index and p.label.word_start <= neg.label.word_start
               and neg.label.word_end <= p.label.word_end
               and (p.label.word_end - p.label.word_start) > (neg.label.word_end - neg.label.word_start)
               for p in positives):
            continue
        pos_len = max((p.label.word_end - p.label.word_start for p in positives
                       if p.line_index == neg.line_index), default=0)
        neg_len = neg.label.word_end - neg.label.word_start
        if not positives or neg_len >= pos_len or neg.line_index == cand.line_index:
            sc.score += NEGATIVE_PENALTY
            sc.reasons.append(f"libellé négatif « {neg.label.label} » : {NEGATIVE_PENALTY}")
            break
    return sc


def rank(scored: list[ScoredCandidate]) -> tuple[Optional[ScoredCandidate], list[ScoredCandidate], bool]:
    """
    Trie les candidats par score décroissant.

    Retour : (meilleur ou None, liste triée, ambiguïté).
    Ambiguïté : le 2e candidat a une VALEUR différente et un score à moins de
    AMBIGUITY_MARGIN du premier.
    """
    valid = sorted([s for s in scored if s.score > 0], key=lambda s: s.score, reverse=True)
    if not valid:
        return None, [], False
    best = valid[0]
    ambiguous = any(s.candidate.value != best.candidate.value and best.score - s.score < AMBIGUITY_MARGIN
                    for s in valid[1:])
    return best, valid, ambiguous
