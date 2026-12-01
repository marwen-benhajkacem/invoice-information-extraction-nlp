"""
src/fuzzy_matching.py — Reconnaissance des libellés (exacte ou approximative).

Application de la distance de Levenshtein.

Rôle dans le pipeline :
    Pour chaque ligne normalisée (« totai incl gst rm »), on cherche les
    libellés du dictionnaire `FIELD_LABELS` (config/field_patterns.py) :
        - mode "exact"  (méthode A) : le N-gramme doit être identique au libellé ;
        - mode "fuzzy"  (méthodes B et C) : la similarité normalisée de
          Levenshtein doit dépasser un seuil choisi sur l'ensemble de
          développement (scripts/run_evaluation.py --tune-threshold).

    Exemple : « totai » vs « total » → distance 1, similarité 1 - 1/5 = 0.80.

Garde-fous contre les correspondances trop permissives :
    1. Les libellés COURTS (< MIN_FUZZY_LENGTH caractères, ex. « tax », « date »,
       « ht ») ne sont reconnus qu'à l'identique : à 1 erreur près, « tax »
       ressemble à « fax », « date » à « data »…
    2. Les termes DISCRIMINANTS (« ht », « ttc », « incl », « excl »…) doivent
       être identiques : on ne confond jamais HT et TTC, ni incl et excl.
    3. On compare des N-grammes ayant le MÊME nombre de mots que le libellé.

Sortie : liste de `LabelMatch` (champ, libellé attendu, texte observé,
distance, similarité, position des mots dans la ligne).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

from config.field_patterns import DISCRIMINANT_TERMS, FIELD_LABELS, NEGATIVE_LABELS
from src.levenshtein import levenshtein_distance, levenshtein_fast

DEFAULT_THRESHOLD = 0.80     # valeur par défaut ; la valeur retenue est réglée sur le dev
MIN_FUZZY_LENGTH = 5         # libellés plus courts : correspondance exacte uniquement


@dataclass
class LabelMatch:
    """Un libellé reconnu dans une ligne."""

    field: str            # champ concerné (« amount_ttc »…) ou « neg:amount_ttc » pour un libellé négatif
    label: str            # libellé attendu (dictionnaire)
    observed: str         # N-gramme observé dans la ligne normalisée
    distance: int         # distance de Levenshtein
    similarity: float     # 1 - distance / max(len)
    word_start: int       # indice du premier mot du N-gramme
    word_end: int         # indice (exclu) du dernier mot
    exact: bool

    @property
    def relative_end(self) -> float:
        """Utilisé pour savoir si une valeur est « après » le libellé."""
        return float(self.word_end)


@lru_cache(maxsize=1)
def _labels_by_length() -> dict[int, list[tuple[str, str]]]:
    """Index des libellés par nombre de mots : {n: [(champ, libellé), ...]}."""
    index: dict[int, list[tuple[str, str]]] = {}
    for f, labels in FIELD_LABELS.items():
        for label in labels:
            index.setdefault(len(label.split()), []).append((f, label))
    for f, labels in NEGATIVE_LABELS.items():
        for label in labels:
            index.setdefault(len(label.split()), []).append(("neg:" + f, label))
    return index


def _discriminants_ok(observed_words: list[str], label_words: list[str]) -> bool:
    """
    Les mots DISCRIMINANTS (« ht », « ttc », « incl », « excl »…) ne tolèrent
    aucune erreur :
      - à nombre de mots égal, chaque mot discriminant doit être identique à la
        même position ;
      - sinon (mots collés ou coupés par l'OCR), chaque discriminant du libellé
        doit apparaître dans le texte observé, et le texte observé ne doit pas
        contenir de discriminant absent du libellé.
    """
    if len(observed_words) == len(label_words):
        for obs, lab in zip(observed_words, label_words):
            if (lab in DISCRIMINANT_TERMS or obs in DISCRIMINANT_TERMS) and obs != lab:
                return False
            # Alignement mot à mot : les mots courts (≤ 2 lettres) doivent être
            # identiques, les autres ne tolèrent qu'environ 1 erreur pour 4 lettres.
            # Évite « de facture » ≈ « n facture » (similarité globale 0.8).
            if obs != lab and (len(lab) <= 2 or levenshtein_fast(obs, lab) > max(1, len(lab) // 4)):
                return False
        return True
    observed = " ".join(observed_words)
    if any(lab not in observed for lab in label_words if lab in DISCRIMINANT_TERMS):
        return False
    return all(obs in label_words for obs in observed_words if obs in DISCRIMINANT_TERMS)


def compare_label(observed: str, label: str, threshold: float = DEFAULT_THRESHOLD,
                  fast: bool = True) -> tuple[bool, int, float]:
    """
    Décide si `observed` correspond à `label` (comparaison approximative).

    Retour : (décision, distance, similarité).
    `fast=True` utilise RapidFuzz (même distance, plus rapide) ; `fast=False`
    la version pédagogique de src/levenshtein.py.
    """
    if observed == label:
        return True, 0, 1.0
    if len(label) < MIN_FUZZY_LENGTH:
        return False, -1, 0.0
    if any(ch.isdigit() for ch in label + observed):
        return False, -1, 0.0  # les chiffres sont discriminants (« gst 6 » ≠ « gst 8 »)
    dist = levenshtein_fast(observed, label) if fast else levenshtein_distance(observed, label)
    sim = 1.0 - dist / max(len(observed), len(label))
    if sim < threshold:
        return False, dist, sim
    if not _discriminants_ok(observed.split(), label.split()):
        return False, dist, sim
    return True, dist, sim


def find_labels(norm_line: str, mode: str = "fuzzy",
                threshold: float = DEFAULT_THRESHOLD, fast: bool = True) -> list[LabelMatch]:
    """
    Recherche tous les libellés présents dans une ligne normalisée.

    Paramètres :
        norm_line : ligne normalisée (Line.norm).
        mode      : "exact" (méthode A) ou "fuzzy" (méthodes B et C).
        threshold : seuil de similarité (mode fuzzy).

    En mode fuzzy, un libellé de n mots est comparé aux N-grammes de n-1, n
    et n+1 mots : l'OCR colle ou coupe parfois des mots (« ROUND D TOTAL »
    pour « ROUNDED TOTAL » : 3 mots observés, 2 attendus, distance 1).

    Les correspondances qui se chevauchent sont conservées : c'est l'analyse
    du contexte qui tranchera (par exemple « total » et « total incl gst »
    peuvent être reconnus tous les deux, le plus long sera préféré).
    """
    words = norm_line.split()
    matches: list[LabelMatch] = []
    index = _labels_by_length()
    for w in range(1, max(index) + 2):
        for i in range(0, len(words) - w + 1):
            observed = " ".join(words[i:i + w])
            sizes = (w,) if mode == "exact" else (w - 1, w, w + 1)
            for n in sizes:
                for f, label in index.get(n, []):
                    if mode == "exact":
                        if observed == label:
                            matches.append(LabelMatch(f, label, observed, 0, 1.0, i, i + w, True))
                        continue
                    if n != w and (len(label) < MIN_FUZZY_LENGTH + 3
                                   or any(ch.isdigit() for ch in observed)):
                        # Fusion/coupure de mots : seulement pour les libellés assez
                        # longs, et jamais si la fenêtre contient un chiffre (sinon
                        # « total amount 8 » ≈ « total amount » absorberait la valeur).
                        continue
                    ok, dist, sim = compare_label(observed, label, threshold, fast)
                    if ok:
                        matches.append(LabelMatch(f, label, observed, dist, sim, i, i + w, dist == 0))
    return matches


def best_label_per_field(matches: list[LabelMatch]) -> dict[str, LabelMatch]:
    """
    Pour chaque champ, garde le libellé le plus pertinent : celui qui a le plus
    de mots (« total incl gst » plutôt que « total »), puis le plus similaire.
    """
    best: dict[str, LabelMatch] = {}
    for m in matches:
        cur = best.get(m.field)
        key = (len(m.label.split()), m.similarity, len(m.label))
        if cur is None or key > (len(cur.label.split()), cur.similarity, len(cur.label)):
            best[m.field] = m
    return best
