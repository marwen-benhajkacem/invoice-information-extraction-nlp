"""
src/tokenization.py — Tokenisation adaptée aux documents financiers.

Rôle dans le pipeline :
    Découpe une ligne de texte en tokens SANS casser les chaînes structurées
    (dates, montants, numéros de facture, e-mails, abréviations à points).
    Les tokens servent à :
        - construire les N-grammes de mots comparés aux libellés (fuzzy_matching),
        - afficher la tokenisation dans l'application (page Prétraitement),
        - calculer le WER (liste de mots).

Pourquoi une tokenisation par regex :
    La tokenisation « par espaces » ou « par ponctuation » casse
    « 01/02/2026 » en 3 morceaux et « 1,205.50 » en 2. On utilise donc une
    tokenisation PAR EXPRESSIONS RÉGULIÈRES : une disjonction ordonnée de
    motifs, du plus spécifique au plus général. re.finditer essaie les
    alternatives dans l'ordre à chaque position.

Pourquoi pas NLTK / BPE ?
    - word_tokenize de NLTK est entraîné sur de la prose anglaise et découpe
      « RM9.00 » ou « INV-2018/045 » de façon imprévisible.
    - BPE (sous-mots) découperait les numéros de facture en fragments appris
      statistiquement : utile pour un modèle neuronal, nuisible ici.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

# Chaque alternative a un nom (groupe nommé) → le type du token.
# L'ORDRE est important : la première alternative qui correspond gagne.
TOKEN_PATTERN = re.compile(
    r"""
    (?P<EMAIL>[\w.+-]+@[\w-]+\.[\w.]+)                         # contact@entreprise.com
  | (?P<DATE>\d{1,4}[/.\-]\d{1,2}[/.\-]\d{1,4})                 # 25/12/2018, 2018-12-25
  | (?P<AMOUNT>\d{1,3}(?:[ ,.]\d{3})+(?:[.,]\d{1,3})?          # 1 205,000 ; 1,205.50
              |\d+[.,]\d{1,3})                                 # 9.00 ; 12,5
  | (?P<ID>[A-Za-z]+[/\-#]\w*\d[\w/\-]*                         # FAC-2026/045, INV-0012
         |[A-Za-z]*\d[\w]*(?:[/\-#][\w]+)+                         # 01-145995, 12A/34
         |[A-Za-z]+\d[\w]*|\d+[A-Za-z][\w]*)                   # OR18032018, 123AB
  | (?P<ABBR>(?:[A-Za-z]\.){2,})                               # T.T.C., S.A.R.L.
  | (?P<NUMBER>\d+)                                            # 0012 (zéros conservés)
  | (?P<WORD>[^\W\d_]+(?:['’][^\W\d_]+)*)                      # mots (lettres, accents)
  | (?P<SYMBOL>[^\w\s])                                        # : # % $ € ...
    """,
    re.VERBOSE | re.UNICODE,
)


@dataclass
class Token:
    """Un token avec son type et sa position (début, fin) dans la ligne."""

    text: str
    kind: str
    start: int
    end: int


def tokenize(text: str) -> list[Token]:
    """
    Tokenise une ligne (ou un texte) en conservant les positions.

    Exemple :
        tokenize("TOTAL RM 1,205.50") →
            [WORD 'TOTAL', WORD 'RM', AMOUNT '1,205.50']
    """
    return [Token(m.group(), m.lastgroup or "?", m.start(), m.end())
            for m in TOKEN_PATTERN.finditer(text)]


def tokenize_words(text: str) -> list[str]:
    """Version simplifiée : uniquement les chaînes des tokens (sans symboles)."""
    return [t.text for t in tokenize(text) if t.kind != "SYMBOL"]


def whitespace_tokenize(text: str) -> list[str]:
    """Tokenisation naïve par espaces (baseline de comparaison, et WER)."""
    return text.split()


def word_ngrams(words: list[str], n_min: int = 1, n_max: int = 4) -> list[tuple[int, int, str]]:
    """
    Génère les N-grammes de mots d'une liste de mots.

    Retour : liste de (indice_début, indice_fin_exclu, texte_du_ngramme).
    Exemple : ["total", "amount", "due"] avec n ≤ 2 →
        (0,1,'total'), (1,2,'amount'), (2,3,'due'), (0,2,'total amount'), (1,3,'amount due')

    Remarque : il s'agit ici d'énumérer des séquences contiguës pour les
    comparer à des libellés composés, PAS d'un modèle de langue probabiliste.
    """
    grams = []
    for n in range(n_min, n_max + 1):
        for i in range(0, len(words) - n + 1):
            grams.append((i, i + n, " ".join(words[i:i + n])))
    return grams
