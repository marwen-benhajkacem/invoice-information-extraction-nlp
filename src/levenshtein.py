"""
src/levenshtein.py — Distances d'édition (partie algorithmique).

Rôle dans le pipeline :
    Ce module fournit les fonctions de comparaison de chaînes utilisées par
    `src/fuzzy_matching.py` pour reconnaître des libellés mal lus par l'OCR
    (« Totai TTC » au lieu de « Total TTC ») et par `src/evaluation.py` pour
    calculer le CER / WER (taux d'erreur caractère / mot) de l'OCR.

Notions utilisées :
    - Distance de Hamming : substitutions uniquement, chaînes de même longueur.
    - Distance de Levenshtein : insertion, suppression, substitution.
    - Distance de Damerau-Levenshtein (variante « OSA ») : ajoute la
      transposition de deux caractères adjacents.
    - Programmation dynamique : on remplit une matrice D où D[i][j] est la
      distance entre les i premiers caractères de `a` et les j premiers de `b`.

Entrées : deux séquences (chaînes de caractères ou listes de mots).
Sorties : un entier (distance) ou un réel entre 0 et 1 (similarité).

Remarque : cette implémentation est volontairement PÉDAGOGIQUE (Python pur,
lisible). Le pipeline peut aussi utiliser RapidFuzz (bibliothèque C++ optimisée)
qui calcule exactement la même distance de Levenshtein (coût 1 pour chaque
opération) ; voir `levenshtein_fast` ci-dessous et le test d'équivalence dans
tests/test_levenshtein.py.
"""

from __future__ import annotations

from typing import Sequence, TypeVar

T = TypeVar("T")


def hamming_distance(a: Sequence[T], b: Sequence[T]) -> int:
    """
    Distance de Hamming : nombre de positions où les deux séquences diffèrent.

    Elle n'autorise que les substitutions, donc les deux séquences doivent
    avoir la même longueur.

    Exemple : hamming_distance("Totai", "Total") == 1

    Lève :
        ValueError si les longueurs sont différentes.
    """
    if len(a) != len(b):
        raise ValueError("La distance de Hamming exige deux chaînes de même longueur.")
    return sum(1 for x, y in zip(a, b) if x != y)


def levenshtein_matrix(a: Sequence[T], b: Sequence[T]) -> list[list[int]]:
    """
    Construit la matrice de programmation dynamique de Levenshtein.

    Principe :
        D[i][0] = i       → transformer a[:i] en chaîne vide = i suppressions
        D[0][j] = j       → transformer la chaîne vide en b[:j] = j insertions
        D[i][j] = min(
            D[i-1][j]   + 1,   # suppression de a[i-1]
            D[i][j-1]   + 1,   # insertion de b[j-1]
            D[i-1][j-1] + c,   # substitution (c = 0 si caractères égaux, 1 sinon)
        )

    Paramètres :
        a, b : séquences à comparer (chaînes, ou listes de mots pour le WER).

    Retour :
        La matrice complète de taille (len(a)+1) x (len(b)+1).
        La distance finale est la case en bas à droite : D[len(a)][len(b)].

    Complexité :
        Temps  O(n × m)   (on remplit chaque case une fois)
        Espace O(n × m)   (on garde toute la matrice, utile pour l'afficher)
    """
    n, m = len(a), len(b)

    # 1) Création de la matrice remplie de zéros.
    D = [[0] * (m + 1) for _ in range(n + 1)]

    # 2) Initialisation de la première colonne et de la première ligne.
    for i in range(n + 1):
        D[i][0] = i
    for j in range(m + 1):
        D[0][j] = j

    # 3) Remplissage ligne par ligne : chaque case dépend de ses trois voisines
    #    déjà calculées (haut, gauche, diagonale haut-gauche).
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            D[i][j] = min(
                D[i - 1][j] + 1,         # suppression
                D[i][j - 1] + 1,         # insertion
                D[i - 1][j - 1] + cost,  # substitution (ou correspondance)
            )
    return D


def levenshtein_distance(a: Sequence[T], b: Sequence[T]) -> int:
    """
    Distance de Levenshtein : nombre minimal d'insertions, suppressions et
    substitutions pour transformer `a` en `b`.

    Version optimisée en mémoire : on ne garde que deux lignes de la matrice
    (la précédente et la courante), car la récurrence ne regarde que la ligne
    du dessus. Espace O(min(n, m)) au lieu de O(n × m) ; le résultat est
    identique à `levenshtein_matrix(a, b)[-1][-1]`.

    Chaînes vides : levenshtein_distance("", "abc") == 3 (3 insertions).

    Exemples :
        levenshtein_distance("Totai TTC", "Total TTC") == 1
        levenshtein_distance("lnvoice", "Invoice") == 1
    """
    # On met la séquence la plus courte en colonnes pour économiser la mémoire.
    if len(a) < len(b):
        a, b = b, a
    if len(b) == 0:
        return len(a)

    previous = list(range(len(b) + 1))  # correspond à la ligne D[0]
    for i in range(1, len(a) + 1):
        current = [i] + [0] * len(b)    # D[i][0] = i
        for j in range(1, len(b) + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            current[j] = min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + cost)
        previous = current
    return previous[-1]


def damerau_levenshtein_distance(a: Sequence[T], b: Sequence[T]) -> int:
    """
    Distance de Damerau-Levenshtein (variante « Optimal String Alignment »).

    Ajoute à Levenshtein la transposition de deux caractères adjacents :
        si a[i-1] == b[j-2] et a[i-2] == b[j-1] :
            D[i][j] = min(D[i][j], D[i-2][j-2] + 1)

    Exemple : « Totla » → « Total » coûte 1 (transposition) au lieu de 2.
    """
    n, m = len(a), len(b)
    D = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        D[i][0] = i
    for j in range(m + 1):
        D[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            D[i][j] = min(D[i - 1][j] + 1, D[i][j - 1] + 1, D[i - 1][j - 1] + cost)
            if i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                D[i][j] = min(D[i][j], D[i - 2][j - 2] + 1)
    return D[n][m]


def normalized_similarity(a: str, b: str) -> float:
    """
    Similarité normalisée entre 0 et 1 :

        similarité = 1 - distance / max(len(a), len(b))

    Cas particulier : deux chaînes vides sont considérées identiques (1.0).

    Attention : ce n'est PAS une probabilité calibrée ; c'est seulement une
    mise à l'échelle de la distance pour pouvoir fixer un seuil commun à des
    libellés de longueurs différentes.
    """
    longest = max(len(a), len(b))
    if longest == 0:
        return 1.0
    return 1.0 - levenshtein_distance(a, b) / longest


def levenshtein_fast(a: str, b: str) -> int:
    """
    Même distance que `levenshtein_distance`, calculée par RapidFuzz (C++).

    RapidFuzz implémente l'algorithme de Levenshtein « bit-parallèle »
    (Hyyrö 2003) : le résultat est identique, seule la vitesse change.
    Si RapidFuzz n'est pas installé, on retombe sur la version pédagogique.
    """
    try:
        from rapidfuzz.distance import Levenshtein
    except ImportError:  # pragma: no cover - dépend de l'environnement
        return levenshtein_distance(a, b)
    return Levenshtein.distance(a, b)


def error_rate(reference: Sequence[T], hypothesis: Sequence[T]) -> float:
    """
    Taux d'erreur générique = (S + D + I) / N, avec N = longueur de la référence.

    - Appliqué à des chaînes de caractères → CER (Character Error Rate).
    - Appliqué à des listes de mots      → WER (Word Error Rate).

    S + D + I est exactement la distance de Levenshtein entre la référence et
    l'hypothèse. Si la référence est vide, on renvoie 0.0 si l'hypothèse est
    aussi vide, sinon 1.0 (convention documentée).
    """
    if len(reference) == 0:
        return 0.0 if len(hypothesis) == 0 else 1.0
    return levenshtein_distance(reference, hypothesis) / len(reference)


def levenshtein_alignment(a: str, b: str) -> tuple[list[tuple[int, int]], list[tuple[str, str, str]]]:
    """
    Retrouve UN chemin optimal dans la matrice (« remontée » ou backtrace).

    On part de la case finale D[n][m] et on remonte vers D[0][0] en choisissant,
    à chaque pas, une case voisine qui explique la valeur courante :
        diagonale  → correspondance (même caractère) ou substitution,
        haut       → suppression d'un caractère de `a`,
        gauche     → insertion d'un caractère de `b`.

    Retour :
        path : cases (i, j) du chemin, de (0, 0) à (n, m) — pour les colorer ;
        ops  : opérations dans l'ordre de lecture, ex. ("substitution", "i", "l").
    Utilisé par le laboratoire de l'application pour EXPLIQUER la distance.
    """
    D = levenshtein_matrix(a, b)
    i, j = len(a), len(b)
    path, ops = [(i, j)], []
    while i > 0 or j > 0:
        if i > 0 and j > 0:
            cost = 0 if a[i - 1] == b[j - 1] else 1
            if D[i][j] == D[i - 1][j - 1] + cost:
                ops.append(("correspondance" if cost == 0 else "substitution", a[i - 1], b[j - 1]))
                i, j = i - 1, j - 1
                path.append((i, j))
                continue
        if i > 0 and D[i][j] == D[i - 1][j] + 1:
            ops.append(("suppression", a[i - 1], ""))
            i -= 1
        else:
            ops.append(("insertion", "", b[j - 1]))
            j -= 1
        path.append((i, j))
    return path[::-1], ops[::-1]


def format_matrix(a: str, b: str) -> str:
    """
    Retourne la matrice de Levenshtein sous forme de texte lisible (pour la
    documentation et l'application Streamlit).
    """
    D = levenshtein_matrix(a, b)
    header = "      ε " + " ".join(f"{c:>2}" for c in b)
    lines = [header]
    for i, row in enumerate(D):
        label = "ε" if i == 0 else a[i - 1]
        lines.append(f"{label:>3} " + " ".join(f"{v:>2}" for v in row))
    return "\n".join(lines)


if __name__ == "__main__":
    # Petite démonstration (exemples pédagogiques artificiels).
    print(format_matrix("totai", "total"))
    print("distance =", levenshtein_distance("totai", "total"))
