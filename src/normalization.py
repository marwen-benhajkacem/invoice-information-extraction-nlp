"""
src/normalization.py — Normalisation des libellés, dates, montants et devises.

Rôle dans le pipeline :
    Après le nettoyage (text_preprocessing) et la tokenisation, on transforme
    différentes représentations d'une même information vers une forme commune :
        « T.T.C. »            → « ttc »                (libellé)
        « 25 Mar 2018 »       → « 2018-03-25 »         (date ISO)
        « 1 205,000 TND »     → Decimal("1205.000"), « TND »  (montant + devise)

Aspects traités :
    casse, diacritiques, acronymes/abréviations, dates, nombres.

Principe essentiel : on NE DÉTRUIT JAMAIS la valeur originale. Chaque fonction
renvoie la valeur normalisée ET conserve la chaîne brute ailleurs (dans les
objets « candidats » du regex_extractor).

Pourquoi Decimal et pas float ?
    float est binaire : 0.1 + 0.2 == 0.30000000000000004. Pour comparer des
    montants (HT + TVA == TTC) ou évaluer « 9.00 » contre « 9 », on veut une
    arithmétique décimale exacte → decimal.Decimal.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from datetime import date
from decimal import Decimal, InvalidOperation
from typing import Optional

# ---------------------------------------------------------------------------
# 1. Libellés
# ---------------------------------------------------------------------------

# Un « mot normalisable » est :
#   - soit une abréviation à points (« T.T.C. », « H.T. », « S.A.R.L. »), que l'on
#     compacte en un seul mot (sinon « T.T.C. » deviendrait « t t c ») ;
#   - soit une suite de lettres/chiffres, éventuellement avec % ou # (« 6% », « #12 »).
_NORM_TOKEN = re.compile(r"(?:[^\W\d_]\.\s?){2,}|(?:[^\W_]|[%#])+")


def strip_accents(text: str) -> str:
    """
    Supprime les diacritiques (é → e, ç → c) pour la RECHERCHE de libellés.

    Technique : décomposition Unicode NFD (« é » = « e » + accent combinant),
    puis suppression des caractères de catégorie « Mn » (marques non espaçantes).
    À n'utiliser que sur une copie de travail, jamais sur la valeur finale
    d'un fournisseur.
    """
    decomposed = unicodedata.normalize("NFD", text)
    return "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")


def normalize_with_spans(text: str) -> tuple[list[str], list[tuple[int, int]]]:
    """
    Découpe une ligne en mots NORMALISÉS en gardant, pour chacun, sa position
    (début, fin) dans le texte ORIGINAL.

    Pourquoi les positions ? Le libellé est reconnu sur la version normalisée
    (« total incl gst »), mais la valeur doit être lue dans le texte original
    (« RM 30.90 »). Les positions permettent de faire le lien sans perdre
    l'information d'origine.

    Normalisation de chaque mot : minuscules, suppression des accents,
    suppression des caractères autres que a-z, 0-9, % et #.
    """
    words, spans = [], []
    for m in _NORM_TOKEN.finditer(text):
        w = strip_accents(m.group().lower())
        w = re.sub(r"[^a-z0-9%#]", "", w)
        if w:
            words.append(w)
            spans.append((m.start(), m.end()))
    return words, spans


def normalize_label(text: str) -> str:
    """
    Forme normalisée d'un libellé, utilisée pour la comparaison exacte ou
    approximative (Levenshtein) avec le dictionnaire de libellés.

    Étapes : minuscules → abréviations à points compactées → suppression des
    accents → ponctuation remplacée par des espaces → espaces multiples réduits.

    Exemples :
        normalize_label("TOTAL T.T.C.")  == "total ttc"
        normalize_label("Montant H.T. :") == "montant ht"
        normalize_label("Date d'émission") == "date d emission"
    """
    return " ".join(normalize_with_spans(text)[0])


# ---------------------------------------------------------------------------
# 2. Dates
# ---------------------------------------------------------------------------

MONTHS = {
    # anglais
    "jan": 1, "january": 1, "feb": 2, "february": 2, "mar": 3, "march": 3,
    "apr": 4, "april": 4, "may": 5, "jun": 6, "june": 6, "jul": 7, "july": 7,
    "aug": 8, "august": 8, "sep": 9, "sept": 9, "september": 9, "oct": 10,
    "october": 10, "nov": 11, "november": 11, "dec": 12, "december": 12,
    # français (sans accents, car on compare après strip_accents)
    "janv": 1, "janvier": 1, "fevr": 2, "fevrier": 2, "mars": 3, "avr": 4,
    "avril": 4, "mai": 5, "juin": 6, "juil": 7, "juillet": 7, "aout": 8,
    "septembre": 9, "octobre": 10, "novembre": 11, "decembre": 12,
}


@dataclass
class NormalizedDate:
    """Résultat de la normalisation d'une date."""

    raw: str                    # chaîne originale
    iso: Optional[str]          # « YYYY-MM-DD » si non ambiguë et valide
    status: str                 # "valid", "ambiguous", "invalid"
    note: str = ""              # explication (ex. « jour/mois inversables »)


def _expand_year(y: int) -> int:
    """Année sur 2 chiffres → 4 chiffres (convention : 00-69 → 20xx, 70-99 → 19xx)."""
    if y < 100:
        return 2000 + y if y < 70 else 1900 + y
    return y


def _safe_date(y: int, m: int, d: int) -> Optional[date]:
    """Construit une date si elle existe (gère les 30 février, etc.)."""
    try:
        return date(y, m, d)
    except ValueError:
        return None


def normalize_date(raw: str, day_first: Optional[bool] = True) -> NormalizedDate:
    """
    Convertit une date trouvée dans un document vers le format ISO YYYY-MM-DD.

    Paramètres :
        raw       : chaîne telle que détectée par la regex (« 25/12/2018 »,
                    « 2019-03-05 », « 12 Mar 2019 », « Mar 12, 2019 »...).
        day_first : convention du document pour les dates numériques A/B/AAAA.
                    True  → JJ/MM (Europe, Malaisie : cas de SROIE),
                    False → MM/JJ (États-Unis),
                    None  → inconnue : si A et B sont tous deux ≤ 12, la date
                            est déclarée ambiguë au lieu d'être devinée.

    Retour :
        NormalizedDate(raw, iso, status, note).
    """
    s = strip_accents(raw.strip().lower())
    s = re.sub(r"\s+", " ", s).strip("()[] ")

    # Cas 0 : format compact à 8 chiffres (« 20180304 » ou « 25032018 »),
    # rencontré dans certaines annotations SROIE. AAAAMMJJ est essayé d'abord.
    m = re.fullmatch(r"\d{8}", s)
    if m:
        for y, mo, d, label in ((s[:4], s[4:6], s[6:], "AAAAMMJJ"), (s[4:], s[2:4], s[:2], "JJMMAAAA")):
            dt = _safe_date(int(y), int(mo), int(d))
            if dt and 1990 <= dt.year <= 2100:
                return NormalizedDate(raw, dt.isoformat(), "valid", f"format compact {label}")
        return NormalizedDate(raw, None, "invalid", "nombre à 8 chiffres non interprétable")

    # Cas 1 : AAAA-MM-JJ (ou AAAA/MM/JJ) → non ambigu.
    m = re.fullmatch(r"(\d{4})[/.\-](\d{1,2})[/.\-](\d{1,2})", s)
    if m:
        y, mo, d = map(int, m.groups())
        dt = _safe_date(y, mo, d)
        return NormalizedDate(raw, dt.isoformat() if dt else None,
                              "valid" if dt else "invalid")

    # Cas 2 : A/B/AA(AA) numérique.
    m = re.fullmatch(r"(\d{1,2})\s?[/.\-]\s?(\d{1,2})\s?[/.\-]\s?(\d{2,4})", s)
    if m:
        a, b, y = int(m.group(1)), int(m.group(2)), _expand_year(int(m.group(3)))
        dmy = _safe_date(y, b, a)  # lecture jour/mois
        mdy = _safe_date(y, a, b)  # lecture mois/jour
        if dmy is None and mdy is None:
            return NormalizedDate(raw, None, "invalid", "date inexistante")
        if dmy and mdy and dmy != mdy:
            if day_first is None:
                return NormalizedDate(raw, None, "ambiguous",
                                      "jour et mois inversables (≤ 12)")
            chosen = dmy if day_first else mdy
            return NormalizedDate(raw, chosen.isoformat(), "valid",
                                  "convention " + ("JJ/MM" if day_first else "MM/JJ"))
        chosen = dmy or mdy
        note = "" if (dmy and mdy) else "une seule lecture possible"
        return NormalizedDate(raw, chosen.isoformat(), "valid", note)

    # Cas 3 : JJ Mois AAAA  (« 12 mar 2019 », « 01-Jan-2018 », « 1 octobre 2026 »)
    m = re.fullmatch(r"(\d{1,2})(?:st|nd|rd|th|er)?[\s\-/.]*([a-z]{3,9})\.?[\s\-/.,]*(\d{2,4})", s)
    if m and m.group(2) in MONTHS:
        d, mo, y = int(m.group(1)), MONTHS[m.group(2)], _expand_year(int(m.group(3)))
        dt = _safe_date(y, mo, d)
        return NormalizedDate(raw, dt.isoformat() if dt else None,
                              "valid" if dt else "invalid")

    # Cas 4 : Mois JJ, AAAA  (« March 12, 2019 »)
    m = re.fullmatch(r"([a-z]{3,9})\.?\s(\d{1,2})(?:st|nd|rd|th)?,?\s(\d{4})", s)
    if m and m.group(1) in MONTHS:
        mo, d, y = MONTHS[m.group(1)], int(m.group(2)), int(m.group(3))
        dt = _safe_date(y, mo, d)
        return NormalizedDate(raw, dt.isoformat() if dt else None,
                              "valid" if dt else "invalid")

    return NormalizedDate(raw, None, "invalid", "format non reconnu")


# ---------------------------------------------------------------------------
# 3. Montants et devises
# ---------------------------------------------------------------------------

# Symboles / codes de devise reconnus. On ne devine JAMAIS une devise absente.
CURRENCY_SYMBOLS = {
    "€": "EUR", "eur": "EUR", "euro": "EUR", "euros": "EUR",
    "$": "USD", "usd": "USD", "us$": "USD",
    "£": "GBP", "gbp": "GBP",
    "rm": "MYR", "myr": "MYR",
    "tnd": "TND", "dt": "TND",
    "sgd": "SGD", "s$": "SGD",
}


@dataclass
class NormalizedAmount:
    """Résultat de la normalisation d'un montant."""

    raw: str
    value: Optional[Decimal]
    currency: Optional[str]
    status: str        # "valid" ou "invalid"
    note: str = ""


def detect_currency(text: str) -> Optional[str]:
    """
    Recherche un symbole ou un code de devise dans une chaîne.

    Les codes alphabétiques sont cherchés avec des frontières de mot (\\b) pour
    ne pas confondre « rm » avec la fin de « form ».
    """
    low = text.lower()
    for symbol in ("€", "£", "us$", "s$", "$"):
        if symbol in low:
            return CURRENCY_SYMBOLS[symbol]
    for code in ("eur", "euros", "euro", "usd", "gbp", "myr", "rm", "tnd", "dt", "sgd"):
        if re.search(rf"(?<![a-z]){code}(?![a-z])", low):
            return CURRENCY_SYMBOLS[code]
    return None


def parse_amount(raw: str, decimal_hint: Optional[str] = None) -> NormalizedAmount:
    """
    Convertit une chaîne de montant en Decimal, en déterminant le séparateur
    décimal à partir de la forme du nombre.

    Règles (dans l'ordre) :
        1. On retire la devise et les espaces internes servant de milliers
           (« 1 205,000 » → « 1205,000 »).
        2. Si « . » ET « , » sont présents : le DERNIER est le séparateur
           décimal (« 1.205,50 » → 1205.50 ; « 1,205.50 » → 1205.50).
        3. Si un seul séparateur est présent :
             - suivi de exactement 3 chiffres ET répété (« 1,205,000 ») → milliers ;
             - suivi de 1, 2 ou 3 chiffres → décimal par défaut ;
               3 chiffres seuls (« 1,205 ») est AMBIGU (1.205 TND ou 1205 ?) :
               on utilise `decimal_hint` si fourni, sinon on choisit décimal
               et on l'indique dans `note`.
        4. Aucun séparateur → entier.

    Paramètres :
        raw          : « RM 9.00 », « 1 205,000 TND », « $1,205.50 »...
        decimal_hint : "." ou "," si la convention du document est connue.
    """
    currency = detect_currency(raw)
    s = raw.strip()
    # Retire tout ce qui n'est ni chiffre ni séparateur ni signe moins.
    s = re.sub(r"[^\d.,\-\s]", "", s).strip()
    # Espaces entre groupes de 3 chiffres = séparateur de milliers (style FR).
    s = re.sub(r"(?<=\d)\s(?=\d{3}\b)", "", s)
    s = s.replace(" ", "")
    if not re.search(r"\d", s):
        return NormalizedAmount(raw, None, currency, "invalid", "aucun chiffre")

    note = ""
    if "." in s and "," in s:
        dec = "." if s.rfind(".") > s.rfind(",") else ","
        thousands = "," if dec == "." else "."
        s = s.replace(thousands, "").replace(dec, ".")
    elif "," in s or "." in s:
        sep = "," if "," in s else "."
        parts = s.split(sep)
        if len(parts) > 2 and all(len(p) == 3 for p in parts[1:]):
            s = "".join(parts)  # 1,205,000 → milliers
        elif len(parts) == 2 and len(parts[1]) == 3:
            if decimal_hint is not None and decimal_hint != sep:
                s = "".join(parts)
                note = f"'{sep}' interprété comme séparateur de milliers (convention du document)"
            else:
                s = parts[0] + "." + parts[1]
                note = f"'{sep}' suivi de 3 chiffres : interprété comme décimal (ambigu)"
        elif len(parts) == 2:
            s = parts[0] + "." + parts[1]
        else:
            return NormalizedAmount(raw, None, currency, "invalid", "séparateurs incohérents")
    try:
        value = Decimal(s)
    except InvalidOperation:
        return NormalizedAmount(raw, None, currency, "invalid", "conversion impossible")
    return NormalizedAmount(raw, value, currency, "valid", note)


def amounts_equal(a: Optional[Decimal], b: Optional[Decimal], tolerance: Decimal = Decimal("0.01")) -> bool:
    """Compare deux montants avec une tolérance d'arrondi (par défaut 1 centime)."""
    if a is None or b is None:
        return False
    return abs(a - b) <= tolerance


def normalize_company_name(name: str) -> str:
    """
    Normalisation légère d'un nom d'entreprise pour l'ÉVALUATION uniquement :
    majuscules, espaces multiples réduits, ponctuation de bord retirée.
    Les accents et caractères internes sont conservés.
    """
    s = unicodedata.normalize("NFKC", name).upper()
    s = re.sub(r"\s+", " ", s)
    return s.strip(" .,:;-")
