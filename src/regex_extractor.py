"""
src/regex_extractor.py — Détection des CANDIDATS par expressions régulières.

Rôle dans le pipeline :
    lignes prétraitées → listes de candidats (dates, montants, références,
    noms de fournisseur possibles), chacun avec :
        - sa valeur brute (texte original, jamais modifiée),
        - sa valeur normalisée (ISO, Decimal…),
        - sa position (indice de ligne, début/fin dans la ligne).

    Les regex DÉTECTENT ; elles ne CHOISISSENT pas. Une facture contient
    plusieurs dates (facture, échéance…) et plusieurs montants (articles,
    sous-total, TVA, total, espèces rendues…). Le choix est fait ensuite par
    src/context_analysis.py à partir des libellés et du contexte.

Les motifs sont définis et commentés dans config/field_patterns.py.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Optional

from config.field_patterns import (AMOUNT_PATTERN, DATE_PATTERNS, INVOICE_NUMBER_PATTERN,
                                   LEGAL_FORM_PATTERN, NOT_SUPPLIER_PATTERN, VALUE_AFTER_LABEL)
from src.normalization import normalize_date, parse_amount
from src.text_preprocessing import Line


@dataclass
class Candidate:
    """Une valeur candidate détectée par une regex."""

    kind: str                 # "date", "amount", "reference", "supplier"
    raw: str                  # texte original
    value: Any                # valeur normalisée (str ISO, Decimal, str)
    line_index: int
    start: int                # position dans la ligne (caractères)
    end: int
    pattern: str = ""         # nom du motif ayant produit le candidat
    info: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Dates
# ---------------------------------------------------------------------------

def find_dates(lines: list[Line], day_first: Optional[bool] = True) -> list[Candidate]:
    """
    Détecte toutes les dates de toutes les lignes.

    Les motifs sont essayés du plus fiable au moins fiable (iso, textuel,
    numérique). Si deux motifs se chevauchent sur la même zone de texte, on
    garde le premier (évite de compter « 2018-12-25 » deux fois).
    Les dates impossibles (31/02) sont conservées avec le statut "invalid" :
    la validation décidera, on ne les cache pas.
    """
    out: list[Candidate] = []
    for line in lines:
        taken: list[tuple[int, int]] = []
        for name, pattern in DATE_PATTERNS.items():
            for m in pattern.finditer(line.text):
                s, e = m.span("date")
                if any(s < te and e > ts for ts, te in taken):
                    continue
                taken.append((s, e))
                nd = normalize_date(m.group("date"), day_first=day_first)
                out.append(Candidate("date", m.group("date"), nd.iso, line.index, s, e, name,
                                     {"status": nd.status, "note": nd.note}))
    return out


# ---------------------------------------------------------------------------
# Montants
# ---------------------------------------------------------------------------

def find_amounts(lines: list[Line], decimal_hint: Optional[str] = None) -> list[Candidate]:
    """
    Détecte tous les montants (nombres avec 2 ou 3 décimales).

    On exclut les nombres suivis de « % » (taux de TVA « 6.00% ») et ceux qui
    font partie d'une date (« 25.12.2018 ») ou d'une heure.
    """
    out: list[Candidate] = []
    for line in lines:
        date_spans = [(m.start(), m.end()) for p in DATE_PATTERNS.values() for m in p.finditer(line.text)]
        for m in AMOUNT_PATTERN.finditer(line.text):
            s, e = m.span("amount")
            if line.text[e:e + 2].strip().startswith("%"):
                continue
            if any(s < de and e > ds for ds, de in date_spans):
                continue
            na = parse_amount(m.group(0), decimal_hint=decimal_hint)
            if na.value is None:
                continue
            out.append(Candidate("amount", m.group("amount"), na.value, line.index, s, e, "amount",
                                 {"currency": na.currency, "note": na.note, "full_match": m.group(0)}))
    return out


# ---------------------------------------------------------------------------
# Références (numéro de facture)
# ---------------------------------------------------------------------------

def reference_after(text: str, start: int) -> Optional[tuple[str, int, int]]:
    """
    Cherche une référence (ex. « 01-145995 ») juste APRÈS une position donnée
    (la fin d'un libellé « Invoice No »). Renvoie (valeur, début, fin) ou None.
    """
    m = VALUE_AFTER_LABEL.match(text[start:])
    if not m:
        return None
    ref = m.group("ref").rstrip(".-/_")
    s = start + m.start("ref")
    return ref, s, s + len(ref)


def find_invoice_numbers_baseline(lines: list[Line]) -> list[Candidate]:
    """
    Baseline (méthode A) : un seul motif « libellé exact + valeur » appliqué
    à chaque ligne (INVOICE_NUMBER_PATTERN dans config/field_patterns.py).
    """
    out = []
    for line in lines:
        for m in INVOICE_NUMBER_PATTERN.finditer(line.text):
            out.append(Candidate("reference", m.group("ref"), m.group("ref"), line.index,
                                 m.start("ref"), m.end("ref"), "invoice_number_pattern"))
    return out


# ---------------------------------------------------------------------------
# Fournisseur
# ---------------------------------------------------------------------------

def supplier_line_features(line: Line) -> dict:
    """
    Caractéristiques d'une ligne pouvant contenir le nom du fournisseur.

    - legal_form : présence d'une forme juridique (SDN BHD, SARL, LTD…)
    - excluded   : ligne qui n'est certainement pas un nom (téléphone,
                   « TAX INVOICE », adresse « JALAN… », numéro d'enregistrement…)
    - letters    : nombre de lettres ; upper_ratio : proportion de majuscules
    - digit_ratio: proportion de chiffres (une adresse ou un n° en contient beaucoup)
    """
    text = line.text
    letters = sum(ch.isalpha() for ch in text)
    digits = sum(ch.isdigit() for ch in text)
    upper = sum(ch.isupper() for ch in text)
    return {
        "legal_form": bool(LEGAL_FORM_PATTERN.search(text)),
        "excluded": bool(NOT_SUPPLIER_PATTERN.search(text)) or letters < 3,
        "letters": letters,
        "upper_ratio": upper / letters if letters else 0.0,
        "digit_ratio": digits / max(len(text), 1),
    }


def is_continuation_line(text: str) -> bool:
    """
    Vrai si une ligne n'est composée QUE d'une forme juridique ou d'un mot de
    commerce qui prolonge le nom de l'entreprise de la ligne voisine
    (ex. « TSH POWER HARDWARE » puis « TRADING », ou « PASARAYA ... » puis « SDN BHD »).
    """
    return bool(re.fullmatch(
        r"(?i)\s*(?:\(m\)\s*)?(?:sdn\.?\s*bhd\.?|bhd\.?|berhad|s/b|trading|enterprise|ltd\.?|limited|"
        r"inc\.?|llc|sarl|restaurant|holdings|marketing)(?:\s*\([\w\s.-]{1,20}\))?\s*[.,]?\s*", text))


REGISTRATION_SUFFIX = re.compile(r"\s*\(?\s*(?:co\.?\s*(?:reg\.?|no\.?)\s*[:.]?\s*)?\d{3,}-[A-Z]\s*\)?\s*$", re.IGNORECASE)


def clean_supplier_name(name: str) -> str:
    """
    Retire du nom les éléments qui n'en font pas partie : numéro
    d'enregistrement final « (126926-H) », ponctuation de bord. La valeur
    brute reste disponible dans `raw_value`.
    """
    return REGISTRATION_SUFFIX.sub("", name).strip(" :;,-")
