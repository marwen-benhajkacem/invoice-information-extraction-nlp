"""
config/field_patterns.py — Motifs regex et dictionnaire de libellés (centralisés).

Expressions régulières : tous les motifs sont ici, pour
pouvoir les lire, les tester (tests/test_regex_extractor.py) et les modifier
sans toucher au code d'extraction.

Les motifs ont été ajustés en observant les documents de l'ensemble de
DÉVELOPPEMENT (SROIE train + lot de développement du dataset d'images), jamais
ceux de test.

Rappel de syntaxe :
    \\d chiffre · \\s espace · \\b frontière de mot · ? optionnel · + une ou plus
    {n,m} entre n et m · (?:...) groupe non capturant · (?P<nom>...) groupe nommé
    (?i) insensible à la casse · | disjonction
"""

from __future__ import annotations

import re

# ---------------------------------------------------------------------------
# 1. Dates
# ---------------------------------------------------------------------------
# Mois en lettres (anglais + français sans accents), utilisés dans DATE_TEXTUAL.
_MONTHS = (r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|"
           r"aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?|"
           r"janv(?:ier)?|f[ée]vr?(?:ier)?|mars|avr(?:il)?|mai|juin|juil(?:let)?|ao[uû]t|"
           r"septembre|octobre|novembre|d[ée]cembre)")

DATE_PATTERNS: dict[str, re.Pattern] = {
    # 2018-12-25 ou 2018/12/25  → année en premier, non ambigu
    "iso": re.compile(r"(?<!\d)(?P<date>(?:19|20)\d{2}[/.\-](?:0?[1-9]|1[0-2])[/.\-](?:0?[1-9]|[12]\d|3[01]))(?!\d)"),
    # 25/12/2018, 25-12-18, 25.12.2018 (l'espace autour du séparateur est toléré :
    # l'OCR produit souvent « 25/12/ 2018 »).
    # (?P<sep>[/.\-]) capture le 1er séparateur et (?P=sep) — l'équivalent nommé
    # de la référence arrière \1 — exige que le 2e séparateur soit le
    # MÊME : « 25/12/2018 » est accepté, le code produit « FZ02 - 6/54 » non.
    # (?<![\w/.\-]) : la date ne doit pas être collée à une lettre (« HC03-7-15 »).
    # Les deux premiers nombres sont volontairement génériques ([0-3]?\d) : la regex
    # ne sait pas si c'est JJ/MM ou MM/JJ ; c'est normalize_date qui tranche
    # (et déclare l'ambiguïté si les deux lectures sont possibles).
    "numeric": re.compile(r"(?<![\w/.\-])(?P<date>[0-3]?\d\s?(?P<sep>[/.\-])\s?[0-3]?\d\s?(?P=sep)\s?(?:19|20)?\d{2})(?![\d/])"),
    # 25 Dec 2018, 25-DEC-18, 1er octobre 2026
    "textual_dmy": re.compile(rf"(?i)(?<![\w])(?P<date>(?:0?[1-9]|[12]\d|3[01])(?:st|nd|rd|th|er)?[\s\-/.]*{_MONTHS}\.?[\s\-/.,]*(?:19|20)?\d{{2}})(?!\d)"),
    # Dec 25, 2018
    "textual_mdy": re.compile(rf"(?i)(?<![\w])(?P<date>{_MONTHS}\.?\s(?:0?[1-9]|[12]\d|3[01])(?:st|nd|rd|th)?,?\s(?:19|20)\d{{2}})(?!\d)"),
}

# ---------------------------------------------------------------------------
# 2. Montants
# ---------------------------------------------------------------------------
# Un montant = partie entière (éventuellement groupée par milliers avec ,  .  ou espace)
# + partie décimale OBLIGATOIRE de 2 ou 3 chiffres.
# Exiger les décimales évite de prendre des quantités (« 2 »), des numéros
# de téléphone ou des codes pour des montants : c'est un choix de PRÉCISION,
# au prix de quelques faux négatifs (montants entiers « RM 10 »).
AMOUNT_PATTERN = re.compile(
    r"(?<![\d.,])"                                   # pas de chiffre juste avant
    r"(?P<currency_before>(?:RM|MYR|USD|EUR|TND|SGD|GBP|\$|€|£)\s?)?"
    r"(?P<amount>-?\d{1,3}(?:[,. ]\d{3})+[.,]\d{2,3}|-?\d+[.,]\d{2,3})"
    r"(?!\d)"                                        # pas de chiffre juste après
    r"(?:\s?(?P<currency_after>RM|MYR|USD|EUR|TND|DT|SGD|€|\$))?",
    re.IGNORECASE,
)

# ---------------------------------------------------------------------------
# 3. Numéro de facture
# ---------------------------------------------------------------------------
# Une « référence » : commence par une lettre ou un chiffre, contient au moins
# un chiffre, et peut contenir - / . _ (ex. « INV-2018/045 », « 40482 », « CS00012345 »).
REFERENCE_VALUE = r"(?P<ref>(?=[A-Za-z0-9\-/._]*\d)[A-Za-z0-9][A-Za-z0-9\-/._]{1,29})"

# Libellé + séparateur optionnel + valeur sur la même ligne.
# Le libellé lui-même est reconnu à part (exact ou Levenshtein) ; ce motif
# sert à capturer la valeur APRÈS la position du libellé.
# « ° » / « º » : reste de « N° » quand le libellé reconnu s'arrête à « N ».
VALUE_AFTER_LABEL = re.compile(r"^\s*(?:[:#.\-°º]|no\.?|n°|num(?:ber)?\.?)?\s*[:#]?\s*" + REFERENCE_VALUE,
                               re.IGNORECASE)

# Motif « tout en un » pour la baseline (méthode A, libellés exacts uniquement).
INVOICE_NUMBER_PATTERN = re.compile(
    r"(?i)\b(?:invoice|inv|bill|receipt|facture|tax\s+invoice|cash\s+bill|doc(?:ument)?)\s*"
    r"(?:no|number|num|n°|#|id)\.?\s*[:#]?\s*" + REFERENCE_VALUE
)

# ---------------------------------------------------------------------------
# 4. Formes juridiques (indice pour le fournisseur)
# ---------------------------------------------------------------------------
LEGAL_FORM_PATTERN = re.compile(
    r"(?i)\b(?:sdn|bhd|berhad|s/b|enterprise|trading|s\.?a\.?r\.?l|s\.?a\.?s|sarl|sas|"
    r"ltd|limited|llc|inc|corp(?:oration)?|gmbh|plc|co\.|company|marketing|industries|holdings|group)\b"
)
# Noms de commerces fréquents (indice plus faible qu'une forme juridique).
BUSINESS_WORD_PATTERN = re.compile(
    r"(?i)\b(?:restaurant|restoran|kedai|pasaraya|supermarket|mart|store|shop|hardware|cafe|bistro|"
    r"bakery|pharmacy|station|stationery|book|books|trading|gallery|electrical|motor|kitchen)\b"
)
# Lignes qui ne sont certainement pas un nom de fournisseur.
NOT_SUPPLIER_PATTERN = re.compile(
    r"(?i)(tax\s*invoice|invoice|receipt|facture|^tel|^fax|phone|gst\s*(?:reg|id|no)|"
    r"co\.?\s*(?:reg|no)|www\.|@|^no\.?\s*\d|jalan|^date|total|cashier|^\d)"
)

# ---------------------------------------------------------------------------
# 5. Dictionnaire de libellés (pour la correspondance exacte ET Levenshtein)
# ---------------------------------------------------------------------------
# Écrits sous forme NORMALISÉE (src.normalization.normalize_label : minuscules,
# sans accents, ponctuation → espace). Adapté aux langues observées :
# anglais (SROIE, Malaisie ; dataset d'images) + français.
FIELD_LABELS: dict[str, list[str]] = {
    # « from » seul est trop générique (« download ... from ») : il n'est retenu
    # que s'il est en début de ligne (contrainte appliquée dans pipeline.py).
    "supplier": ["supplier", "vendor", "seller", "fournisseur", "from", "sold by", "emetteur"],
    "invoice_date": ["invoice date", "date of invoice", "date de facture", "date d emission",
                     "date facture", "bill date", "receipt date", "date issued", "date of issue", "date"],
    "invoice_number": ["invoice number", "invoice no", "invoice #", "invoice id", "invoice",
                       "inv no", "numero de facture", "n facture", "facture n", "reference facture",
                       "bill no", "receipt no", "receipt #", "doc no", "document no", "cash bill no",
                       "tax invoice no", "no facture"],
    # Montant HORS TAXES
    "amount_ht": ["total ht", "montant ht", "hors taxes", "total hors taxes", "sous total",
                  "subtotal", "sub total", "total excluding tax", "amount excluding tax",
                  "total excl gst", "total excluding gst", "total excl tax", "net amount",
                  "total sales excluding gst", "total amount excluding gst",
                  "sales excl gst", "net worth"],
    # Montant TOUTES TAXES COMPRISES
    "amount_ttc": ["total ttc", "montant ttc", "toutes taxes comprises", "total including tax",
                   "total including gst", "total incl gst", "total inclusive gst", "total incl tax",
                   "grand total", "total amount", "total sales inclusive gst", "nett total",
                   "net total", "total rm", "total", "amount due", "total due",
                   "total amount payable", "rounded total", "total rounded", "total sales",
                   "gross worth"],
    # Libellés de la TVA (utilisés par la validation financière)
    "tax": ["tva", "gst", "vat", "tax", "total gst", "sst", "service tax", "total tax", "gst 6%",
            "6% gst", "gst summary"],
}

# Libellés qui ressemblent à un total mais n'en sont PAS (à exclure).
NEGATIVE_LABELS: dict[str, list[str]] = {
    "amount_ttc": ["change", "cash", "tender", "paid", "rounding", "round adj", "rounding adjustment",
                   "balance", "discount", "gst", "tax", "qty", "total qty", "total quantity",
                   "item", "items", "cash tendered", "total item", "total items"],
    "invoice_date": ["due date", "date d echeance", "echeance", "delivery date", "order date",
                     "date de livraison", "payment date", "print date", "expiry", "exp date"],
    "invoice_number": ["order no", "po no", "customer no", "account no", "tel no", "phone",
                       "gst no", "gst reg no", "co no", "company no", "reg no", "table no",
                       "member no", "card no", "terminal", "cashier", "fax no", "telephone"],
}

# Termes DISCRIMINANTS : deux libellés proches orthographiquement mais de sens
# opposé ne doivent jamais être confondus (« total ht » / « total ttc »,
# « incl » / « excl »). Le fuzzy matching exige que ces mots soient
# reconnus avec au plus 0 erreur (voir src/fuzzy_matching.py).
DISCRIMINANT_TERMS = {"ht", "ttc", "excl", "incl", "excluding", "including", "inclusive",
                      "exclusive", "hors", "sub", "sous", "due", "net", "nett", "grand"}


# ---------------------------------------------------------------------------
# 6. Segmentation des textes « à plat » (sans retours à la ligne)
# ---------------------------------------------------------------------------
# Le texte OCR fourni avec le dataset d'images est sur UNE seule ligne. On le
# re-segmente en pseudo-lignes en insérant un retour à la ligne AVANT ces
# mots-clés de section (observés sur le dev), ce qui rend possible la
# recherche « libellé → valeur » par ligne. Insensible à la casse.
FLAT_TEXT_SEGMENT_PATTERN = re.compile(
    r"(?i)\b(?=invoice\s+no\b|date\s+of\s+issue\b|seller\s*:|client\s*:|tax\s+id\b|iban\b|"
    r"items\b|summary\b|total\b|due\s+date\b|bill\s+to\b|ship\s+to\b|subtotal\b)"
)

# ---------------------------------------------------------------------------
# 7. Noms de sociétés « grammaticaux » (colonnes entrelacées Seller / Client)
# ---------------------------------------------------------------------------
# Formes observées sur le dev du dataset d'images :
#   « Nguyen-Roach », « Hernandez Inc », « Stone, Kramer and Diaz », « Lee and Sons »
_NAME = r"[A-Z][a-z]+(?:-[A-Z][a-z]+)?"
COMPANY_NAME_PATTERN = re.compile(
    rf"(?P<name>{_NAME},\s{_NAME}\sand\s{_NAME}"            # Stone, Kramer and Diaz
    rf"|{_NAME}\s(?:Inc|Ltd|PLC|LLC|Group|and\sSons)\b"     # Hernandez Inc
    rf"|[A-Z][a-z]+-[A-Z][a-z]+)"                           # Nguyen-Roach
)

