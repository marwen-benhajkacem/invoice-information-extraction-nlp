"""
src/validation.py — Validation et cohérence des informations extraites.

Rôle dans le pipeline (avant-dernière étape) :
    résultat d'extraction → liste d'avertissements (jamais de correction silencieuse).

Vérifications :
    - date : existe dans le calendrier, année plausible (1990 → année courante + 1) ;
    - numéro de facture : longueur raisonnable, contient au moins un chiffre ;
    - montants : positifs, au plus 3 décimales ;
    - cohérence financière : TTC ≈ HT + TVA (si les trois sont connus),
      avec une tolérance d'arrondi ; sinon simple contrôle HT ≤ TTC signalé
      comme avertissement (pas une règle absolue : remises, avoirs…).

Principe : la validation SIGNALE. Elle peut passer un champ au statut
"needs_review", mais ne modifie jamais la valeur extraite.
"""

from __future__ import annotations

import re
from datetime import date
from decimal import Decimal
from typing import Optional

ROUNDING_TOLERANCE = Decimal("0.05")  # 5 centimes : arrondis de TVA / « rounding adjustment »


def validate_date_iso(iso: Optional[str]) -> Optional[str]:
    """Renvoie un message d'avertissement si la date ISO est invalide ou improbable."""
    if iso is None:
        return None
    try:
        d = date.fromisoformat(iso)
    except ValueError:
        return f"Date invalide : {iso}"
    if not (1990 <= d.year <= date.today().year + 1):
        return f"Année improbable pour une facture : {d.year}"
    return None


def validate_invoice_number(value: Optional[str]) -> Optional[str]:
    """Un numéro de facture doit contenir au moins un chiffre et faire 3 à 30 caractères."""
    if value is None:
        return None
    if not re.search(r"\d", value):
        return f"Numéro de facture sans chiffre : {value}"
    if not (3 <= len(value) <= 30):
        return f"Longueur inhabituelle du numéro de facture : {value}"
    return None


def validate_amount(value: Optional[Decimal], name: str) -> Optional[str]:
    """Un montant doit être positif et avoir au plus 3 décimales."""
    if value is None:
        return None
    if value < 0:
        return f"{name} négatif : {value} (avoir ?)"
    exponent = value.as_tuple().exponent
    if isinstance(exponent, int) and exponent < -3:
        return f"{name} avec plus de 3 décimales : {value}"
    return None


def check_financial_consistency(ht: Optional[Decimal], tax: Optional[Decimal],
                                ttc: Optional[Decimal]) -> Optional[str]:
    """
    Vérifie TTC = HT + TVA (± tolérance). Si la TVA est inconnue, vérifie
    seulement HT ≤ TTC. Renvoie un avertissement ou None.
    """
    if ht is not None and ttc is not None and tax is not None:
        if abs(ht + tax - ttc) > ROUNDING_TOLERANCE:
            return f"Incohérence : HT ({ht}) + TVA ({tax}) ≠ TTC ({ttc})"
        return None
    if ht is not None and ttc is not None and ht > ttc:
        return f"HT ({ht}) supérieur au TTC ({ttc}) : vérifier (remise, avoir, inversion ?)"
    return None


def validate_result(result: dict) -> list[str]:
    """
    Applique toutes les vérifications à un résultat d'extraction et renvoie
    la liste des avertissements. Les champs concernés passent en "needs_review".
    """
    warnings: list[str] = []

    def flag(field_name: str, message: Optional[str]) -> None:
        """Enregistre un avertissement et passe le champ concerné en « needs_review »."""
        if message:
            warnings.append(message)
            f = result.get(field_name) or {}
            if f.get("status") in ("extracted", "calculated"):
                f["status"] = "needs_review"

    flag("invoice_date", validate_date_iso((result.get("invoice_date") or {}).get("value")))
    flag("invoice_number", validate_invoice_number((result.get("invoice_number") or {}).get("value")))

    def dec(name: str) -> Optional[Decimal]:
        """Lit la valeur d'un champ montant sous forme de Decimal (ou None)."""
        v = (result.get(name) or {}).get("value")
        return Decimal(v) if v is not None else None

    ht, ttc = dec("amount_ht"), dec("amount_ttc")
    tax_raw = result.get("tax_amount")
    tax = Decimal(tax_raw) if tax_raw is not None else None
    flag("amount_ht", validate_amount(ht, "Montant HT"))
    flag("amount_ttc", validate_amount(ttc, "Montant TTC"))
    consistency = check_financial_consistency(ht, tax, ttc)
    if consistency:
        warnings.append(consistency)
    return warnings
