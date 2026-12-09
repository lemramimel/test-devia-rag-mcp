"""Calcul de tarifs TransAlpes : frais d'expédition, remise, conversion de devise.

Logique pure (aucune dépendance MCP) : les règles viennent de `corpus/tarifs-transport.md` et
`corpus/douane-hors-ue.md`. Les montants sont des `Decimal`, arrondis au centime, demi vers le haut.
"""

import math
from decimal import ROUND_HALF_UP, Decimal

from pydantic import BaseModel

from mcp_server.errors import ToolInputError

CENT = Decimal("0.01")

# Grille hors taxes : bornes hautes (kg, incluses) et prix par zone 1 à 4.
GRILLE: list[tuple[Decimal, tuple[str, str, str, str]]] = [
    (Decimal(5), ("6.90", "11.50", "15.90", "24.00")),
    (Decimal(10), ("8.90", "14.90", "19.90", "29.50")),
    (Decimal(20), ("12.50", "21.00", "27.50", "41.00")),
    (Decimal(30), ("16.90", "28.50", "36.00", "55.00")),
    (Decimal(50), ("24.90", "42.00", "54.00", "79.00")),
]
POIDS_MAX_KG = Decimal(50)
DIVISEUR_VOLUMETRIQUE = 5000
EXPRESS = Decimal("0.40")
FROID = Decimal("0.35")
CARBURANT = Decimal("0.085")
RENDEZ_VOUS = Decimal("4.50")
VOLUMINEUX = Decimal("15.00")
ASSURANCE_TAUX = Decimal("0.012")
ASSURANCE_MIN = Decimal("2.00")
VALEUR_DECLAREE_MAX = Decimal(10_000)
DEDOUANEMENT = Decimal("35.00")
DEDOUANEMENT_LIGNES_INCLUSES = 3
DEDOUANEMENT_LIGNE_SUP = Decimal("12.00")

# Graphies de la Suisse reconnues (comparées après strip et casefold).
PAYS_SUISSE = {"suisse", "switzerland", "schweiz", "svizzera", "ch", "suisse (ch)"}

# Taux fictifs et fixes : unités de devise pour 1 EUR.
TAUX_PAR_EUR: dict[str, Decimal] = {
    "EUR": Decimal("1"),
    "CHF": Decimal("0.94"),
    "GBP": Decimal("0.85"),
    "NOK": Decimal("11.70"),
    "USD": Decimal("1.08"),
}


class ShippingQuote(BaseModel):
    zone: int
    billed_weight_kg: Decimal
    base_price_eur: Decimal
    transport_eur: Decimal
    fuel_surcharge_eur: Decimal
    appointment_eur: Decimal
    bulky_eur: Decimal
    insurance_eur: Decimal
    customs_eur: Decimal
    total_ht_eur: Decimal


class DiscountResult(BaseModel):
    original_eur: Decimal
    percent: Decimal
    discount_eur: Decimal
    final_eur: Decimal


class ConversionResult(BaseModel):
    amount: Decimal
    from_currency: str
    to_currency: str
    rate: Decimal
    converted: Decimal


def _q(valeur: Decimal) -> Decimal:
    return valeur.quantize(CENT, rounding=ROUND_HALF_UP)


def _nombre(valeur: object, nom: str) -> Decimal:
    try:
        d = Decimal(str(valeur))
    except Exception:
        raise ToolInputError(f"{nom} doit être un nombre (reçu : {valeur!r}).") from None
    if not d.is_finite():
        raise ToolInputError(f"{nom} doit être un nombre fini.")
    return d


def shipping_cost(
    *,
    zone: int,
    weight_kg: float,
    express: bool = False,
    appointment: bool = False,
    declared_value_eur: float = 0,
    length_cm: float | None = None,
    width_cm: float | None = None,
    height_cm: float | None = None,
    destination_country: str | None = None,
    customs_lines: int = 1,
    temperature_controlled: bool = False,
) -> ShippingQuote:
    if zone not in (1, 2, 3, 4):
        raise ToolInputError("zone doit valoir 1, 2, 3 ou 4 (voir la grille tarifaire).")
    poids = _nombre(weight_kg, "weight_kg")
    if poids <= 0:
        raise ToolInputError("weight_kg doit être strictement positif.")
    valeur = _nombre(declared_value_eur, "declared_value_eur")
    if valeur < 0:
        raise ToolInputError("declared_value_eur ne peut pas être négative.")
    if valeur > VALEUR_DECLAREE_MAX:
        raise ToolInputError("declared_value_eur dépasse le maximum de 10 000 € par colis.")
    if temperature_controlled and zone not in (1, 2):
        raise ToolInputError("Le service TransAlpes Froid n'existe qu'en zone 1 et en zone 2.")
    if customs_lines < 1:
        raise ToolInputError("customs_lines doit être au moins 1.")

    dims = [length_cm, width_cm, height_cm]
    if any(d is not None for d in dims) and any(d is None for d in dims):
        raise ToolInputError("length_cm, width_cm et height_cm vont ensemble : donner les trois.")
    volumineux = False
    facture = poids
    if all(d is not None for d in dims):
        noms = ("length_cm", "width_cm", "height_cm")
        L, W, H = (_nombre(d, n) for d, n in zip(dims, noms, strict=True))
        if min(L, W, H) <= 0:
            raise ToolInputError("Les dimensions doivent être strictement positives.")
        if max(L, W, H) > 200:
            raise ToolInputError(
                "Plus grande dimension au-delà de 200 cm : envoi en palette sur devis."
            )
        volumetrique = Decimal(math.ceil(L * W * H / DIVISEUR_VOLUMETRIQUE))
        facture = max(poids, volumetrique)
        volumineux = max(L, W, H) > 120 or L + W + H >= 250

    if facture > POIDS_MAX_KG:
        raise ToolInputError(
            f"Poids facturé de {facture} kg : au-delà de 50 kg, l'envoi est traité en palette "
            "sur devis, aucun prix n'est calculable ici."
        )
    base = next(Decimal(prix[zone - 1]) for borne, prix in GRILLE if facture <= borne)

    # Le froid s'ajoute à l'express (coefficient 1,75) et l'impose.
    majoration = (EXPRESS if express or temperature_controlled else 0) + (
        FROID if temperature_controlled else 0
    )
    transport = _q(base * (1 + majoration)) if majoration else base
    carburant = _q(transport * CARBURANT)
    bulky = VOLUMINEUX if volumineux else Decimal("0.00")
    rdv = RENDEZ_VOUS if appointment and not volumineux else Decimal("0.00")
    assurance = (
        _q(max(ASSURANCE_MIN, valeur * ASSURANCE_TAUX)) if valeur > 0 else Decimal("0.00")
    )
    pays = (destination_country or "").strip().casefold()
    douane = Decimal("0.00")
    if zone == 4 or pays in PAYS_SUISSE:
        supp = max(0, customs_lines - DEDOUANEMENT_LIGNES_INCLUSES)
        douane = DEDOUANEMENT + supp * DEDOUANEMENT_LIGNE_SUP

    total = transport + carburant + bulky + rdv + assurance + douane
    return ShippingQuote(
        zone=zone,
        billed_weight_kg=facture,
        base_price_eur=base,
        transport_eur=transport,
        fuel_surcharge_eur=carburant,
        appointment_eur=rdv,
        bulky_eur=bulky,
        insurance_eur=assurance,
        customs_eur=douane,
        total_ht_eur=total,
    )


def apply_discount(*, amount_eur: float, percent: float) -> DiscountResult:
    montant = _nombre(amount_eur, "amount_eur")
    pct = _nombre(percent, "percent")
    if montant < 0:
        raise ToolInputError("amount_eur ne peut pas être négatif.")
    if not 0 <= pct <= 100:
        raise ToolInputError("percent doit être compris entre 0 et 100.")
    original = _q(montant)
    remise = _q(original * pct / 100)
    return DiscountResult(
        original_eur=original, percent=pct, discount_eur=remise, final_eur=original - remise
    )


def convert_currency(*, amount: float, from_currency: str, to_currency: str) -> ConversionResult:
    montant = _nombre(amount, "amount")
    if montant < 0:
        raise ToolInputError("amount ne peut pas être négatif.")
    src, dst = from_currency.strip().upper(), to_currency.strip().upper()
    for code in (src, dst):
        if code not in TAUX_PAR_EUR:
            raise ToolInputError(
                f"Devise inconnue : {code!r}. Devises prises en charge : "
                f"{', '.join(TAUX_PAR_EUR)}."
            )
    taux = TAUX_PAR_EUR[dst] / TAUX_PAR_EUR[src]
    return ConversionResult(
        amount=montant,
        from_currency=src,
        to_currency=dst,
        rate=taux.quantize(Decimal("0.000001"), rounding=ROUND_HALF_UP),
        converted=_q(montant * taux),
    )
