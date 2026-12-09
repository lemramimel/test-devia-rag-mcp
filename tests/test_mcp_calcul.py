"""Outils de calcul : tarifs, remise, devises (logique pure, sans MCP)."""

from decimal import Decimal

import pytest

from mcp_server import pricing
from mcp_server.pricing import ToolInputError


def total(**kw) -> Decimal:
    return pricing.shipping_cost(**kw).total_ht_eur


# --- frais d'expédition ---------------------------------------------------------


def test_exemple_standard_du_corpus():
    q = pricing.shipping_cost(zone=1, weight_kg=8)
    assert q.transport_eur == Decimal("8.90")
    assert q.fuel_surcharge_eur == Decimal("0.76")
    assert q.total_ht_eur == Decimal("9.66")


def test_exemple_express_rdv_assurance_du_corpus():
    q = pricing.shipping_cost(
        zone=1, weight_kg=8, express=True, appointment=True, declared_value_eur=200
    )
    assert q.transport_eur == Decimal("12.46")
    assert q.fuel_surcharge_eur == Decimal("1.06")
    assert q.appointment_eur == Decimal("4.50")
    assert q.insurance_eur == Decimal("2.40")
    assert q.total_ht_eur == Decimal("20.42")


@pytest.mark.parametrize(
    ("zone", "poids", "prix"),
    [
        (1, 5, "6.90"),
        (1, 5.01, "8.90"),
        (2, 10, "14.90"),
        (3, 20, "27.50"),
        (4, 30, "55.00"),
        (4, 50, "79.00"),
    ],
)
def test_tranches_de_poids_bornes_incluses(zone, poids, prix):
    assert pricing.shipping_cost(zone=zone, weight_kg=poids).base_price_eur == Decimal(prix)


def test_poids_volumetrique_arrondi_au_kg_superieur():
    # 60 x 40 x 30 = 72 000 / 5 000 = 14,4 -> 15 kg > 4 kg réels : tranche 10-20 kg.
    q = pricing.shipping_cost(zone=1, weight_kg=4, length_cm=60, width_cm=40, height_cm=30)
    assert q.billed_weight_kg == Decimal("15")
    assert q.base_price_eur == Decimal("12.50")


def test_poids_reel_retenu_s_il_depasse_le_volumetrique():
    q = pricing.shipping_cost(zone=1, weight_kg=8, length_cm=10, width_cm=10, height_cm=10)
    assert q.billed_weight_kg == Decimal("8")


def test_colis_volumineux_inclut_le_rendez_vous():
    q = pricing.shipping_cost(zone=1, weight_kg=8, length_cm=130, width_cm=10, height_cm=10,
                              appointment=True)
    assert q.bulky_eur == Decimal("15.00")
    assert q.appointment_eur == Decimal("0.00")


def test_somme_des_dimensions_declenche_le_volumineux():
    q = pricing.shipping_cost(zone=1, weight_kg=8, length_cm=120, width_cm=120, height_cm=10)
    assert q.bulky_eur == Decimal("15.00")


def test_assurance_minimum_2_euros():
    q = pricing.shipping_cost(zone=1, weight_kg=8, declared_value_eur=50)
    assert q.insurance_eur == Decimal("2.00")


def test_zone_4_ajoute_dedouanement_sans_carburant():
    q = pricing.shipping_cost(zone=4, weight_kg=8)
    assert q.customs_eur == Decimal("35.00")
    # 29,50 + carburant 2,51 (29,50 x 8,5 % = 2,5075) + 35,00
    assert q.fuel_surcharge_eur == Decimal("2.51")
    assert q.total_ht_eur == Decimal("67.01")


def test_lignes_tarifaires_supplementaires():
    q = pricing.shipping_cost(zone=4, weight_kg=8, customs_lines=5)
    assert q.customs_eur == Decimal("59.00")  # 35 + 2 x 12


def test_suisse_en_zone_2_est_dedouanee():
    q = pricing.shipping_cost(zone=2, weight_kg=8, destination_country="Suisse")
    assert q.customs_eur == Decimal("35.00")
    assert pricing.shipping_cost(zone=2, weight_kg=8, destination_country="Italie").customs_eur == 0


def test_arrondi_demi_vers_le_haut():
    # 8,90 x 1,40 = 12,46 ; 24,00 x 1,40 = 33,60 ; 6,90 x 8,5 % = 0,5865 -> 0,59
    assert pricing.shipping_cost(zone=1, weight_kg=5).fuel_surcharge_eur == Decimal("0.59")


@pytest.mark.parametrize(
    "kw",
    [
        {"zone": 5, "weight_kg": 8},
        {"zone": 0, "weight_kg": 8},
        {"zone": 1, "weight_kg": 0},
        {"zone": 1, "weight_kg": -3},
        {"zone": 1, "weight_kg": 8, "declared_value_eur": 10_000.01},
        {"zone": 1, "weight_kg": 8, "declared_value_eur": -1},
        {"zone": 1, "weight_kg": 8, "length_cm": 10},  # dimensions incomplètes
        {"zone": 1, "weight_kg": 8, "customs_lines": 0},
    ],
)
def test_entrees_invalides_erreur_explicite(kw):
    with pytest.raises(ToolInputError) as exc:
        pricing.shipping_cost(**kw)
    assert str(exc.value).strip()


def test_au_dela_de_50_kg_palette_sur_devis():
    with pytest.raises(ToolInputError, match="palette|devis"):
        pricing.shipping_cost(zone=1, weight_kg=51)


def test_poids_volumetrique_au_dela_de_50_kg_palette():
    with pytest.raises(ToolInputError, match="devis"):
        pricing.shipping_cost(zone=1, weight_kg=5, length_cm=100, width_cm=100, height_cm=30)


# --- remise ---------------------------------------------------------------------


def test_remise_20_pourcent():
    r = pricing.apply_discount(amount_eur=8.90, percent=20)
    assert r.discount_eur == Decimal("1.78")
    assert r.final_eur == Decimal("7.12")


def test_remise_arrondie_au_centime():
    r = pricing.apply_discount(amount_eur=10.05, percent=15)  # 1,5075
    assert r.discount_eur == Decimal("1.51")
    assert r.final_eur == Decimal("8.54")


def test_remise_zero_et_cent():
    assert pricing.apply_discount(amount_eur=50, percent=0).final_eur == Decimal("50.00")
    assert pricing.apply_discount(amount_eur=50, percent=100).final_eur == Decimal("0.00")


@pytest.mark.parametrize("kw", [{"amount_eur": -1, "percent": 10},
                                {"amount_eur": 10, "percent": -5},
                                {"amount_eur": 10, "percent": 100.5}])
def test_remise_invalide(kw):
    with pytest.raises(ToolInputError):
        pricing.apply_discount(**kw)


# --- devises --------------------------------------------------------------------


def test_conversion_eur_vers_chf():
    r = pricing.convert_currency(amount=100, from_currency="EUR", to_currency="CHF")
    assert r.converted == Decimal("94.00")


def test_conversion_croisee_et_insensible_a_la_casse():
    r = pricing.convert_currency(amount=100, from_currency="gbp", to_currency="chf")
    assert r.converted == Decimal("110.59")  # 100 / 0,85 x 0,94


def test_conversion_identite():
    r = pricing.convert_currency(amount=12.34, from_currency="EUR", to_currency="EUR")
    assert r.converted == Decimal("12.34")


def test_devise_inconnue_liste_les_devises_prises_en_charge():
    with pytest.raises(ToolInputError, match="CHF"):
        pricing.convert_currency(amount=1, from_currency="EUR", to_currency="XYZ")


def test_montant_negatif_refuse():
    with pytest.raises(ToolInputError):
        pricing.convert_currency(amount=-1, from_currency="EUR", to_currency="CHF")


# --- correctifs de relecture ----------------------------------------------------


def test_plus_de_200_cm_palette_sur_devis():
    with pytest.raises(ToolInputError, match="devis"):
        pricing.shipping_cost(zone=1, weight_kg=8, length_cm=201, width_cm=5, height_cm=5)
    q = pricing.shipping_cost(zone=1, weight_kg=8, length_cm=200, width_cm=5, height_cm=5)
    assert q.bulky_eur == Decimal("15.00")


@pytest.mark.parametrize(
    ("dims", "volumineux"),
    [((120, 10, 10), False), ((121, 10, 10), True), ((120, 120, 9), False), ((120, 120, 10), True)],
)
def test_bornes_du_colis_volumineux(dims, volumineux):
    q = pricing.shipping_cost(zone=1, weight_kg=8, length_cm=dims[0], width_cm=dims[1],
                              height_cm=dims[2])
    assert (q.bulky_eur == Decimal("15.00")) is volumineux


def test_temperature_dirigee_coefficient_1_75():
    q = pricing.shipping_cost(zone=1, weight_kg=8, temperature_controlled=True)
    assert q.transport_eur == Decimal("15.58")  # 8,90 x 1,75 = 15,575


@pytest.mark.parametrize("zone", [3, 4])
def test_temperature_dirigee_zones_1_et_2_seulement(zone):
    with pytest.raises(ToolInputError, match="zone"):
        pricing.shipping_cost(zone=zone, weight_kg=8, temperature_controlled=True)


def test_vraie_demi_valeur_arrondie_vers_le_haut():
    assert pricing.apply_discount(amount_eur=0.05, percent=10).discount_eur == Decimal("0.01")
