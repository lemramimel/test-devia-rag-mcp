"""Correctifs de la relecture de rattrapage : domaine calcul."""

from decimal import Decimal

import pytest

from mcp_server import pricing

GRILLE_ATTENDUE = {
    # (zone, poids) : prix, bornes hautes incluses puis juste au-dessus
    (1, 5): "6.90", (2, 5): "11.50", (3, 5): "15.90", (4, 5): "24.00",
    (1, 10): "8.90", (2, 10): "14.90", (3, 10): "19.90", (4, 10): "29.50",
    (1, 20): "12.50", (2, 20): "21.00", (3, 20): "27.50", (4, 20): "41.00",
    (1, 30): "16.90", (2, 30): "28.50", (3, 30): "36.00", (4, 30): "55.00",
    (1, 50): "24.90", (2, 50): "42.00", (3, 50): "54.00", (4, 50): "79.00",
}
TRANCHE_SUIVANTE = {5: 10, 10: 20, 20: 30, 30: 50}


@pytest.mark.parametrize(("zone", "poids"), list(GRILLE_ATTENDUE))
def test_grille_complete_borne_haute(zone, poids):
    q = pricing.shipping_cost(zone=zone, weight_kg=poids)
    assert q.base_price_eur == Decimal(GRILLE_ATTENDUE[(zone, poids)])


@pytest.mark.parametrize(("zone", "poids"), [k for k in GRILLE_ATTENDUE if k[1] != 50])
def test_grille_juste_au_dessus_de_la_borne(zone, poids):
    q = pricing.shipping_cost(zone=zone, weight_kg=poids + 0.01)
    assert q.base_price_eur == Decimal(GRILLE_ATTENDUE[(zone, TRANCHE_SUIVANTE[poids])])


@pytest.mark.parametrize(
    "pays",
    ["Switzerland", "CH", "ch", "Schweiz", "Svizzera", "SUISSE", "  Suisse  ", "Suisse (CH)"],
)
def test_suisse_reconnue_sous_toutes_ses_graphies(pays):
    q = pricing.shipping_cost(zone=2, weight_kg=8, destination_country=pays)
    assert q.customs_eur == Decimal("35.00")


def test_suisse_lignes_tarifaires_supplementaires():
    q = pricing.shipping_cost(zone=2, weight_kg=8, destination_country="Switzerland",
                              customs_lines=5)
    assert q.customs_eur == Decimal("59.00")


@pytest.mark.parametrize("pays", ["Italie", "Allemagne", None, ""])
def test_autres_pays_zone_2_sans_dedouanement(pays):
    assert pricing.shipping_cost(zone=2, weight_kg=8, destination_country=pays).customs_eur == 0


def test_froid_et_express_ne_se_cumulent_pas_deux_fois():
    q = pricing.shipping_cost(zone=1, weight_kg=8, express=True, temperature_controlled=True)
    assert q.transport_eur == Decimal("15.58")  # 8,90 x 1,75, pas x 2,15
    assert q.fuel_surcharge_eur == Decimal("1.32")  # 15,58 x 8,5 % = 1,3243


def test_froid_en_zone_2():
    q = pricing.shipping_cost(zone=2, weight_kg=8, temperature_controlled=True)
    assert q.transport_eur == Decimal("26.08")  # 14,90 x 1,75 = 26,075


def test_froid_avec_colis_volumineux():
    q = pricing.shipping_cost(zone=1, weight_kg=8, temperature_controlled=True, length_cm=130,
                              width_cm=10, height_cm=10)
    assert q.bulky_eur == Decimal("15.00")
    assert q.total_ht_eur == Decimal("15.58") + Decimal("1.32") + Decimal("15.00")


@pytest.mark.parametrize(
    ("brut", "attendu"),
    [("0.125", "0.13"), ("0.025", "0.03"), ("0.135", "0.14"), ("2.675", "2.68"), ("0.124", "0.12")],
)
def test_arrondi_demi_vers_le_haut_discriminant(brut, attendu):
    # 0,125 et 0,025 divergent d'un arrondi au pair (0,12 et 0,02).
    assert pricing._q(Decimal(brut)) == Decimal(attendu)


def test_remise_calculee_sur_le_montant_arrondi():
    r = pricing.apply_discount(amount_eur=10.005, percent=50)
    assert r.original_eur == Decimal("10.01")
    assert r.discount_eur == Decimal("5.01")  # 10,01 x 50 % = 5,005
    assert r.final_eur == Decimal("5.00")


def test_volumetrique_pile_a_50_kg_accepte():
    # 50 x 50 x 100 = 250 000 / 5 000 = 50 kg exactement : dernière tranche.
    q = pricing.shipping_cost(zone=1, weight_kg=5, length_cm=50, width_cm=50, height_cm=100)
    assert q.billed_weight_kg == Decimal("50")
    assert q.base_price_eur == Decimal("24.90")


def test_refus_au_dela_de_200_cm_sans_calcul_volumetrique(monkeypatch):
    appels = []
    vrai = pricing.math.ceil
    monkeypatch.setattr(pricing.math, "ceil", lambda x: (appels.append(x), vrai(x))[1])
    with pytest.raises(pricing.ToolInputError, match="200 cm"):
        pricing.shipping_cost(zone=1, weight_kg=8, length_cm=201, width_cm=5, height_cm=5)
    assert appels == []
