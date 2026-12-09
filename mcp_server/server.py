"""Serveur MCP TransAlpes : domaine calcul de tarifs (stdio)."""

import asyncio
import logging
import os
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import Annotated, Any

from mcp.server.fastmcp import FastMCP
from mcp.server.fastmcp.exceptions import ToolError
from pydantic import BaseModel, Field

from mcp_server import pricing

log = logging.getLogger("mcp_server")

TIMEOUT_ENV = "MCP_TOOL_TIMEOUT_S"
TIMEOUT_DEFAUT_S = 10.0


def _timeout_depuis_env() -> float:
    brut = os.environ.get(TIMEOUT_ENV)
    if brut is None or not brut.strip():
        return TIMEOUT_DEFAUT_S
    try:
        valeur = float(brut)
    except ValueError:
        valeur = 0.0
    if not valeur > 0 or valeur == float("inf"):
        raise ValueError(f"{TIMEOUT_ENV} doit être un nombre de secondes strictement positif")
    return valeur


def create_server(timeout_s: float | None = None) -> FastMCP:
    delai = timeout_s if timeout_s is not None else _timeout_depuis_env()
    if not delai > 0:
        raise ValueError(f"{TIMEOUT_ENV} doit être un nombre de secondes strictement positif")
    # Pool dédié : un calcul bloqué après timeout ne retient pas l'arrêt de la boucle.
    pool = ThreadPoolExecutor(thread_name_prefix="mcp-tool")
    mcp = FastMCP(
        "transalpes-calcul",
        instructions=(
            "Outils de calcul TransAlpes : frais d'expédition hors taxes, remise, conversion "
            "de devise. Les montants sont en euros sauf mention contraire."
        ),
    )

    async def executer(nom: str, fonction: Callable[..., BaseModel], **kwargs: Any) -> BaseModel:
        boucle = asyncio.get_running_loop()
        try:
            return await asyncio.wait_for(
                boucle.run_in_executor(pool, lambda: fonction(**kwargs)), timeout=delai
            )
        except pricing.ToolInputError as exc:
            raise ToolError(str(exc)) from None
        except TimeoutError:
            log.warning("outil %s : délai de %s s dépassé", nom, delai)
            msg = f"L'outil {nom} a dépassé le délai de {delai:g} s ; réessayer."
            raise ToolError(msg) from None
        except Exception:
            log.exception("outil %s : erreur interne", nom)
            raise ToolError(f"Erreur interne dans l'outil {nom} ; réessayer plus tard.") from None

    @mcp.tool(
        description=(
            "Calcule le prix d'expédition TransAlpes d'un colis, hors taxes : grille par zone "
            "(1 France, 2 Suisse/Italie/Allemagne/Belgique/Luxembourg, 3 Espagne/Portugal/"
            "Autriche/Pays-Bas, 4 Royaume-Uni/Norvège) et poids facturé (le plus grand du poids "
            "réel et du poids volumétrique), options express, rendez-vous, assurance, colis "
            "volumineux et dédouanement. Renvoie le détail de chaque poste et le total. "
            "Au-delà de 50 kg : erreur (palette sur devis)."
        )
    )
    async def calculer_frais_expedition(
        zone: Annotated[int, Field(ge=1, le=4, description="Zone tarifaire (1 à 4).")],
        weight_kg: Annotated[
            float, Field(gt=0, description="Poids réel du colis en kilogrammes.")
        ],
        express: Annotated[
            bool, Field(description="Livraison express (+40 % sur le transport).")
        ] = False,
        appointment: Annotated[
            bool, Field(description="Livraison sur rendez-vous (4,50 € par colis).")
        ] = False,
        declared_value_eur: Annotated[
            float,
            Field(ge=0, le=10000, description="Valeur déclarée (€) pour l'assurance ; 0 sans."),
        ] = 0,
        length_cm: Annotated[
            float | None, Field(gt=0, description="Longueur en cm ; avec largeur et hauteur.")
        ] = None,
        width_cm: Annotated[float | None, Field(gt=0, description="Largeur en cm.")] = None,
        height_cm: Annotated[float | None, Field(gt=0, description="Hauteur en cm.")] = None,
        destination_country: Annotated[
            str | None,
            Field(description="Pays de destination ; 'Suisse' déclenche le dédouanement."),
        ] = None,
        customs_lines: Annotated[
            int,
            Field(ge=1, description="Lignes tarifaires douanières (zone 4, Suisse) ; 3 incluses."),
        ] = 1,
        temperature_controlled: Annotated[
            bool, Field(description="TransAlpes Froid, 2 à 8 °C, zones 1 et 2 : +35 %, en express.")
        ] = False,
    ) -> pricing.ShippingQuote:
        return await executer(
            "calculer_frais_expedition",
            pricing.shipping_cost,
            zone=zone,
            weight_kg=weight_kg,
            express=express,
            appointment=appointment,
            declared_value_eur=declared_value_eur,
            length_cm=length_cm,
            width_cm=width_cm,
            height_cm=height_cm,
            destination_country=destination_country,
            customs_lines=customs_lines,
            temperature_controlled=temperature_controlled,
        )

    @mcp.tool(
        description=(
            "Applique une remise en pourcentage à un montant en euros. Renvoie le montant "
            "initial, la remise et le montant final, arrondis au centime."
        )
    )
    async def appliquer_remise(
        amount_eur: Annotated[float, Field(ge=0, description="Montant avant remise, en euros.")],
        percent: Annotated[
            float, Field(ge=0, le=100, description="Taux de remise en pourcent, de 0 à 100.")
        ],
    ) -> pricing.DiscountResult:
        return await executer(
            "appliquer_remise", pricing.apply_discount, amount_eur=amount_eur, percent=percent
        )

    @mcp.tool(
        description=(
            "Convertit un montant entre devises (EUR, CHF, GBP, NOK, USD) avec les taux fixes "
            "de TransAlpes (indicatifs, non temps réel). Renvoie le taux et le montant converti."
        )
    )
    async def convertir_devise(
        amount: Annotated[float, Field(ge=0, description="Montant à convertir.")],
        from_currency: Annotated[str, Field(description="Code ISO de la devise source, ex. EUR.")],
        to_currency: Annotated[str, Field(description="Code ISO de la devise cible, ex. CHF.")],
    ) -> pricing.ConversionResult:
        return await executer(
            "convertir_devise",
            pricing.convert_currency,
            amount=amount,
            from_currency=from_currency,
            to_currency=to_currency,
        )

    return mcp
