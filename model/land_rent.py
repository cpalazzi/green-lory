"""Land rent, a sensitivity: a share of the revenue of a land plant's PV and wind, after the solve.

No case pays a land rent (decided 27 November 2026). The owners of land under solar and wind farms
in the US and Europe are mostly paid a share of the farm's revenue, so the sensitivity charges each
land plant a share of the revenue of its PV and wind (REVENUE_SHARES; land_rent in
inputs/parameters.yaml): 3.9 %, the capacity fee of the US Bureau of Land Management for solar and
wind on federal land, and 10 %, the average lease of German onshore wind. The plant sells no
electricity, so the revenue is valued at the cost of its PV and wind: rent_per_tonne is the share
times their cost per tonne of ammonia (RENEWABLE_COST_COLUMNS).

lease_per_tonne charges a rent per area instead, by default the Navajo Nation's lease for a solar
farm, on all of a plant's PV land and a tenth of its wind spacing area (the Bureau's encumbrance
factors): a check of the shares on desert land.

The rent is added to a run's results and enters no run. Added after the solve, it is an upper
bound: a plant designed with the rent would cost more than without it, but no more than this.
"""
from __future__ import annotations

import pandas as pd

from .parameters import eur2020_per, parameter

# The values below, with their sources: inputs/parameters.yaml, section land_rent
_LAND_RENT = parameter("land_rent")
REVENUE_SHARES = {name: float(share) for name, share in _LAND_RENT["revenue_shares"].items()}
NAVAJO_LEASE_USD_PER_ACRE = float(_LAND_RENT["navajo_lease_usd_per_acre"])
NAVAJO_LEASE_PRICE_YEAR = int(_LAND_RENT["navajo_lease_price_year"])
WIND_RENT_SHARE = float(_LAND_RENT["wind_rent_share"])
ACRES_PER_KM2 = 1.0 / 0.0040468564224
# The cost per tonne of the plant's PV (fixed and tracking) and wind, in EUR2020 (model/plant.py,
# COST_COMPONENT_SPECS)
RENEWABLE_COST_COLUMNS = ("lcoa_tech_solar_eur_per_t", "lcoa_tech_solar_tracking_eur_per_t", "lcoa_tech_wind_eur_per_t")


def rent_per_tonne(surface: pd.DataFrame, share: float) -> pd.Series:
    """Each plant's land rent in EUR2020 per tonne of ammonia at a share of the revenue of its PV
    and wind (a fraction, such as REVENUE_SHARES["central"]), valued at their cost per tonne.
    Indexed like surface."""
    if not 0.0 <= float(share) < 1.0:
        raise ValueError(f"a revenue share is a fraction from 0 to 1, not {share}")
    missing = [column for column in RENEWABLE_COST_COLUMNS if column not in surface.columns]
    if missing:
        raise ValueError(f"the surface has no {', '.join(missing)}")
    return (float(share) * surface[list(RENEWABLE_COST_COLUMNS)].sum(axis=1)).rename("land_rent_eur_per_t")


def lease_per_tonne(surface: pd.DataFrame, usd_per_acre: float = NAVAJO_LEASE_USD_PER_ACRE,
                    price_year: int = NAVAJO_LEASE_PRICE_YEAR) -> pd.Series:
    """Each plant's land rent in EUR2020 per tonne of ammonia at a rent per area, in US dollars of
    price_year per acre a year (the Navajo Nation's lease by default), on all of its PV land
    (solar_land_used_km2) and WIND_RENT_SHARE of its wind spacing area (wind_land_used_km2), over
    its output (annual_ammonia_production_t). Indexed like surface."""
    rent = float(usd_per_acre) * ACRES_PER_KM2 * eur2020_per("USD", price_year)
    land = surface["solar_land_used_km2"].to_numpy(float) + WIND_RENT_SHARE * surface["wind_land_used_km2"].to_numpy(float)
    return pd.Series(rent * land / surface["annual_ammonia_production_t"].to_numpy(float), index=surface.index,
                     name="land_rent_eur_per_t")
