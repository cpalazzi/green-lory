"""model/land_rent.py: the land rent sensitivity, a share of the revenue of a plant's PV and wind."""
from __future__ import annotations

import pandas as pd
import pytest

from model import land_rent
from model.parameters import eur2020_per


def _plants():
    return pd.DataFrame({"latitude": [-23.0, 26.0], "longitude": [-69.0, 30.0],
                         "lcoa_tech_solar_eur_per_t": [40.0, 30.0], "lcoa_tech_solar_tracking_eur_per_t": [0.0, 20.0],
                         "lcoa_tech_wind_eur_per_t": [60.0, 50.0], "lcoa_tech_battery_eur_per_t": [25.0, 25.0],
                         "solar_land_used_km2": [60.0, 100.0], "wind_land_used_km2": [0.0, 40.0],
                         "annual_ammonia_production_t": [1e6, 1e6]}, index=[7, 9])


def test_the_rent_is_a_share_of_the_cost_of_pv_and_wind():
    assert land_rent.REVENUE_SHARES == {"central": 0.039, "high": 0.10}
    rent = land_rent.rent_per_tonne(_plants(), land_rent.REVENUE_SHARES["central"])
    # the battery pays nothing
    assert rent.index.tolist() == [7, 9] and rent.tolist() == pytest.approx([0.039 * 100.0, 0.039 * 100.0])
    with pytest.raises(ValueError, match="lcoa_tech_wind_eur_per_t"):
        land_rent.rent_per_tonne(_plants().drop(columns="lcoa_tech_wind_eur_per_t"), 0.1)
    with pytest.raises(ValueError, match="fraction"):
        land_rent.rent_per_tonne(_plants(), 3.9)


def test_a_rent_per_area_falls_on_pv_land_and_a_tenth_of_wind_land():
    assert land_rent.WIND_RENT_SHARE == 0.1
    per_km2 = 545.0 * 247.105381 * eur2020_per("USD", 2025)
    rent = land_rent.lease_per_tonne(_plants())
    assert rent.index.tolist() == [7, 9]
    assert rent.tolist() == pytest.approx([60.0 * per_km2 / 1e6, (100.0 + 0.1 * 40.0) * per_km2 / 1e6])
