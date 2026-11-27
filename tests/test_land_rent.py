"""model/land_rent.py: the land-cover shares of PV's and wind's land, and the rent of the sensitivity.

MODIS is replaced by a synthetic 0.5-degree class cube read through a fake pyhdf, as in
tests/test_land_table.py.
"""
from __future__ import annotations

import sys
import types
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
import pytest

from model import land_rent
from model.land_table import LandAvailabilityConfig, _aggregate_availability_from_hdf4

FINE = 0.5
N_Y, N_X = int(round(180 / FINE)), int(round(360 / FINE))
WATER, BARREN, CROPLAND, OPEN_SHRUBLAND, GRASSLAND, URBAN = 0, 16, 12, 7, 10, 13


def _cube(boxes):
    """Water everywhere except the boxes, given as ((south, west, north, east), {class: percent})."""
    cube = np.zeros((N_Y, N_X, 17), dtype=float)
    cube[:, :, WATER] = 100.0
    for (south, west, north, east), classes in boxes:
        y0, y1 = int(round((90.0 - north) / FINE)), int(round((90.0 - south) / FINE))
        x0, x1 = int(round((west + 180.0) / FINE)), int(round((east + 180.0) / FINE))
        cube[y0:y1, x0:x1, :] = 0.0
        for klass, percent in classes.items():
            cube[y0:y1, x0:x1, klass] = percent
    return cube


def _fake_pyhdf(cube):
    class Dataset:
        def info(self):
            return ("Land_Cover_Type_1_Percent", 3, cube.shape, 0, 0)

        def __getitem__(self, key):
            return cube[key]

    class File:
        def __init__(self, *_args, **_kwargs):
            pass

        def select(self, _name):
            return Dataset()

        def end(self):
            pass

    sd = types.ModuleType("pyhdf.SD")
    sd.SD, sd.SDC = File, types.SimpleNamespace(READ=0)
    package = types.ModuleType("pyhdf")
    package.SD = sd
    return {"pyhdf": package, "pyhdf.SD": sd}


GRID = {"lat_bounds": (-3.0, 15.0), "fine_degree": FINE, "coarse_degree": 1.0}


def test_the_sums_are_the_land_tables_availabilities():
    # boxes that straddle cell edges, so that the centring, the dateline and the row weights count
    cube = _cube([((9.5, 19.5, 11.0, 21.0), {BARREN: 60.0, OPEN_SHRUBLAND: 40.0}),
                  ((-2.0, 179.5, 0.5, 180.0), {GRASSLAND: 50.0, CROPLAND: 50.0}),
                  ((-2.0, -180.0, 0.5, -179.0), {CROPLAND: 100.0})])
    config = LandAvailabilityConfig(output_csv=Path("unused.csv"), land_cover_path=Path("synthetic.hdf"),
                                    include_offshore_wind=False, **GRID)
    with mock.patch.dict(sys.modules, _fake_pyhdf(cube)):
        table = _aggregate_availability_from_hdf4(config).set_index(["latitude", "longitude"])
        sums = land_rent.class_weighted_availability(land_rent.TECH_AVAILABILITY, Path("synthetic.hdf"),
                                                     **GRID).set_index(["latitude", "longitude"])
    assert sums.index.equals(table.index)
    assert np.abs(sums["solar"] - table["solar_availability"]).max() < 1e-12
    assert np.abs(sums["wind"] - table["wind_onshore_availability"]).max() < 1e-12
    assert sums.loc[(10.0, 20.0), "solar"] > 0 and sums.loc[(0.0, -180.0), "wind"] > 0


def test_each_technologys_land_spreads_over_the_classes_it_may_use():
    cube = _cube([((-0.5, -0.5, 0.5, 0.5), {BARREN: 50.0, OPEN_SHRUBLAND: 50.0}),
                  ((-0.5, 0.5, 0.5, 1.5), {BARREN: 50.0, CROPLAND: 50.0}),
                  ((-0.5, 1.5, 0.5, 2.5), {URBAN: 100.0})])
    with mock.patch.dict(sys.modules, _fake_pyhdf(cube)):
        shares = land_rent.land_cover_shares(Path("synthetic.hdf"), **GRID).set_index(["latitude", "longitude"])
    # PV and wind may use all of the barren land and half of the shrubland
    for tech in ("solar", "wind"):
        assert shares.loc[(0.0, 0.0), [f"{tech}_barren_share", f"{tech}_rangeland_share"]].tolist() == pytest.approx([2 / 3, 1 / 3])
    # PV may not use cropland; wind may use 5 % of it
    assert shares.loc[(0.0, 1.0), ["solar_barren_share", "solar_cropland_share"]].tolist() == pytest.approx([1.0, 0.0])
    assert shares.loc[(0.0, 1.0), "wind_cropland_share"] == pytest.approx(0.025 / 0.525)
    # urban land: rooftop PV only, so no wind land at all; the sea: no land
    assert shares.loc[(0.0, 2.0), "solar_urban_share"] == pytest.approx(1.0)
    assert (shares.loc[(0.0, 2.0), land_rent.share_columns("wind")] == 0.0).all()
    assert (shares.loc[(5.0, 40.0)] == 0.0).all()


def test_a_plant_pays_each_classs_rent_on_its_pv_land_and_a_tenth_of_its_wind_land():
    from model.parameters import eur2020_per

    rents = land_rent.rent_eur2020_per_km2()
    assert rents["rangeland"] == pytest.approx(15.50 * 247.105381 * eur2020_per("USD", 2025))
    assert land_rent.WIND_RENT_SHARE == 0.1 and set(rents) == {"cropland", "rangeland", "barren", "urban"}
    shares = pd.DataFrame({"latitude": [26.0, -23.0], "longitude": [30.0, -69.0],
                           **{column: 0.0 for tech in ("solar", "wind") for column in land_rent.share_columns(tech)}})
    shares.loc[0, ["solar_rangeland_share", "solar_barren_share", "wind_cropland_share", "wind_barren_share"]] = [0.25, 0.75, 0.5, 0.5]
    shares.loc[1, ["solar_barren_share", "wind_barren_share"]] = [1.0, 1.0]
    plants = pd.DataFrame({"latitude": [-23.0, 26.0], "longitude": [-69.0, 30.0], "solar_land_used_km2": [60.0, 100.0],
                           "wind_land_used_km2": [0.0, 40.0], "annual_ammonia_production_t": [1e6, 1e6]}, index=[7, 9])
    rent = land_rent.rent_per_tonne(plants, shares)
    expected_nile = (100.0 * (0.25 * rents["rangeland"] + 0.75 * rents["barren"])
                     + 0.1 * 40.0 * (0.5 * rents["cropland"] + 0.5 * rents["barren"])) / 1e6
    assert rent.index.tolist() == [7, 9]
    assert rent.tolist() == pytest.approx([60.0 * rents["barren"] / 1e6, expected_nile])
    with pytest.raises(ValueError, match="no land-cover shares"):
        land_rent.rent_per_tonne(plants.assign(latitude=[-24.0, 26.0]), shares)
