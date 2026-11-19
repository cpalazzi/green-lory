"""The form for a finance table by country and technology, for whoever estimates the rates.

The plant model takes an interest rate for each technology in each country (a finance table by
country, inputs/README.md); Ameli et al.'s (2021) series give one rate per region for every
technology. This form asks for rates by country and group of technologies (TECHNOLOGY_GROUPS), for
each country or territory whose rate a run uses: a land cell takes the rate of its country or
territory (inputs/cells/cell_countries.csv), and a sea plant that of the sovereign country of the
exclusive economic zone that holds its cell (eez_iso3; international waters take the highest rate
of the table). Each row gives the country's land and sea cells and the potential of its land plants
among the lowest-cost 2,000 Mt/yr of `site` (SITE_RUN), so that the rates that matter most come
first, with Ameli et al.'s two rates for reference and blank columns (FILL_COLUMNS) for the rates,
in %, their year, source and notes.

    python -m model.finance_template

writes inputs/finance/wacc_by_country_and_technology_form.csv, with a provenance file beside it.
A filled form becomes a finance table by country for the land plants (onshore wind as their
`wind`) and one by cell for the sea plants (offshore wind as their `wind`; the sea plants have no
PV), with all_pct for every technology whose group is left blank and for the model's penalty
components (PENALTY_COMPONENTS).
"""
from __future__ import annotations

import argparse

import pandas as pd

from . import results
from .config import FINANCE_DIR
from .countries import CELL_COUNTRIES_CSV, FINANCE_TABLES, _write, cell_countries

FORM_CSV = FINANCE_DIR / "wacc_by_country_and_technology_form.csv"
# The runs that give the cells: the land plants of site (water and construction costs that vary by
# location, at a uniform 5 %) and the sea plants outside protected areas (their zones)
SITE_RUN = "gl_dea2050_wacc5_bspat_wspat_land100oct_fixed"
SEA_RUN = "gl_dea2050_wacc5_bflat_wflat_land100oct_fixed_offshore_mpa"
SUPPLY_MT_PER_YEAR = 2_000.0
# The plant's technologies that carry a capital cost (the technology YAMLs), by group of the form.
# Onshore and offshore wind are both the plant's `wind`, of the land and of the sea plants
TECHNOLOGY_GROUPS = {
    "solar_pct": ("solar", "solar_tracking"),
    "onshore_wind_pct": ("wind",),
    "offshore_wind_pct": ("wind",),
    "battery_pct": ("battery_storage", "battery_pcs_charge", "battery_pcs_discharge"),
    "hydrogen_pct": ("electrolysis", "hydrogen_compression", "compressed_hydrogen_store", "hydrogen_from_storage",
                     "hydrogen_fuel_cell"),
    "ammonia_pct": ("ammonia_synthesis", "ammonia"),
}
# Components that price what the plant must not do rather than equipment: they take all_pct
PENALTY_COMPONENTS = ("penalty_link", "accumulated_penalty")
ALL_COLUMN = "all_pct"
FILL_COLUMNS = (ALL_COLUMN, *TECHNOLOGY_GROUPS, "rate_year", "source", "notes")
REFERENCE_COLUMNS = ("iso3", "country", "sovereign_iso3", "ameli_region", "land_cells", "sea_cells",
                     "site_lowest_cost_supply_mt", "ameli_reduced_pct", "ameli_lowcarbon_pct")


def lowest_cost_supply(surface: pd.DataFrame, countries: pd.DataFrame, mt_per_year: float = SUPPLY_MT_PER_YEAR) -> pd.Series:
    """The potential (Mt/yr) of each country's plants among the lowest-cost mt_per_year of a surface,
    by iso3 (countries: the cell-country table, indexed by latitude and longitude)."""
    curve = results.supply_curve(surface)
    needed = curve[curve["cumulative_mt_per_year"].shift(fill_value=0.0) < mt_per_year]
    iso3 = countries["iso3"].reindex(pd.MultiIndex.from_frame(needed[["latitude", "longitude"]])).to_numpy()
    return needed[results.CAPACITY_COLUMN].groupby(iso3).sum() / 1e6


def reference_rates() -> pd.DataFrame:
    """Each country's sovereign, region and rates (%) in Ameli et al.'s two series, from the
    finance tables by country of model/countries.py."""
    reduced, lowcarbon = (pd.read_csv(FINANCE_TABLES[series]) for series in ("reduced", "lowcarbon"))
    table = reduced[["iso3", "country", "sovereign_iso3", "ameli_region"]].copy()
    table["ameli_reduced_pct"] = (100 * reduced["interest_rate"]).round(1)
    table["ameli_lowcarbon_pct"] = (100 * table["iso3"].map(lowcarbon.set_index("iso3")["interest_rate"])).round(1)
    return table


def build_form(land_countries: pd.Series, sea_zones: pd.Series, supply_mt: pd.Series, reference: pd.DataFrame) -> pd.DataFrame:
    """One row for each country with land cells (land_countries: the iso3 of each land cell) or sea
    cells (sea_zones: the zone's sovereign of each sea cell, empty in international waters), the
    largest potential among the lowest-cost supply first (supply_mt, by iso3), then the most cells;
    reference gives the country's name, sovereign, region and Ameli et al.'s rates."""
    counts = pd.DataFrame({"land_cells": land_countries.value_counts(), "sea_cells": sea_zones.dropna().value_counts()})
    counts = counts.fillna(0).astype(int)
    unknown = sorted(set(counts.index) - set(reference["iso3"]))
    if unknown:
        raise ValueError(f"Cells in countries without a row in the finance tables: {unknown}")
    form = reference.merge(counts, left_on="iso3", right_index=True)
    form["site_lowest_cost_supply_mt"] = form["iso3"].map(supply_mt).fillna(0.0).round(1)
    form = form.sort_values(["site_lowest_cost_supply_mt", "land_cells", "sea_cells", "iso3"],
                            ascending=[False, False, False, True])
    for column in FILL_COLUMNS:
        form[column] = ""
    return form[[*REFERENCE_COLUMNS, *FILL_COLUMNS]].reset_index(drop=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.parse_args(argv)
    countries = cell_countries()
    site = results.load_surface(SITE_RUN)
    land = countries["iso3"].reindex(pd.MultiIndex.from_frame(site[["latitude", "longitude"]]))
    if land.isna().any():
        raise ValueError(f"{int(land.isna().sum())} land cells of {SITE_RUN} without a country in {CELL_COUNTRIES_CSV}")
    zones = results.depth_classes(SEA_RUN)["eez_iso3"]
    form = build_form(pd.Series(land.to_numpy()), zones, lowest_cost_supply(site, countries), reference_rates())
    manifests = {run: str(results.load_surface(run)["manifest_sha256"].iloc[0]) for run in (SITE_RUN, SEA_RUN)}
    _write(form, FORM_CSV, {"cell_countries": CELL_COUNTRIES_CSV, **{f"ameli_{series}": path for series, path in FINANCE_TABLES.items()}},
           written_by="python -m model.finance_template", run_manifests=manifests, supply_mt_per_year=SUPPLY_MT_PER_YEAR,
           technology_groups={group: list(techs) for group, techs in TECHNOLOGY_GROUPS.items()})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
