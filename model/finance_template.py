"""The form for rates of the cost of capital by place and technology, and land rents by place.

The plant model takes an interest rate for each technology in each country (a finance table by
country, inputs/README.md); Ameli et al.'s (2021) series give one rate per region for every
technology. This form asks for rates by group of technologies (TECHNOLOGY_GROUPS) at the level of
the estimator's data: a country, a region within a country, or a site (LOCATION_COLUMNS). Each row
gives a place, a rate in % a year for each group and one for the whole plant, the annual rent of land
for a solar or wind farm with its unit (LAND_COLUMN, LAND_UNIT_COLUMN), and the year, source and
notes of these values (FORM_COLUMNS); three example rows (EXAMPLES) show one place of each kind.

    python -m model.finance_template

writes the form to send, the workbook inputs/finance/wacc_by_country_and_technology_form.xlsx
(FORM_XLSX), with a provenance file beside it (PROVENANCE_JSON): a sheet that says what to fill, a sheet of the technologies (what each group covers in the plant, its lifetime in the model
and its share of the plants' cost; technology_table), the sheet of rates, and a sheet of the
countries whose rates the runs use (country_table). A land cell takes the rate of its country or
territory (inputs/cells/cell_countries.csv), and a sea plant that of the sovereign country of the
exclusive economic zone that holds its cell (eez_iso3; international waters take a high rate of
the table, offshore.international_waters_rate_quantile in inputs/parameters.yaml). The countries come in the order of their potential among the lowest-cost
2,000 Mt/yr of `site` (SITE_RUN), so that the rates that matter most come first, with their land
and sea cells and their region and rates in Ameli et al.'s two series (REFERENCE_COLUMNS).

read_form reads a filled form back from the workbook, or from a CSV with its columns (FORM_COLUMNS),
without the examples, and real_rates turns nominal rates into real ones.

    python -m model.finance_template tables --form <filled form> --name <name> [--nominal <currency>] ...

turns a filled form into a finance table by country for the land plants (onshore wind as their
`wind`) and one by cell for the sea plants (offshore wind as their `wind`; the sea plants have no
PV), and a land rent table by country (write_tables; finance_table_paths names them). The gap rules
are finance_table's: all_pct for a group left blank, the median of the region's countries in the
form for a country without a rate, and for the penalty components (PENALTY_COMPONENTS) all_pct or
the mean of the country's group rates. The land rent, in any currency and unit (LAND_DEFAULT_UNIT
where the unit is blank), is stated as the site-cost table's land_cost_usd_per_km2_year
(land_rents): in 2020 euros by the model's currency rule (model.parameters.eur2020_per, which needs
the rates of the rent's currency and price year), per km2, then in the table's 2020 dollars. No
case pays a rent; the land rent sensitivity (model/land_rent.py) charges a share of the revenue of
the plant's PV and wind.
Rows for regions or sites are refused: they need the regions' boundaries and a rule for the cells
near a site.
"""
from __future__ import annotations

import argparse
import json
import re
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pandas as pd

from . import results, technology
from .config import DEFAULT_TECH_YAML, FINANCE_DIR, SITE_COSTS_DIR, repo_path
from .countries import CELL_COUNTRIES_CSV, FINANCE_TABLES, _sha256, cell_countries
from .parameters import MODEL_PRICE_YEAR, eur2020_per, parameter

FORM_XLSX = FINANCE_DIR / "wacc_by_country_and_technology_form.xlsx"
PROVENANCE_JSON = FORM_XLSX.with_name(FORM_XLSX.stem + "_provenance.json")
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
# Expected inflation by currency, for turning nominal rates into real ones (real_rates;
# inputs/parameters.yaml, currency.expected_inflation)
EXPECTED_INFLATION = {str(code).upper(): float(rate) for code, rate in parameter("currency.expected_inflation").items()}
ALL_COLUMN = "all_pct"
RATE_COLUMNS = (*TECHNOLOGY_GROUPS, ALL_COLUMN)
# Where a row's rates apply: a country (iso3 and country), a region within it (region: its name or
# its ISO 3166-2 code) or a site (latitude and longitude, in decimal degrees)
LOCATION_COLUMNS = ("iso3", "country", "region", "latitude", "longitude")
# The annual rent of land for a solar or wind farm, and its unit: a currency with its price year, paid
# per area or per MW (LAND_DEFAULT_UNIT, in money of the row's year, where the unit is blank)
LAND_COLUMN = "land_rent"
LAND_UNIT_COLUMN = "land_rent_unit"
LAND_DEFAULT_UNIT = "EUR per hectare a year"
FORM_COLUMNS = (*LOCATION_COLUMNS, *RATE_COLUMNS, LAND_COLUMN, LAND_UNIT_COLUMN, "rate_year", "source", "notes")
REFERENCE_COLUMNS = ("site_lowest_cost_supply_mt", "land_cells", "sea_cells", "ameli_region",
                     "ameli_reduced_pct", "ameli_lowcarbon_pct", "sovereign_iso3")
COUNTRY_COLUMNS = ("iso3", "country", *REFERENCE_COLUMNS)
# Each rate column's technology and what it covers in the plant, as the workbook names them
TECHNOLOGY_NAMES = {
    "solar_pct": ("Solar PV", "Utility-scale photovoltaic panels, fixed-tilt and single-axis tracking"),
    "onshore_wind_pct": ("Onshore wind", "Wind turbines on land"),
    "offshore_wind_pct": ("Offshore wind", "Wind turbines at sea, with their foundations and cables (plants at sea only)"),
    "battery_pct": ("Battery storage", "Lithium-ion battery and its inverters"),
    "hydrogen_pct": ("Hydrogen", "Alkaline electrolysers, hydrogen compressors, steel hydrogen tanks, and a fuel cell "
                                 "that can turn stored hydrogen back into electricity"),
    "ammonia_pct": ("Ammonia", "Haber-Bosch synthesis loop with its air separation unit, and a refrigerated ammonia tank"),
    ALL_COLUMN: ("Whole plant", "One rate for every technology, for data without a split by technology; it also stands "
                                "for any technology left blank"),
}
# The workbook's column headings
HEADINGS = {
    "iso3": "ISO3", "country": "Country or territory", "region": "Region within the country",
    "latitude": "Latitude (°)", "longitude": "Longitude (°)",
    **{column: f"{name} (% a year)" for column, (name, _) in TECHNOLOGY_NAMES.items()},
    LAND_COLUMN: "Land rent", LAND_UNIT_COLUMN: "Unit of the land rent", "rate_year": "Year", "source": "Source",
    "notes": "Notes",
    "site_lowest_cost_supply_mt": "Potential among the lowest-cost 2,000 Mt/yr (Mt/yr)",
    "land_cells": "Land cells", "sea_cells": "Sea cells", "ameli_region": "World region in Ameli et al.",
    "ameli_reduced_pct": "Ameli et al., reduced (% a year)",
    "ameli_lowcarbon_pct": "Ameli et al., low-carbon (% a year)", "sovereign_iso3": "Sovereign (ISO3)",
}
# The cost columns of a surface (model/plant.py, COST_COMPONENT_SPECS) that make up each group; the
# surface's `other` holds the rest: the battery's inverters, the fuel cell and the penalties
SHARE_COLUMNS = {
    "solar_pct": ("lcoa_tech_solar_eur_per_t", "lcoa_tech_solar_tracking_eur_per_t"),
    "onshore_wind_pct": ("lcoa_tech_wind_eur_per_t",),
    "offshore_wind_pct": ("lcoa_tech_wind_eur_per_t",),
    "battery_pct": ("lcoa_tech_battery_eur_per_t",),
    "hydrogen_pct": ("lcoa_tech_electrolyser_eur_per_t", "lcoa_tech_hydrogen_compression_eur_per_t",
                     "lcoa_tech_hydrogen_store_eur_per_t"),
    "ammonia_pct": ("lcoa_tech_ammonia_synthesis_eur_per_t", "lcoa_tech_ammonia_store_eur_per_t"),
}
# One example row for each kind of place; read_form leaves out the rows whose source is EXAMPLE_SOURCE
EXAMPLE_SOURCE = "Example"
EXAMPLES = (
    {"iso3": "AUS", "country": "Australia", "solar_pct": 5.5, "onshore_wind_pct": 6.0, "offshore_wind_pct": 7.5,
     "battery_pct": 6.5, "hydrogen_pct": 8.0, "ammonia_pct": 7.0, ALL_COLUMN: 6.5, LAND_COLUMN: 30.0,
     LAND_UNIT_COLUMN: "EUR2024 per hectare a year", "rate_year": "2024", "notes": "A whole country: Region and the coordinates left blank"},
    {"iso3": "AUS", "country": "Australia", "region": "Western Australia", "solar_pct": 5.0, "onshore_wind_pct": 5.5,
     ALL_COLUMN: 6.0, LAND_COLUMN: 20.0, LAND_UNIT_COLUMN: "AUD2024 per hectare a year", "rate_year": "2024",
     "notes": "A region within the country: its name, or its ISO 3166-2 code (AU-WA)"},
    {"iso3": "CHL", "country": "Chile", "latitude": -23.65, "longitude": -70.40, "solar_pct": 6.0, ALL_COLUMN: 7.0,
     LAND_COLUMN: 60.0, LAND_UNIT_COLUMN: "USD2023 per acre a year", "rate_year": "2024",
     "notes": "A site, such as a project: its latitude and longitude in decimal degrees, negative south of the equator "
              "and west of Greenwich"},
)
# The rows to fill in the workbook's sheet Rates, after the examples
EMPTY_ROWS = 500


def lowest_cost_plants(surface: pd.DataFrame, mt_per_year: float = SUPPLY_MT_PER_YEAR) -> pd.DataFrame:
    """The plants of a surface, cheapest first, until their potential reaches mt_per_year."""
    curve = results.supply_curve(surface)
    return curve[curve["cumulative_mt_per_year"].shift(fill_value=0.0) < mt_per_year]


def lowest_cost_supply(surface: pd.DataFrame, countries: pd.DataFrame, mt_per_year: float = SUPPLY_MT_PER_YEAR) -> pd.Series:
    """The potential (Mt/yr) of each country's plants among the lowest-cost mt_per_year of a surface,
    by iso3 (countries: the cell-country table, indexed by latitude and longitude)."""
    needed = lowest_cost_plants(surface, mt_per_year)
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


def country_table(land_countries: pd.Series, sea_zones: pd.Series, supply_mt: pd.Series, reference: pd.DataFrame) -> pd.DataFrame:
    """One row for each country with land cells (land_countries: the iso3 of each land cell) or sea
    cells (sea_zones: the zone's sovereign of each sea cell, empty in international waters), the
    largest potential among the lowest-cost supply first (supply_mt, by iso3), then the most cells;
    reference gives the country's name, sovereign, region and Ameli et al.'s rates."""
    counts = pd.DataFrame({"land_cells": land_countries.value_counts(), "sea_cells": sea_zones.dropna().value_counts()})
    counts = counts.fillna(0).astype(int)
    unknown = sorted(set(counts.index) - set(reference["iso3"]))
    if unknown:
        raise ValueError(f"Cells in countries without a row in the finance tables: {unknown}")
    table = reference.merge(counts, left_on="iso3", right_index=True)
    table["site_lowest_cost_supply_mt"] = table["iso3"].map(supply_mt).fillna(0.0).round(1)
    table = table.sort_values(["site_lowest_cost_supply_mt", "land_cells", "sea_cells", "iso3"],
                              ascending=[False, False, False, True])
    return table[list(COUNTRY_COLUMNS)].reset_index(drop=True)


def example_form() -> pd.DataFrame:
    """The form's columns with the example rows (EXAMPLES), their source EXAMPLE_SOURCE."""
    return pd.DataFrame([{**example, "source": EXAMPLE_SOURCE} for example in EXAMPLES], columns=list(FORM_COLUMNS))


def cost_shares(plants: pd.DataFrame) -> dict[str, float]:
    """Each group's share (%) of the plant cost (lcoa_plant_eur_per_t) of plants, summed over them."""
    total = plants["lcoa_plant_eur_per_t"].sum()
    return {group: 100 * plants[list(columns)].to_numpy().sum() / total for group, columns in SHARE_COLUMNS.items()}


def technology_table(land: pd.DataFrame, lowest: pd.DataFrame, sea: pd.DataFrame, techs: Mapping) -> pd.DataFrame:
    """The technologies of the form, one row for each rate column: its name, what it covers, the
    lifetimes of its components in the model (techs: the technology inputs) and its share (%) of the
    cost of the land plants (land), of those among the lowest-cost supply (lowest) and of the sea
    plants (sea). Onshore wind is the land plants' wind and offshore wind the sea plants'."""
    land_shares, lowest_shares, sea_shares = cost_shares(land), cost_shares(lowest), cost_shares(sea)
    land_shares["offshore_wind_pct"] = lowest_shares["offshore_wind_pct"] = 0.0
    sea_shares["solar_pct"] = sea_shares["onshore_wind_pct"] = 0.0
    rows = []
    for column in RATE_COLUMNS:
        components = TECHNOLOGY_GROUPS.get(column) or tuple(tech for techs_ in TECHNOLOGY_GROUPS.values() for tech in techs_)
        lifetimes = sorted({int(techs[tech]["lifetime_years"]) for tech in components})
        name, covers = TECHNOLOGY_NAMES[column]
        rows.append({"column": column, "technology": name, "covers": covers,
                     "lifetime_years": str(lifetimes[0]) if len(lifetimes) == 1 else f"{lifetimes[0]} to {lifetimes[-1]}",
                     "land_share_pct": land_shares.get(column, 100.0), "lowest_cost_share_pct": lowest_shares.get(column, 100.0),
                     "sea_share_pct": sea_shares.get(column, 100.0)})
    return pd.DataFrame(rows)


def _readme(countries: pd.DataFrame, plants: Mapping[str, int]) -> list[tuple[str, str]]:
    """The paragraphs of the workbook's first sheet, as (style, text): title, heading or text."""
    first = int((countries["site_lowest_cost_supply_mt"] > 0).sum())
    return [
        ("title", "Cost of capital and land rent for green ammonia plants, by place and technology"),
        ("heading", "What the form is for"),
        ("text", "The green-lory model sizes an islanded green ammonia plant in every one-degree cell on land and at sea: "
                 "wind turbines, solar panels, a battery, electrolysers, hydrogen storage, and an ammonia synthesis loop "
                 "with its tank. The capital cost of each technology is annualised at a cost of capital, and the land "
                 "the plant takes up carries a rent. This form collects both, by country, or by region or site where "
                 "the data are that detailed. Values for a few countries are useful too."),
        ("heading", "The sheet Rates"),
        ("text", "Each row holds the values for one place: a weighted average cost of capital (WACC) for each "
                 "technology, in % a year (6.5 for 6.5 %), and the rent of land. Blank cells are fine. A single rate for "
                 "a place, without a split by technology, goes under Whole plant, which also stands for any technology "
                 "left blank. Source and Notes are for where the values come from, such as a database or a set of "
                 "financed projects."),
        ("text", "The sheet Technologies lists what each column covers in the plant, its lifetime in the model and its "
                 "share of the plants' cost, and so which rates matter most."),
        ("heading", "Places"),
        ("text", "A row can be a whole country, by its three-letter ISO code and name, with Region and the coordinates "
                 "blank; a region within a country, such as a state or province, by its name or ISO 3166-2 code (for "
                 "example AU-WA for Western Australia); or a site, such as a project, by its latitude and longitude in "
                 "decimal degrees, negative south of the equator and west of Greenwich. Rows 2 to 4 of the sheet Rates "
                 "are examples of each, in grey, and can be overwritten. Regions that are not administrative ones need "
                 "their boundaries, for example as a shapefile."),
        ("heading", "Basis and year"),
        ("text", "The model works in constant 2020 euros and leaves out taxes. Rates on any basis can be converted: a "
                 "note on whether they are nominal or real, and before or after tax, is enough. Year is the year the "
                 "rates and the land rent apply to, for example 2024 for projects financed now or 2050 for a "
                 "projection; values for both years can go in two copies of the form."),
        ("heading", "Land rent"),
        ("text", "Land rent is the annual rent of land for a solar or wind farm. Its unit gives the currency, the price "
                 "year and what the rent is paid for, for example EUR2024 per hectare a year, USD2023 per acre a year "
                 "or USD2024 per MW of wind a year. A blank unit means euros per hectare a year in money of the row's "
                 "Year, so a projection needs the price year in its unit. Purchase prices can go in instead, with a "
                 "note saying so."),
        ("text", "Every rent is converted to 2020 euros per km² a year: other currencies at the European Central Bank's "
                 "average exchange rate of their price year, then to 2020 prices with the euro area's Harmonised Index "
                 "of Consumer Prices (HICP), and rents per MW through the land per MW of the model's wind and solar "
                 "farms. A plant that makes 1 Mt of ammonia a year takes up a median 100 km², mostly solar panels, so a "
                 "rent of 100 euros per hectare a year adds about 1 euro per tonne of ammonia."),
        ("heading", "Countries that matter most"),
        ("text", f"The sheet Countries lists the {len(countries)} countries and territories with cells on land or at sea, "
                 f"in order of their potential among the 2,000 Mt a year of ammonia that the model's lowest-cost "
                 f"plants can make. The first {first} hold all of that potential, and a line marks where they end. The "
                 f"sheet also gives each country's land and sea cells, of the {plants['land']:,} land and "
                 f"{plants['sea']:,} sea cells (the other sea cells lie in international waters), its world region, its "
                 "rates in the reduced and low-carbon series of Ameli et al. (2021), and the sovereign country whose "
                 "rate applies at sea."),
        ("heading", "How gaps are filled"),
        ("text", "A technology left blank takes the row's Whole plant rate. Where only some regions or sites of a "
                 "country have values, the rest of the country takes the country's own. A country without a rate takes "
                 "the form's rates for the same technology in its world region (as Ameli et al. (2021) group countries; "
                 "sheet Countries), or else Ameli et al.'s rate for that region. A plant at sea takes the rate of the "
                 "country whose exclusive economic zone holds it, and a plant in international waters a high rate: the "
                 "90th percentile of the countries' rates. "
                 "A country without a land rent pays none."),
    ]


def write_workbook(countries: pd.DataFrame, technologies: pd.DataFrame, path: Path, *, plants: Mapping[str, int]) -> None:
    """The form as a workbook: sheets Read me (what to fill), Technologies (technologies), Rates (the
    examples in grey, then EMPTY_ROWS empty rows with the columns' number formats and input checks)
    and Countries (countries, for reference); plants gives the numbers of cells and plants for the
    text."""
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
    from openpyxl.utils import get_column_letter
    from openpyxl.worksheet.datavalidation import DataValidation

    def fill(colour):
        return PatternFill("solid", start_color=colour, end_color=colour)

    def headings(sheet, columns, height):
        for index, column in enumerate(columns, start=1):
            cell = sheet.cell(row=1, column=index, value=HEADINGS[column])
            cell.font, cell.fill, cell.alignment = bold, heading_fill, Alignment(wrap_text=True, vertical="center")
        sheet.row_dimensions[1].height = height

    font, bold, italic = (Font(name="Arial", size=10, **style) for style in ({}, {"bold": True}, {"italic": True}))
    wrap, top = Alignment(wrap_text=True, vertical="top"), Alignment(vertical="top")
    example_fill, heading_fill = fill("F2F2F2"), fill("D9D9D9")
    formats = {**dict.fromkeys(RATE_COLUMNS, "0.0"), "latitude": "0.00", "longitude": "0.00",
               "site_lowest_cost_supply_mt": "#,##0.0", "land_cells": "#,##0", "sea_cells": "#,##0",
               "ameli_reduced_pct": "0.0", "ameli_lowcarbon_pct": "0.0"}
    letters = {column: get_column_letter(index) for index, column in enumerate(FORM_COLUMNS, start=1)}
    book = Workbook()

    readme = book.active
    readme.title = "Read me"
    readme.column_dimensions["A"].width = 34
    readme.column_dimensions["B"].width = 80
    row = 1
    for style, text in _readme(countries, plants):
        cell = readme.cell(row=row, column=1, value=text)
        cell.font = {"title": Font(name="Arial", size=14, bold=True), "heading": Font(name="Arial", size=11, bold=True)}.get(style, font)
        if style == "text":
            readme.merge_cells(start_row=row, start_column=1, end_row=row, end_column=2)
            cell.alignment = wrap
            readme.row_dimensions[row].height = 13.5 * (len(text) // 105 + 1) + 3
        row += 2 if style == "title" else 1

    sheet = book.create_sheet("Technologies")
    titles = ["Column in Rates", "Technology", "What it covers in the plant", "Lifetime in the model (years)",
              "Share of the cost of the land plants (%)", "Share of the cost of the lowest-cost land plants (%)",
              "Share of the cost of the plants at sea (%)"]
    widths = [10, 16, 60, 14, 16, 18, 16]
    for index, (title, width) in enumerate(zip(titles, widths), start=1):
        cell = sheet.cell(row=1, column=index, value=title)
        cell.font, cell.fill, cell.alignment = bold, heading_fill, wrap
        sheet.column_dimensions[get_column_letter(index)].width = width
    sheet.row_dimensions[1].height = 42
    for number, entry in enumerate(technologies.itertuples(index=False), start=2):
        values = [letters[entry.column], entry.technology, entry.covers, entry.lifetime_years,
                  round(entry.land_share_pct, 1), round(entry.lowest_cost_share_pct, 1), round(entry.sea_share_pct, 1)]
        for index, value in enumerate(values, start=1):
            cell = sheet.cell(row=number, column=index, value=value)
            cell.font, cell.alignment = font, wrap if index == 3 else top
            if index >= 5:
                cell.number_format = "0.0"
    note_row = len(technologies) + 3
    note = sheet.cell(row=note_row, column=1, value=(
        "Shares: each technology's annualised cost (capital at a uniform 5 % cost of capital, and operation and "
        "maintenance) as a share of the plant's, summed over the plants that can make 1 Mt of ammonia a year: the "
        f"{plants['land_plants']:,} land plants, with water and construction costs that vary by location; the "
        f"{plants['lowest_plants']} of them with the lowest cost, which make 2,000 Mt a year; and the "
        f"{plants['sea_plants']:,} plants at sea. Whole plant is all of the plant: 100 %. The battery's inverters and "
        "the fuel cell, under 1 % together, are left out of the groups' shares."))
    sheet.merge_cells(start_row=note_row, start_column=1, end_row=note_row, end_column=len(titles))
    note.font, note.alignment = font, wrap
    sheet.row_dimensions[note_row].height = 54

    rates = book.create_sheet("Rates")
    headings(rates, FORM_COLUMNS, 42)
    widths = {"iso3": 7, "country": 20, "region": 22, "latitude": 10, "longitude": 10, LAND_COLUMN: 9, LAND_UNIT_COLUMN: 26, "rate_year": 8,
              "source": 24, "notes": 70}
    for column in FORM_COLUMNS:
        rates.column_dimensions[letters[column]].width = widths.get(column, 11)
    examples = example_form()
    last_row = 1 + len(examples) + EMPTY_ROWS
    for number in range(2, last_row + 1):
        example = examples.iloc[number - 2] if number - 2 < len(examples) else None
        for index, column in enumerate(FORM_COLUMNS, start=1):
            value = None if example is None or pd.isna(example[column]) else example[column]
            cell = rates.cell(row=number, column=index, value=value)
            cell.font = font if example is None else italic
            if example is not None:
                cell.fill = example_fill
            if column in formats:
                cell.number_format = formats[column]
    checks = {  # columns: (title, type, bounds, error, prompt)
        RATE_COLUMNS: ("Rate", "decimal", ("0.5", "50"), "A rate in % a year between 0.5 and 50, for example 6.5.",
                       "WACC in % a year, for example 6.5; the basis (nominal or real, before or after tax) can go in Notes"),
        (LAND_COLUMN,): ("Land rent", "decimal", ("0", "10000000"), "A rent of 0 or more, in the unit of the next column.",
                         "Annual rent of land for a solar or wind farm, in the unit of the next column"),
        (LAND_UNIT_COLUMN,): ("Unit", None, (), "", "Currency with its price year, and what the rent is paid for, for "
                              "example EUR2024 per hectare a year; blank means euros per hectare a year of the row's Year"),
        ("iso3",): ("Country", "textLength", ("3",), "The country's three-letter ISO 3166 code, for example AUS.",
                    "Three-letter ISO 3166 code, for example AUS"),
        ("region",): ("Region", None, (), "", "A state, province or other region within the country, by its name or "
                      "its ISO 3166-2 code (for example AU-WA); blank for the whole country"),
        ("latitude",): ("Latitude", "decimal", ("-90", "90"), "A latitude in decimal degrees, between -90 and 90.",
                        "Decimal degrees, negative south of the equator, for example -23.65"),
        ("longitude",): ("Longitude", "decimal", ("-180", "180"), "A longitude in decimal degrees, between -180 and 180.",
                         "Decimal degrees, negative west of Greenwich, for example -70.40"),
    }
    for columns, (title, kind, bounds, error, prompt) in checks.items():
        limits = dict(zip(("formula1", "formula2"), bounds))
        check = DataValidation(type=kind, operator=("equal" if len(bounds) == 1 else "between") if kind else None,
                               allow_blank=True, showErrorMessage=bool(kind), errorTitle=title if kind else None,
                               error=error or None, showInputMessage=True, promptTitle=title, prompt=prompt, **limits)
        rates.add_data_validation(check)
        check.add(f"{letters[columns[0]]}2:{letters[columns[-1]]}{last_row}")
    rates.freeze_panes = "D2"

    table = book.create_sheet("Countries")
    headings(table, COUNTRY_COLUMNS, 54)
    widths = {"iso3": 7, "country": 28, "site_lowest_cost_supply_mt": 15, "land_cells": 9, "sea_cells": 9,
              "ameli_region": 11, "sovereign_iso3": 10}
    for index, column in enumerate(COUNTRY_COLUMNS, start=1):
        table.column_dimensions[get_column_letter(index)].width = widths.get(column, 12)
    last_supplier = int((countries["site_lowest_cost_supply_mt"] > 0).sum()) + 1
    for number, record in enumerate(countries[list(COUNTRY_COLUMNS)].itertuples(index=False), start=2):
        for index, (column, value) in enumerate(zip(COUNTRY_COLUMNS, record), start=1):
            cell = table.cell(row=number, column=index, value=None if pd.isna(value) else value)
            cell.font = font
            if column in formats:
                cell.number_format = formats[column]
            if number == last_supplier:
                cell.border = Border(bottom=Side(style="medium"))
    table.freeze_panes = "C2"
    table.auto_filter.ref = f"A1:{get_column_letter(len(COUNTRY_COLUMNS))}{len(countries) + 1}"
    book.save(path)


def read_form(path: Path) -> pd.DataFrame:
    """A filled form, from the workbook (sheet Rates) or a CSV with its columns or the workbook's
    headings, with the columns FORM_COLUMNS first, without the examples and the empty rows; the rates
    (% a year), the land rents and the coordinates as numbers, and blank cells as NaN. Source and
    Notes may be missing (blank), and columns without a heading, such as a saved index, are dropped."""
    path = Path(path)
    names = {heading: column for column, heading in HEADINGS.items()}
    text = {"iso3": str, "rate_year": str}
    if path.suffix == ".xlsx":
        form = pd.read_excel(path, sheet_name="Rates", dtype={HEADINGS[column]: kind for column, kind in text.items()})
    else:
        headings = set(pd.read_csv(path, nrows=0).columns)
        form = pd.read_csv(path, keep_default_na=False, na_values=[""],
                           dtype={(HEADINGS[column] if HEADINGS[column] in headings else column): kind
                                  for column, kind in text.items()})
    form = form.rename(columns=names)
    form = form.drop(columns=[column for column in form.columns if str(column).startswith("Unnamed:")])
    for column in ("source", "notes"):
        if column not in form.columns:
            form[column] = pd.NA
    missing = sorted(set(FORM_COLUMNS) - set(form.columns))
    if missing:
        raise ValueError(f"{path} lacks the form's columns {missing}")
    form = form[[*FORM_COLUMNS, *(column for column in form.columns if column not in FORM_COLUMNS)]]
    kept = form["source"].ne(EXAMPLE_SOURCE) & form[list(FORM_COLUMNS)].notna().any(axis=1)
    form = form[kept].reset_index(drop=True)
    numbers = [*RATE_COLUMNS, LAND_COLUMN, "latitude", "longitude"]
    form[numbers] = form[numbers].apply(pd.to_numeric, errors="raise")
    return form


def real_rates(form: pd.DataFrame, currency: str = "USD") -> pd.DataFrame:
    """The form with its rates (RATE_COLUMNS, % a year) turned from nominal into real with the Fisher
    equation, (1 + nominal) / (1 + inflation) - 1, at the expected inflation of the rates' currency
    (EXPECTED_INFLATION), for nominal rates such as those of CCG's FinCoRE tool, which builds them on
    the 10-year US Treasury yield. Rates after tax stay after tax: the model leaves out taxes, as
    IRENA's levelised costs do with their real after-tax rates. Blank rates stay blank."""
    code = currency.strip().upper()
    if code not in EXPECTED_INFLATION:
        raise ValueError(f"no expected inflation for {currency!r}: add it to currency.expected_inflation "
                         "in inputs/parameters.yaml")
    columns = list(RATE_COLUMNS)
    real = form.copy()
    real[columns] = 100.0 * ((1.0 + form[columns].astype(float) / 100.0) / (1.0 + EXPECTED_INFLATION[code]) - 1.0)
    return real


# ---------------------------------------------------------------------------------------------
# A filled form as finance tables and land rents
# ---------------------------------------------------------------------------------------------

# The form's wind rate for each kind of plant: onshore wind is the land plants' `wind` and
# offshore wind the sea plants'
WIND_COLUMNS = {"land": "onshore_wind_pct", "sea": "offshore_wind_pct"}
# A region none of whose countries has a rate in the form takes Ameli et al.'s current rate for
# low-carbon investment there, the series that, like a form, gives current rates
FALLBACK_COLUMN = "ameli_lowcarbon_pct"
# km2 in each unit of area a rent may be paid per
KM2_PER_AREA_UNIT = {"sqkm": 1.0, "sq km": 1.0, "km2": 1.0, "km²": 1.0, "square kilometre": 1.0, "square kilometer": 1.0,
                     "hectare": 0.01, "ha": 0.01, "acre": 0.0040468564224}
RENT_UNIT_PATTERN = re.compile(r"^\s*(?P<currency>[A-Za-z]{3})\s*(?P<year>\d{4})?\s+per\s+(?P<area>.+?)\s+(?:a|per)\s+year\s*$",
                               re.IGNORECASE)
# The site-cost table's column for the rent, in its currency (2020 dollars) per km2 a year
RENT_COLUMN = "land_cost_usd_per_km2_year"
SEA_CELLS_CSV = SITE_COSTS_DIR / "site_costs_sea_20pct.csv"


def finance_table_paths(name: str) -> dict[str, Path]:
    """The tables a filled form becomes (write_tables), by kind: the finance table by country of
    the land plants, the finance table by cell of the sea plants (gitignored, as other tables by
    cell) and the land rents by country."""
    return {"land": FINANCE_DIR / f"{name}_wacc_by_country.csv", "sea": FINANCE_DIR / f"{name}_wacc_sea_cells.csv",
            "rents": FINANCE_DIR / f"{name}_land_rent_by_country.csv"}


def country_rows(form: pd.DataFrame, codes, *, drop=()) -> pd.DataFrame:
    """The form's rows of whole countries, indexed by iso3, without the codes in drop (parts of a
    country whose own row the form also gives, such as an emirate). Rows for a region or a site
    are refused, since they need the regions' boundaries and a rule for the cells near a site; so
    are codes that are not a country or territory of codes and countries given twice."""
    rows = form[~form["iso3"].isin(set(drop))]
    local = rows[rows[["region", "latitude", "longitude"]].notna().any(axis=1)]
    if len(local):
        raise NotImplementedError(f"Rows for regions or sites ({sorted(set(local['iso3']))}) need the regions' boundaries "
                                  "and a rule for the cells near a site")
    unknown = sorted(set(rows["iso3"]) - set(codes))
    if unknown:
        raise ValueError(f"Codes that are not a country or territory of the map: {unknown}; drop them if another row "
                         "covers them")
    twice = sorted(set(rows.loc[rows["iso3"].duplicated(), "iso3"]))
    if twice:
        raise ValueError(f"Countries given twice: {twice}")
    return rows.set_index("iso3")


def finance_table(form: pd.DataFrame, reference: pd.DataFrame, *, site: str = "land", drop=()) -> pd.DataFrame:
    """A finance table by country (inputs/README.md, finance) for the land or the sea plants (site)
    from a filled form of real rates (real_rates turns nominal ones), with a row for each
    technology of every code of reference (reference_rates, which gives each code its region).

    Each technology of a group (TECHNOLOGY_GROUPS; the site's wind from WIND_COLUMNS) takes the
    country's rate for the group, or else its Whole plant rate (all_pct). A country without
    either takes the median of the group's rates of the form's countries in its region
    (ameli_region), or, where none of them has one, Ameli et al.'s current rate of the region
    (FALLBACK_COLUMN); Antarctica, which has no region, takes the group's highest rate. The
    penalty components, and any technology the table does not name, take the row "all": the
    country's all_pct, or else the mean of its group rates; they are never built, so their rate
    does not change the results. Columns: iso3, country, tech, interest_rate (a fraction),
    rate_group (the form's column), rate_basis, ameli_region and sovereign_iso3."""
    if site not in WIND_COLUMNS:
        raise ValueError(f"site must be one of {sorted(WIND_COLUMNS)}")
    rows = country_rows(form, reference["iso3"], drop=drop)
    groups = [group for group in TECHNOLOGY_GROUPS if group not in WIND_COLUMNS.values() or group == WIND_COLUMNS[site]]
    codes = reference.set_index("iso3")
    region = codes["ameli_region"].replace("", np.nan)
    rates, basis = pd.DataFrame(index=codes.index), pd.DataFrame(index=codes.index)
    for group in groups:
        own = rows[group].fillna(rows[ALL_COLUMN]).astype(float)
        stated = pd.Series(np.where(rows[group].notna(), "form", "form, Whole plant"), index=rows.index)
        regional = own.dropna().groupby(region.reindex(own.dropna().index)).median()
        rate = own.reindex(codes.index)
        kind = stated.where(own.notna()).reindex(codes.index)
        for value, label in ((region.map(regional), "median of the region's countries in the form"),
                             (codes[FALLBACK_COLUMN].where(region.notna()), "Ameli et al.'s current rate of the region")):
            fill = rate.isna() & value.notna()
            rate, kind = rate.where(~fill, value), kind.where(~fill, label)
        highest = rate.isna()
        rates[group], basis[group] = rate.where(~highest, rate.max()), kind.where(~highest, "highest rate (no region)")
    whole = rows[ALL_COLUMN].astype(float).reindex(codes.index)
    rates[ALL_COLUMN] = whole.fillna(rates[groups].mean(axis=1))
    basis[ALL_COLUMN] = np.where(whole.notna(), "form, Whole plant", "mean of the country's group rates")
    techs = [(group, "wind" if group in WIND_COLUMNS.values() else tech) for group in groups for tech in TECHNOLOGY_GROUPS[group]]
    techs.append((ALL_COLUMN, "all"))
    table = pd.DataFrame([{"iso3": iso3, "country": codes.at[iso3, "country"], "tech": tech,
                           "interest_rate": rates.at[iso3, group] / 100.0, "rate_group": group,
                           "rate_basis": basis.at[iso3, group], "ameli_region": codes.at[iso3, "ameli_region"],
                           "sovereign_iso3": codes.at[iso3, "sovereign_iso3"]}
                          for iso3 in codes.index for group, tech in techs])
    if table["interest_rate"].isna().any() or not table["interest_rate"].between(0.0, 1.0, inclusive="left").all():
        raise ValueError("Every rate of a finance table is a fraction in [0, 1)")
    return table


def rent_per_km2_eur2020(rent: float, unit, year) -> float:
    """A rent of the form in 2020 euros per km2 a year: its unit gives the currency, price year
    and area (for example "USD2025 per sqkm per year" or "EUR2024 per hectare a year"); a blank
    unit means LAND_DEFAULT_UNIT in money of the row's year. Rents per MW are not read yet."""
    text = LAND_DEFAULT_UNIT if pd.isna(unit) or not str(unit).strip() else str(unit)
    match = RENT_UNIT_PATTERN.match(text)
    if match is None:
        raise ValueError(f"Unit of the land rent not understood: {text!r}; for example 'EUR2024 per hectare a year'")
    area = match["area"].strip()
    if area.lower() not in KM2_PER_AREA_UNIT:
        raise NotImplementedError(f"Rents per {area!r} are not read yet: give them per area "
                                  f"({', '.join(sorted(KM2_PER_AREA_UNIT))})")
    price_year = int(match["year"]) if match["year"] else int(str(year))
    return float(rent) / KM2_PER_AREA_UNIT[area.lower()] * eur2020_per(match["currency"], price_year)


def land_rents(form: pd.DataFrame, reference: pd.DataFrame, *, drop=(), repeated_rents_are_fills: bool = False) -> pd.DataFrame:
    """Each country's land rent from a filled form, with a row for every code of reference: the
    rent as sent (land_rent, land_rent_unit), in 2020 euros per km2 a year by the model's currency
    rule (rent_eur2020_per_km2_year; model.parameters.eur2020_per), in the site-cost table's 2020
    dollars per km2 a year (RENT_COLUMN), at the 2020 rate at which the model turns them back into
    euros, and its basis (rent_basis). A country without a rent pays none. With
    repeated_rents_are_fills, a rent that two or more rows share stands in for countries without
    data, not a country's own value, and pays none until the estimator flags those rows (Luke
    Hatton's draft of 26 November 2026 gives 36 rows the median rent)."""
    rows = country_rows(form, reference["iso3"], drop=drop)
    codes = reference.set_index("iso3")
    sent = rows[[LAND_COLUMN, LAND_UNIT_COLUMN, "rate_year"]].reindex(codes.index)
    eur = pd.Series([0.0 if pd.isna(rent) else rent_per_km2_eur2020(rent, unit, year)
                     for rent, unit, year in sent.itertuples(index=False)], index=codes.index)
    has_rent = sent[LAND_COLUMN].notna()
    repeated = has_rent & sent[LAND_COLUMN].duplicated(keep=False) if repeated_rents_are_fills else has_rent & False
    basis = np.select([repeated, has_rent], ["repeated rent, a fill: none until flagged", "form"], "no rent in the form")
    paid = eur.where(has_rent & ~repeated, 0.0)
    return pd.DataFrame({"iso3": codes.index, "country": codes["country"].to_numpy(),
                         LAND_COLUMN: sent[LAND_COLUMN].to_numpy(), LAND_UNIT_COLUMN: sent[LAND_UNIT_COLUMN].to_numpy(),
                         "rate_year": sent["rate_year"].to_numpy(), "rent_eur2020_per_km2_year": paid.to_numpy(),
                         RENT_COLUMN: (paid / eur2020_per("USD", MODEL_PRICE_YEAR)).to_numpy(), "rent_basis": basis})


def write_tables(form_path: Path, name: str, *, nominal_currency: str | None = None, drop=(),
                 repeated_rents_are_fills: bool = False, sea_cells_csv: Path = SEA_CELLS_CSV) -> dict[str, Path]:
    """The tables of a filled form (finance_table_paths), each with a provenance file beside it:
    the rates made real first where nominal_currency names their currency (real_rates)."""
    from .sea_cells import INTERNATIONAL_WATERS_RATE_QUANTILE, sea_finance_table

    form_path = repo_path(form_path)
    form = read_form(form_path)
    rates = real_rates(form, nominal_currency) if nominal_currency else form
    reference = reference_rates()
    land = finance_table(rates, reference, site="land", drop=drop)
    sea_by_country = finance_table(rates, reference, site="sea", drop=drop)
    cells = pd.read_csv(repo_path(sea_cells_csv), keep_default_na=False, na_values=[""])
    tables = {"land": land, "sea": sea_finance_table(cells, sea_by_country),
              "rents": land_rents(form, reference, drop=drop, repeated_rents_are_fills=repeated_rents_are_fills)}
    paths = finance_table_paths(name)
    command = (f"python -m model.finance_template tables --form {form_path.relative_to(repo_path('.'))} --name {name}"
               + (f" --nominal {nominal_currency}" if nominal_currency else "") + (f" --drop {' '.join(drop)}" if drop else "")
               + (" --repeated-rents-are-fills" if repeated_rents_are_fills else ""))
    inputs = {"form": form_path, **{f"ameli_{series}": path for series, path in FINANCE_TABLES.items()}}
    common = {"written_by": command, "nominal_currency": nominal_currency,
              "expected_inflation": EXPECTED_INFLATION.get(nominal_currency.upper()) if nominal_currency else None,
              "dropped": list(drop), "form_rows": int(len(form)), "rate_years": sorted(set(form["rate_year"].dropna()))}
    for kind, table in tables.items():
        path = repo_path(paths[kind])
        table.to_csv(path, index=False)
        record = {**common, "path": str(path.relative_to(repo_path("."))), "rows": int(len(table)), "sha256": _sha256(path),
                  "inputs": {key: {"path": str(repo_path(source).relative_to(repo_path("."))), "sha256": _sha256(repo_path(source))}
                             for key, source in {**inputs, **({"sea_cells": sea_cells_csv} if kind == "sea" else {})}.items()}}
        if kind == "rents":
            record["countries_by_basis"] = {basis: int(count) for basis, count in table["rent_basis"].value_counts().items()}
            fills = table[table["rent_basis"].str.startswith("repeated")]
            record["fills"] = {"rent_as_sent": sorted({float(rent) for rent in fills[LAND_COLUMN]}), "iso3": fills["iso3"].tolist()}
        else:
            by_country = land if kind == "land" else sea_by_country
            record["site"] = kind
            if kind == "sea":
                rates_by_tech = by_country.groupby("tech", sort=False)["interest_rate"]
                record["international_waters"] = {
                    "quantile": INTERNATIONAL_WATERS_RATE_QUANTILE,
                    "rates": {tech: float(rate) for tech, rate in rates_by_tech.quantile(INTERNATIONAL_WATERS_RATE_QUANTILE).items()}}
            record["countries_by_basis"] = {basis: int(count) for basis, count
                                            in by_country.loc[by_country["tech"] == "solar", "rate_basis"].value_counts().items()}
        path.with_name(path.stem + "_provenance.json").write_text(json.dumps(record, indent=2, default=str) + "\n")
    return paths


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command")
    commands.add_parser("form", help="write the form to send (the default)")
    tables = commands.add_parser("tables", help="turn a filled form into finance tables and land rents")
    tables.add_argument("--form", type=Path, required=True, help="the filled form: the workbook or a CSV of it")
    tables.add_argument("--name", required=True, help="the tables' name, such as hatton2026")
    tables.add_argument("--nominal", metavar="CURRENCY", help="the rates are nominal in this currency: make them real first")
    tables.add_argument("--drop", nargs="*", default=[], metavar="ISO3", help="rows to leave out, such as parts of a country "
                        "whose own row the form gives")
    tables.add_argument("--repeated-rents-are-fills", action="store_true",
                        help="a rent that two or more rows share is a fill and pays none")
    tables.add_argument("--sea-cells", type=Path, default=SEA_CELLS_CSV, help="the sea cells and their zones (eez_iso3)")
    args = parser.parse_args(argv)
    if args.command == "tables":
        paths = write_tables(args.form, args.name, nominal_currency=args.nominal, drop=tuple(args.drop),
                             repeated_rents_are_fills=args.repeated_rents_are_fills, sea_cells_csv=args.sea_cells)
        print("wrote " + ", ".join(str(path.relative_to(repo_path("."))) for path in paths.values()))
        return 0
    cells = cell_countries()
    site = results.load_surface(SITE_RUN)
    land = cells["iso3"].reindex(pd.MultiIndex.from_frame(site[["latitude", "longitude"]]))
    if land.isna().any():
        raise ValueError(f"{int(land.isna().sum())} land cells of {SITE_RUN} without a country in {CELL_COUNTRIES_CSV}")
    zones = results.depth_classes(SEA_RUN)["eez_iso3"]
    countries = country_table(pd.Series(land.to_numpy()), zones, lowest_cost_supply(site, cells), reference_rates())
    land_plants, sea_plants = results.supply_curve(site), results.supply_curve(results.load_surface(SEA_RUN))
    lowest = lowest_cost_plants(site)
    technologies = technology_table(land_plants, lowest, sea_plants, technology.load_tech_inputs(DEFAULT_TECH_YAML))
    write_workbook(countries, technologies, FORM_XLSX, plants={"land": len(site), "sea": len(zones), "land_plants": len(land_plants),
                                                               "lowest_plants": len(lowest), "sea_plants": len(sea_plants)})
    manifests = {run: str(results.load_surface(run)["manifest_sha256"].iloc[0]) for run in (SITE_RUN, SEA_RUN)}
    inputs = {"cell_countries": CELL_COUNTRIES_CSV, **{f"ameli_{series}": path for series, path in FINANCE_TABLES.items()}}
    provenance = {
        "written_by": "python -m model.finance_template", "path": str(FORM_XLSX.relative_to(repo_path("."))),
        "sha256": _sha256(FORM_XLSX),
        "inputs": {name: {"path": str(Path(source).relative_to(repo_path("."))), "sha256": _sha256(repo_path(source))}
                   for name, source in inputs.items()},
        "run_manifests": manifests, "supply_mt_per_year": SUPPLY_MT_PER_YEAR,
        "technology_groups": {group: list(techs) for group, techs in TECHNOLOGY_GROUPS.items()},
        "countries": {"rows": int(len(countries)), "with_lowest_cost_supply": int((countries["site_lowest_cost_supply_mt"] > 0).sum()),
                      "first": countries["iso3"].head(5).tolist()},
        "technologies": technologies.round(1).to_dict(orient="records"),
    }
    PROVENANCE_JSON.write_text(json.dumps(provenance, indent=2) + "\n")
    print(f"wrote {FORM_XLSX.relative_to(repo_path('.'))} and {PROVENANCE_JSON.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
