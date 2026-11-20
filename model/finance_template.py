"""The form for rates of the cost of capital by place and technology, for whoever estimates them.

The plant model takes an interest rate for each technology in each country (a finance table by
country, inputs/README.md); Ameli et al.'s (2021) series give one rate per region for every
technology. This form asks for rates by group of technologies (TECHNOLOGY_GROUPS) at the level of
the estimator's data: a country, a region within a country, or a site (LOCATION_COLUMNS). Each row
gives a place, a rate in % a year for each group and one for the whole plant, and the rates' year,
source and notes (FORM_COLUMNS); three example rows (EXAMPLES) show one place of each kind.

    python -m model.finance_template

writes inputs/finance/wacc_by_country_and_technology_form.csv (the columns and the examples), with a
provenance file beside it, and the form as a workbook to send (FORM_XLSX): a sheet that says what to
fill, a sheet of the technologies (what each group covers in the plant, its lifetime in the model
and its share of the plants' cost; technology_table), the sheet of rates, and a sheet of the
countries whose rates the runs use (country_table). A land cell takes the rate of its country or
territory (inputs/cells/cell_countries.csv), and a sea plant that of the sovereign country of the
exclusive economic zone that holds its cell (eez_iso3; international waters take the highest rate
of the table). The countries come in the order of their potential among the lowest-cost
2,000 Mt/yr of `site` (SITE_RUN), so that the rates that matter most come first, with their land
and sea cells and their region and rates in Ameli et al.'s two series (REFERENCE_COLUMNS).

read_form reads a filled form back from either file, without the examples. A filled form becomes a
finance table by country for the land plants (onshore wind as their `wind`) and one by cell for the
sea plants (offshore wind as their `wind`; the sea plants have no PV), with all_pct for every
technology whose group is left blank and for the model's penalty components (PENALTY_COMPONENTS).
Rates for regions or sites also need the regions' boundaries and a rule for the cells near a site.
"""
from __future__ import annotations

import argparse
from collections.abc import Mapping
from pathlib import Path

import pandas as pd

from . import results, technology
from .config import DEFAULT_TECH_YAML, FINANCE_DIR, repo_path
from .countries import CELL_COUNTRIES_CSV, FINANCE_TABLES, _sha256, _write, cell_countries

FORM_CSV = FINANCE_DIR / "wacc_by_country_and_technology_form.csv"
FORM_XLSX = FORM_CSV.with_suffix(".xlsx")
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
RATE_COLUMNS = (*TECHNOLOGY_GROUPS, ALL_COLUMN)
# Where a row's rates apply: a country (iso3 and country), a region within it (region: its name or
# its ISO 3166-2 code) or a site (latitude and longitude, in decimal degrees)
LOCATION_COLUMNS = ("iso3", "country", "region", "latitude", "longitude")
FORM_COLUMNS = (*LOCATION_COLUMNS, *RATE_COLUMNS, "rate_year", "source", "notes")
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
    ALL_COLUMN: ("Whole plant", "One rate for every technology, where you have no split by technology; it also stands "
                                "for any technology left blank"),
}
# The workbook's column headings
HEADINGS = {
    "iso3": "ISO3", "country": "Country or territory", "region": "Region within the country",
    "latitude": "Latitude (°)", "longitude": "Longitude (°)",
    **{column: f"{name} (% a year)" for column, (name, _) in TECHNOLOGY_NAMES.items()},
    "rate_year": "Year of the rates", "source": "Source", "notes": "Notes",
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
     "battery_pct": 6.5, "hydrogen_pct": 8.0, "ammonia_pct": 7.0, ALL_COLUMN: 6.5, "rate_year": "2024",
     "notes": "A whole country: Region and the coordinates left blank"},
    {"iso3": "AUS", "country": "Australia", "region": "Western Australia", "solar_pct": 5.0, "onshore_wind_pct": 5.5,
     ALL_COLUMN: 6.0, "rate_year": "2024",
     "notes": "A region within the country: its name, or its ISO 3166-2 code (AU-WA)"},
    {"iso3": "CHL", "country": "Chile", "latitude": -23.65, "longitude": -70.40, "solar_pct": 6.0, ALL_COLUMN: 7.0,
     "rate_year": "2024", "notes": "A site, such as a project: its latitude and longitude in decimal degrees, "
                                   "negative south of the equator and west of Greenwich"},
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
        ("title", "Cost of capital for green ammonia plants, by place and technology"),
        ("heading", "What this form is for"),
        ("text", "The green-lory model sizes an islanded green ammonia plant in every one-degree cell on land and at sea: "
                 "wind turbines, solar panels, a battery, electrolysers, hydrogen storage, and an ammonia synthesis loop "
                 "with its tank. It annualises the capital cost of each technology at a cost of capital. We ask for that "
                 "rate for each technology, by country or, where your data allow, by region within a country or by site."),
        ("heading", "What to fill in"),
        ("text", "In the sheet Rates, one row for each place you have rates for, with a real (inflation-free), pre-tax "
                 "weighted average cost of capital (WACC), in % a year, for each technology. Type 6.5 for 6.5 %. Leave a "
                 "cell blank where you have no estimate. The sheet Technologies says what each column covers in the "
                 "plant, its lifetime in the model and its share of the plants' cost, so that you can see which rates "
                 "matter most."),
        ("text", "If you have one rate for a place and no split by technology, fill Whole plant only. Whole plant also "
                 "stands for any technology you leave blank. In Source and Notes, say where the rates come from (for "
                 "example a database or a set of financed projects) and anything we should know about them."),
        ("heading", "Where each rate applies"),
        ("text", "Give the place of each row at the level of your data: a whole country, by its three-letter ISO code and "
                 "its name, with Region and the coordinates left blank; a region within a country, such as a state or "
                 "province, by its name or its ISO 3166-2 code (for example AU-WA for Western Australia); or a site, such "
                 "as a project, by its latitude and longitude in decimal degrees, negative south of the equator and west "
                 "of Greenwich. Rows 2 to 4 of the sheet Rates show one of each: please replace or delete them. If your "
                 "regions are not administrative ones, please send their boundaries (for example as a shapefile) and "
                 "name each region in Region."),
        ("heading", "The basis of the rates"),
        ("text", "Real and pre-tax, because the model works in constant 2020 euros without taxes. If your rates are nominal "
                 "or after tax, fill them as they are and say so in Notes. In Year of the rates, give the year they apply "
                 "to: for example 2024 for projects financed now, or 2050 for a projection. If you have both, please send "
                 "two copies of the form."),
        ("heading", "Which countries matter most"),
        ("text", f"The sheet Countries lists the {len(countries)} countries and territories with cells on land or at sea, "
                 f"ordered by their potential among the 2,000 Mt a year of ammonia that the model's lowest-cost plants "
                 f"can make. The first {first} hold all of that potential, so their rates matter most; a line under them "
                 f"marks where they end. The sheet also gives each country's land and sea cells, of the "
                 f"{plants['land']:,} land and {plants['sea']:,} sea cells (the other sea cells lie in international "
                 "waters), its world region and rates in the reduced and low-carbon series of Ameli et al. (2021), and "
                 "the sovereign country whose rate applies at sea."),
        ("heading", "How we fill gaps"),
        ("text", "A technology left blank takes the row's Whole plant rate. Where a country has rates for some of its "
                 "regions or sites, the rest of the country takes the country's own rate. A country with no rate takes "
                 "your rates for the same technology in its world region (as Ameli et al. (2021) group countries; sheet "
                 "Countries), or else Ameli et al.'s rate for that region. A plant at sea takes the rate of the country "
                 "whose exclusive economic zone holds it, and a plant in international waters the highest rate."),
        ("heading", "Colours"),
        ("text", "In the sheet Rates, the yellow cells are to fill in, and the three grey rows in italics are the "
                 "examples. The sheets Technologies and Countries are for reference."),
    ]


def write_workbook(countries: pd.DataFrame, technologies: pd.DataFrame, path: Path, *, plants: Mapping[str, int]) -> None:
    """The form as a workbook: sheets Read me (what to fill), Technologies (technologies), Rates (the
    examples in grey, then EMPTY_ROWS rows to fill in yellow) and Countries (countries, for
    reference); plants gives the numbers of cells and plants for the text."""
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
    from openpyxl.utils import get_column_letter
    from openpyxl.worksheet.datavalidation import DataValidation

    def fill(colour):
        return PatternFill("solid", start_color=colour, end_color=colour)

    def headings(sheet, columns, colour, height):
        for index, column in enumerate(columns, start=1):
            cell = sheet.cell(row=1, column=index, value=HEADINGS[column])
            cell.font, cell.fill, cell.alignment = bold, colour, Alignment(wrap_text=True, vertical="center")
        sheet.row_dimensions[1].height = height

    font, bold, italic = (Font(name="Arial", size=10, **style) for style in ({}, {"bold": True}, {"italic": True}))
    wrap, top = Alignment(wrap_text=True, vertical="top"), Alignment(vertical="top")
    to_fill, to_fill_head, given, given_head = fill("FFF2CC"), fill("FFE699"), fill("F2F2F2"), fill("D9D9D9")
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
        cell.font, cell.fill, cell.alignment = bold, given_head, wrap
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
    headings(rates, FORM_COLUMNS, to_fill_head, 42)
    widths = {"iso3": 7, "country": 20, "region": 22, "latitude": 10, "longitude": 10, "rate_year": 10, "source": 24,
              "notes": 70}
    for column in FORM_COLUMNS:
        rates.column_dimensions[letters[column]].width = widths.get(column, 11)
    examples = example_form()
    last_row = 1 + len(examples) + EMPTY_ROWS
    for number in range(2, last_row + 1):
        example = examples.iloc[number - 2] if number - 2 < len(examples) else None
        for index, column in enumerate(FORM_COLUMNS, start=1):
            value = None if example is None or pd.isna(example[column]) else example[column]
            cell = rates.cell(row=number, column=index, value=value)
            cell.font, cell.fill = (font, to_fill) if example is None else (italic, given)
            if column in formats:
                cell.number_format = formats[column]
    checks = {  # columns: (title, type, bounds, error, prompt)
        RATE_COLUMNS: ("Rate", "decimal", ("0.5", "50"), "Please enter a real, pre-tax rate in % a year between 0.5 and "
                       "50, for example 6.5.", "Real, pre-tax WACC in % a year, for example 6.5"),
        ("iso3",): ("Country", "textLength", ("3",), "Please enter the country's three-letter ISO 3166 code, for "
                    "example AUS.", "Three-letter ISO 3166 code, for example AUS"),
        ("region",): ("Region", None, (), "", "A state, province or other region within the country, by its name or "
                      "its ISO 3166-2 code (for example AU-WA); blank for the whole country"),
        ("latitude",): ("Latitude", "decimal", ("-90", "90"), "Please enter a latitude in decimal degrees, between -90 "
                        "and 90.", "Decimal degrees, negative south of the equator, for example -23.65"),
        ("longitude",): ("Longitude", "decimal", ("-180", "180"), "Please enter a longitude in decimal degrees, "
                         "between -180 and 180.", "Decimal degrees, negative west of Greenwich, for example -70.40"),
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
    headings(table, COUNTRY_COLUMNS, given_head, 54)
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
    """A filled form, from its CSV or its workbook (sheet Rates), with the CSV's columns first
    (FORM_COLUMNS), without the examples and the empty rows; the rates (% a year) and the
    coordinates as numbers, and blank cells as NaN."""
    path = Path(path)
    if path.suffix == ".xlsx":
        names = {heading: column for column, heading in HEADINGS.items()}
        form = pd.read_excel(path, sheet_name="Rates", dtype={HEADINGS["iso3"]: str, HEADINGS["rate_year"]: str})
        form = form.rename(columns=names)
    else:
        form = pd.read_csv(path, keep_default_na=False, na_values=[""], dtype={"iso3": str, "rate_year": str})
    missing = sorted(set(FORM_COLUMNS) - set(form.columns))
    if missing:
        raise ValueError(f"{path} lacks the form's columns {missing}")
    form = form[[*FORM_COLUMNS, *(column for column in form.columns if column not in FORM_COLUMNS)]]
    kept = form["source"].ne(EXAMPLE_SOURCE) & form[list(FORM_COLUMNS)].notna().any(axis=1)
    form = form[kept].reset_index(drop=True)
    numbers = [*RATE_COLUMNS, "latitude", "longitude"]
    form[numbers] = form[numbers].apply(pd.to_numeric, errors="raise")
    return form


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.parse_args(argv)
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
    _write(example_form(), FORM_CSV, {"cell_countries": CELL_COUNTRIES_CSV, **{f"ameli_{series}": path for series, path in FINANCE_TABLES.items()}},
           written_by="python -m model.finance_template", run_manifests=manifests, supply_mt_per_year=SUPPLY_MT_PER_YEAR,
           technology_groups={group: list(techs) for group, techs in TECHNOLOGY_GROUPS.items()},
           countries={"rows": int(len(countries)), "with_lowest_cost_supply": int((countries["site_lowest_cost_supply_mt"] > 0).sum()),
                      "first": countries["iso3"].head(5).tolist()},
           workbook={"path": str(FORM_XLSX.relative_to(repo_path("."))), "sha256": _sha256(FORM_XLSX),
                     "technologies": technologies.round(1).to_dict(orient="records")})
    print(f"wrote {FORM_XLSX.relative_to(repo_path('.'))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
