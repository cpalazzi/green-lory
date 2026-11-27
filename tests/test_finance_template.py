"""The form for rates of the cost of capital by place and technology (model/finance_template.py)."""
import pandas as pd
import pytest

from model import finance_template as form
from model import technology
from model.config import DEFAULT_TECH_YAML

REFERENCE = pd.DataFrame({
    "iso3": ["AUS", "CHL", "DNK", "GRL", "MCO"],
    "country": ["Australia", "Chile", "Denmark", "Greenland", "Monaco"],
    "sovereign_iso3": ["AUS", "CHL", "DNK", "DNK", "MCO"],
    "ameli_region": ["AUS", "CSA", "WEU", "WEU", "WEU"],
    "ameli_reduced_pct": [5.1, 5.1, 4.0, 4.0, 4.0],
    "ameli_lowcarbon_pct": [6.1, 9.0, 4.2, 4.2, 4.2],
})


def test_the_groups_cover_every_technology_with_a_capital_cost():
    costed = set(technology.costed_technologies(technology.load_tech_inputs(DEFAULT_TECH_YAML)))
    grouped = {tech for techs in form.TECHNOLOGY_GROUPS.values() for tech in techs}
    assert grouped | set(form.PENALTY_COMPONENTS) == costed
    assert not grouped & set(form.PENALTY_COMPONENTS)


def test_the_countries_with_cells_come_the_largest_lowest_cost_supply_first():
    land = pd.Series(["AUS", "AUS", "CHL", "GRL", "GRL", "GRL"])
    sea = pd.Series(["AUS", "DNK", "DNK", None])  # the last cell is in international waters
    supply = pd.Series({"CHL": 120.0, "AUS": 40.0})
    table = form.country_table(land, sea, supply, REFERENCE)
    # Monaco has no cell; Denmark only sea cells; Greenland land cells but no lowest-cost supply
    assert table["iso3"].tolist() == ["CHL", "AUS", "GRL", "DNK"]
    assert table.set_index("iso3").loc[["AUS", "DNK", "GRL"], ["land_cells", "sea_cells"]].to_numpy().tolist() == [
        [2, 1], [0, 2], [3, 0]]
    assert list(table.columns) == list(form.COUNTRY_COLUMNS)


def test_a_cell_in_a_country_without_a_rate_stops_the_table():
    with pytest.raises(ValueError, match="FRO"):
        form.country_table(pd.Series(["AUS", "FRO"]), pd.Series([], dtype=object), pd.Series(dtype=float), REFERENCE)


def test_the_examples_show_a_country_a_region_and_a_site():
    examples = form.example_form()
    assert list(examples.columns) == list(form.FORM_COLUMNS)
    assert (examples["source"] == form.EXAMPLE_SOURCE).all()
    places = examples[["region", "latitude", "longitude"]].notna().to_numpy().tolist()
    assert places == [[False, False, False], [True, False, False], [False, True, True]]


def _plants(**costs):
    """Plants with the cost columns of a surface: each group's cost per tonne and the plant cost."""
    frame = pd.DataFrame({column: [0.0, 0.0] for columns in form.SHARE_COLUMNS.values() for column in columns})
    for column, values in costs.items():
        frame[column] = values
    frame["lcoa_plant_eur_per_t"] = frame[sorted(set(frame.columns))].sum(axis=1)
    return frame


def test_the_technologies_give_each_rate_its_share_of_the_plant_cost_and_its_lifetimes():
    land = _plants(lcoa_tech_solar_eur_per_t=[60.0, 0.0], lcoa_tech_wind_eur_per_t=[0.0, 40.0],
                   lcoa_tech_electrolyser_eur_per_t=[40.0, 60.0])
    sea = _plants(lcoa_tech_wind_eur_per_t=[50.0, 50.0], lcoa_tech_ammonia_synthesis_eur_per_t=[50.0, 50.0])
    techs = technology.load_tech_inputs(DEFAULT_TECH_YAML)
    table = form.technology_table(land, land.iloc[:1], sea, techs).set_index("column")
    assert list(table.index) == list(form.RATE_COLUMNS)
    assert table.loc["solar_pct", "land_share_pct"] == 30.0 and table.loc["solar_pct", "lowest_cost_share_pct"] == 60.0
    # onshore wind is the land plants' wind and offshore wind the sea plants'
    assert table.loc["onshore_wind_pct", ["land_share_pct", "sea_share_pct"]].tolist() == [20.0, 0.0]
    assert table.loc["offshore_wind_pct", ["land_share_pct", "sea_share_pct"]].tolist() == [0.0, 50.0]
    assert table.loc[form.ALL_COLUMN, ["land_share_pct", "sea_share_pct"]].tolist() == [100.0, 100.0]
    lifetimes = {int(techs[tech]["lifetime_years"]) for tech in form.TECHNOLOGY_GROUPS["hydrogen_pct"]}
    assert table.loc["hydrogen_pct", "lifetime_years"] == f"{min(lifetimes)} to {max(lifetimes)}"


def test_the_workbook_puts_the_place_and_the_rates_first_and_reads_back_what_is_typed_in(tmp_path):
    from openpyxl import load_workbook

    countries = form.country_table(pd.Series(["AUS", "CHL", "GRL"]), pd.Series(["DNK"]), pd.Series({"CHL": 120.0}), REFERENCE)
    plants = _plants(lcoa_tech_solar_eur_per_t=[60.0, 30.0], lcoa_tech_wind_eur_per_t=[40.0, 70.0])
    technologies = form.technology_table(plants, plants, plants, technology.load_tech_inputs(DEFAULT_TECH_YAML))
    path = tmp_path / "form.xlsx"
    form.write_workbook(countries, technologies, path, plants={"land": 3, "sea": 1, "land_plants": 2, "lowest_plants": 2, "sea_plants": 2})
    book = load_workbook(path)
    assert book.sheetnames == ["Read me", "Technologies", "Rates", "Countries"]
    rates = book["Rates"]
    assert [cell.value for cell in rates[1]] == [form.HEADINGS[column] for column in form.FORM_COLUMNS]
    # the examples in grey, then empty rows, with the rates checked down to the last
    assert [rates[f"A{row}"].value for row in (2, 3, 4)] == ["AUS", "AUS", "CHL"] and rates["C3"].value == "Western Australia"
    assert rates["A2"].fill.start_color.rgb.endswith("F2F2F2") and rates["A5"].fill.fill_type is None
    last = 1 + len(form.EXAMPLES) + form.EMPTY_ROWS
    assert rates.max_row == last
    assert f"F2:L{last}" in [str(ranges) for check in rates.data_validations.dataValidation for ranges in check.sqref.ranges]
    assert book["Technologies"]["A2"].value == "F"  # the column of solar PV in Rates
    assert [row[0].value for row in book["Countries"].iter_rows(min_row=2)] == countries["iso3"].tolist()
    # neither the examples nor the empty rows come back; a row typed in does, from either file
    assert form.read_form(path).empty
    typed = {"iso3": "AUS", "country": "Australia", "region": "Queensland", "solar_pct": 5.0, "all_pct": 6.0,
             form.LAND_COLUMN: 30.0, form.LAND_UNIT_COLUMN: "AUD2024 per hectare a year", "rate_year": "2024",
             "source": "Projects"}
    for column, value in typed.items():
        rates.cell(row=5, column=form.FORM_COLUMNS.index(column) + 1, value=value)
    book.save(path)
    back = form.read_form(path)
    assert list(back.columns) == list(form.FORM_COLUMNS)
    assert back[list(typed)].to_dict(orient="records") == [typed]
    assert back[["battery_pct", "latitude"]].isna().all().all()
    pd.concat([form.example_form(), back]).to_csv(tmp_path / "form.csv", index=False)
    pd.testing.assert_frame_equal(form.read_form(tmp_path / "form.csv"), back, check_dtype=False)


def test_nominal_rates_become_real_at_the_expected_inflation_of_their_currency():
    nominal = pd.DataFrame([{column: None for column in form.FORM_COLUMNS}])
    nominal.loc[0, ["iso3", "solar_pct", "hydrogen_pct"]] = ["NGA", 13.74, 15.43]
    real = form.real_rates(nominal, "USD")
    inflation = form.EXPECTED_INFLATION["USD"]
    assert real.loc[0, "solar_pct"] == pytest.approx(100.0 * (1.1374 / (1.0 + inflation) - 1.0))
    assert real.loc[0, "hydrogen_pct"] < 15.43 and pd.isna(real.loc[0, "battery_pct"]) and real.loc[0, "iso3"] == "NGA"
    with pytest.raises(ValueError, match="AUD"):
        form.real_rates(nominal, "AUD")


def test_a_csv_with_the_workbooks_headings_and_no_source_or_notes_reads_back(tmp_path):
    # as an estimator may send it: the headings of the sheet Rates, a saved index, no Source or Notes,
    # and columns of their own after the form's
    row = {"iso3": "NGA", "country": "Nigeria", "solar_pct": 13.74, "hydrogen_pct": 15.43, form.LAND_COLUMN: 62100.0,
           form.LAND_UNIT_COLUMN: "USD2025 per sqkm per year", "rate_year": "2026"}
    sent = pd.DataFrame([{**{form.HEADINGS[column]: row.get(column) for column in form.FORM_COLUMNS
                             if column not in ("source", "notes")}, "Risk free rate": 4.0}])
    sent.to_csv(tmp_path / "sent.csv")  # with the index, whose column has no heading
    back = form.read_form(tmp_path / "sent.csv")
    assert list(back.columns) == [*form.FORM_COLUMNS, "Risk free rate"]
    assert back[list(row)].to_dict(orient="records") == [row]
    assert back[["source", "notes", "battery_pct"]].isna().all().all()


# --- a filled form as finance tables and land rents --------------------------------------------

REGIONS = pd.DataFrame({
    "iso3": ["CHL", "PER", "BOL", "AUS", "ATA"],
    "country": ["Chile", "Peru", "Bolivia", "Australia", "Antarctica"],
    "sovereign_iso3": ["CHL", "PER", "BOL", "AUS", "ATA"],
    "ameli_region": ["CSA", "CSA", "CSA", "AUS", None],
    "ameli_reduced_pct": [5.1, 5.1, 5.1, 5.1, 5.1],
    "ameli_lowcarbon_pct": [9.2, 9.2, 9.2, 6.1, 11.8],
})


def _filled(*rows):
    frame = pd.DataFrame([{**{column: None for column in form.FORM_COLUMNS}, **row} for row in rows], columns=list(form.FORM_COLUMNS))
    numbers = [*form.RATE_COLUMNS, form.LAND_COLUMN, "latitude", "longitude"]
    frame[numbers] = frame[numbers].astype(float)
    return frame


CHILE = {"iso3": "CHL", "solar_pct": 5.0, "onshore_wind_pct": 6.0, "offshore_wind_pct": 7.0, "battery_pct": 8.0,
         "hydrogen_pct": 9.0, "ammonia_pct": 10.0}
PERU = {"iso3": "PER", "solar_pct": 7.0, "all_pct": 8.0}


def _rates(table, iso3):
    return table[table["iso3"] == iso3].set_index("tech")["interest_rate"].mul(100).round(6).to_dict()


def test_each_technology_takes_its_groups_rate_and_the_gaps_are_filled_by_region():
    land = form.finance_table(_filled(CHILE, PERU), REGIONS, site="land")
    assert len(land) == len(REGIONS) * 14 and set(land["tech"]) == {"all", *(t for techs in form.TECHNOLOGY_GROUPS.values() for t in techs)}
    chile, peru, bolivia = _rates(land, "CHL"), _rates(land, "PER"), _rates(land, "BOL")
    assert (chile["solar_tracking"], chile["wind"], chile["battery_pcs_charge"], chile["hydrogen_fuel_cell"], chile["ammonia"]) == (
        5.0, 6.0, 8.0, 9.0, 10.0)
    assert chile["all"] == pytest.approx((5.0 + 6.0 + 8.0 + 9.0 + 10.0) / 5)  # no Whole plant: the mean of the groups
    assert (peru["solar"], peru["wind"], peru["electrolysis"], peru["all"]) == (7.0, 8.0, 8.0, 8.0)  # blank groups: Whole plant
    # Bolivia: the median of its region's countries in the form
    assert (bolivia["solar"], bolivia["wind"], bolivia["ammonia"]) == (6.0, 7.0, 9.0)
    # Australia's region has no country in the form: Ameli et al.'s current rate; Antarctica the highest
    assert set(_rates(land, "AUS").values()) == {6.1}
    assert (_rates(land, "ATA")["solar"], _rates(land, "ATA")["ammonia"]) == (7.0, 10.0)
    basis = land[land["tech"] == "solar"].set_index("iso3")["rate_basis"]
    assert basis.to_dict() == {"CHL": "form", "PER": "form", "BOL": "median of the region's countries in the form",
                               "AUS": "Ameli et al.'s current rate of the region", "ATA": "highest rate (no region)"}
    # the sea plants' wind takes the offshore rate
    sea = form.finance_table(_filled(CHILE, PERU), REGIONS, site="sea")
    assert (_rates(sea, "CHL")["wind"], _rates(sea, "PER")["wind"], _rates(sea, "BOL")["wind"]) == (7.0, 8.0, 7.5)


def test_a_finance_table_from_the_form_gives_every_technology_a_rate(tmp_path):
    path = tmp_path / "rates_by_country.csv"
    form.finance_table(_filled(CHILE, PERU), REGIONS).to_csv(path, index=False)
    table, key = technology.load_finance_table(path)
    costed = set(technology.costed_technologies(technology.load_tech_inputs(DEFAULT_TECH_YAML)))
    named = set(table["tech"]) - {"all"}
    assert key == "country" and named == costed - set(form.PENALTY_COMPONENTS)


def test_rows_for_parts_of_a_country_are_dropped_and_others_refused():
    rows = _filled(CHILE, {**PERU, "iso3": "LIM"})
    with pytest.raises(ValueError, match="LIM"):
        form.finance_table(rows, REGIONS)
    assert set(form.finance_table(rows, REGIONS, drop=("LIM",))["rate_basis"]) >= {"form"}
    with pytest.raises(ValueError, match="twice"):
        form.finance_table(_filled(CHILE, CHILE), REGIONS)
    with pytest.raises(NotImplementedError, match="boundaries"):
        form.finance_table(_filled(CHILE, {**PERU, "region": "Arequipa"}), REGIONS)


def test_a_rent_is_read_in_its_currency_year_and_area():
    from model.parameters import eur2020_per

    assert form.rent_per_km2_eur2020(100.0, "EUR2020 per hectare a year", "2026") == pytest.approx(10_000.0)
    assert form.rent_per_km2_eur2020(1_000.0, "USD2025 per sqkm per year", "2026") == pytest.approx(1_000.0 * eur2020_per("USD", 2025))
    assert form.rent_per_km2_eur2020(10.0, "EUR2020 per acre a year", "2026") == pytest.approx(10.0 * 247.105381)
    # a blank unit: euros per hectare a year of the row's year
    assert form.rent_per_km2_eur2020(30.0, None, "2018") == pytest.approx(3_000.0 * eur2020_per("EUR", 2018))
    with pytest.raises(NotImplementedError, match="MW"):
        form.rent_per_km2_eur2020(500.0, "USD2024 per MW of wind a year", "2024")
    with pytest.raises(ValueError, match="not understood"):
        form.rent_per_km2_eur2020(500.0, "USD per hectare", "2024")


def test_land_rents_are_in_the_site_cost_tables_dollars_and_repeated_rents_are_fills():
    from model.parameters import eur2020_per

    unit = {form.LAND_UNIT_COLUMN: "USD2025 per sqkm per year", "rate_year": "2026"}
    rows = _filled({**CHILE, form.LAND_COLUMN: 19_804.0, **unit}, {**PERU, form.LAND_COLUMN: 32_140.0, **unit},
                   {"iso3": "BOL", "solar_pct": 9.0, form.LAND_COLUMN: 32_140.0, **unit})
    rents = form.land_rents(rows, REGIONS, repeated_rents_are_fills=True).set_index("iso3")
    usd2020 = 19_804.0 * eur2020_per("USD", 2025) / eur2020_per("USD", 2020)
    assert rents.loc["CHL", form.RENT_COLUMN] == pytest.approx(usd2020)
    assert rents.loc[["PER", "BOL", "AUS"], form.RENT_COLUMN].tolist() == [0.0, 0.0, 0.0]
    assert rents["rent_basis"].to_dict() == {"CHL": "form", "PER": "repeated rent, a fill: none until flagged",
                                             "BOL": "repeated rent, a fill: none until flagged", "AUS": "no rent in the form",
                                             "ATA": "no rent in the form"}
    assert rents.loc["PER", form.LAND_COLUMN] == 32_140.0  # the value as sent stays in the table
    paid = form.land_rents(rows, REGIONS).set_index("iso3")
    assert paid.loc["PER", form.RENT_COLUMN] == pytest.approx(32_140.0 / 19_804.0 * usd2020)
