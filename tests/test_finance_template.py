"""The form for a finance table by country and technology (model/finance_template.py)."""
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


def test_the_form_lists_the_countries_with_cells_the_largest_lowest_cost_supply_first():
    land = pd.Series(["AUS", "AUS", "CHL", "GRL", "GRL", "GRL"])
    sea = pd.Series(["AUS", "DNK", "DNK", None])  # the last cell is in international waters
    supply = pd.Series({"CHL": 120.0, "AUS": 40.0})
    table = form.build_form(land, sea, supply, REFERENCE)
    # Monaco has no cell; Denmark only sea cells; Greenland land cells but no lowest-cost supply
    assert table["iso3"].tolist() == ["CHL", "AUS", "GRL", "DNK"]
    assert table.set_index("iso3").loc[["AUS", "DNK", "GRL"], ["land_cells", "sea_cells"]].to_numpy().tolist() == [
        [2, 1], [0, 2], [3, 0]]
    assert list(table.columns) == [*form.REFERENCE_COLUMNS, *form.FILL_COLUMNS]
    assert (table[list(form.FILL_COLUMNS)] == "").all().all()


def test_a_cell_in_a_country_without_a_rate_stops_the_form():
    with pytest.raises(ValueError, match="FRO"):
        form.build_form(pd.Series(["AUS", "FRO"]), pd.Series([], dtype=object), pd.Series(dtype=float), REFERENCE)
