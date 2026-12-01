"""model/suppliers.py: green-lory surfaces as supplier tables of the network model."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
import pandas as pd

from model.accounting import HEADLINE_PLANT_SPLIT_KEYS
from model.suppliers import (CAPACITY, COST_COMBINATION, ELECTRICITY_COSTS, check_table_identity, combine_costs, convert,
                             derive_land_share, verify_derivation)
from model import site_costs, suppliers


class SupplierExportTests(unittest.TestCase):
    def setUp(self):
        self.row = {"latitude": -23, "longitude": -69, "country": "Chile",
                    "lcoa_eur_per_t": 180.48, CAPACITY: 2.5e6,
                    "annual_ammonia_production_t": 1e6, "currency": "EUR", "grid_energy_mwh": 0,
                    "is_gridless_feasible": True, "is_full_year_result": True,
                    "preferred_supplier_capacity_column": CAPACITY,
                    **dict.fromkeys(ELECTRICITY_COSTS, 10.)}
        self.reference = pd.DataFrame({"country": ["Chile"], "iso3": ["CHL"]})

    def test_units_and_capacity(self):
        result = convert(pd.DataFrame([self.row]), self.reference).iloc[0]
        self.assertEqual(result.Index, "-23_-69_1000000.0")
        self.assertAlmostEqual(result.LCOA, 180.48 / (1 / 1.1810 * 1.012 * 1.003))  # USD2018, the shared currency rule
        self.assertEqual(result.Max_capacity, 2.5)
        self.assertAlmostEqual(result.Electricity_Cost_Frac, 30/180.48)

    def test_no_capacity_fallback(self):
        self.row.pop(CAPACITY)
        self.row["max_gridless_onshore_ammonia_capacity_t"] = 9e6
        with self.assertRaises(ValueError):
            convert(pd.DataFrame([self.row]), self.reference)

    def test_unknown_country_rejected(self):
        self.row["country"] = "Unknown"
        with self.assertRaises(ValueError):
            convert(pd.DataFrame([self.row]), self.reference)

    def test_explicit_cutoff_excludes_only_subthreshold_unassigned_cells(self):
        unknown = dict(self.row, latitude=0, country=None)
        unknown[CAPACITY] = 999999.
        frame = pd.DataFrame([self.row, unknown])
        self.assertEqual(len(convert(frame, self.reference, minimum_capacity=1)), 1)
        frame.loc[1, CAPACITY] = 1e6
        with self.assertRaisesRegex(ValueError, "unassigned"):
            convert(frame, self.reference, minimum_capacity=1)

    def test_drop_unassigned_removes_nan_country_cells_only(self):
        unknown = dict(self.row, latitude=0, country=None)
        unknown[CAPACITY] = 2e6
        frame = pd.DataFrame([self.row, unknown])
        with self.assertRaisesRegex(ValueError, "unassigned"):
            convert(frame, self.reference, minimum_capacity=1)
        kept = convert(frame, self.reference, minimum_capacity=1, drop_unassigned=True)
        self.assertEqual(len(kept), 1)
        self.assertEqual(kept.iso3.iloc[0], self.reference.iso3.iloc[0])
        frame.loc[1, "country"] = "Unknown"
        with self.assertRaises(ValueError):
            convert(frame, self.reference, minimum_capacity=1, drop_unassigned=True)

    def test_non_gridless_rejected(self):
        self.row["is_gridless_feasible"] = False
        with self.assertRaises(ValueError):
            convert(pd.DataFrame([self.row]), self.reference)



class DerivationTest(unittest.TestCase):
    def test_derivation_must_match_parent_qa_and_output(self):
        prov = {"kind": "post_hoc_land_share_variant", "parent_surface": {"path": "p", "sha256": "abc"}, "multiplier": 0.1,
                "effective_land_competition_fraction": 0.02, "columns_rescaled": ["x"], "lcoa_columns_untouched": True,
                "output": {"path": "o", "sha256": "def"}}
        record = verify_derivation(prov, {"output_sha256": "abc"}, "def")
        self.assertEqual(record["multiplier"], 0.1)
        with self.assertRaises(ValueError):
            verify_derivation(prov, {"output_sha256": "zzz"}, "def")
        with self.assertRaises(ValueError):
            verify_derivation(prov, {"output_sha256": "abc"}, "other")
        with self.assertRaises(ValueError):
            verify_derivation(dict(prov, kind="something"), {"output_sha256": "abc"}, "def")

    def test_a_combination_must_match_its_plant_parents_qa_and_output(self):
        # the plant parent may itself be a variant: its check report is the one the export takes
        prov = {"kind": COST_COMBINATION, "rule": "r", "plant_parent": {"qa": {"output_sha256": "abc"}},
                "water_parent": {"qa": {"output_sha256": "xyz"}}, "columns_from_water_parent": ["water_cost_usd_per_m3"],
                "columns_recomputed": ["lcoa_eur_per_t"], "columns_added": [], "water_pipeline_note": "n",
                "output": {"path": "o", "sha256": "def"}}
        self.assertEqual(verify_derivation(prov, {"output_sha256": "abc"}, "def")["water_parent"]["qa"]["output_sha256"], "xyz")
        with self.assertRaisesRegex(ValueError, "takes its plants from a run"):  # the water parent's report
            verify_derivation(prov, {"output_sha256": "xyz"}, "def")
        with self.assertRaises(ValueError):
            verify_derivation(prov, {"output_sha256": "abc"}, "other")


class LandShareTest(unittest.TestCase):
    def test_capacities_scale_and_costs_stay(self):
        with tempfile.TemporaryDirectory() as directory:
            surface = Path(directory) / "surface.csv"
            pd.DataFrame({"latitude": [-23.0], "longitude": [117.0], "lcoa_eur_per_t": [420.0],
                          "land_constraint": ["after_solve"], CAPACITY: [5e6],
                          "scaled_design_renewable_capacity_scale_factor": [2.0]}).to_csv(surface, index=False)
            provenance = derive_land_share(surface, 0.1, 0.20, Path(directory) / "two_percent")
            derived = pd.read_csv(Path(directory) / "two_percent" / "global_run_results.csv")
            self.assertAlmostEqual(derived[CAPACITY].iloc[0], 5e5)
            self.assertAlmostEqual(derived["scaled_design_renewable_capacity_scale_factor"].iloc[0], 0.2)
            self.assertEqual(derived["lcoa_eur_per_t"].iloc[0], 420.0)
            self.assertAlmostEqual(provenance["effective_land_competition_fraction"], 0.02)
            self.assertEqual(json.loads((Path(directory) / "two_percent" / "provenance.json").read_text())["multiplier"], 0.1)

    def test_a_sea_run_leaves_out_its_protected_water(self):
        with tempfile.TemporaryDirectory() as directory:
            surface, protected = Path(directory) / "surface.csv", Path(directory) / "protected_areas.csv"
            pd.DataFrame({"latitude": [-48.0, 55.0, 10.0], "longitude": [70.0, 2.0, -30.0], "lcoa_eur_per_t": [400.0, 700.0, 900.0],
                          "land_constraint": "after_solve", CAPACITY: [2e6, 4e6, 1e6]}).to_csv(surface, index=False)
            # the third cell is not in the table: none of its sea is protected
            pd.DataFrame({"latitude": [55.0, -48.0], "longitude": [2.0, 70.0], "protected_water_pct": [25.0, 100.0]}).to_csv(protected, index=False)
            provenance = derive_land_share(surface, 5.0, 0.20, Path(directory) / "sea100", protected_areas=protected)
            derived = pd.read_csv(Path(directory) / "sea100" / "global_run_results.csv")
            self.assertEqual(derived[CAPACITY].tolist(), [0.0, 15e6, 5e6])
            self.assertEqual(derived["protected_water_pct"].tolist(), [100.0, 25.0, 0.0])
            self.assertEqual(derived["lcoa_eur_per_t"].tolist(), [400.0, 700.0, 900.0])
            self.assertEqual(provenance["protected_areas"]["cells_with_protected_water"], 2)
            with self.assertRaises(ValueError):  # already applied
                derive_land_share(Path(directory) / "sea100" / "global_run_results.csv", 1.0, 1.0, Path(directory) / "again",
                                  protected_areas=protected)

    def test_only_after_solve_surfaces_rescale(self):
        with tempfile.TemporaryDirectory() as directory:
            surface = Path(directory) / "surface.csv"
            pd.DataFrame({"latitude": [0.0], "longitude": [0.0], "land_constraint": ["in_solve"], CAPACITY: [1e6]}).to_csv(surface, index=False)
            with self.assertRaises(ValueError):
                derive_land_share(surface, 0.1, 0.20, Path(directory) / "out")


class TableIdentityTest(unittest.TestCase):
    manifest = {"scenario": {"id": "gl_run"}, "run_id": "20261030T000000Z-abc"}

    def test_rows_must_carry_the_run_records_ids(self):
        frame = pd.DataFrame({"scenario_id": ["gl_run"] * 2, "run_id": ["20261030T000000Z-abc"] * 2})
        self.assertEqual(check_table_identity(frame, self.manifest), {"scenario_id": "gl_run", "run_id": "20261030T000000Z-abc"})
        frame.loc[1, "run_id"] = "older"
        with self.assertRaisesRegex(ValueError, "column run_id holds .*older.*run record .* says '20261030T000000Z-abc'"):
            check_table_identity(frame, self.manifest)


def write_run(folder, name, frame):
    """A result table with the run record and passed check report of a global run."""
    surface, manifest, qa = (folder / f"{name}_{kind}" for kind in ("surface.csv", "manifest.json", "qa.json"))
    frame.to_csv(surface, index=False)
    manifest.write_text(json.dumps({"scenario": {"id": frame.scenario_id.iloc[0]}, "run_id": frame.run_id.iloc[0],
                                    "execution": {"capacity_rule": "scaled_reference_design"}}))
    qa.write_text(json.dumps({"status": "passed", "output_sha256": suppliers.digest(surface), "manifest_sha256": suppliers.digest(manifest),
                              "stage": "global", "full_year_required": True, "expected_row_count": len(frame), "row_count": len(frame)}))
    return surface, manifest, qa


class SeaSupplierTests(unittest.TestCase):
    def setUp(self):
        base = {"country": None, "lcoa_eur_per_t": 500., CAPACITY: 4e6, "annual_ammonia_production_t": 1e6, "currency": "EUR",
                "grid_energy_mwh": 0, "is_gridless_feasible": True, "is_full_year_result": True,
                "preferred_supplier_capacity_column": CAPACITY, **dict.fromkeys(ELECTRICITY_COSTS, 10.),
                "scenario_id": "sea", "run_id": "r2"}
        self.land = pd.DataFrame([{**base, "latitude": 54, "longitude": -4, "country": "United Kingdom", "lcoa_eur_per_t": 255.,
                                   CAPACITY: 2e6, "scenario_id": "land", "run_id": "r1"}])
        self.sea = pd.DataFrame([{**base, "latitude": lat, "longitude": lon} for lat, lon in [(54, -4), (40, -40), (0, 173)]])
        self.zones = pd.DataFrame({"latitude": [54, 40, 0], "longitude": [-4, -40, 173], "eez_iso3": ["GBR", None, "KIR"]})
        self.reference = pd.DataFrame({"country": ["United Kingdom"], "iso3": ["GBR"]})

    def test_a_sea_plant_is_its_own_supplier_in_its_zone(self):
        table = convert(self.sea, self.reference, sea_zones=self.zones)
        self.assertEqual(list(table.Index), ["54_-4_1000000.0_sea", "40_-40_1000000.0_sea", "0_173_1000000.0_sea"])
        self.assertEqual(list(table.iso3), ["GBR", "XIW", "KIR"])
        self.assertEqual(list(table.country), ["United Kingdom", "International waters", "KIR"])

    def test_columns_stay_those_of_the_network(self):
        # the published code reads Electricity_Cost_Frac as the last column
        land, sea = convert(self.land, self.reference), convert(self.sea, self.reference, sea_zones=self.zones)
        self.assertEqual(list(land.columns), list(sea.columns))
        self.assertEqual(list(sea.columns)[-1], "Electricity_Cost_Frac")

    def _write(self, folder, name, frame):
        return write_run(folder, name, frame)

    def test_export_joins_a_land_and_a_sea_run(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            land, land_manifest, land_qa = self._write(folder, "land", self.land)
            sea, sea_manifest, sea_qa = self._write(folder, "sea", self.sea)
            reference, zones = folder / "reference.csv", folder / "zones.csv"
            self.reference.to_csv(reference, index=False)
            self.zones.to_csv(zones, index=False)
            args = SimpleNamespace(surface=land, qa=land_qa, manifest=land_manifest, country_reference=reference, output=folder / "out",
                                   allow_diagnostic=False, minimum_capacity=1., drop_unassigned=False, sea_surface=sea, sea_qa=sea_qa,
                                   sea_manifest=sea_manifest, sea_zones=zones)
            with contextlib.redirect_stdout(io.StringIO()):
                suppliers.export(args)
            table = pd.read_csv(folder / "out" / suppliers.SUPPLIER_TABLE)
            record = json.loads((folder / "out" / suppliers.SUPPLIER_PROVENANCE).read_text())
        self.assertEqual(list(table.Index), ["54_-4_1000000.0", "54_-4_1000000.0_sea", "40_-40_1000000.0_sea", "0_173_1000000.0_sea"])
        self.assertEqual(record["exported_positive_capacity_rows"], 1)
        self.assertEqual(record["sea"]["exported_positive_capacity_rows"], 3)
        self.assertEqual(record["sea"]["international_waters_rows"], 1)
        self.assertEqual(record["sea"]["run_id"], "r2")
        self.assertIsNone(record["sea"]["derivation"])

    def test_export_takes_a_derived_sea_table(self):
        # a sea run's variant at another share, without its protected water, is exported against
        # its parent's check report, as a derived land table is
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            land, land_manifest, land_qa = self._write(folder, "land", self.land)
            parent, sea_manifest, sea_qa = self._write(folder, "sea", self.sea)
            reference, zones, protected = folder / "reference.csv", folder / "zones.csv", folder / "protected.csv"
            self.reference.to_csv(reference, index=False)
            self.zones.to_csv(zones, index=False)
            self.zones[["latitude", "longitude"]].assign(protected_water_pct=[0.0, 0.0, 100.0]).to_csv(protected, index=False)
            provenance = derive_land_share(parent, 5.0, 0.2, folder / "sea100", protected_areas=protected)
            args = SimpleNamespace(surface=land, qa=land_qa, manifest=land_manifest, country_reference=reference, output=folder / "out",
                                   allow_diagnostic=False, minimum_capacity=1., drop_unassigned=False,
                                   sea_surface=folder / "sea100" / "global_run_results.csv", sea_qa=sea_qa, sea_manifest=sea_manifest,
                                   sea_zones=zones, sea_derived_provenance=None)
            with self.assertRaisesRegex(ValueError, "check report"):  # the derived table is not the one the report checked
                suppliers.export(args)
            args.sea_derived_provenance = folder / "sea100" / "provenance.json"
            with contextlib.redirect_stdout(io.StringIO()):
                suppliers.export(args)
            table = pd.read_csv(folder / "out" / suppliers.SUPPLIER_TABLE)
            record = json.loads((folder / "out" / suppliers.SUPPLIER_PROVENANCE).read_text())
        # the cell at (0, 173) is all protected water: its sea plant has no capacity left
        self.assertEqual(list(table.Index), ["54_-4_1000000.0", "54_-4_1000000.0_sea", "40_-40_1000000.0_sea"])
        self.assertEqual(list(table.Max_capacity), [2.0, 20.0, 20.0])
        self.assertEqual(record["sea"]["derivation"]["multiplier"], 5.0)
        self.assertEqual(record["sea"]["derivation"]["parent_surface"]["sha256"], provenance["parent_surface"]["sha256"])

    def _export_land(self, folder, land, drop_unassigned=True):
        # the land plants alone, relabelled by a cell-country table of three cells: two that a
        # country covers and one that only lies nearest to one
        surface, manifest, qa = self._write(folder, "land", land)
        reference, cells = folder / "reference.csv", folder / "cells.csv"
        pd.DataFrame({"country": ["United Kingdom", "Ireland"], "iso3": ["GBR", "IRL"]}).to_csv(reference, index=False)
        pd.DataFrame({"latitude": [54, 53, 59], "longitude": [-4, -8, -30], "iso3": ["GBR", "IRL", "ISL"],
                      "country": ["United Kingdom", "Ireland", "Iceland"], "assignment": ["overlap", "overlap", "nearest"],
                      "distance_km": [0.0, 0.0, 150.0]}).to_csv(cells, index=False)
        args = SimpleNamespace(surface=surface, qa=qa, manifest=manifest, country_reference=reference, output=folder / "out",
                               allow_diagnostic=False, minimum_capacity=1., drop_unassigned=drop_unassigned, cell_countries=cells)
        with contextlib.redirect_stdout(io.StringIO()):
            suppliers.export(args)
        return (pd.read_csv(folder / "out" / suppliers.SUPPLIER_TABLE),
                json.loads((folder / "out" / suppliers.SUPPLIER_PROVENANCE).read_text()))

    def test_export_relabels_the_land_plants_with_their_covering_country(self):
        # a run labelled before 13 November 2026 takes the covering country of each cell; a cell
        # that no country covers loses its country, and --drop-unassigned its plant
        land = pd.concat([self.land, self.land.assign(latitude=53, longitude=-8), self.land.assign(latitude=59, longitude=-30)],
                         ignore_index=True)
        with tempfile.TemporaryDirectory() as directory:
            table, record = self._export_land(Path(directory), land)
        self.assertEqual(list(table.iso3), ["GBR", "IRL"])
        self.assertEqual(list(table.country), ["United Kingdom", "Ireland"])
        self.assertEqual(record["country_relabel"]["cells_relabelled"], 2)
        self.assertEqual(record["country_relabel"]["cells_relabelled_at_or_above_cutoff"], 2)
        self.assertEqual(record["dropped_unassigned_rows_at_or_above_cutoff"], 1)

    def test_a_run_with_rates_by_country_keeps_its_countries(self):
        # relabelling would separate a plant's rate from the country that chose it
        land = pd.concat([self.land.assign(interest_rate_solar=0.04),
                          self.land.assign(latitude=53, longitude=-8, interest_rate_solar=0.06)], ignore_index=True)
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "rates vary by cell"):
                self._export_land(Path(directory), land)
        # labelled as the cell table labels it, the run passes unchanged
        land.loc[1, "country"] = "Ireland"
        with tempfile.TemporaryDirectory() as directory:
            table, record = self._export_land(Path(directory), land)
        self.assertEqual(list(table.iso3), ["GBR", "IRL"])
        self.assertEqual(record["country_relabel"]["cells_relabelled"], 0)


def result_table(plant_eur_per_t, water_usd_per_m3, capacity, scenario_id, run_id, cells=((54, -4), (53, -8))):
    """A result table whose costs follow model/accounting.py: 1 Mt/yr, 1.5 m3 of water per tonne at
    0.5 EUR per USD; the plant objective splits into build 10 %, technology 50 %, O&M 20 %,
    interest 15 % and 5 % other."""
    production, usage, fx = 1e6, 1.5, 0.5
    plant, water = plant_eur_per_t * production, water_usd_per_m3 * usage * production * fx
    headline = plant + water
    plant_pct = plant / headline * 100
    rows = [{"latitude": lat, "longitude": lon, "country": "United Kingdom", "scenario_id": scenario_id, "run_id": run_id,
             "currency": "EUR", "site_cost_source_currency": "USD", "site_costs_in_headline": True,
             "site_cost_source_to_output_fx": fx, "annual_ammonia_production_t": production,
             "plant_objective_cost_eur_per_year": plant, "lcoa_plant_eur_per_t": plant_eur_per_t,
             "water_cost_usd_per_m3": water_usd_per_m3, "water_usage_m3_per_t_nh3": usage,
             "water_cost_usd_per_t": water_usd_per_m3 * usage, "water_cost_usd_per_year": water_usd_per_m3 * usage * production,
             "water_cost_eur_per_year": water, "water_cost_eur_per_t": water / production,
             "land_cost_eur_per_year": 0.0, "land_cost_eur_per_t": 0.0, "site_cost_eur_per_year": water,
             "total_cost_eur_per_year": headline, "lcoa_eur_per_t": headline / production, "lcoa_gridless_eur_per_t": headline / production,
             "headline_cost_identity_residual_eur_per_year": 0.0, "plant_cost_pct": plant_pct,
             "water_cost_pct": water / headline * 100, "land_cost_pct": 0.0,
             **{key: share * plant_pct / 100 for key, share in zip(HEADLINE_PLANT_SPLIT_KEYS, (10.0, 50.0, 20.0, 15.0))},
             "other_cost_pct": 5.0 * plant_pct / 100, "headline_cost_share_total_pct": 100.0, "headline_cost_share_residual_pct": 0.0,
             "tech_share_wind_pct": 40.0, "capital_cost_share_pct": 70.0, CAPACITY: capacity, "grid_energy_mwh": 0,
             "is_gridless_feasible": True, "is_full_year_result": True, "preferred_supplier_capacity_column": CAPACITY,
             **dict.fromkeys(ELECTRICITY_COSTS, 50.0)} for lat, lon in cells]
    return pd.DataFrame(rows)


class CostCombinationTests(unittest.TestCase):
    """combine: one run's plants with another run's water cost (water alone, construction alone)."""

    def setUp(self):
        # base-like plants at 300 EUR/t with water at 2 USD/m3; site-like plants at 400 EUR/t with water at 10 USD/m3
        self.base = result_table(300.0, 2.0, 2e6, "base", "r1")
        self.site = result_table(400.0, 10.0, 5e6, "site", "r2")

    def test_the_plants_of_one_run_take_the_water_of_another(self):
        combined = combine_costs(self.base, self.site).iloc[0]
        water = 10.0 * 1.5 * 0.5  # 7.5 EUR/t
        self.assertAlmostEqual(combined.water_cost_eur_per_t, water)
        self.assertAlmostEqual(combined.lcoa_eur_per_t, 300.0 + water)
        self.assertAlmostEqual(combined.lcoa_gridless_eur_per_t, 300.0 + water)
        self.assertAlmostEqual(combined.total_cost_eur_per_year, (300.0 + water) * 1e6)
        self.assertEqual(combined.lcoa_plant_eur_per_t, 300.0)
        self.assertEqual(combined[CAPACITY], 2e6)  # the plant's capacity
        self.assertAlmostEqual(combined.water_cost_pct, water / 307.5 * 100)
        self.assertAlmostEqual(combined.plant_cost_pct, 300.0 / 307.5 * 100)
        self.assertAlmostEqual(combined.build_cost_pct, 10.0 * 300.0 / 307.5)
        self.assertAlmostEqual(combined.other_cost_pct, 5.0 * 300.0 / 307.5)
        self.assertAlmostEqual(combined.headline_cost_share_total_pct, 100.0)
        self.assertEqual((combined.tech_share_wind_pct, combined.capital_cost_share_pct), (40.0, 70.0))  # shares of the plant cost
        self.assertEqual((combined.run_id, combined.water_cost_run_id, combined.water_cost_scenario_id), ("r1", "r2", "site"))

    def test_a_run_with_its_own_water_is_unchanged(self):
        again = combine_costs(self.site, self.site)
        for column in self.site.columns:
            if self.site[column].dtype.kind == "f":
                np.testing.assert_allclose(again[column], self.site[column], rtol=1e-12, atol=1e-9, err_msg=column)

    def test_the_two_tables_must_match(self):
        for water, pattern in ((self.site.iloc[::-1], "same cells"),
                               (self.site.assign(water_usage_m3_per_t_nh3=1.62), "water_usage_m3_per_t_nh3"),
                               (self.site.assign(site_costs_in_headline=False), "out of the headline"),
                               (self.site.assign(water_cost_eur_per_t=1.0), "does not follow")):
            with self.subTest(pattern=pattern), self.assertRaisesRegex(ValueError, pattern):
                combine_costs(self.base, water)

    def test_export_takes_a_combined_table_against_its_plant_parents_report(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            base, base_manifest, base_qa = write_run(folder, "base", self.base)
            site, site_manifest, site_qa = write_run(folder, "site", self.site)
            provenance = suppliers.combine_surfaces(SimpleNamespace(
                plant_surface=base, plant_qa=base_qa, plant_manifest=base_manifest, plant_derived_provenance=None,
                water_surface=site, water_qa=site_qa, water_manifest=site_manifest, water_derived_provenance=None,
                allow_diagnostic=False, output_dir=folder / "water_alone"))
            reference = folder / "reference.csv"
            pd.DataFrame({"country": ["United Kingdom"], "iso3": ["GBR"]}).to_csv(reference, index=False)
            args = SimpleNamespace(surface=folder / "water_alone" / "global_run_results.csv", qa=site_qa, manifest=site_manifest,
                                   country_reference=reference, output=folder / "out", allow_diagnostic=False, minimum_capacity=1.,
                                   drop_unassigned=False, derived_provenance=folder / "water_alone" / "provenance.json",
                                   scenario_id_override="water_alone")
            with self.assertRaisesRegex(ValueError, "takes its plants from a run"):  # the water parent's report
                suppliers.export(args)
            args.qa, args.manifest = base_qa, base_manifest
            with contextlib.redirect_stdout(io.StringIO()):
                suppliers.export(args)
            table = pd.read_csv(folder / "out" / suppliers.SUPPLIER_TABLE)
            record = json.loads((folder / "out" / suppliers.SUPPLIER_PROVENANCE).read_text())
            base_sha256 = suppliers.digest(base)
        self.assertEqual(provenance["output"]["rows"], 2)
        np.testing.assert_allclose(table.LCOA, 307.5 / suppliers.EUR2020_PER_USD2018)
        self.assertEqual(list(table.Max_capacity), [2.0, 2.0])
        self.assertEqual(record["derivation"]["kind"], COST_COMBINATION)
        self.assertEqual(record["derivation"]["water_parent"]["run_id"], "r2")
        self.assertEqual(record["derivation"]["plant_parent"]["surface"]["sha256"], base_sha256)
        self.assertEqual((record["scenario_id"], record["parent_scenario_id"]), ("water_alone", "base"))


class WaterAtCostOfCapitalTests(unittest.TestCase):
    """price_water_at_cost_of_capital: each cell's water pipeline at the cell's cost of capital."""

    def setUp(self):
        # a cell that holds its source and one 100 km from it, with no construction factors
        self.flow = 1.5 * site_costs.REFERENCE_AMMONIA_T_PER_YEAR
        self.site_table = pd.DataFrame({
            "latitude": [54.0, 53.0], "longitude": [-4.0, -8.0], "water_source_distance_km": [0.0, 100.0],
            "water_source_cost_usd_per_m3": 2.0, "cold_multiplier": 1.0, "equipment_cost_multiplier": 1.0,
            "installation_multiplier": 1.0, "labour_multiplier": 1.0, "depth_multiplier": 1.0, "slope_multiplier": 1.0})
        prices = site_costs.water_price_usd_per_m3(self.site_table, self.flow)
        self.result = pd.concat([result_table(300.0, price, 2e6, "all", "r4", cells=(cell,))
                                 for price, cell in zip(prices, ((54.0, -4.0), (53.0, -8.0)))], ignore_index=True)

    def test_a_run_at_the_tables_rate_is_unchanged(self):
        again = suppliers.price_water_at_cost_of_capital(self.result.assign(interest_rate_solar=0.05), self.site_table)
        for column in ("water_cost_usd_per_m3", "water_cost_eur_per_t", "lcoa_eur_per_t", "plant_cost_pct", "water_cost_pct"):
            np.testing.assert_allclose(again[column], self.result[column], rtol=1e-12, err_msg=column)

    def test_a_higher_rate_raises_the_water_of_a_cell_away_from_its_source(self):
        priced = suppliers.price_water_at_cost_of_capital(self.result.assign(interest_rate_solar=0.12), self.site_table)
        near, far = priced.iloc[0], priced.iloc[1]
        self.assertAlmostEqual(near.water_cost_usd_per_m3, 2.0)  # it holds its source
        pipeline = site_costs.water_pipeline_cost(self.flow, 0.12)
        price = 2.0 + 100.0 * (pipeline["capital_usd_per_m3_km"] + pipeline["energy_usd_per_m3_km"])
        self.assertAlmostEqual(far.water_cost_usd_per_m3, price)
        self.assertGreater(price, self.result.water_cost_usd_per_m3.iloc[1])
        self.assertAlmostEqual(far.lcoa_eur_per_t, 300.0 + price * 1.5 * 0.5)
        self.assertEqual(far.lcoa_plant_eur_per_t, 300.0)  # the plant stands
        self.assertAlmostEqual(far.headline_cost_share_total_pct, 100.0)
        self.assertEqual(far.water_pipeline_rate, 0.12)

    def test_a_run_that_prices_its_own_pipeline_is_left_as_it_is(self):
        # a run since 1 December 2026 reports the rate its pipeline took (model/surface.py)
        run = self.result.assign(interest_rate_solar=0.12, water_pipeline_rate=0.12)
        again = suppliers.price_water_at_cost_of_capital(run, self.site_table)
        pd.testing.assert_frame_equal(again, run)

    def test_the_site_table_must_give_the_runs_price(self):
        with self.assertRaisesRegex(ValueError, "at its own rate"):
            suppliers.price_water_at_cost_of_capital(self.result.assign(interest_rate_solar=0.05),
                                                     self.site_table.assign(water_source_distance_km=[0.0, 50.0]))
        with self.assertRaisesRegex(ValueError, "lacks the columns"):
            suppliers.price_water_at_cost_of_capital(self.result, self.site_table)


class LegacyNetworkInterfaceTest(unittest.TestCase):
    """The table green-lory exports is one the published network accepts (needs the legacy_gpo link)."""

    def test_export_passes_the_network_supplier_checks(self):
        try:
            from legacy_gpo.run import select_suppliers
        except ImportError:
            self.skipTest("legacy_gpo (green-porpoise) is not linked")
        rows = []
        for lat, lon, lcoa, capacity in [(-23, -69, 420.0, 3.5e6), (-23, 117, 450.0, 2.0e6), (-21, 135, 400.0, 0.5e6)]:
            rows.append({"latitude": lat, "longitude": lon, "country": "Chile" if lon < 0 else "Australia",
                         "lcoa_eur_per_t": lcoa, CAPACITY: capacity, "annual_ammonia_production_t": 1e6,
                         "currency": "EUR", "grid_energy_mwh": 0, "is_gridless_feasible": True,
                         "is_full_year_result": True, "preferred_supplier_capacity_column": CAPACITY,
                         **dict.fromkeys(ELECTRICITY_COSTS, 10.)})
        reference = pd.DataFrame({"country": ["Chile", "Australia"], "iso3": ["CHL", "AUS"]})
        table = convert(pd.DataFrame(rows), reference, minimum_capacity=1)
        selected, effective, duplicates = select_suppliers(table, count=4000, minimum=1.0)
        # the 0.5 Mt/yr cell is below the 1 Mt/yr cutoff; the others in order of cost
        self.assertEqual(list(effective.Index), ["-23_-69_1000000.0", "-23_117_1000000.0"])
        self.assertTrue(duplicates.empty)

    def test_the_network_takes_two_suppliers_in_one_cell(self):
        try:
            from legacy_gpo.run import select_suppliers
        except ImportError:
            self.skipTest("legacy_gpo (green-porpoise) is not linked")
        row = {"latitude": 54, "longitude": -4, "country": "United Kingdom", "lcoa_eur_per_t": 255., CAPACITY: 2e6,
               "annual_ammonia_production_t": 1e6, "currency": "EUR", "grid_energy_mwh": 0, "is_gridless_feasible": True,
               "is_full_year_result": True, "preferred_supplier_capacity_column": CAPACITY, **dict.fromkeys(ELECTRICITY_COSTS, 10.)}
        reference = pd.DataFrame({"country": ["United Kingdom"], "iso3": ["GBR"]})
        land = convert(pd.DataFrame([row]), reference, minimum_capacity=1)
        sea = convert(pd.DataFrame([{**row, "lcoa_eur_per_t": 500., CAPACITY: 4e6}]), reference, minimum_capacity=1,
                      sea_zones=pd.DataFrame({"latitude": [54], "longitude": [-4], "eez_iso3": ["GBR"]}))
        selected, effective, duplicates = select_suppliers(pd.concat([land, sea], ignore_index=True), count=4000, minimum=1.0)
        self.assertEqual(list(effective.Index), ["54_-4_1000000.0", "54_-4_1000000.0_sea"])  # both kept, cheapest first
        self.assertTrue(duplicates.empty)
