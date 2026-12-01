"""model/suppliers.py: green-lory surfaces as supplier tables of the network model."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import pandas as pd

from model.suppliers import CAPACITY, ELECTRICITY_COSTS, check_table_identity, convert, derive_land_share, verify_derivation
from model import suppliers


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
        surface, manifest, qa = (folder / f"{name}_{kind}" for kind in ("surface.csv", "manifest.json", "qa.json"))
        frame.to_csv(surface, index=False)
        manifest.write_text(json.dumps({"scenario": {"id": frame.scenario_id.iloc[0]}, "run_id": frame.run_id.iloc[0],
                                        "execution": {"capacity_rule": "scaled_reference_design"}}))
        qa.write_text(json.dumps({"status": "passed", "output_sha256": suppliers.digest(surface), "manifest_sha256": suppliers.digest(manifest),
                                  "stage": "global", "full_year_required": True, "expected_row_count": len(frame), "row_count": len(frame)}))
        return surface, manifest, qa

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
