"""Supplier tables: green-lory surfaces as supplier tables of the green-porpoise network model.

- ``export``: a QA-passed surface (the global result table) to the green-porpoise supplier
  schema (``Index``, ``LCOA`` in USD2018, ``Max_capacity`` in Mt/yr of a 1 Mt reference plant,
  ``iso3``, ...), written as ``suppliers_USD2018.csv`` with ``suppliers_USD2018_provenance.json``
  beside it: the input paths and hashes, the currency conversion, the capacity cutoff and every
  exclusion, and the CSV's hash, which green-porpoise checks before a network run. Costs are
  converted from EUR2020 to USD2018 by the shared currency rule (inputs/parameters.yaml,
  currency): 0.8595 EUR2020 per USD2018; exports before 30 October 2026 used the Way YAML's
  0.9024. The surface itself is never changed.
  A sea run's surface can join it (``--sea-surface``): a coastal cell's land and sea plants are
  separate suppliers, so a sea plant's ``Index`` ends in ``_sea``, and its country is its economic
  zone's sovereign (inputs/site_costs/sea_zones.csv), XIW in international waters.
  ``--cell-countries`` relabels the land plants with the covering country of each cell
  (inputs/cells/cell_countries.csv), the country the runs report since 13 November 2026, so that
  a run made before then is exported with the same countries as the runs after it; the
  provenance file counts the cells it relabels. Costs do not depend on the label in ``base`` and
  ``site``, which take one interest rate everywhere.
- ``derive``: a land-share variant of a QA-passed surface without a new solve. Under
  ``land_constraint: after_solve`` the plant design and LCOA do not depend on the land share;
  only the scaled-design capacities do, and linearly. So the 2 % variant of a 20 % surface is
  the same table with every scaled-design capacity multiplied by 0.1, recorded in
  ``provenance.json`` with the parent's hash; ``export --derived-provenance`` checks it against
  the parent's QA report. For a sea run solved without protected areas, ``--protected-areas``
  also leaves the protected share of each cell's water out of its sea
  (inputs/site_costs/protected_areas.csv), as the sea build now does (model/sea_cells.py): the
  capacities scale with the sea area too.
- ``combine``: one run's plants with another run's water cost, without a new solve. Water does not
  enter the solve (model/accounting.py adds it to the plant's cost after the solve), so the plant
  parent's designs, plant costs and capacities stand with the water parent's price of water; the
  water cost, the totals and the headline shares are recomputed as model/accounting.py computes
  them. Water alone is base's plants with site's water, and construction alone site's plants with
  base's water, as green-serval-paper splits the cost (model/results.py, ``cost_factors``). Site's
  price of water includes its construction factors on the water pipeline's capital
  (model/site_costs.py), so water alone carries that part of the construction cost.
  ``provenance.json`` records both parents' checks; ``export --derived-provenance`` checks it
  against the plant parent's QA report.

    python -m model.suppliers derive --surface <merged csv> --multiplier 0.1 --parent-share 0.20 \
        --output-dir <new dir> [--protected-areas inputs/site_costs/protected_areas.csv]
    python -m model.suppliers combine --plant-surface <csv> --plant-qa <validation.json> --plant-manifest <manifest.json> \
        [--plant-derived-provenance <provenance.json>] --water-surface <csv> --water-qa <validation.json> \
        --water-manifest <manifest.json> [--water-derived-provenance <provenance.json>] --output-dir <new dir>
    python -m model.suppliers export --surface <csv> --qa <validation.json> --manifest <manifest.json> \
        --country-reference inputs/cells/country_reference_20261113_v1.csv --cell-countries inputs/cells/cell_countries.csv \
        --minimum-capacity 1 --drop-unassigned --output <new dir>

The network itself runs in the green-porpoise repository. Its linopy model
(``src/green_porpoise/``) reads ``suppliers_USD2018.csv`` and checks the provenance file beside it
(``inputs.read_supplier_table``), as the published model does (``src/legacy_gpo/``, linked here,
untracked, as ``legacy_gpo/``; ``--supplier-table``). Exports written before 30 October 2026 name
the provenance file ``contract.json``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import site_costs
from .accounting import HEADLINE_PLANT_SPLIT_KEYS
from .parameters import eur2020_per
from .site_geography import SEA_ZONES_CSV

CAPACITY = "scaled_design_max_gridless_onshore_ammonia_capacity_t"
# EUR2020 per USD2018 by the shared currency rule: the ECB's 2018 rate, then euro-area inflation
# to 2020 (0.8595). The Way YAML's 0.9024 (US inflation to 2020, then the 2020 rate) until
# 30 October 2026; the legacy runs and the reconciliation keep it.
EUR2020_PER_USD2018 = eur2020_per("USD", 2018)
ELECTRICITY_COSTS = [f"lcoa_tech_{technology}_eur_per_t" for technology in ("wind", "solar", "solar_tracking")]
CAPACITY_PREFIX = "scaled_design_max_"  # every column the land share scales
# The network needs a code on every supplier for its routes; ISO 3166 leaves codes in X to users
INTERNATIONAL_WATERS_ISO3 = "XIW"
INTERNATIONAL_WATERS = "International waters"
SEA_INDEX_SUFFIX = "_sea"
SUPPLIER_TABLE = "suppliers_USD2018.csv"
SUPPLIER_PROVENANCE = "suppliers_USD2018_provenance.json"
COST_COMBINATION = "post_hoc_cost_combination"
# combine: the column it takes from the water parent, and those it recomputes from it as
# model/accounting.py computes them; every other column is the plant parent's
WATER_PRICE = "water_cost_usd_per_m3"
RECOMPUTED = ["water_cost_usd_per_t", "water_cost_usd_per_year", "water_cost_eur_per_year", "water_cost_eur_per_t",
              "site_cost_eur_per_year", "total_cost_eur_per_year", "lcoa_eur_per_t", "lcoa_gridless_eur_per_t",
              "headline_cost_identity_residual_eur_per_year", "plant_cost_pct", "water_cost_pct", "land_cost_pct",
              *HEADLINE_PLANT_SPLIT_KEYS, "other_cost_pct", "headline_cost_share_total_pct", "headline_cost_share_residual_pct"]
COMBINE_REQUIRED = ["latitude", "longitude", "scenario_id", "run_id", "currency", "site_cost_source_currency",
                    "site_costs_in_headline", "site_cost_source_to_output_fx", "annual_ammonia_production_t",
                    "plant_objective_cost_eur_per_year", WATER_PRICE, "water_usage_m3_per_t_nh3", "water_cost_eur_per_t",
                    "land_cost_eur_per_year", "plant_cost_pct", *HEADLINE_PLANT_SPLIT_KEYS]


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path, payload):
    with Path(path).open("x", encoding="utf8") as f:
        json.dump(payload, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")


def _zone_countries(positive, zones, reference):
    """A sea run's rows: each cell's sovereign (iso3) and its name, or the code alone for a small
    state outside the country reference, and international waters outside every zone."""
    held = positive[["latitude", "longitude"]].merge(zones[["latitude", "longitude", "eez_iso3"]], on=["latitude", "longitude"], how="left")
    iso = held.eez_iso3.fillna(INTERNATIONAL_WATERS_ISO3)
    names = reference.drop_duplicates("iso3").set_index("iso3").country.to_dict() | {INTERNATIONAL_WATERS_ISO3: INTERNATIONAL_WATERS}
    return pd.Series(iso.to_numpy(), index=positive.index), pd.Series(iso.map(names).fillna(iso).to_numpy(), index=positive.index)


def covering_countries(frame, cell_table):
    """Each cell's covering country, the country covering most of the cell, as the runs report it
    since 13 November 2026 (model/surface.py, covering_countries): None where no country polygon
    touches the cell (assignment ``nearest`` in the cell-country table) or the table lacks it."""
    covered = cell_table[cell_table["assignment"] == "overlap"]
    names = dict(zip(zip(covered.latitude.round(4), covered.longitude.round(4)), covered.country))
    cells = zip(frame.latitude.round(4), frame.longitude.round(4))
    return pd.Series([names.get(cell) for cell in cells], index=frame.index, dtype=object)


def convert(frame, country_reference, minimum_capacity=0., drop_unassigned=False, sea_zones=None):
    """Supplier table in the deposited green-porpoise schema.

    drop_unassigned=True removes cells whose country is NaN (no polygon overlap in the country
    geojson) before the ISO3 check; export() records how many cells and how much capacity that
    removed.  Without the flag such cells above the cutoff are an error. sea_zones (the table of
    economic zones) marks a sea run: every row gets its zone's country and a sea Index."""
    if not np.isfinite(minimum_capacity) or minimum_capacity < 0:
        raise ValueError(f"--minimum-capacity must be finite and nonnegative (Mt/yr); got {minimum_capacity}")
    required = ["latitude", "longitude", "country", "lcoa_eur_per_t", CAPACITY,
                "annual_ammonia_production_t", "currency", "grid_energy_mwh",
                "is_gridless_feasible", "is_full_year_result", "preferred_supplier_capacity_column",
                *ELECTRICITY_COSTS]
    missing = set(required) - set(frame)
    if missing:
        raise ValueError(f"result table (--surface) lacks the columns {sorted(missing)}")
    if frame[["latitude", "longitude"]].duplicated().any():
        duplicated = frame.loc[frame[["latitude", "longitude"]].duplicated(), ["latitude", "longitude"]]
        raise ValueError(f"result table (--surface) has {len(duplicated)} repeated cells, e.g. "
                         f"{duplicated.head(3).to_dict('records')}")
    for name in ("is_gridless_feasible", "is_full_year_result"):
        if not frame[name].astype(str).str.lower().isin(["true", "1"]).all():
            raise ValueError(f"result table column {name} must be true in every row; "
                             f"{int((~frame[name].astype(str).str.lower().isin(['true', '1'])).sum())} rows are not")
    if not frame.currency.eq("EUR").all():
        raise ValueError(f"result table column currency must be EUR, the model currency; found {sorted(frame.currency.astype(str).unique())}")
    if not frame.preferred_supplier_capacity_column.eq(CAPACITY).all():
        raise ValueError(f"result table column preferred_supplier_capacity_column must be {CAPACITY}; "
                         f"found {sorted(frame.preferred_supplier_capacity_column.astype(str).unique())}")
    numeric = ["latitude", "longitude", "lcoa_eur_per_t", CAPACITY, "annual_ammonia_production_t", *ELECTRICITY_COSTS]
    bad = {column: int((~np.isfinite(frame[column].to_numpy(float))).sum()) for column in numeric}
    bad = {column: count for column, count in bad.items() if count}
    if bad:
        raise ValueError(f"result table has NaN or infinite values (column: rows): {bad}")
    if (frame.lcoa_eur_per_t <= 0).any() or (frame[CAPACITY] < 0).any():
        raise ValueError(f"result table has {int((frame.lcoa_eur_per_t <= 0).sum())} rows with lcoa_eur_per_t <= 0 "
                         f"and {int((frame[CAPACITY] < 0).sum())} with {CAPACITY} < 0")
    if not np.allclose(frame.annual_ammonia_production_t, 1e6, rtol=0, atol=1):
        raise ValueError("result table column annual_ammonia_production_t must be 1e6 t in every row (the network "
                         "scales the 1 Mt/yr reference design); found "
                         f"{frame.annual_ammonia_production_t.min():.6g} to {frame.annual_ammonia_production_t.max():.6g}")
    reference = country_reference[["country", "iso3"]].drop_duplicates()
    if reference.country.duplicated().any():
        raise ValueError(f"--country-reference gives more than one iso3 for {sorted(reference.country[reference.country.duplicated()].unique())}")
    positive = frame[(frame[CAPACITY] > 0) & (frame[CAPACITY] >= minimum_capacity * 1e6)].copy()
    if sea_zones is not None:
        iso, positive["country"] = _zone_countries(positive, sea_zones, reference)
    else:
        if drop_unassigned:
            positive = positive[positive.country.notna()].copy()
        iso = positive.country.map(reference.set_index("country").iso3)
        if iso.isna().any():
            unknown = positive.loc[iso.isna(), "country"].fillna("<unassigned>").astype(str)
            raise ValueError(f"--country-reference has no iso3 for {sorted(unknown.unique())} "
                             "(--drop-unassigned drops cells without a country)")
    # Match existing GPO grid IDs exactly, without rounding non-integer cells.
    def coordinate(value):
        return str(int(value)) if float(value).is_integer() else format(value, ".12g")
    ids = positive.latitude.map(coordinate) + "_" + positive.longitude.map(coordinate) + "_1000000.0"
    if sea_zones is not None:
        ids = ids + SEA_INDEX_SUFFIX
    electricity_fraction = positive[ELECTRICITY_COSTS].sum(axis=1) / positive.lcoa_eur_per_t
    if not electricity_fraction.between(-1e-8, 1 + 1e-8).all():
        raise ValueError(f"Electricity_Cost_Frac (wind and PV cost over LCOA) lies outside 0-1 in "
                         f"{int((~electricity_fraction.between(-1e-8, 1 + 1e-8)).sum())} cells")
    return pd.DataFrame({
        "Index": ids, "Latitude": positive.latitude, "Longitude": positive.longitude,
        "iso3": iso, "country": positive.country,
        "LCOA": positive.lcoa_eur_per_t / EUR2020_PER_USD2018,
        "Production": 1e6,
        "Max_capacity": positive[CAPACITY] / 1e6,
        "Electricity_Cost_Frac": electricity_fraction,
    }).reset_index(drop=True)


def verify_derivation(provenance, qa, surface_sha256):
    """A post-hoc derivative (derive_land_share, or combine_surfaces) is exported against its
    parent's QA report: the QA must identify the parent surface (for a combination, the surface
    that the plant parent's QA checked) and the provenance must identify this file.  Returns the
    derivation record for the supplier table's provenance file."""
    if provenance.get("kind") == COST_COMBINATION:
        plant = provenance["plant_parent"]
        if plant["qa"]["output_sha256"] != qa.get("output_sha256"):
            raise ValueError(f"--derived-provenance takes its plants from a run whose check report is for a result table with "
                             f"sha256 {plant['qa']['output_sha256']}, but the check report (--qa) is for {qa.get('output_sha256')}")
        if provenance["output"]["sha256"] != surface_sha256:
            raise ValueError(f"--derived-provenance describes a table with sha256 {provenance['output']['sha256']}, "
                             f"but --surface has {surface_sha256}")
        return {key: provenance[key] for key in ("kind", "rule", "plant_parent", "water_parent", "columns_from_water_parent",
                                                 "columns_recomputed", "columns_added", "water_pipeline_note")}
    if provenance.get("kind") != "post_hoc_land_share_variant":
        raise ValueError(f"--derived-provenance has kind {provenance.get('kind')!r}; only post_hoc_land_share_variant "
                         f"and {COST_COMBINATION} can be exported")
    if provenance["parent_surface"]["sha256"] != qa.get("output_sha256"):
        raise ValueError(f"--derived-provenance was derived from a result table with sha256 {provenance['parent_surface']['sha256']}, "
                         f"but the check report (--qa) is for {qa.get('output_sha256')}")
    if provenance["output"]["sha256"] != surface_sha256:
        raise ValueError(f"--derived-provenance describes a table with sha256 {provenance['output']['sha256']}, "
                         f"but --surface has {surface_sha256}")
    return {"kind": provenance["kind"], "parent_surface": provenance["parent_surface"],
            "multiplier": provenance["multiplier"],
            "effective_land_competition_fraction": provenance["effective_land_competition_fraction"],
            "columns_rescaled": provenance["columns_rescaled"], "lcoa_columns_untouched": provenance["lcoa_columns_untouched"]}


def check_table_identity(frame, manifest):
    """The run's scenario and run ids from its run record (manifest.json), checked against every row of its result table."""
    identity = {"scenario_id": manifest["scenario"]["id"], "run_id": manifest["run_id"]}
    for key, value in identity.items():
        if not frame[key].eq(value).all():
            found = sorted(frame[key].astype(str).unique())[:5]
            raise ValueError(f"result table (--surface) column {key} holds {found}, but its run record (--manifest) says {value!r}")
    return identity


def read_checked_surface(surface, qa_path, manifest_path, allow_diagnostic, derived_path=None):
    """A result table checked against its QA report and run record, with those two, its ids and
    its derivation record."""
    qa = json.loads(qa_path.read_text())
    manifest = json.loads(manifest_path.read_text())
    if qa.get("status") != "passed":
        raise ValueError(f"check report (--qa) has status {qa.get('status')!r}; only a passed result table can be exported")
    derivation = None
    surface_sha256 = digest(surface)
    if derived_path is not None:
        derivation = verify_derivation(json.loads(Path(derived_path).read_text()), qa, surface_sha256)
        derivation["provenance_path"] = str(Path(derived_path).resolve())
        derivation["provenance_sha256"] = digest(Path(derived_path))
    elif qa.get("output_sha256") != surface_sha256:
        raise ValueError(f"check report (--qa) was written for a result table with sha256 {qa.get('output_sha256')}; "
                         f"--surface has {surface_sha256}")
    if qa.get("manifest_sha256") != digest(manifest_path):
        raise ValueError(f"check report (--qa) was written for a run record with sha256 {qa.get('manifest_sha256')}; "
                         f"--manifest has {digest(manifest_path)}")
    if not allow_diagnostic and qa.get("stage") != "global":
        raise ValueError(f"check report (--qa) is for the {qa.get('stage')!r} stage; only a global result table can be "
                         "exported without --allow-diagnostic")
    if qa.get("full_year_required") is not True:
        raise ValueError("check report (--qa) does not require a full year (full_year_required is not true); "
                         "only full-year results can be exported")
    frame = pd.read_csv(surface)
    if len(frame) != qa["expected_row_count"] or len(frame) != qa["row_count"]:
        raise ValueError(f"result table (--surface) has {len(frame)} rows; its check report expects "
                         f"{qa['expected_row_count']} and counted {qa['row_count']}")
    return frame, qa, manifest, check_table_identity(frame, manifest), derivation


def export(args):
    frame, qa, manifest, identity, derivation = read_checked_surface(
        args.surface, args.qa, args.manifest, args.allow_diagnostic, getattr(args, "derived_provenance", None))
    # The ids the provenance file records: a derived table (the 2 % land share of a 20 % run) is
    # exported under its own scenario id and names the run it came from
    provenance_ids = dict(identity)
    if getattr(args, "scenario_id_override", None):
        provenance_ids["scenario_id"] = args.scenario_id_override
        provenance_ids["parent_scenario_id"] = identity["scenario_id"]
    minimum = getattr(args, "minimum_capacity", 0.)
    drop_unassigned = bool(getattr(args, "drop_unassigned", False))
    exported = (frame[CAPACITY] >= minimum * 1e6) & (frame[CAPACITY] > 0)
    relabel = None
    if getattr(args, "cell_countries", None) is not None:
        covering = covering_countries(frame, pd.read_csv(args.cell_countries))
        changed = ~((frame.country == covering) | (frame.country.isna() & covering.isna()))
        # a run with rates by country chose each plant's rates by the countries it ran with
        rates = frame[[column for column in frame.columns if column.startswith("interest_rate")]].apply(pd.to_numeric, errors="coerce")
        varying = list(rates.columns[(rates.max() - rates.min()).fillna(0.0) > 1e-9])
        if changed.any() and varying:
            raise ValueError(f"--cell-countries would relabel {int(changed.sum())} cells of a run whose rates vary by cell "
                             f"({varying[0]}, ...); its rates were chosen by the countries it was run with")
        relabel = {"rule": "covering country of each cell (assignment overlap), as model/surface.py covering_countries; "
                           "none where no country polygon touches the cell",
                   "path": str(Path(args.cell_countries).resolve()), "sha256": digest(args.cell_countries),
                   "cells_relabelled": int(changed.sum()), "cells_relabelled_at_or_above_cutoff": int((changed & exported).sum())}
        frame = frame.assign(country=covering)
    unassigned_mask = frame.country.isna() & exported
    reference = pd.read_csv(args.country_reference)
    supplier = convert(frame, reference, minimum, drop_unassigned=drop_unassigned)
    land_suppliers = len(supplier)
    sea = None
    if getattr(args, "sea_surface", None) is not None:
        sea_frame, sea_qa, _, sea_identity, sea_derivation = read_checked_surface(
            args.sea_surface, args.sea_qa, args.sea_manifest, args.allow_diagnostic, getattr(args, "sea_derived_provenance", None))
        sea_supplier = convert(sea_frame, reference, minimum, sea_zones=pd.read_csv(args.sea_zones))
        supplier = pd.concat([supplier, sea_supplier], ignore_index=True)
        sea = {**sea_identity, "source_rows": len(sea_frame), "exported_positive_capacity_rows": len(sea_supplier),
               "international_waters_rows": int(sea_supplier.iso3.eq(INTERNATIONAL_WATERS_ISO3).sum()),
               "derivation": sea_derivation,
               "inputs": {name: {"path": str(path.resolve()), "sha256": digest(path)} for name, path in
                          [("surface", args.sea_surface), ("qa", args.sea_qa), ("manifest", args.sea_manifest), ("zones", args.sea_zones)]}}
    args.output.mkdir(parents=True, exist_ok=False)
    destination = args.output / SUPPLIER_TABLE
    supplier.to_csv(destination, index=False)
    report = {
        "schema_version": 1, **provenance_ids,
        "scope": "diagnostic_only" if qa["stage"] != "global" else "global",
        "inputs": {name: {"path": str(path.resolve()), "sha256": digest(path)} for name, path in
                   [("surface", args.surface), ("qa", args.qa), ("manifest", args.manifest), ("country_reference", args.country_reference)]},
        "exporter_sha256": digest(__file__),
        "currency": "USD", "price_year": 2018, "source_currency": "EUR", "source_price_year": 2020,
        "source_to_output_factor": 1 / EUR2020_PER_USD2018,
        "conversion_basis": "Shared currency rule (model.parameters.eur2020_per): ECB 2018 annual rate, then euro-area HICP 2018 to 2020",
        "capacity_source_column": CAPACITY, "capacity_units": "Mt_NH3_per_year (1 Mt reference multiplier)",
        "capacity_rule": manifest["execution"]["capacity_rule"],
        "electricity_cost_fraction_basis": "Wind + fixed-PV + tracking-PV annualised generation cost / headline LCOA; excludes storage and conversion plant",
        "source_rows": len(frame), "exported_positive_capacity_rows": land_suppliers, "sea": sea,
        "excluded_zero_capacity_rows": int((frame[CAPACITY] == 0).sum()),
        "minimum_capacity_Mt_per_year": minimum,
        "excluded_positive_below_cutoff_rows": int(((frame[CAPACITY] > 0) & (frame[CAPACITY] < minimum * 1e6)).sum()),
        "derivation": derivation,
        "country_relabel": relabel,
        "scenario_id_override": getattr(args, "scenario_id_override", None),
        "unassigned_country_policy": "dropped" if drop_unassigned else "rejected",
        "dropped_unassigned_rows_at_or_above_cutoff": int(unassigned_mask.sum()) if drop_unassigned else 0,
        "dropped_unassigned_capacity_Mt_per_year": float(frame.loc[unassigned_mask, CAPACITY].sum() / 1e6) if drop_unassigned else 0.0,
        "supplier_selection": "Explicit export capacity cutoff applied; downstream cheapest-site ranking not yet applied",
        "output": str(destination.resolve()), "output_sha256": digest(destination),
    }
    write_json(args.output / SUPPLIER_PROVENANCE, report)
    print(json.dumps(report, indent=2))


def derive_land_share(surface: Path, multiplier: float, parent_share: float, output_dir: Path,
                      protected_areas: Path | None = None) -> dict:
    """Rescale the scaled-design capacities of an after_solve surface to another land share and,
    with the protected-area table protected_areas (a sea run's surface only), to each cell's sea
    outside protected areas.

    Writes global_run_results.csv and provenance.json to output_dir (new) and returns the provenance.
    """
    surface, output_dir = Path(surface), Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    df = pd.read_csv(surface, low_memory=False)
    if "land_constraint" in df.columns and set(df["land_constraint"].dropna().unique()) - {"after_solve"}:
        raise ValueError("Only after_solve surfaces can be rescaled post hoc")
    scaled = [c for c in df.columns if c.startswith(CAPACITY_PREFIX)]
    if not scaled:
        raise ValueError("No scaled_design capacity columns found")
    factor = pd.Series(multiplier, index=df.index)
    if protected_areas is not None:
        if "protected_water_pct" in df.columns:
            raise ValueError("The surface already leaves protected areas out of the sea (protected_water_pct)")
        keys = ["latitude", "longitude"]
        protected = df[keys].merge(pd.read_csv(protected_areas)[[*keys, "protected_water_pct"]], on=keys, how="left")
        df["protected_water_pct"] = protected["protected_water_pct"].fillna(0.0).to_numpy()
        factor = factor * (1.0 - df["protected_water_pct"] / 100.0)
    for c in scaled:
        df[c] = pd.to_numeric(df[c], errors="coerce") * factor
    if "scaled_design_renewable_capacity_scale_factor" in df.columns:
        df["scaled_design_renewable_capacity_scale_factor"] = pd.to_numeric(df["scaled_design_renewable_capacity_scale_factor"], errors="coerce") * factor
    df["land_share_multiplier_applied"] = multiplier
    df["land_competition_fraction_effective"] = parent_share * multiplier
    out = output_dir / "global_run_results.csv"
    df.to_csv(out, index=False)
    provenance = {
        "schema_version": 1,
        "kind": "post_hoc_land_share_variant",
        "parent_surface": {"path": str(surface.resolve()), "sha256": digest(surface)},
        "parent_land_competition_fraction": parent_share,
        "multiplier": multiplier,
        "effective_land_competition_fraction": parent_share * multiplier,
        "columns_rescaled": scaled + (["scaled_design_renewable_capacity_scale_factor"] if "scaled_design_renewable_capacity_scale_factor" in df.columns else []),
        "lcoa_columns_untouched": True,
        "justification": "land_constraint=after_solve: the reference design is solved without land; capacity scales linearly with the land share",
        "protected_areas": None if protected_areas is None else {
            "path": str(Path(protected_areas).resolve()), "sha256": digest(Path(protected_areas)),
            "rule": "capacities also x (1 - protected_water_pct / 100): the cell's sea outside protected areas, as model/sea_cells.py",
            "cells_with_protected_water": int((df["protected_water_pct"] > 0).sum()),
        },
        "output": {"path": str(out.resolve()), "sha256": digest(out), "rows": int(len(df))},
    }
    (output_dir / "provenance.json").write_text(json.dumps(provenance, indent=2))
    return provenance


def combine_costs(plant: pd.DataFrame, water: pd.DataFrame, tolerance_pct: float = 1e-8) -> pd.DataFrame:
    """The result table plant with the price of water (water_cost_usd_per_m3) of the result table
    water, and the water cost, totals and headline shares that follow, computed as
    model/accounting.py computes them: water cost = price x water use x production x exchange rate;
    LCOA = (plant objective + water + land) / production; the four plant splits scale with the
    plant's share of the headline and other_cost_pct is the residual. The shares of the plant cost
    (tech_share_*, capital_cost_share_pct) and every other column stay the plant's. The rows also
    name the run that set the water price (water_cost_scenario_id, water_cost_run_id).

    Both tables must hold the same cells in the same order, with the same production, water use
    per tonne and exchange rate, and with the site costs in the headline LCOA."""
    missing = sorted((set(COMBINE_REQUIRED) - set(plant)) | (set(COMBINE_REQUIRED) - set(water)))
    if missing:
        raise ValueError(f"the result tables lack the columns {missing}")
    key = ["latitude", "longitude"]
    if len(plant) != len(water) or not np.array_equal(plant[key].to_numpy(float), water[key].to_numpy(float)):
        raise ValueError("the plant and water result tables must hold the same cells in the same order")
    for role, frame in (("plant", plant), ("water", water)):
        if not (frame.currency.eq("EUR").all() and frame.site_cost_source_currency.eq("USD").all()):
            raise ValueError(f"the {role} result table must give its costs in EUR and its site costs in USD")
        if not frame.site_costs_in_headline.astype(str).str.lower().isin(["true", "1"]).all():
            raise ValueError(f"the {role} result table leaves its site costs out of the headline LCOA in some rows")
    for column in ("annual_ammonia_production_t", "water_usage_m3_per_t_nh3", "site_cost_source_to_output_fx"):
        if not np.allclose(plant[column].to_numpy(float), water[column].to_numpy(float), rtol=1e-12, atol=0.0):
            raise ValueError(f"the plant and water result tables differ in {column}")
    out = _with_water_price(plant, water[WATER_PRICE].to_numpy(float), tolerance_pct)
    if not np.allclose(out.water_cost_eur_per_t.to_numpy(), water.water_cost_eur_per_t.to_numpy(float), rtol=1e-9, atol=1e-9):
        raise ValueError(f"the water result table's water_cost_eur_per_t does not follow from its {WATER_PRICE}")
    out["water_cost_scenario_id"] = water.scenario_id.to_numpy()
    out["water_cost_run_id"] = water.run_id.to_numpy()
    return out


# price_water_at_cost_of_capital: the rate of the water pipeline, that of PV and onshore wind, the
# country's own rate without a technology premium (inputs/README.md, finance); 5 % in the runs
# with one rate everywhere, which it leaves unchanged
PIPELINE_RATE = "interest_rate_solar"


def price_water_at_cost_of_capital(result: pd.DataFrame, site_table: pd.DataFrame, tolerance_pct: float = 1e-8) -> pd.DataFrame:
    """The result table result with each cell's water pipeline annualised at the cell's cost of
    capital (PIPELINE_RATE) instead of the site-cost table's 5 %, and the water cost, totals and
    headline shares that follow, as combine_costs computes them. Water does not enter the solve
    (model/accounting.py adds it after), so the designs, plant costs and capacities stand.

    site_table is the run's site-cost table (results.site_cost_table): at its own rate it must
    give the run's price of water in every cell. The rows also give the rate
    (water_pipeline_rate). A run made since 1 December 2026 prices its pipeline so itself
    (model/surface.py, cell_water_price) and reports water_pipeline_rate: its table is returned
    unchanged."""
    if "water_pipeline_rate" in result and PIPELINE_RATE in result and np.allclose(
            result["water_pipeline_rate"].to_numpy(float), result[PIPELINE_RATE].to_numpy(float), rtol=0.0, atol=1e-12):
        return result.copy()
    key = ["latitude", "longitude"]
    missing = sorted({PIPELINE_RATE, WATER_PRICE, "water_usage_m3_per_t_nh3", *COMBINE_REQUIRED} - set(result))
    if missing:
        raise ValueError(f"the result table lacks the columns {missing}")
    cells = result[key].merge(site_table, on=key, how="left", validate="one_to_one")
    if cells["water_source_distance_km"].isna().any():
        raise ValueError(f"{int(cells['water_source_distance_km'].isna().sum())} cells of the result table are not in the site-cost table")
    usage = result["water_usage_m3_per_t_nh3"].unique()
    if len(usage) != 1:
        raise ValueError("the result table must use one amount of water per tonne of ammonia")
    flow = float(usage[0]) * site_costs.REFERENCE_AMMONIA_T_PER_YEAR
    # the site-cost CSV stores its multipliers rounded, so the price recomputed at the table's rate
    # differs from the run's by up to about 1e-5 USD/m3: the change of rate is added to the run's own
    # price, so that a run at the table's rate keeps its price exactly
    at_table_rate = site_costs.water_price_usd_per_m3(cells, flow)
    price = result[WATER_PRICE].to_numpy(float)
    if not np.allclose(at_table_rate, price, rtol=1e-6, atol=1e-4):
        raise ValueError(f"the site-cost table does not give the result table's {WATER_PRICE} at its own rate")
    rates = result[PIPELINE_RATE].to_numpy(float)
    out = _with_water_price(result, price + site_costs.water_price_usd_per_m3(cells, flow, rates) - at_table_rate, tolerance_pct)
    out["water_pipeline_rate"] = rates
    return out


def _with_water_price(plant: pd.DataFrame, price_usd_per_m3: np.ndarray, tolerance_pct: float) -> pd.DataFrame:
    """The result table plant at the price of water price_usd_per_m3 (one per row), with the water
    cost, totals and headline shares that follow, computed as model/accounting.py computes them
    (combine_costs)."""
    out = plant.copy()
    production, fx = plant.annual_ammonia_production_t, plant.site_cost_source_to_output_fx
    out[WATER_PRICE] = price_usd_per_m3
    out["water_cost_usd_per_t"] = out[WATER_PRICE] * plant.water_usage_m3_per_t_nh3
    out["water_cost_usd_per_year"] = out.water_cost_usd_per_t * production
    out["water_cost_eur_per_year"] = out.water_cost_usd_per_year * fx
    out["water_cost_eur_per_t"] = out.water_cost_eur_per_year / production
    out["site_cost_eur_per_year"] = out.water_cost_eur_per_year + plant.land_cost_eur_per_year
    plant_cost = plant.plant_objective_cost_eur_per_year
    headline = plant_cost + out.site_cost_eur_per_year
    out["total_cost_eur_per_year"] = headline
    out["lcoa_eur_per_t"] = headline / production
    if "lcoa_gridless_eur_per_t" in out:
        out["lcoa_gridless_eur_per_t"] = out.lcoa_eur_per_t.where(plant.lcoa_gridless_eur_per_t.notna())
    if "headline_cost_identity_residual_eur_per_year" in out:
        out["headline_cost_identity_residual_eur_per_year"] = headline - (plant_cost + out.site_cost_eur_per_year)
    plant_pct = plant_cost / headline * 100.0
    for column in HEADLINE_PLANT_SPLIT_KEYS:
        out[column] = plant[column] * plant_pct / plant.plant_cost_pct
    out["plant_cost_pct"] = plant_pct
    out["water_cost_pct"] = out.water_cost_eur_per_year / headline * 100.0
    out["land_cost_pct"] = plant.land_cost_eur_per_year / headline * 100.0
    other = 100.0 - out[[*HEADLINE_PLANT_SPLIT_KEYS, "water_cost_pct", "land_cost_pct"]].sum(axis=1)
    if (other < -tolerance_pct).any():
        raise ValueError(f"the headline shares exceed 100 % in {int((other < -tolerance_pct).sum())} rows")
    out["other_cost_pct"] = other.clip(lower=0.0)
    out["headline_cost_share_total_pct"] = out[[*HEADLINE_PLANT_SPLIT_KEYS, "other_cost_pct", "water_cost_pct", "land_cost_pct"]].sum(axis=1)
    out["headline_cost_share_residual_pct"] = 100.0 - out.headline_cost_share_total_pct
    return out


def combine_surfaces(args) -> dict:
    """``combine``: checks both parents as export checks a surface (read_checked_surface), writes
    combine_costs of the two as global_run_results.csv with provenance.json to a new
    --output-dir, and returns the provenance."""
    frames, records = {}, {}
    for role in ("plant", "water"):
        surface, qa_path, manifest_path = (Path(getattr(args, f"{role}_{name}")) for name in ("surface", "qa", "manifest"))
        frame, qa, _, identity, derivation = read_checked_surface(
            surface, qa_path, manifest_path, args.allow_diagnostic, getattr(args, f"{role}_derived_provenance", None))
        frames[role] = frame
        records[role] = {**identity, "stage": qa["stage"], "derivation": derivation,
                         "surface": {"path": str(surface.resolve()), "sha256": digest(surface)},
                         "qa": {"path": str(qa_path.resolve()), "sha256": digest(qa_path), "output_sha256": qa["output_sha256"]},
                         "manifest": {"path": str(manifest_path.resolve()), "sha256": digest(manifest_path)}}
    combined = combine_costs(frames["plant"], frames["water"])
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    out = output_dir / "global_run_results.csv"
    combined.to_csv(out, index=False)
    provenance = {
        "schema_version": 1,
        "kind": COST_COMBINATION,
        "rule": f"the plant parent's result table (designs, plant costs, capacities, ids) with the water parent's {WATER_PRICE}; "
                "the water cost, totals and headline shares recomputed as model/accounting.py computes them",
        "justification": "water does not enter the solve: model/accounting.py adds its cost to the plant's after the solve",
        "water_pipeline_note": "the water parent's price of water includes its construction factors on the water pipeline's "
                               "capital (model/site_costs.py, site_cost_table)",
        "plant_parent": records["plant"], "water_parent": records["water"],
        "columns_from_water_parent": [WATER_PRICE],
        "columns_recomputed": [column for column in RECOMPUTED if column in combined.columns],
        "columns_added": ["water_cost_scenario_id", "water_cost_run_id"],
        "combiner_sha256": digest(__file__),
        "output": {"path": str(out.resolve()), "sha256": digest(out), "rows": int(len(combined))},
    }
    write_json(output_dir / "provenance.json", provenance)
    return provenance


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("export", help="a QA-passed surface as a supplier table of the network model")
    for name in ("surface", "qa", "manifest", "country-reference", "output"):
        p.add_argument(f"--{name}", type=Path, required=True)
    p.add_argument("--allow-diagnostic", action="store_true")
    p.add_argument("--derived-provenance", type=Path, default=None,
                   help="provenance.json of a post-hoc land-share variant; the QA report then identifies the parent surface")
    p.add_argument("--scenario-id-override", default=None, help="scenario id recorded for a derived surface (e.g. the 2 %% variant)")
    p.add_argument("--drop-unassigned", action="store_true",
                   help="Drop cells without a country polygon (NaN country) instead of rejecting the export; counted in the provenance file")
    p.add_argument("--cell-countries", type=Path, default=None,
                   help="relabel the land plants with the covering country of each cell in this table "
                        "(inputs/cells/cell_countries.csv), as the runs since 13 November 2026 report it")
    for name in ("sea-surface", "sea-qa", "sea-manifest"):
        p.add_argument(f"--{name}", type=Path, default=None, help="a sea run's plants, as further suppliers")
    p.add_argument("--sea-derived-provenance", type=Path, default=None,
                   help="provenance.json of a post-hoc variant of the sea run (--sea-qa then identifies its parent)")
    p.add_argument("--sea-zones", type=Path, default=SEA_ZONES_CSV)
    p.add_argument("--minimum-capacity", type=float, default=0., help="Explicit minimum annual capacity in Mt; raw surface stays unchanged")
    d = commands.add_parser("derive", help="a land-share variant of an after_solve surface")
    d.add_argument("--surface", type=Path, required=True, help="merged global_run_results.csv of the parent run")
    d.add_argument("--multiplier", type=float, required=True, help="capacity multiplier, e.g. 0.1 for 20 %% -> 2 %%")
    d.add_argument("--parent-share", type=float, required=True)
    d.add_argument("--output-dir", type=Path, required=True)
    d.add_argument("--protected-areas", type=Path, default=None,
                   help="a sea run's surface: leave the protected share of each cell's water out too (inputs/site_costs/protected_areas.csv)")
    c = commands.add_parser("combine", help="one run's plants with another run's water cost")
    for role in ("plant", "water"):
        for name in ("surface", "qa", "manifest"):
            c.add_argument(f"--{role}-{name}", type=Path, required=True)
        c.add_argument(f"--{role}-derived-provenance", type=Path, default=None,
                       help=f"provenance.json of the {role} parent when it is a post-hoc variant (--{role}-qa then identifies its parent)")
    c.add_argument("--allow-diagnostic", action="store_true")
    c.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "export":
        export(args)
    elif args.command == "combine":
        print(json.dumps(combine_surfaces(args), indent=2))
    else:
        print(json.dumps(derive_land_share(args.surface, args.multiplier, args.parent_share, args.output_dir,
                                           protected_areas=args.protected_areas), indent=2))


if __name__ == "__main__":
    main()
