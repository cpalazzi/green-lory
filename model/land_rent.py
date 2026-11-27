"""Land rent, a sensitivity: the rent of the land a plant's PV and wind take up, after the solve.

No case pays a land rent (decided 27 November 2026). A rent does not change the plant's design, so
the sensitivity adds it to a run's results: every plant pays the US rent of each land-cover class
its PV and wind take up (land_rent in inputs/parameters.yaml): USDA's average cash rents of
cropland and of pasture, the pasture rent also on barren land, as the US Bureau of Land Management
charges solar and wind on its desert land, and the cropland rent on urban land (rooftop PV). PV
pays on all of its land and wind on a tenth of its spacing area, the Bureau's encumbrance factors.

A technology's land in a cell is taken to spread over the land-cover classes as their available
areas do: the MODIS land-cover fractions (MCD12C1, Land Cover Type 1) weighted by the land table's
availability of each class for the technology (land.solar_class_availability;
land.wind_class_availability without water), over the land table's cells, centred on whole
degrees, with its spherical weights (model/land_table.py, step 1):

    share of a group of classes = sum over the group of (class fraction x availability)
                                  / sum over all classes of (class fraction x availability)

Protected and steep land leave every class of a cell alike, so the shares hold for the land table
without rebuilding it.

    python -m model.land_rent shares

writes LAND_COVER_SHARES_CSV, each cell's share of PV's and of wind's land in each group of
RENT_CLASSES (solar_<group>_share, wind_<group>_share), with a provenance file. rent_per_tonne
gives each plant of a run its rent in EUR2020 per tonne of ammonia.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pandas as pd

from .config import LAND_COVER_FILE, SITE_COSTS_DIR, repo_path
from .land_table import (
    MODIS_CLASS_SOLAR_AVAILABILITY,
    MODIS_CLASS_WIND_AVAILABILITY,
    MODIS_WATER_CLASS,
    _half_cell,
    _reduce_band,
)
from .parameters import eur2020_per, file_record, parameter

# The values below, with their sources: inputs/parameters.yaml, section land_rent
_LAND_RENT = parameter("land_rent")
RENT_PRICE_YEAR = int(_LAND_RENT["price_year"])
RENT_CLASSES = {group: tuple(int(klass) for klass in classes) for group, classes in _LAND_RENT["classes"].items()}
RENT_USD_PER_ACRE = {group: float(rent) for group, rent in _LAND_RENT["usd_per_acre"].items()}
WIND_RENT_SHARE = float(_LAND_RENT["wind_rent_share"])
if set(RENT_USD_PER_ACRE) != set(RENT_CLASSES):
    raise ValueError("land_rent.usd_per_acre needs a rent for each group of land_rent.classes")
ACRES_PER_KM2 = 1.0 / 0.0040468564224
LAND_COVER_SHARES_CSV = SITE_COSTS_DIR / "land_cover_shares.csv"
LAND_COVER_DATASET = "Land_Cover_Type_1_Percent"
KEYS = ["latitude", "longitude"]
# Each technology's availability of each land-cover class (wind on land only)
TECH_AVAILABILITY = {
    "solar": dict(MODIS_CLASS_SOLAR_AVAILABILITY),
    "wind": {klass: value for klass, value in MODIS_CLASS_WIND_AVAILABILITY.items() if klass != MODIS_WATER_CLASS},
}


def _factors(availability: Mapping[int, float], n_classes: int) -> np.ndarray:
    factors = np.zeros(int(n_classes), dtype=float)
    for klass, value in availability.items():
        if 0 <= int(klass) < n_classes:
            factors[int(klass)] = float(value)
    return factors


def class_weighted_availability(availability: Mapping[str, Mapping[int, float]], land_cover_path: str | Path = LAND_COVER_FILE,
                                *, lat_bounds: tuple[float, float] = (-75.0, 75.0), fine_degree: float = 0.05,
                                coarse_degree: float = 1.0) -> pd.DataFrame:
    """Each centred cell's area-weighted mean of the MODIS class fractions times the factors of each
    named map (availability: {name: {class: factor}}), one column per name, as the land table
    averages them (model/land_table.py, _aggregate_availability_from_hdf4): bands of whole pixels
    shifted by half a cell so that each label is a cell's centre, the first column wrapping the
    dateline, and rows weighted by their spherical area."""
    from pyhdf.SD import SD, SDC

    group = int(round(coarse_degree / fine_degree))
    if not np.isclose(group * fine_degree, coarse_degree) or group % 2:
        raise ValueError("Centred cells need an even whole number of MODIS pixels across a cell")
    shift = group // 2
    hdf = SD(str(repo_path(land_cover_path)), SDC.READ)
    try:
        data = hdf.select(LAND_COVER_DATASET)
        name, rank, dims, _, _ = data.info()
        if rank != 3:
            raise ValueError(f"Unexpected MODIS variable shape for {name!r}: rank={rank}, dims={dims}")
        n_y, n_x, n_classes = dims
        if n_x % group:
            raise ValueError("The MODIS longitudes must divide into whole cells")
        factors = {label: _factors(values, n_classes) for label, values in availability.items()}
        starts = np.arange(shift, n_y - group + 1, group)
        labels = 90.0 - fine_degree * starts - coarse_degree + _half_cell(coarse_degree)
        keep = (labels >= lat_bounds[0] - 1e-9) & (labels <= lat_bounds[1] + 1e-9)
        longitudes = np.round(-180.0 + coarse_degree * np.arange(n_x // group), 6)
        frames = []
        for start, latitude in zip(starts[keep], labels[keep]):
            cube = np.asarray(data[int(start):int(start) + group, 0:n_x, :], dtype=float) / 100.0
            cube = np.roll(cube, shift, axis=1)
            edges = np.deg2rad(90.0 - fine_degree * float(start) - fine_degree * np.arange(group + 1))
            weights = np.sin(edges[:-1]) - np.sin(edges[1:])
            weights = weights / weights.sum()
            band = {label: np.clip(_reduce_band(np.tensordot(cube, values, axes=([2], [0])), group, weights), 0.0, 1.0)
                    for label, values in factors.items()}
            frames.append(pd.DataFrame({"latitude": round(float(latitude), 6), "longitude": longitudes, **band}))
    finally:
        hdf.end()
    return pd.concat(frames, ignore_index=True)


def share_columns(tech: str) -> list[str]:
    """The columns of LAND_COVER_SHARES_CSV for a technology (solar or wind), one per group."""
    return [f"{tech}_{group}_share" for group in RENT_CLASSES]


def land_cover_shares(land_cover_path: str | Path = LAND_COVER_FILE, **grid) -> pd.DataFrame:
    """Each cell's share of PV's and of wind's land in each group of RENT_CLASSES (module docstring);
    0 where a technology has no land in the cell."""
    maps = {}
    for tech, availability in TECH_AVAILABILITY.items():
        maps[tech] = availability
        for group, classes in RENT_CLASSES.items():
            maps[f"{tech}_{group}"] = {klass: value for klass, value in availability.items() if klass in classes}
    sums = class_weighted_availability(maps, land_cover_path, **grid)
    shares = sums[KEYS].copy()
    for tech in TECH_AVAILABILITY:
        total = sums[tech].to_numpy()
        for group in RENT_CLASSES:
            part = sums[f"{tech}_{group}"].to_numpy()
            shares[f"{tech}_{group}_share"] = np.divide(part, total, out=np.zeros_like(total), where=total > 0)
    return shares


def rent_eur2020_per_km2(usd_per_acre: Mapping[str, float] | None = None, price_year: int = RENT_PRICE_YEAR) -> dict[str, float]:
    """Each group's rent in EUR2020 per km2 a year, from rents in US dollars of price_year per acre
    (RENT_USD_PER_ACRE by default), by the model's currency rule."""
    rents = RENT_USD_PER_ACRE if usd_per_acre is None else usd_per_acre
    return {group: float(rents[group]) * ACRES_PER_KM2 * eur2020_per("USD", price_year) for group in RENT_CLASSES}


def rent_per_tonne(surface: pd.DataFrame, shares: pd.DataFrame | None = None,
                   usd_per_acre: Mapping[str, float] | None = None) -> pd.Series:
    """Each plant's land rent in EUR2020 per tonne of ammonia: the rent of each group on its share of
    the plant's PV land (solar_land_used_km2) and of a tenth of its wind spacing area
    (wind_land_used_km2), over the plant's output (annual_ammonia_production_t); shares is the
    table of land_cover_shares (LAND_COVER_SHARES_CSV by default). Indexed like surface."""
    if shares is None:
        shares = pd.read_csv(repo_path(LAND_COVER_SHARES_CSV))
    rents = rent_eur2020_per_km2(usd_per_acre)
    keys = pd.MultiIndex.from_arrays([surface["latitude"].astype(float).round(4), surface["longitude"].astype(float).round(4)])
    table = shares.set_index(pd.MultiIndex.from_arrays([shares["latitude"].astype(float).round(4),
                                                        shares["longitude"].astype(float).round(4)])).reindex(keys)
    if table[share_columns("solar")].isna().any().any():
        raise ValueError(f"{int(table['solar_barren_share'].isna().sum())} plants have no land-cover shares")
    solar = sum(table[f"solar_{group}_share"].to_numpy() * rent for group, rent in rents.items())
    wind = WIND_RENT_SHARE * sum(table[f"wind_{group}_share"].to_numpy() * rent for group, rent in rents.items())
    annual = solar * surface["solar_land_used_km2"].to_numpy(float) + wind * surface["wind_land_used_km2"].to_numpy(float)
    return pd.Series(annual / surface["annual_ammonia_production_t"].to_numpy(float), index=surface.index,
                     name="land_rent_eur_per_t")


def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_land_cover_shares(output: Path = LAND_COVER_SHARES_CSV, land_cover_path: Path = LAND_COVER_FILE) -> pd.DataFrame:
    shares = land_cover_shares(land_cover_path)
    output = repo_path(output)
    shares.round(6).to_csv(output, index=False)
    source = repo_path(land_cover_path)
    try:
        shown = str(source.relative_to(repo_path(".")))
    except ValueError:
        shown = str(source)
    provenance = {
        "written_by": "python -m model.land_rent shares", "rows": int(len(shares)), "sha256": _sha256(output),
        "inputs": {"land_cover": {"path": shown, "sha256": _sha256(source)}},
        "parameters_yaml": file_record(),
        "classes": {group: list(classes) for group, classes in RENT_CLASSES.items()},
        "availability": {tech: {str(klass): value for klass, value in availability.items()}
                         for tech, availability in TECH_AVAILABILITY.items()},
    }
    output.with_name(output.stem + "_provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    return shares


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    shares = commands.add_parser("shares", help="each cell's share of PV's and wind's land in each rent class")
    shares.add_argument("--land-cover", type=Path, default=LAND_COVER_FILE)
    shares.add_argument("--output", type=Path, default=LAND_COVER_SHARES_CSV)
    args = parser.parse_args(argv)
    table = write_land_cover_shares(args.output, args.land_cover)
    print(f"wrote {args.output}: {len(table):,} cells")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
