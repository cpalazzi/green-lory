# inputs/: what the model reads, apart from raw data

This folder holds the model's assumptions and the small tables copied from publications
(tracked), and the tables generated from them that are small enough to track, each with a
`*_provenance.json` beside it giving its inputs' hashes. Generated tables too large for git are
gitignored here, and `runs.yaml` pins their hashes. Elsewhere:

- raw data (land cover, terrain, protected areas, lakes, travel times, weather): `../data/`,
  listed with hashes in `../data/README.md`;
- land tables and other campaign outputs: `../results/campaigns/` and the campaign folders on
  ARC; `../data/README.md` names the accepted ones;
- which of these files each run uses: `../runs.yaml` (`green-lory show <run id>`).

## `parameters.yaml`: the modelling assumptions

Every modelling assumption other than technology costs, one value per key with its source:
the plant's reference output (`plant`); land-cover availability, protected-area statuses, slope classes and PV row geometry (`land`);
the rule for the cells a campaign solves (`run_cells`); the wind wake factor and the land
correction's thresholds (`weather`); what counts as a water source (`water_sources`); and the
remote factor and cold rule, the slope factors and the water pipeline's unit costs (`site_costs`), the costs of plants at sea (`offshore`);
and the physical constants with a source, such as the heating values that turn energy into
tonnes (`physical`).
`model/parameters.py` reads it; the land, geography and site-cost tables and every run manifest
record its hash, so a table built with other values can be told apart. A table built before a
change of these values must be rebuilt (the land tables on ARC).

## `tech/`: technology costs

One YAML per cost case; a YAML may `extends:` another and override its values
(`model/technology.py`). Each file gives every technology's values: overnight costs in EUR2020
per MW (per MWh for storage, on an output basis for conversion links) with the equipment part
(`tech_cost_per_mw`) and the build part (`build_cost_per_mw`) apart, lifetime, fixed O&M and
default interest rate, each link's conversion recipe, and the operating values (the ammonia
synthesis minimum load and ramp limits, the battery's standing loss per day). The plant bundle,
`model/plants/ammonia_plant_1mt/`, holds only the plant's structure. Each file is
`tech_config_ammonia_plant_2050_<case>.yaml`:

| Case | Description | Used by |
|---|---|---|
| `dea_colocated` | The campaign case: extends the DEA 2050 file with co-located wind and PV, the tracking footprint of Bolinger and Bolinger (2022) and the baseline water cost of 2 EUR2020 per tonne of water | the key runs and the campaign; the default of every command (`model/config.py`) |
| `dea` | Danish Energy Agency technology data, 2050 values; the data sheets and rows are named in its header | the file above |
| `way_eur` | Way et al. (2022) 2050 costs as implemented in lcoa-opt (Salmon and Verschuur), converted to EUR2020 | the Way files below; the legacy annuity in `legacy_lcoa/run_legacy_cells.py` |
| `way_eur_nominal_compression` | The Way case with the nominal hydrogen-compressor cost | the reconciling run (`rep_way2050_flat_amelired_4h_tracking_nominal_h2`) |
| `way_eur_explicit_compressor_dea_tank` | Overlay of the Way case: the explicit compressor with the DEA 2050 tank-only hydrogen store | the supply pilot (`reconciliation/supply_pilot/`) |

## `finance/`: interest rates

Interest rates come from the run, never from a technology YAML. A run with one rate for every
technology and cell sets `interest_rate` in `runs.yaml` and needs no file. A run with rates that
vary sets `finance_csv` to a finance table, pinned by its hash, in one of two forms:

- **by country**: columns `iso3, tech, interest_rate`. Each cell takes its country's rates through
  `cells/cell_countries.csv`;
- **by cell**: columns `lat, lon, tech, interest_rate`, for anything finer than a country.

`tech` is a technology of the plant (`solar`, `solar_tracking`, `wind`, `electrolysis`,
`ammonia_synthesis`, `battery_storage`, ...: the names of the technology YAMLs) or `all`, which
gives the rate of every technology the table does not name for that country or cell.
`interest_rate` is a fraction. Other columns (a source, a region) are kept for the reader and
ignored by the model; site-cost columns are refused. Every technology at every cell a run solves
must get a rate, or the run stops before solving and lists the gaps
(`model/technology.py`, `finance_overrides`). The tables by country of Ameli et al.'s rates are built in the repository
(`python -m model.countries`, from the two inputs below); other datasets are turned into finance
tables outside it, and the table records the result. Tables by country are small and tracked;
tables by cell are large and gitignored, and `arc/stage_release.sh` copies the one a run pins
into its release after checking the hash.

| File | Description | Used by |
|---|---|---|
| `ameli2021_tiam_ucl_regions.csv` | The countries of each of the 16 regions of the TIAM-UCL model, transcribed from Ameli et al. (2021), Supplementary Table 4 (doi:10.1038/s41467-021-24305-3), one row per ISO code, with the table's three catch-alls (Other Africa, Other Latin America, Other Asia) as rows without a code and notes where a name needs reading (Congo, Netherlands Antilles, Yugoslavia) | `model/countries.py` (the region of each sovereign country) |
| `ameli2021_wacc_by_region.csv` | Ameli et al.'s (2021) weighted average cost of capital of each region, read from the bubble labels of Fig. 2: the low-carbon (current) and the reduced series | `model/countries.py` (the rates of the tables below) |
| `ameli2021_lowcarbon_wacc_by_country.csv` | Ameli's low-carbon (current) rates by country: one rate for all technologies for each of the 238 countries and territories of Natural Earth's 1:10m map (`data/README.md`), the rate of its region (`ameli_region`), which is the region of its sovereign country (`sovereign_iso3`) in the region list above, or for a sovereign the list does not name the list's catch-all for its continent (`region_basis`); Antarctica (no run cell) takes the highest rate, as international waters do (`python -m model.countries`, 13 November 2026; `*_provenance.json`) | the low-carbon sensitivity of the campaign's `finance` and `all` (those cases from 14 October to 11 November 2026, decision D5) |
| `ameli2021_reduced_wacc_by_country.csv` | The same for Ameli's reduced series (5.1 % in most regions; 1.8 % in Japan, 4.0 % in Western Europe, 4.3 % in the UK, 4.4 % in the United States and 4.6 % in Canada): the series of Verschuur et al. (2024) | the campaign's `finance` and `all` from 11 to 26 November 2026, then their sensitivity |
| `ameli2021_reduced_wacc_sea_cells.csv`, `ameli2021_lowcarbon_wacc_sea_cells.csv` (by cell, gitignored) | The rates of the 40,197 sea cells: each takes the rate of the sovereign country of the exclusive economic zone that holds it and in international waters the highest rate of the table, 5.1 % (reduced) or 11.8 % (low-carbon; `offshore` in `../parameters.yaml`); `sea_finance_table` of `model/sea_cells.py` with the table by country above (rebuilt on 13 November 2026 with the tables by country of `model/countries.py`: the reduced table byte for byte, the low-carbon table with 125 cells of the zones of Fiji and Cyprus at the rates of Other Asia and the Middle East) | the sea runs of `finance` and `all`, and their low-carbon sensitivity |
| `amelired_interest_inputs_2050.csv` (by cell, gitignored) | Ameli reduced rates for 52,704 cells and 15 technologies, built in June 2026 for the replication of the legacy model (25 MB). Tracked until 9 October 2026: `git show 79b72f2:inputs/amelired_interest_inputs_2050.csv` recovers it | the reconciling run; the supply pilot |
| `amelired_interest_inputs_2050_center.csv` (by cell, gitignored) | The table above extended to the 54,360 cells of the September centred land table, each missing cell taking the rates of the nearest covered cell (23 MB) | the Ameli key run of September |
| `amelired_interest_fill_2050_center.csv` (gitignored) | The 1,656 cells that fill added, with the cell each copies and the distance | review |
| `wacc_by_country_and_technology_form.xlsx` | The form for rates by place (a country, a region within it or a site) and group of technologies, and land rents by place, to be filled by the people who estimate them: a workbook with what to fill, the technologies, the form itself with three example rows, and the countries (below; `python -m model.finance_template`, 20 November 2026; `*_provenance.json`) | for Luke, for the finance case of the green-serval paper |
| `hatton2026_wacc_by_country.csv` | Luke Hatton's rates for 2026 by country and technology for the land plants (onshore wind as their `wind`), real and after tax: his draft of 26 November 2026 (`data/CoC_LandCost_Extract_For_Carlo.csv`), nominal rates in US dollars after tax from CCG's FinCoRE tool, made real at 2.33 % (`python -m model.finance_template tables`, below; 26 November 2026; `*_provenance.json`). Of the 238 codes, 174 take his rows, 63 the median of their region's countries in his draft and Antarctica each technology's highest rate; `rate_group` and `rate_basis` give each rate's source | the campaign's `finance` and `all` from 26 November 2026 |
| `hatton2026_wacc_sea_cells.csv` (by cell, gitignored) | The same rates for the 40,197 sea cells, offshore wind as their `wind`: each cell takes the rates of its zone's sovereign, and a cell in international waters the 90th percentile of each technology's rates (15.6 % real for offshore wind, as in Ghana or Liberia; Luke's highest, Lebanon's, is 29.1 %) | the sea runs of `finance` and `all` |
| `hatton2026_land_rent_by_country.csv` | The rents of Luke's draft by country (the World Bank's farmland value of 2025, CWON 2024, times 4 %), as sent and in the site-cost table's 2020 dollars per km² a year (`land_rents`, below); his 34 rents filled with the median, and the 64 codes without a rent, pay none | no run: no case pays a land rent |

**The form for rates by place and technology.** One row for each place that has values, with the
columns:

- the place: `iso3` and `country` (Natural Earth's 1:10m map), and for a rate that covers part
  of the country, `region` (a state, province or other region within it, by name or ISO 3166-2
  code) or `latitude` and `longitude` (a site, in decimal degrees);
- a rate in % a year for each group of technologies, `solar_pct` (`solar`, `solar_tracking`),
  `onshore_wind_pct` (`wind` of the land plants), `offshore_wind_pct` (`wind` of the sea plants),
  `battery_pct` (`battery_storage`, `battery_pcs_charge`, `battery_pcs_discharge`),
  `hydrogen_pct` (`electrolysis`, `hydrogen_compression`, `compressed_hydrogen_store`,
  `hydrogen_from_storage`, `hydrogen_fuel_cell`) and `ammonia_pct` (`ammonia_synthesis`,
  `ammonia`); `all_pct`, one rate for the whole plant, which also stands for every group left
  blank;
- `land_rent` and `land_rent_unit`, the annual rent of land for a solar or wind farm and its
  unit: a currency with its price year, paid per area or per MW (for example `EUR2024 per hectare
  a year`; euros per hectare a year in money of the row's year where the unit is blank);
- `rate_year` (the year of the rates and the rent), `source` and `notes`.

Three example rows, whose `source` is `Example`, show a whole country, a region and a site;
`read_form` reads the workbook back, or a CSV with these columns or the workbook's headings, without
the examples; Source and Notes may be missing, as in the draft of 26 November 2026.

The workbook holds the form in its sheet Rates: the examples in grey, then 500 empty rows, with
checks on the rates (0.5 to 50 % a year), the rents, the codes and the coordinates.
Its sheet Read me describes the form (rates in % a year on any basis named in Notes, their year,
one rate for the whole plant where there is no split, the place each row applies to, the land
rent, its unit, how it is converted to 2020 euros and what it adds per tonne) and how gaps are
filled. Its sheet
Technologies says what each group covers in the plant, the lifetimes of its components in the
model and its share of the plants' cost (`technology_table`): on land, solar PV 31 %, hydrogen
29 %, ammonia 21 %, onshore wind 16 % and the battery 3 %; at sea, offshore wind 58 %. Its sheet
Countries lists, for reference, the 217 countries and territories whose rate a run uses: the 214
that hold land cells and 3 whose zones hold only sea cells (`country_table`). They are ordered by
the potential of each country's land plants among the lowest-cost 2,000 Mt/yr of `site` (water and
construction costs that vary by location, at a uniform 5 %): 26 countries hold that supply, Chile,
Egypt, Saudi Arabia, Peru and Namibia the most. The sheet gives that potential
(`site_lowest_cost_supply_mt`), `land_cells` (of the 16,885), `sea_cells` (of the 40,197, in the
zones whose sovereign is the country; the other 24,254 are in international waters),
`ameli_region`, Ameli et al.'s rates in % (`ameli_reduced_pct`, `ameli_lowcarbon_pct`) and
`sovereign_iso3`.

Rates may come on any basis, named in Notes or by their source. Nominal rates become real with
`real_rates` (Fisher equation), at the expected inflation of their currency
(`currency.expected_inflation` in `parameters.yaml`: for US dollars the mean 10-year breakeven
inflation rate of 2025, 2.33 %). Rates after tax stay after tax, since the model leaves out taxes,
as IRENA's levelised costs use real after-tax rates (IRENA 2024, Renewable power generation costs in
2023). Luke Hatton's draft of 26 November 2026 is nominal, in US dollars and after tax: CCG's
FinCoRE tool builds it on the 10-year US Treasury yield and applies the tax shield to debt, as in
IRENA's cost-of-financing survey (IRENA 2023, equation 1). Ameli et al.'s rates, also after tax by
their equation 1, are used as published, since their paper does not say whether they are nominal
or real.

A filled form becomes finance tables with

    python -m model.finance_template tables --form <filled form> --name <name> \
        [--nominal <currency>] [--drop <iso3> ...] [--repeated-rents-are-fills]

which writes `<name>_wacc_by_country.csv` (the land plants), `<name>_wacc_sea_cells.csv` (the sea
plants) and `<name>_land_rent_by_country.csv` here, each with a provenance file
(`finance_template.write_tables`). `--nominal` makes the rates real first (`real_rates`). Then:

- each technology of a group takes the country's rate for the group, or else its Whole plant rate
  (`all_pct`); the land plants' `wind` takes onshore wind, the sea plants' offshore wind;
- a country without either takes the median of the group's rates of the form's countries in its
  Ameli region (`ameli_region` of the sheet Countries), or Ameli et al.'s current rate of the
  region where none of them has one; Antarctica, which has no region, takes the group's highest
  rate;
- the penalty components (`penalty_link`, `accumulated_penalty`) and any technology the table does
  not name take the row `all`: the country's `all_pct`, or else the mean of its group rates; they
  are never built, so their rate does not change the results;
- each sea cell takes the rates of the sovereign of its exclusive economic zone, technology by
  technology, and a cell in international waters the 90th percentile of each technology's rates
  (`offshore.international_waters_rate_quantile` in `parameters.yaml`: a high rate, but not that
  of a country at war; `sea_finance_table` of `model/sea_cells.py`, which gives the Ameli tables
  above byte for byte, since for them it is the highest rate);
- rows for regions or sites are refused until their boundaries and a rule for the cells near a site
  exist, and rows for a part of a country whose own row the form gives are left out with `--drop`
  (Luke's draft gives Ras Al Khaimah and Sharjah beside the United Arab Emirates).

No case pays a land rent (decided 27 November 2026). The land rent table by country states the
form's rents in the site-cost table's 2020 dollars per km² a year (`land_cost_usd_per_km2_year`,
`land_rents`): in 2020 euros by the currency rule (`currency` in `parameters.yaml`,
`model.parameters.eur2020_per`), per km² (100 hectares or 247.1 acres; rents per MW are not read
yet), then in 2020 dollars at the rate at which the model turns them back into euros, 0.875506
EUR/USD. With `--repeated-rents-are-fills`, a rent that two or more rows share is a fill, not a
country's own value, and pays none. The land rent sensitivity charges a share of the revenue of
the plant's PV and wind instead (`model/land_rent.py`, `land_rent` in `parameters.yaml`), added
after the solve.
The water pipelines keep the 5 % of `site_costs.water_pipeline.discount_rate`
in `parameters.yaml`.

## `site_costs/`: location factors

The tables behind the equipment, installation and slope multipliers and the water price: the
AEMO consultants' location-factor tables (transcribed), the per-cell geography (travel times,
port distances, water), the remoteness fit and the site-cost table of the October land build.
`site_costs/README.md` describes each file.

## `weather/`

| File | Description | Used by |
|---|---|---|
| `era5_point_weights_1deg.csv` | For each of the 10,971 cells with at least 1 % water, the land and total area weights of the 25 ERA5 points (0.25 degrees) inside it, from the Global Lakes and Wetlands Database v2 (`python -m model.weather_land weights`) | the land correction of the weather profiles (`arc/jobs/10_weather_land_correction.sh`) |

## `cells/`: cell and country lists

| File | Description | Used by |
|---|---|---|
| `cell_countries.csv` | Each cell's country for the 54,360 cells of the land tables: the country or territory covering most of the cell in Natural Earth's 1:10m map (`data/README.md`; `assignment` overlap), else the country of the nearest such cell, with the distance (`nearest`: the sea of the land tables' rows; 27 of the 16,885 run cells). A territory keeps its own ISO 3166 code; an area without one takes the code of the country ISO 3166 counts it in (Somaliland Somalia, Northern Cyprus Cyprus, Kosovo Serbia) or, for a dependency, its sovereign's; areas without any code are left out (`python -m model.countries`, 13 November 2026; until then Natural Earth's 1:110m map, with 653 run cells by the nearest rule) | finance tables by country; the results' country column (overlap cells only) |
| `un_m49_regions.csv` | The UN's standard regions (M49, United Nations Statistics Division): each country's or area's region, sub-region and intermediate region by ISO-alpha3 code, as published on the M49 overview page (248 rows, retrieved 10 Nov 2026; `un_m49_regions_provenance.json`). M49 does not list Taiwan, which `model/results.py` gives the region of its neighbours | the regions of the results notebook (`results.cell_regions`) |
| `country_reference_20261113_v1.csv` | The 238 names of the cell-country table with their codes (`python -m model.countries`) | the supplier export of runs solved with the cell-country table of 13 November 2026 (`model/suppliers.py --country-reference`) |
| `country_reference_20260928_v1.csv` | 194 country names with their ISO 3166 alpha-3 codes: the September export's 177 and the aliases its provenance file lists | the cell-country table until 13 November 2026; the supplier export of the runs solved with it |
| `diagnostic_cells.csv` | Three cells (Atacama, north-west Australia, central Australia) | the smoke and diagnostic stages (`arc/submit_lory_sequence.sh`) |
| `diagnostic_cells_sea.csv` | Three sea cells, one per depth class: Dogger Bank (fixed), the Kerguelen shelf (floating, remote) and the mid-Atlantic near the Azores (deep) | the smoke and diagnostic stages of a sea run (`--diagnostic-locations`) |
| `validation_cells_step4.csv` | 1,317 cells (`group`): all of Australia's 786 run cells of the October land table, and 562 of the 563 cells of the legacy sample (`legacy_lcoa/cells_sample_v1.csv`: the three focal cells plus 80 cells from each 10-degree band of absolute latitude between 0 and 70 degrees, drawn on 15 September 2026 from the 15,377 cells of the published supplier table; one has no suitable land in October); 31 cells are in both | the four-hour against hourly comparison of campaign step 4 (`--global-locations`) |

## Left at the top level

`spatial_cost_inputs.csv` (76 MB) holds the per-cell spatial costs of the removed notebook 02.
Only `reconciliation/coast_inland.py` reads it; both go in step 6 of `CAMPAIGN_PLAN.md`.

## References

- Ameli, N., Dessens, O., Winning, M., Cronin, J., Chenet, H., Drummond, P., Calzadilla, A.,
  Anandarajah, G. and Grubb, M. (2021). Higher cost of finance exacerbates a climate investment
  trap in developing economies. *Nature Communications* 12, 4046.
  https://doi.org/10.1038/s41467-021-24305-3
- Bolinger, M. and Bolinger, G. (2022). Land requirements for utility-scale PV: an empirical
  update on power and energy density. *IEEE Journal of Photovoltaics* 12(2).
  https://doi.org/10.1109/JPHOTOV.2021.3136805
- Danish Energy Agency. Technology Data: generation of electricity and district heating;
  renewable fuels; energy storage. The sheets used are named in each YAML.
- Way, R., Ives, M. C., Mealy, P. and Farmer, J. D. (2022). Empirically grounded technology
  forecasts and the energy transition. *Joule* 6(9), 2057-2082.
  https://doi.org/10.1016/j.joule.2022.08.009
