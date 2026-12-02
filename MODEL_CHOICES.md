# Modelling choices of the improved green-lory model

One list of the choices behind the improved runs: which are settled, and which are open. Once
the open ones are settled, this file becomes the model specification and the repository
reorganisation (README, "Planned layout") starts. Written 6 October 2026 from the decisions of
16 September to 5 October; dates say when a choice was made. "Cost to change" says whether
changing the choice needs only post-processing of the existing key surfaces or a new solve.

## Settled

| Choice | Decision | Since | Where it is set |
|---|---|---|---|
| Technology costs | DEA 2050; Way 2050 only for the reconciling run | 16 Sep | `tech_yaml` in `runs.yaml` |
| Plant values checked (D9) | DEA costs per unit of hydrogen or ammonia converted from LHV to the model's HHV buses (hydrogen tank, Haber-Bosch); DEA's compressor with its own electricity use (9.1 %); Haber-Bosch minimum load 20 % (DEA) and ramps 20 %/h (Armijo and Philibert 2020); key-run LCOA -19 to -22 EUR/t at the focal cells. Ammonia tank 260 EUR/MWh (Fletcher et al. 2023, 3,000 AUD/t), which the October campaign used; revised on 28 and 29 Oct (next row) | 14 Oct | `inputs/tech/tech_config_ammonia_plant_2050_dea.yaml`; `CAMPAIGN_PLAN.md` section 4 |
| Inputs shared with green-caribou | aligned, all in EUR2020: ammonia tank 250.4 EUR/MWh (IEA 2019 import-terminal tank, 1,565 EUR2020/t, 4 % O&M; 80.3 on 28 Oct, from green-caribou's earlier Cesaro 2022 value); electrolyser efficiency 0.828 on HHV and fixed O&M 4 % (DEA rows 11 and 36); battery other project costs on the energy store (DEA note M); hydrogen tank 12,133 EUR/MWh and compressor 152.1 kEUR/MW (DEA 151a's 2050 component rows carry the 2020 price update twice); compressor lifetime 25 years and fixed O&M 1.2 % (DEA 151a text, Table 7). Pressure (30 Oct): the electrolyser delivers about 30 bar, as DEA assumes (renewable fuels catalogue, chapter 1.1, p. 30; sheet 5.4, note C), so Haber-Bosch has no feed compressor and DEA's synthesis and ASU electricity, 0.0872 MWh per MWh of ammonia (0.545 MWh/t; 0.16 before, the legacy value), and the storage compressor starts at 30 bar (54.5 kEUR/MW, 0.0327 MWh/MWh, isothermal scaling as in green-caribou); green-caribou adopts the same. Currency: the shared rule (row below). Key-run LCOA at the focal cells, all changes since 28 Oct: -4.6 (Chile), -5.8 (Pilbara), +1.7 EUR/t (central Australia). Different on purpose: the discount rate (green-caribou 7 % flat, as PyPSA-Earth), green-caribou's 2050 battery scenario (a tenth of its 2030 cost) and the energy basis (HHV here, LHV there; the values agree once converted) | 28 Oct, 29 Oct, 30 Oct | `inputs/tech/tech_config_ammonia_plant_2050_dea.yaml`; `CAMPAIGN_PLAN.md` (28 and 29 October) |
| Currency | EUR2020 for LCOA. A cost in another currency or price year is converted at the ECB's annual rate of its price year, then brought to 2020 with the euro-area HICP, the rule shared with green-caribou (30 Oct; the water pipeline's dollars were escalated with the US CPI until then, 0.5 % more). Results in another currency or year: divide by one factor (`model.parameters.eur2020_per`); the design does not change. The supplier table for the green-porpoise network model (each cell's LCOA and capacity, `suppliers_USD2018.csv`) is in USD2018, the network model's currency, converted by the same rule (0.8595 EUR2020 per USD2018, `EUR2020_PER_USD2018` in `model/suppliers.py`; the Way factor 0.9024 until 30 Oct, which the legacy runs and the reconciliation keep): 5 % higher in USD2018 than before | 23 Sep, 30 Oct | `currency` in `inputs/parameters.yaml`; result columns, contract export (`model/suppliers.py`) |
| Finance | uniform 5 % WACC as the base: Ameli et al.'s (2021) costs of capital reduced by policy, 5.1 % in most regions, rounded, the rates of the published network (Verschuur et al. 2024): a rounded, non-profit-oriented cost of capital (16-23 Sep; Carlo, 1 Dec), which green-serval-paper states without a source; from 26 November 2026 the campaign's finance runs (`finance`, `site+finance`) take Luke Hatton's rates by country and technology for 2026 (CCG's FinCoRE tool: nominal, in US dollars, after tax), made real at the 2.33 % expected inflation of US dollars and kept after tax as in IRENA's levelised costs; countries he does not give take the median of their region's countries in his table, and plants in international waters the 90th percentile of each technology's rates, a high rate but not that of a country at war (27 Nov; 15.6 % for offshore wind, where his highest, Lebanon's, is 29.1 %; `model/finance_template.py`, `finance_table`; `inputs/README.md`). Ameli's reduced WACC by country, the series of Verschuur et al. (2024) and the finance case from 11 to 26 November, and their low-carbon (current) WACC were sensitivities from 26 November (Carlo: "Luke's capital costs. Ameli as a sensitivity in appendix"); on 2 December their campaign runs were dropped and only the reconciliation runs keep Ameli's reduced rates (Carlo: "just keep the ameli runs needed for reconciliation, drop the others"), since the reduced series is 5.1 % in 11 of 16 regions and brought `finance` and `site+finance` within 1 % of `base` and `site`; the papers compare Luke's rates with Ameli's in a sentence, which needs no runs. Each cell's country comes from Natural Earth's 1:10m map of countries and territories, and each country takes the region of its sovereign in Ameli et al.'s list of the countries of each TIAM-UCL region (Supplementary Table 4), or the list's catch-all for its continent, on land as at sea (`model/countries.py`; Carlo, 13 Nov: "use a dataset to assign countries to territories all over rather than edit one by one") | 5 Oct, 14 Oct, 11 Nov, 13 Nov, 26 Nov, 2 Dec | `interest_rate` (uniform) or `finance_csv` (by country) in `runs.yaml` |
| Time resolution | hourly, one weather year (2019); a four-hour step lowers LCOA by 2.1 % at the median and raises supply by 11 % (step 4, 1,317 sampled cells: Australia and a latitude-stratified global sample), so it is not used | Sep, 14 Oct | `time_step_h` |
| Weather of coastal cells | the 1-degree profiles average the cell, sea included; for the campaign the profiles of cells with at least 1 % water are rescaled to their land with ERA5 at 0.25 degrees | 8 Oct | `weather_land_correction`; thresholds in `inputs/parameters.yaml` (weather) |
| PV | fixed tilt only; tracking-only is a named sensitivity; the optimiser does not choose between them | 16 Sep | `pv_policy`, plant bundle |
| Tracking footprint | 1.458 x the fixed-tilt area (Bolinger and Bolinger 2022) | 16 Sep | `inputs/tech/tech_config_ammonia_plant_2050_dea_colocated.yaml` |
| Wind/PV land sharing | co-located: only the wind direct-impact share (0.03 of the footprint, Denholm et al. 2009) excludes PV | 16 Sep | `land_allocation` |
| Land table | centred 1-degree cells; MODIS MCD12C1 2022 with the Table-2 factors; WDPA exclusions counted on land only (water inside protected areas left out since 8 October); land above 20 degrees excluded (15 until 7 October) and the land's share in three slope classes recorded | 16 and 23 Sep, 7-8 Oct | `land_table` in `runs.yaml` (the October build, `land_center_slope20_20261008_v2` on ARC, for the campaign); the rules in `inputs/parameters.yaml` (land) |
| Land share | 20 % of suitable land as the base, 2 % as the sensitivity | 16 Sep | `land_share`, `land_table` |
| Land and capacity | land applied after the solve; capacity = the 1 Mt/yr reference design scaled until it fills the land, stated as a conservative lower bound, with the three-cell finite-site curves quoted as its bias (at 2 %: Atacama 3.4 against 4.0 Mt/yr feasible, northwest Australia 1.17 against 1.75, central Australia 0.38 against 2.0; approximate, the two use different cost sets) | 5 Oct | `land_constraint`, `capacity_rule` |
| Water | flat 2 EUR2020/m³ (1.62 m³/t: DEA 2050 electrolysis, 9.0 kg of water per kg of hydrogen, air-cooled; 1.5 until 15 Oct) in the headline LCOA. Spatial runs: the same cost, the treated-water cost, at the nearest source plus a pipeline (TWDB Uniform Costing Model, 1.72 USD2020/m³ per 100 km at multipliers of 1 and 5 %), its capital annualised at the cell's cost of capital, the rate of PV and onshore wind (5 % in the site-cost tables and the runs with one rate): set by the run itself after the solve (`surface.cell_water_price`, from the reruns of 1 Dec 2026; water does not enter the solve), and for the runs before them by `suppliers.price_water_at_cost_of_capital`; sources are the sea and permanent lakes and reservoirs covering at least 10 % of a cell (Global Lakes and Wetlands Database v2, classes 01-03 and 06; saline lakes only where the JRC Global Surface Water shows water at least half the time) and large rivers covering at least 1 % (classes 04-05), not ephemeral lakes or salt pans; the treated-water cost the same at sea, lake and river: the cost of desalinated water, which at lakes and rivers leaves fresh water to other users (**state in the paper**; named on 2 Dec, the source price before); no pumping for the elevation gain | 23 Sep, 7-9 Oct, 15 Oct, 1-2 Dec | tech YAML, `site_costs_in_headline`; `inputs/parameters.yaml` (water_sources, site_costs.water_pipeline); `CAMPAIGN_PLAN.md` section 0b |
| Site factor, land rent | flat build cost (multiplier 1), no land rent. Spatial runs: the site factor, the product of remoteness, cold and slope (named on 2 Dec; "construction" before): one remoteness factor on the equipment and installation parts alike, by travel time to a city of 20,000 (x2 at Shamattawa, 0.85 days; from 3 November to 1 December equipment took x1.6, the transportation element alone); a cold factor by each cell's coldest hour of 2019 in the ERA5 data of the weather profiles, linear from 1 at the coldest hour of Corpus Christi's cell to 1.25 at Yamal's, the two plants of the comparison that gives the 25 % (a step at 60 degrees or 3,000 m until 1 December); and a slope factor on the build part of PV and wind (`model/README.md`, cost mechanisms). No case pays a land rent (Carlo, 27 Nov: "zero base"). A sensitivity adds one after the solve, so it needs no run; it is an upper bound on what the rent would add to a plant designed with it. Each land plant pays a share of the revenue of its PV and wind, as the owners of land under solar and wind farms in the US and Europe are mostly paid, valued at their cost, since the plant sells no electricity: 3.9 % (the capacity fee of the US Bureau of Land Management on federal land) and 10 % (German onshore wind leases). It adds 3.98 and 10.19 EUR/t on average to the lowest-cost 2,051 Mt/yr of `site` (1.3 and 3.4 % of their LCOA). The Navajo Nation's lease for a solar farm, 545 USD/acre a year, on all PV land and a tenth of the wind spacing area, would add 5.66 EUR/t, 5.6 % of the cost of their PV and wind (`model/land_rent.py`). Plants at sea pay none | 23 Sep, 7-8 Oct, 3 Nov, 27 Nov, 1 Dec | `cost_scope`, `site_costs_csv`; `inputs/parameters.yaml` (site_costs, land_rent); `model/land_rent.py` |
| Cells | onshore cells with suitable land (16,509) | 23 Sep | `--global-locations`; the rule in `inputs/parameters.yaml` (run_cells) |
| Grid | no grid backstop | Sep | wrapper |
| Networks | 1 Mt/yr supplier cutoff; the campaign networks use the corrected equations (`--corrected` of `legacy_gpo` in green-porpoise) solved to within 1 %, with the sea plants as further suppliers; the September networks used the deposited equations, accepted at the deposit's 1.5 % gap; each run's gap reported. Each land supplier takes the country covering most of its cell, the country the runs report since 13 November; the tables of runs made before then are relabelled when exported (29 Nov, `--cell-countries`), and the 27 coastal cells that no country covers are left out (on all the land, 2 plants of at least 1 Mt/yr, 3.5 Mt/yr). green-porpoise's linopy model (`src/green_porpoise/`) takes the same tables and checks their provenance files | 16 Sep, 5 Oct, 14 Oct, 11 Nov, 29 Nov | `network_defaults` and the networks in `runs.yaml`; `model/suppliers.py` |
| Water delivery alone, site factor alone (water alone and construction alone until 2 Dec) | no runs of their own: base's plants with site's water cost, and site's plants with base's water cost, since water does not enter the solve; green-serval-paper splits the cost the same way (`model/results.py`, `cost_factors`). Site's water cost includes the site factor on the water pipeline's capital, so water delivery alone carries that part of the site factor's cost (a median 0.96 EUR/t for its 4,000 lowest-cost suppliers, before the reruns of 2 Dec). At sea the two water costs are equal (seawater at the plant) | 1 Dec | `water_from` in `runs.yaml`; `python -m model.suppliers combine` |

The capacity choice above replaces section 7.2 of the archived 16 September decision, which
named land-enforced finite-site solves; `reconciliation/DECISION.md` states it.

## Open

### 1. Fixed-PV power density (agreed 5 Oct to keep one rule; value open)

Three latitude-packed rules are in use, which differ in their equator value:

| Rule | At the equator | At 23° | Used by |
|---|---|---|---|
| run-time recomputation from the YAML (0.01 km²/MW) whenever a land table has no `solar_density_method` column | 100 MW/km² | 73.6 MW/km² | every `run_global` surface, including the key runs; pilot v6 |
| land-table column (First Solar module packed after van de Ven 2021) | about 106 | about 78 | the legacy stated method (legacy key run) |
| literal paper reading (9 km²/GW at the equator) | 111 | 83.45 | pilots v1 to v5 |

Empirical check: Bolinger and Bolinger (2022) give a 2019 US median of 0.35 MWdc/acre for fixed
tilt, 87 MWdc/km²: above all three rules even at 23°, although US latitudes need wider row
spacing than 23°.

Recommendation: keep the land-table column as the single rule (written once into the land table
with `solar_density_method`, run-time recomputation removed). It is the paper's stated method,
the legacy stated method uses it (so the legacy/green-lory comparison carries no density
artefact), and the empirical median says it is not optimistic. Before comparing with Bolinger,
settle whether the model's PV megawatts are AC or DC: Salmon's profiles are DC output per MW of
modules (`data/README.md`) and the ERA5 profiles output per MW of AC (`CAMPAIGN_PLAN.md`, section
7a), and a DC/AC ratio of 1.25 changes the comparison more than the choice between these rules.

Cost to change: post-processing. The key surfaces solved without land, so PV-limited capacities
scale by the density ratio (+6 % for the recommended rule); new supplier tables and four
network jobs (about 2 h each).

### 2. Weather data

Every run, legacy and green-lory, uses the 2019 profile stack made for lcoa-opt (wind x 0.93
wake factor, PV normalisation undocumented). The ERA5/atlite 2019 capacity factors on ARC give
7 to 9 % lower fixed-PV and 26 to 38 % lower raw wind capacity factors at the focal cells, have
no tracking field, and have never been run through a solve. The choice does not affect the
legacy/green-lory comparison (both use the same stack), but it moves absolute LCOA more than any
other open item.

Recommendation: keep the legacy stack for the comparison notebook. For the improved model,
decide whether the papers quote absolute LCOA; if they do, run the 563-cell legacy sample with
both weather sources first (small runs) and adopt ERA5/atlite if the difference holds
globally.

Cost to change: a weather loader for the atlite tiles, then new global solves (about 3 h on four
48-core jobs per surface, each submitted only with your confirmation).

### 3. Which further surfaces the papers need

The 16 September plan (`reconciliation/archive/2026-09/PLAN_GLOBAL_CAMPAIGN_20260916.md`
section 4) proposed eight surfaces S1 to S8 (2030 and 2050; finance; spatial build and
remoteness; spatial water; 2 % land). The three key surfaces cover S1, S3 and S8. Open: whether
the sensitivity paper needs the spatial surfaces (S2, S4, S5) and the 2030 surfaces (S6, S7).
The spatial ones wait for a review of their inputs: travel time to the nearest city is doubtful
as remoteness for coastal greenfield ports, and the water-access costs are unreviewed.

Recommendation: fix this list before the workflow is written, because each surface becomes a
run id; keep offshore cells out until bathymetry exclusions and costs exist. See the next
section for the sensitivity paper.

### 4. Smaller open items

- Co-location reference: the 0.03 wind direct-impact share rests on Denholm et al. (2009); a
  better source is a to-do. Post-processing only.
- Capacity range: the scaled design is a lower bound; a per-cell energy-ceiling upper bound is a
  cheap addition if a reviewer asks for a range. Global finite-site curves are not proportionate.
- The legacy key run's id says `way2050` although it reads the x_Cost sheet (`xcost45`). Keep
  it (results are filed under it) or rename with the old id as an alias.

## Next step: the global LCOA heatmap sensitivity paper

With land applied after the solve, LCOA does not depend on the land table, the land share or
the PV density: those change capacity only. The heatmaps of a cost-sensitivity paper therefore
depend on the weather (open item 2), the technology costs and the cost mechanisms (finance,
build and remoteness, water), not on the land choices still open. In order:

1. **Weather basis.** Run the 563-cell legacy sample (`legacy_lcoa/cells_sample_v1.csv`) with the
   improved settings on the legacy stack and on the ERA5/atlite capacity factors (small runs).
   If the difference holds, the paper's surfaces should use ERA5/atlite, and they need a
   tracking field for the tracking sensitivity.
2. **Review the spatial inputs** before any spatial surface: remoteness for coastal cells
   (distance to a port instead of travel time to a city) and water access (desalination plus
   pipeline from the coast).
3. **One-at-a-time surfaces against S1** (`gl_dea2050_wacc5_bflat_wflat_land20c_fixed`), each a
   new run id in `runs.yaml` with a run-store row: build and remoteness alone (S4), water alone
   (S5), all spatial mechanisms (S2), and DEA 2030 (S6). For finance, Ameli's reduced WACC is
   5.1 % almost everywhere, so it moves the median LCOA by under 1 % against uniform 5 %; a
   borrowing-cost sensitivity needs Ameli's low-carbon (current) WACC series (8 to 12 % in the
   regions that matter; `inputs/finance/ameli2021_lowcarbon_wacc_by_country.csv`) or a
   uniform 10 %. A tracking-only twin of S1 is worth adding: tracking changes the ranking of
   PV-only regions (Chile) against wind–PV hybrids (`reconciliation/DECISION.md` section 3).
4. **Figures**: LCOA maps and maps of the change against S1 for each mechanism, the mechanism
   that dominates each cell, and cost-quantity supply curves by region at 2 % and 20 %.

Each hourly 16,509-cell surface is a global submission (confirm each); about 580 CPU-hours in
September for 52,702 cells, so fewer for the onshore subset.

## Structure

Not modelling choices, but they decide what the reorganised code looks like.

Done on 6 October: the plant bundles live in `model/plants/`; the dead functions and the unused
Pyomo import are gone from `model/`.

Done on 7 October (CAMPAIGN_PLAN.md step 2; the focal-cell regression reproduces the accepted
results):

1. **One source for plant parameters.** One plant bundle, `model/plants/ammonia_plant_1mt/`;
   each run takes the link efficiencies from its YAML recipe and the tracking switch from its
   `pv_policy`. The load stays in the bundle (1 Mt/yr for every run).
2. **One capacity column family.** The `max_*` columns are gone; the QA gate checks the
   `scaled_design_*` columns.
3. **Grid backstop.** Removed: the plant has no grid imports and nothing can switch them on.
4. **Dead options.** Removed: the south-west cell anchor, the conservative union fallback, the
   `aggregation_count` plumbing, the netCDF land-cover path and the unused land-build options.
   Still to settle with open item 1: the run-time PV density recomputation.
