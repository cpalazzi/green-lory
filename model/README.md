# model/: the green-lory plant model

The package computes, for each 1-degree cell, the levelised cost of ammonia (LCOA) of a plant
powered by wind and PV, and how much ammonia the cell's land can supply. Modules, in the order
a run uses them:

| Module | Role |
|---|---|
| `parameters.py` | The modelling assumptions other than technology costs and the physical constants, read from `../inputs/parameters.yaml`; every module takes its values from there |
| `config.py` | Paths (data, inputs, plant bundle), the default YAML and bundle, the slope classes, physical constants |
| `technology.py` | The technology YAML (with `extends:`): every technology's values onto the plant bundle's network (link efficiencies from each link's recipe, minimum loads, ramp limits, standing losses), annualised costs, and the per-cell override table (interest rates, build-cost multipliers, water and land prices) |
| `countries.py` | Each cell's country, one assignment for finance tables by country, results and supplier tables (`inputs/cells/cell_countries.csv`, `python -m model.countries`) |
| `finance_template.py` | The form for rates of the cost of capital by place and technology and for land rents (`python -m model.finance_template`), and a filled form as finance tables and land rents (`python -m model.finance_template tables`; `../inputs/README.md`, finance) |
| `weather.py` | Hourly PV and wind profiles of a cell from the NetCDF stack, and block averages for coarser steps |
| `weather_land.py` | The land correction of the profiles of cells with water: point weights from the lakes database, factors from ERA5 at 0.25 degrees (an ARC job) |
| `plant.py` | One plant at one cell: the PyPSA network from the plant bundle, its constraints (Haber-Bosch ramps, battery coupling, land in the solve), the Gurobi solve and its acceptance check, the plant results |
| `accounting.py` | After the solve: cost splits (equipment, installation, O&M, interest), water and land costs in the headline, grid-use classification |
| `land.py` | Land budgets per cell (co-located or exclusive wind and PV land), the capacity rules (`scaled_reference_design`, `solved_quantity`), loading and checking land tables |
| `land_table.py` | Building land tables from MODIS land cover, WDPA protected areas and GEBCO slope classes (`python -m model.land_table --help`) |
| `site_costs.py` | Every location factor of the cost in one table per land build: equipment (port), installation (city), slope, water (`green-lory site-costs`; the cost mechanisms below) |
| `land_rent.py` | The land rent sensitivity: each plant's rent per tonne at a share of the revenue of its PV and wind (`rent_per_tonne`), and at a rent per area, the Navajo Nation's lease for a solar farm (`lease_per_tonne`, a check); no run pays a rent |
| `site_geography.py` | The per-cell and per-site inputs of the site costs, read once from global rasters, and the remoteness fit (`python -m model.site_geography --help`) |
| `sea_cells.py` | The inputs of a sea run from a land table: which cells hold a sea plant, the sea as wind area, wind's costs and the plant multiplier by depth class. `python -m model.sea_cells --land <table> --land-output <csv> --site-costs-output <csv> --locations-output <csv>` |
| `surface.py` | Running the plant over many cells, serially or in forked workers, with a numerical retry chain (`python -m model.surface --help`) |
| `runs.py` | Run definitions (`../runs.yaml`) and the execution record (`../run_store.csv`); the `run_surface` arguments of a defined run |
| `results.py` | Reading results by run id: surfaces, network suppliers, rows at the focal cells, coast against inland; the maps, supply curves and tables of `../notebooks/results.ipynb` (`plot_maps`, `plot_supply_curves`, `summary_table`); `lowest_feasible_plant` gives one plant per cell from a land and a sea run, for combined maps |
| `suppliers.py` | A QA-passed surface as a supplier table of the green-porpoise network model (`export`), post-hoc land-share variants (`derive`), and one run's plants with another run's water cost (`combine`: water delivery alone, site factor alone); the network runs in the green-porpoise repository. A sea run joins with `--sea-surface`, its plants as separate suppliers. |
| `cli.py` | The `green-lory` command: `list`, `show`, `table`, `status`, `path`, `run`, `map`, `site-costs`, `shell` |

`plants/ammonia_plant_1mt/` is the plant; its README lists what the bundle fixes and what each
run sets from its YAML. Runs are data: `../runs.yaml` gives every setting of every run by id,
and the ARC job `../arc/jobs/01_run_global.sh` passes one run's settings to
`surface.run_surface`; `green-lory run <id> --cell=lat,lon` does the same at a few cells locally. Options and result columns are described in `../GLOSSARY.md`, the open
modelling choices in `../MODEL_CHOICES.md`.

## One cell, step by step (`surface.run_cell`)

1. Copy the base network: the plant bundle with the YAML's link efficiencies and the run's PV
   policy, read once per run.
2. Set the costs: every YAML cost annualised at its default interest rate
   (`technology.apply_base_costs`), then the cell's overrides: its interest rates, and, in runs
   with site costs, the equipment part times its equipment multiplier and the installation
   part times its build multiplier (`technology.apply_cell_overrides`; see the cost mechanisms
   below).
3. Read the cell's land row. With `after_solve` (all campaign runs) the land does not limit the
   design; with `in_solve` it bounds wind and PV inside the optimisation.
4. Solve the plant for the cell's year of weather (`plant.solve`).
5. Complete the accounting: water and land costs, cost shares, grid use (`accounting.py`), and
   the capacity: the 1 Mt/yr design scaled until it fills the cell's land (`land.py`).

## Site costs: the cost mechanisms

Runs with site costs (the campaign's `site` and `site+finance`) read a site-cost table built for their land
table (`green-lory site-costs --land <table> --output <csv>`, `site_costs.py`); flat runs (`base`,
`base_4h`) have none and use the YAML's uniform water price. Each technology's overnight cost is
`tech_cost_per_mw` x equipment multiplier + `build_cost_per_mw` x build multiplier, annualised
at the cell's interest rate; fixed O&M is a share of that cost, so it follows both multipliers
(`technology.apply_cell_overrides`). The result rows report the capacity-weighted
`equipment_cost_multiplier` and `build_cost_multiplier` applied (`accounting.cost_splits`).
Remoteness, cold and slope together make the site factor; with water delivery they make the site
costs of the `site` case (`../GLOSSARY.md`, Sources and terms).

| Mechanism | Acts on | Module and function | Input | Reference |
|---|---|---|---|---|
| Remote factor (transport, labour, materials, mobilisation) | `tech_cost_per_mw` and `build_cost_per_mw`, every technology: one factor on both parts | `site_costs.remote_multiplier`: 1 + log(1 + d) / log(1.85), d the travel time in days from a city of 20,000 (`site_costs.travel_min_to_city`): the raster's, otherwise the nearest port's plus the sea leg at 20 km/h | `../inputs/site_costs/cell_geography.csv` (median over the cell's land) and `../inputs/site_costs/port_travel_times.csv`, from Nelson et al. (2019) and `../data/ports/verschuur2024_ports.csv` | x2 at Shamattawa (0.85 days), its x1.99 rounded (DIAND Cost Reference Manual, 1996); one factor on both parts since 1 December 2026 (from 3 November equipment took the transportation element alone, x1.6) |
| Cold | `tech_cost_per_mw` and `build_cost_per_mw`, every technology | `site_costs.cold_rule`: 1 where the cell's coldest hour of the weather year is no colder than that of Corpus Christi's cell, x1.25 where it is at least as cold as Yamal's, linear in between (`site_costs.cold_anchors`; a step at 60 degrees or 3,000 m until 1 December 2026) | `../inputs/site_costs/cell_min_temperature.csv` (`land_min_temperature_c`, at sea `sea_min_temperature_c`): the coldest hour of 2019 of the cell's 2 m air temperature in the ERA5 cutout of the weather profiles, with their weights (`weather_profiles.py`, `min-temperature`) | Yamal LNG against Corpus Christi LNG (Songhurst 2018, Appendix 5) |
| Depth class (sea runs) | wind's costs and every other technology | `sea_cells.wind_cost_ratios` and `plant_multiplier`: fixed up to 70 m, floating to 1,000 m, deep beyond | `cell_elevation.csv` (`sea_depth_m`) | DEA (chapter 21), Brener (2022), floating LNG; `offshore` in `../inputs/parameters.yaml` |
| Slope | `build_cost_per_mw` of PV and wind | `site_costs.slope_multiplier`: 1.0 / 1.3 / 1.6 for land up to 8.5, 14 and 20 degrees (`../inputs/parameters.yaml`), the plant's land share taken flattest first | the land table's `land_pct_slope_*` columns (`land_table.py`, from GEBCO) | Lopez et al. (2025), Table 12 (terrain multipliers); limits as decided on 7 October 2026 |
| Depth | `build_cost_per_mw` | 1 for every onshore cell (offshore cells are not in the table) | | |
| Labour level | `build_cost_per_mw` | 1 everywhere: the build costs keep the Danish Energy Agency's Danish wages in every country, the baseline by choice (the reason is in `../inputs/parameters.yaml`) | | |
| Water | the LCOA, after the solve, at 1.62 t of water (m3) per t of ammonia | `site_costs.site_cost_table`: treated-water cost + distance to the nearest source x pipeline cost per m3 and km (`site_costs.water_pipeline_cost`); the pipeline's materials (30 %) take the equipment multiplier, the rest the PV and wind build multiplier, and all of it the cold factor; the run annualises the pipeline at the cell's rate for PV (`surface.cell_water_price`, `site_costs.water_price_at_rate`; the tables hold it at 5 %) | `cell_geography.csv`: sea and permanent lakes and reservoirs (GLWD v2 classes 1, 2, 3, 6; saline lakes only where the JRC Global Surface Water shows water at least half the time) covering at least 10 % of a cell, or large rivers (classes 4, 5) covering at least 1 % | Treated-water cost: the YAML's baseline, the cost of desalinated water, paid at lakes and rivers too; pipeline: TWDB Uniform Costing Model (HDR and Freese and Nichols 2018); Lehner et al. (2025); Pekel et al. (2016) |
| Land rent | none in any run; a sensitivity adds it to the LCOA after the solve, an upper bound on what it would add to a plant designed with it | `land_rent.rent_per_tonne`: a share of the cost per tonne of the plant's PV and wind, which stands for their revenue (the plant sells no electricity); `land_rent.lease_per_tonne`: a rent per acre on all of the PV land and a tenth of the wind spacing area | `land_rent` in `../inputs/parameters.yaml` | 3.9 %, the capacity fee of the US Bureau of Land Management (43 CFR 2806.52(b)(1)); 10 %, German onshore wind leases (Clean Energy Wire, 2024 and 2026); the Navajo Nation's lease of 545 USD/acre a year for a solar farm (2026) |

The values behind these mechanisms (the remote and cold rules, the slope factors, the water-source
thresholds, the pipeline's unit costs) are in `../inputs/parameters.yaml`, each with its source.
Inputs are built once from the rasters of `../data/README.md` by `site_geography.py`
(`python -m model.site_geography cells | ports | elevation | sea | sites | fit`);
`../inputs/site_costs/README.md` describes them, the rule's check against the Australian factors
and plants at sea (`sea_cells.py`).
