# Development notes

Work in progress and the decisions behind it, dated, for whoever picks the work up next. The runs
are defined in `runs.yaml` and recorded in `run_store.csv`. The plan that covers this repository,
the network model and the two papers is `CONSOLIDATION_PLAN_20261118.md` in green-porpoise.

## The finance case from Luke Hatton's rates (26 and 27 November 2026)

**Input.** Luke Hatton's (Imperial College) draft of 26 November 2026,
`data/CoC_LandCost_Extract_For_Carlo.csv` (untracked; `data/README.md`), in the columns of the
form for rates and rents:

- **Rates** for 2026 by country and group of technologies, from CCG's FinCoRE tool: the 10-year
  US Treasury yield, Damodaran's country and equity risk premiums, and the tax shield on debt. They
  are nominal, in US dollars and after tax. PV and onshore wind share one rate; offshore wind and
  the battery are 0.8 to 1.1 points higher, hydrogen and ammonia 1.5 to 2.1 points higher. There is
  no whole-plant rate.
- **Land rent:** the World Bank's farmland value of 2025 (CWON 2024) times 4 %, in USD2025 per km²
  a year. 36 rows hold the median instead (32,140.65 USD/km², 321 USD/ha).
- **Coverage:** 176 rows. RAK and SHJ (the emirates of Ras Al Khaimah and Sharjah, which the
  United Arab Emirates row covers) are dropped, leaving 174 of the 238 codes of the cell-country
  table. That is 163 of the 217 countries with run cells. The 54 missing ones hold 786 land cells,
  1,210 sea cells and 18 Mt/yr of the lowest-cost 2,000 Mt/yr of `site` (Antigua and Barbuda,
  Saint Lucia and Puerto Rico). The largest are Greenland (141 cells), Chad (103), Mauritania (93),
  Afghanistan (66), South Sudan (53) and Turkmenistan (52).

**Decisions.**

- Rates are real and after tax (Carlo, 26 November). Luke's are made real at 2.33 %, the mean US
  10-year breakeven inflation of 2025 (`real_rates`), and stay after tax, as IRENA's levelised
  costs use real after-tax rates; `irenaCostFinancingRenewable2023` gives the after-tax basis of
  FinCoRE's rates. For example, PV in Nigeria 13.74 % becomes 11.15 %, in Egypt 15.59 % becomes
  12.96 %, in Chile 7.53 % becomes 5.08 % and in Australia 6.50 % becomes 4.08 %. Ameli et al.'s
  rates are used as published.
- Luke's rates are the finance case (Carlo, 26 November: "Luke's capital costs"). Ameli et al.'s
  reduced and current (low-carbon) series are sensitivities, in a short appendix of the
  green-serval paper.
- Gaps (`finance_template.finance_table`): a group left blank takes the row's Whole plant rate. A
  country without a rate takes the median of its region's countries in the draft (63 codes; every
  Ameli region has a country in the draft, so Ameli's own rates fill none). Antarctica takes each
  technology's highest rate. The penalty components take the mean of the country's group rates:
  the draft gives no Whole plant rate, and they are never built.
- Sea plants take the rates of their zone's sovereign, with offshore wind for wind
  (`sea_cells.sea_finance_table`, which now takes a rate per technology).
- International waters take the 90th percentile of the table's rates of each technology
  (`offshore.international_waters_rate_quantile` in `inputs/parameters.yaml`; Carlo, 27 November:
  "high but not warzone"). With Luke's rates that is 15.6 % real for offshore wind, the rate of
  Ghana or Liberia; his highest is Lebanon's, 29.1 %, with Syria, Belarus, Venezuela, Sudan and
  Yemen next. 24,254 of the 40,197 sea cells lie in international waters. For Ameli et al.'s two
  series the 90th percentile is their highest rate, so their sea tables come out byte for byte.
- No case pays a land rent (Carlo, 27 November: "zero base"). The land rent sensitivity charges a
  share of the revenue of a plant's PV and wind (below, Land rent).
- Construction keeps the Danish Energy Agency's Danish wages as the baseline (26 November).

**Built** (from 26 November; `4b21632..b26a9c7` and the commits after it).

- `python -m model.finance_template tables` (`write_tables`, `finance_table`, `land_rents`) writes
  `inputs/finance/hatton2026_wacc_by_country.csv` (the land plants; tracked),
  `hatton2026_wacc_sea_cells.csv` (the sea plants; gitignored, as tables by cell are) and
  `hatton2026_land_rent_by_country.csv`.
- The land rent sensitivity, `model/land_rent.py` (below, Land rent); it works on a run's results,
  so no run pays a rent. Rewritten as a revenue share on 27 November.
- `runs.yaml` has the `..._hatton_...` runs: finance and all, on land and at sea, their 100 %
  variants and the 20 % sea variant of all. Their `run_store.csv` rows are `done` since
  28 November (below, Results). The `..._amelired_...` runs are relabelled as sensitivities.
- 300 tests pass on 29 November.

## Results of `campaign_20261127_v1` (27 and 28 November 2026)

Release `20261127-finance-hatton-v1` (commit `b26a9c7`): the land runs on htc (run
`20261127T192334Z-b26a9c7...`, shards of 37 min to 1 h 25 min), the sea runs on arc
(`20261127T192349Z-b26a9c7...`, 1 h 54 min to 4 h 15 min); job ids in `run_store.csv`. The smoke,
diagnostic and global stages passed QA, and every cell of the four global runs is optimal and
grid-free. The runs are copied to `results/campaigns/campaign_20261127_v1/`, with the 100 % land
and sea variants and the 20 % sea variant of `all` derived locally. Their supplier tables are
exported (below, Supplier tables).

LCOA in EUR2020/t, the land runs on all the land and the sea runs on all the sea outside
protected areas; "2,000 Mt/yr" is the cost of the last tonne of the plants that can make 1 Mt/yr:

| Case | Land, median | Land, 2,000 Mt/yr | Sea, median | Sea, 2,000 Mt/yr |
|---|---|---|---|---|
| `base` | 343.0 | 260.9 | 1,069.5 | 480.1 |
| `site` | 433.8 | 300.7 | 2,581.7 | 579.7 |
| `finance`, Luke | 457.5 | 279.1 | 1,872.8 | 527.1 |
| `all`, Luke | 608.3 | 331.5 | 4,640.9 | 636.7 |
| `finance`, Ameli reduced | 340.2 | 263.0 | 1,063.0 | 468.8 |
| `all`, Ameli reduced | 432.9 | 300.0 | 2,574.3 | 558.5 |

From Ameli et al.'s reduced rates to Luke's:

- **Land.** The median plant's capital-weighted rate (`interest_rate_overall`) is 7.41 % against
  5.10 %. The LCOA rises in 95 % of the cells, by 19.6 % at the median and 107 % at the 95th
  percentile. It falls only in Australia (−1.4 %) and New Zealand (−0.9 %), where Luke's rate for
  PV and wind (4.1 % in Australia) is below Ameli et al.'s 5.1 %. It rises most where his rates are
  highest, 27 to 28 % in Sudan, Venezuela, Syria, Belarus and Yemen, which triples the cost
  (Sudan's median cell from 284 to 920 EUR/t); Russia, with the most cells (3,139), rises 27 % at
  8.3 %.
- **Sea.** International waters (24,254 cells) take the 90th percentile, a capital-weighted
  16.0 %, and their cost doubles (+103 % at the median); the national zones (15,943 cells) rise
  16.6 % at 6.4 %.
- **Design.** The rates by technology change the plants little: at the median plant that can make
  1 Mt/yr, PV, the electrolyser, the battery and hydrogen storage stay within 1 % of their size
  under Ameli et al.'s rates. Wind, a small part of most plants, varies most.
- **Land rent** on Luke's `all` (below): 4.05 and 10.39 EUR/t for its lowest-cost 2,090 Mt/yr
  (1.2 and 3.2 % of the LCOA), the Navajo lease 6.57 EUR/t, close to the shares of `site`.

## Land rent (27 November 2026)

No case pays a land rent (Carlo: "zero base"). The sensitivity charges each land plant a share of
the revenue of its PV and wind, valued at their cost, since the plant sells no electricity
(`model/land_rent.py`, `rent_per_tonne`; `land_rent` in `inputs/parameters.yaml`; Carlo chose it on
27 November from the options below):

- 3.9 %, the capacity fee of the US Bureau of Land Management for solar and wind on federal land,
  "3.9 percent of the project's annual gross proceeds from the sale of electricity" (43 CFR
  2806.52(b)(1)), due where it exceeds the rent per acre;
- 10 %, German onshore wind leases: "around 10 percent of the annual electricity revenue of a wind
  turbine" a few years before 2024, with cases of 30 to 50 % since (taz, in Clean Energy Wire, 15
  October 2024); the municipal utilities' association VKU sets the government's proposed cap of
  3.5 % against an average of 10 % (Clean Energy Wire, 5 October 2026).

Added after the solve, the rent is an upper bound: a plant designed with it would cost more than
without it, but no more than this. For the lowest-cost 2,051 Mt/yr of `site` (means weighted by
potential), PV and wind cost 101.95 EUR2020/t, 34.4 % of the LCOA; 3.9 % adds 3.98 EUR/t (1.3 % of
the LCOA, at most 4.88) and 10 % adds 10.19 (3.4 %, at most 12.50). Over the plants that can make
1 Mt/yr the medians are 6.09 and 15.62 EUR/t.

A check on desert land (`lease_per_tonne`): the Navajo Nation raised the lease of Painted Desert
Power (750 MW of PV with batteries, Coalmine Canyon) from 65 to 545 USD per acre a year in January
2026 (Navajo Nation Council, 12 January 2026; the developer named "dual taxation impacts", so part
of it may stand in for tribal taxes). On all of a plant's PV land and a tenth of its wind spacing
area (the Bureau's encumbrance factors) it adds 5.66 EUR/t to the lowest-cost supply, 5.6 % of the
cost of their PV and wind, between the two shares.

Dropped on 27 November:

- US farmland rents by land-cover class (USDA NASS's cash rents of 2025, cropland 161 and pasture
  15.50 USD/acre, the pasture rent on barren land; in 443a790, with
  `inputs/site_costs/land_cover_shares.csv`, removed since): they added 0.17 EUR/t, so the farm value of the land
  does not matter, and the paper leaves them out (Carlo: "superfluous"). The rule built first, on
  26 November, Luke's farmland rents on land that is not barren, added 0.73 EUR2020/t (8.71 on all
  of the plants' land; Egypt 3.20 against 46.24).
- Carlo's first idea, a cultural value from a US study of solar on tribal land scaled by each
  country's farmland value: no such study was found, and scaling by Luke's farmland values would
  make Egypt's rent 517 times the US one.

## Supplier tables of `networks_20261129_v1` (29 November and 1 December 2026)

The tables for green-dolphin-paper's networks, in `results/campaigns/networks_20261129_v1/suppliers/<network id>/`
(`suppliers_USD2018.csv` and its provenance file): the land plants that can make at least 1 Mt/yr
and the sea plants outside protected areas (`python -m model.suppliers export`, the usage in its
docstring). The plan's section 4, items 1 to 3, and the export of its section 6
(`CONSOLIDATION_PLAN_20261118.md` in green-porpoise).

| Network id (`gpo_gl_dea2050_..._sea_iso1000_1mt_corrected`) | Case | Land and sea suppliers | 4,000 lowest-cost suppliers, USD2018/t | Their potential, Mt/yr | SHA-256 |
|---|---|---|---|---|---|
| `wacc5_bflat_wflat_land100oct_fixed` | `base` | 13,196 and 36,807 | 299.3 to 355.7 | 350,765 | `9bdec2796c35...` |
| `wacc5_bflat_wflat_land20oct_fixed` | `base`, 20 % | 7,961 and 33,891 | 299.3 to 357.4 | 71,352 | `2cc1075d1940...` |
| `wacc5_bflat_wspat_land100oct_fixed` | water alone | 13,196 and 36,807 | 305.3 to 367.4 | 302,445 | `2230e73b2573...` |
| `wacc5_bspat_wflat_land100oct_fixed` | construction alone | 13,154 and 36,809 | 333.7 to 416.4 | 158,599 | `ba02d50ca3e5...` |
| `wacc5_bspat_wspat_land100oct_fixed` | `site` | 13,154 and 36,809 | 333.7 to 423.8 | 152,637 | `a879788797eb...` |
| `hatton_bflat_wflat_land100oct_fixed` | `finance` | 13,119 and 36,806 | 322.9 to 445.8 | 198,198 | `beb76c8c6598...` |
| `hatton_bspat_wspat_land100oct_fixed` | `all` | 13,067 and 36,805 | 340.3 to 528.0 | 117,047 | `b57d202f4468...` |
| `hatton_bspat_wspat_land20oct_fixed` | `all`, 20 % | 7,924 and 33,885 | 353.3 to 610.4 | 31,470 | `1ff684c99260...` |

- **One country rule.** The runs since 13 November label each land cell with the country
  covering most of it (`covering_countries` in `model/surface.py`). `base` and `site`
  (`campaign_20261109_v1`) carry the names of before, which left 653 cells without a country, so
  their tables of 11 November dropped 56 and 55 plants of at least 1 Mt/yr (161 and 160 Mt/yr).
  `export --cell-countries inputs/cells/cell_countries.csv` relabels the land plants by the
  same rule and records the count. It refuses a run whose rates vary by cell, since those rates
  were chosen by the countries the run had. Luke's runs need no relabelling (0 cells).
- **Against the tables of 11 November** (`networks_20261111_v1`): the same costs, capacities
  and cost shares on every common row. 799 cells are relabelled; 128 suppliers change country
  (the United States to Canada 28, Sudan to Egypt 9, Libya to Egypt 5, Kazakhstan to Russia 4),
  and `base` gains 54 plants (157.8 Mt/yr), `site` 53 (156.5) and `base` at 20 % 8 (11.8). The 27
  coastal cells that no country covers are left out, as in the finance tables since 13 November:
  on all the land, 2 plants of at least 1 Mt/yr (3.5 Mt/yr).
- **Water alone and construction alone** (1 December): `base`'s plants
  with `site`'s water cost, and `site`'s plants with `base`'s water cost, without a new solve,
  since water does not enter the solve (`python -m model.suppliers combine`; `water_from` in
  `runs.yaml`). The combined tables sit beside their plant parent's derived table
  (`derived_land100_wspat`, `derived_land100_wflat`, `derived_sea100_mpa_wspat`,
  `derived_sea100_mpa_wflat`), and their `provenance.json` records both parents' checks. The
  water cost, the totals and the headline shares are recomputed by `model/accounting.py`'s rules;
  a table combined with its own water cost comes back to within 1e-14. Each table has its plant
  parent's rows, capacities and countries; on land its LCOA is the parent's plus or minus
  (`site`'s water − `base`'s water) to within 1e-12 USD/t, and `site` − `base` = water +
  construction on the 13,134 land plants of both. At sea the two water costs are equal (3.24
  EUR/t, seawater at the plant), so the sea plants of water alone are `base`'s and those of
  construction alone `site`'s.
- **The caveat of water alone.** `site`'s water cost includes its construction factors on the
  water pipeline's capital, which green-serval-paper's split also counts as water: a median
  0.96 EUR/t (at most 27.83) for the 4,000 lowest-cost suppliers of water alone, too small to
  change a finding.
- **Checks.** All eight pass green-porpoise's `read_supplier_table` (provenance, scope, currency
  and hash) and `select_suppliers` (4,000 suppliers), run from green-porpoise's `.venv`.
- **On ARC** (1 December): all eight, in
  `/data/engs-df-green-ammonia/engs2523/green-lory-campaigns/networks_20261129_v1/suppliers/`, as
  for the earlier network campaigns. The six tables of 29 November were first re-exported with the
  committed `model/suppliers.py` (`4bbd259`), since they recorded the hash of an uncommitted
  version: the tables are byte-identical, and the provenance files differ only in
  `exporter_sha256`.
- **Not exported**: Ameli et al.'s series keep their tables of 13 November (`networks_20261113_v1`),
  which have the same countries.

## Site factors of 1 December 2026

Two construction factors were simplified on 1 December for the papers' high-level framing
(Carlo, in green-serval-paper's review):

- **One remote factor.** The equipment part of each technology's capital cost takes the
  installation factor, x2 at Shamattawa (0.85 days from a city of 20,000), instead of the
  transportation element alone (x1.6). The two parts stay separate, because the slope factor
  scales installation only.
- **The cold factor by temperature**, in place of the step at 60 degrees or 3,000 m. It follows
  each cell's coldest hour of 2019 in the ERA5 data of the weather profiles: 1 where it is no
  colder than the coldest hour of Corpus Christi's cell, 1.25 where it is at least as cold as
  Yamal's, linear in between (Carlo, 1 December: "love that Corpus Yamal interpolation"), so it
  rests on one variable of the model's own weather and on the one comparison that gives the 25 %
  (Songhurst 2018). Unlike latitude and elevation, it tells a mild coast from a cold interior at
  the same latitude. Its limitation, stated in green-serval-paper's limitations on 1 December: IEA
  Wind's practice classifies cold sites from ten or more years of temperatures (below -20 C on
  more than nine days a year, or an annual mean below 0 C; Recommended Practice 13, 2017,
  section 3.1), so a factor from the coldest hour of one year shows a possible sensitivity, not a
  site assessment.
- **The water pipeline at the cell's cost of capital**, in the runs themselves. The run
  annualises each cell's pipeline at the cell's rate for PV and onshore wind, the country's own
  rate, still after the solve, since water does not enter it (`surface.cell_water_price`; the
  result column `water_pipeline_rate`; the merge check accepts it). Only `all` changes; `site`
  and the other runs with one rate keep 5 %. At four test cells of `all`: Saudi Arabia (5.3 %,
  551 km from water) 12.92 to 13.23 USD2020/m3, Sudan (26.3 %, 638 km) 26.78 to 94.05.

The coldest hours come from one job on ARC that read the cutout's temperature on 1 December
(`python -m model.weather_profiles min-temperature`, `arc/jobs/11_weather_profiles.sh`; job
9575280, 35 minutes), into `inputs/site_costs/cell_min_temperature.csv` (`c5df26ac4f90...`).
The two ends are Corpus Christi's coldest hour, +0.64 C, and Yamal's, -39.20 C; Denmark's is
-5.1 C (factor 1.036), Helsinki's -20.9 C (1.135), Winnipeg's -39.6 C (1.25). The site-cost
tables are rebuilt in place: `inputs/site_costs/site_costs_center_20pct_slope20.csv`
(`cdd4b24affd6...`) and `site_costs_sea_20pct.csv` (`1bae92dcc76b...`). Against the tables of
November only the equipment and cold multipliers change and, on land, the water price, whose
pipeline takes both (median +0.27 USD2020/m3 over the 11,242 cells that pipe their water), and
both gain `min_temperature_c`; equipment equals installation in every cell, and the flat table at
sea is unchanged. On land 7,055 cells take no cold factor, 7,592 part of it and 3,392 all of it
(4,393 had the step); at sea 284 take all of it (7,630 had the step).

With the designs held fixed, the cold factor alone hardly moves the lowest-cost supply: the
lowest-cost 2,000 Mt/yr costs 296.1 EUR/t in `site` (296.5 with the step) and 326.8 in `all`
(325.5). It moves the potential below 400 EUR/t, from 227.7 to 218.1 Gt/yr in `site` and from 58.9
to 52.3 in `all`, as the cold interiors of North America and Asia pay more and the Nordic coasts
and the Andes less.

The factors change the designs of `site` and `all`, so those runs are solved again under their
ids, as the reruns of 13 November were: `site`, and `all` with each series of rates (`hatton`,
`amelired`, `amelilc`), on land at 20 % and at sea. The 100 % land and `_mpa` sea runs, water
alone and construction alone are then derived again. `base` and `finance` stand.

## Names of the cases and of the cost's parts (2 December 2026)

The case `all` is called `site+finance` from 2 December (Carlo), because "all" also names the
finance tables' group of every technology and reads as an ordinary word. Run ids keep their
tokens and the job tokens keep `camp-all`. The parts of the cost are named for what they change
(Carlo, 2 December), in the code, the notebook, the docs and the papers:

- **site factor**: remoteness x cold x slope. It multiplies each technology's capital cost,
  equipment and installation alike (slope only PV's and wind's installation), and so its fixed
  O&M, so "construction factor", its earlier name, said too little;
- **water delivery**: the pipeline from the nearest water source, its capital raised by the site
  factor and annualised at the cell's cost of capital;
- **site costs**: the two together, what `site` adds to `base`;
- **cost of capital**: what `finance` adds to `base`;
- **interaction**: what `site+finance` adds beyond the site costs and the cost of capital, the
  cost of capital on the capital that the site factor adds;
- **treated-water cost**: the cost of water at its source, 2 EUR2020 per tonne of water, the cost
  of desalinated water, paid at sea, lake and river alike and in every case, `base` included. Fresh
  water could be treated at lower cost; paying the desalination cost at lakes and rivers leaves
  fresh water to other users. It is a cost, not a price, since no seller sets it; it was called
  the source price. Water costs are given per tonne of water, as the costs of ammonia are per tonne,
  so that the plants' 1.62 t of water per tonne of ammonia compares directly (Carlo, 3 December); the
  code's column and key names keep `_per_m3`, a cubic metre of water being taken as a tonne.

The derived cases water alone and construction alone are called water delivery alone and site
factor alone. `model/results.py` takes the keys `site_factor`, `water_delivery`,
`cost_of_capital` and `interaction` and still reads the old ones; column names, file names and
run ids are unchanged.

## Ameli et al.'s rates in the reconciliation runs only (2 December 2026)

Only the reconciliation runs keep Ameli et al.'s (2021) rates by country: the reconciling run and
its derived table (`rep_way2050_flat_amelired_...`), the legacy runs (`ll_..._ameli_...`), key
run 2 (`gl_dea2050_ameli_bflat_wflat_land20c_fixed`) and their four networks (Carlo, 2
December: "just keep the ameli runs needed for reconciliation, drop the others"). The campaign's
runs with Ameli et al.'s reduced and low-carbon rates, `finance` and `site+finance` on land and
at sea with their derived tables and networks (18 runs and 6 networks), are dropped: their
definitions leave `runs.yaml`, and `run_store.csv` marks them `dropped`. The reduced series is
5.1 % in 11 of its 16 regions, so its cases came within 1 % of `base` and `site` (the results of
`campaign_20261127_v1` above); its use was the comparison with the legacy model, which ran on it,
and the reconciliation runs keep that. The papers compare Luke's rates with Ameli et al.'s two
series in a sentence, which needs no runs. The Ameli runs of `campaign_20261202_v1` were cancelled
before their global stage ran; their diagnostics had finished.

## Results of `campaign_20261202_v1` (2 and 3 December 2026)

`site` and `site+finance` (Luke's rates) were solved again with the site factors of 1 December, on
land and at sea, under their run ids: release `20261202-site-factors-v2` (commit `91682e5`), job ids
in `run_store.csv`. The smoke, diagnostic and global stages passed QA, and every cell of the four
global runs is optimal and grid-free. The runs are copied to `results/campaigns/campaign_20261202_v1/`,
and their 100 % land and `_mpa` sea variants, the 20 % sea variant of `site+finance`, water delivery
alone and site factor alone were derived again on 3 December. The new water delivery alone sits
beside `base`'s table as `derived_land100_wspat_20261203` (and `derived_sea100_mpa_wspat_20261203`),
since the table of 1 December holds the old name until the cleanup. `site` − `base` still equals the
sum of what water delivery alone and site factor alone add, to within 2e-12 EUR/t in every land cell.

LCOA in EUR2020/t, as in the table of `campaign_20261127_v1` above:

| Case | Land, median | Land, 2,000 Mt/yr | Sea, median | Sea, 2,000 Mt/yr | Land below 400 EUR/t, Gt/yr |
|---|---|---|---|---|---|
| `base` (unchanged) | 343.0 | 260.9 | 1,069.5 | 480.1 | 431.2 |
| `site`, 10 November | 433.8 | 300.7 | 2,581.7 | 579.7 | 227.7 |
| `site` | 488.4 | 305.6 | 3,187.7 | 593.0 | 177.8 |
| `finance` (unchanged) | 457.5 | 279.1 | 1,872.8 | 527.1 | 210.5 |
| `site+finance`, 28 November | 608.3 | 331.5 | 4,640.9 | 636.7 | 58.9 |
| `site+finance` | 683.8 | 340.7 | 5,828.1 | 660.2 | 38.6 |
| water delivery alone | 347.2 | 268.1 | 1,069.5 | 480.1 | 430.6 |
| site factor alone | 479.0 | 301.7 | 3,187.7 | 593.0 | 195.7 |

- **The remote factor on equipment raises most cells.** Equipment now takes the installation
  curve (x2 at Shamattawa) instead of the transport element alone (x1.6), so the median land cell's
  equipment factor rises from 1.18 to 1.38, while the installation factor is unchanged in more than
  half of the cells. `site`'s LCOA rises by 9.7 % in the median land cell (+0.3 to +34.5 % from the
  5th to the 95th percentile); 476 cells, which lose part of the old cold step, get cheaper. The
  lowest-cost 2,000 Mt/yr costs 5 EUR/t more in `site` and 9 EUR/t more in `site+finance`, and the
  land potential below 400 EUR/t falls by a fifth in `site` and by a third in `site+finance`.
- **Water delivery stays small**: a median 6.9 EUR/t of ammonia in `site` and 7.8 EUR/t in
  `site+finance`, whose pipeline now takes each cell's rate (a median 6.3 %, at most 28.1 %), against
  3.2 EUR/t at the treated-water cost alone.
- **Where the cheapest 2,000 Mt/yr comes from** (land and sea): `site` spreads it over Egypt (18 %),
  Chile (14 %), Saudi Arabia (13 %), Peru (8 %), Namibia (7 %), Oman (5 %) and others below 4 %;
  `site+finance` takes it from Chile (31 %), the United States (29 %), Australia (19 %), Saudi Arabia
  (18 %) and Peru (3 %).
- **Solver**: 73 and 130 land cells and 3,738 and 6,943 sea cells of `site` and `site+finance` needed
  the numerical retry (a first solve ending suboptimal, solved again with tighter barrier settings),
  close to the runs of November (71, 88, 3,060 and 6,042); every retry ended optimal.

The results notebook reads the new runs, its text gives their numbers, and its water map shows the
site water cost per tonne of treated water, with the plants' 1.62 t of water per tonne of ammonia in
the title (Carlo, 3 December; `water_cost_per_tonne_of_water` in `model/results.py`).

**Supplier tables of `networks_20261203_v1`**, exported as those of 29 November (above) into
`results/campaigns/networks_20261203_v1/suppliers/<network id>/` and copied to ARC
(`green-lory-campaigns/networks_20261203_v1/suppliers/`). All five pass green-porpoise's
`read_supplier_table` and `select_suppliers`. The site runs now carry the covering country of every
cell, so their land plants need no relabelling (0 cells).

| Network id (`gpo_gl_dea2050_..._sea_iso1000_1mt_corrected`) | Case | Land and sea suppliers | 4,000 lowest-cost suppliers, USD2018/t | Their potential, Mt/yr | SHA-256 |
|---|---|---|---|---|---|
| `wacc5_bflat_wspat_land100oct_fixed` | water delivery alone | 13,196 and 36,807 | 305.3 to 368.2 | 297,251 | `841b8181b6e8...` |
| `wacc5_bspat_wflat_land100oct_fixed` | site factor alone | 13,196 and 36,807 | 336.0 to 439.6 | 155,945 | `ae639c5bb21d...` |
| `wacc5_bspat_wspat_land100oct_fixed` | `site` | 13,196 and 36,807 | 336.1 to 446.9 | 152,240 | `3e83ee595bfb...` |
| `hatton_bspat_wspat_land100oct_fixed` | `site+finance` | 13,119 and 36,806 | 341.4 to 578.9 | 119,253 | `f1791f3995b3...` |
| `hatton_bspat_wspat_land20oct_fixed` | `site+finance`, 20 % | 7,935 and 33,876 | 353.5 to 662.3 | 31,287 | `ebcdfc67de1f...` |

`base`, `base` at 20 % and `finance` keep their tables of 29 November.

**Cleanup** (3 December, on Carlo's go-ahead): the results that the reruns supersede, and those of
the runs dropped on 2 December, were deleted on the Mac (4.3 GB) and on ARC (2.6 GB, a held move
and a purge job, 14030661 and 14030663). They were the November executions of `site` and
`site+finance` with their derived tables, the water delivery alone tables of 1 December, the runs
and networks with Ameli et al.'s rates (with the cancelled Ameli stages of `campaign_20261202_v1`),
the networks of 11 to 13 November and `campaign_20261015_v1`, the executions of 15 October on the
legacy weather. Kept: the `base` network of 11 November at 100 % and its supplier table, the
reference of green-porpoise's full-size test 4 (`tests/full_size.py` there). Still kept until
green-porpoise's `runs.yaml` takes the tables of `networks_20261203_v1` and drops its networks
with Ameli et al.'s rates: the five superseded tables of `networks_20261129_v1` and the tables of
`networks_20261113_v1`. The plan and records are in `results/_maintenance/2026-12-03/` (untracked)
and, on ARC, in `_maintenance/2026-12-03/`; `run_store.csv` notes each deletion.

## Open

1. **Networks**: the tables above, for the networks of green-dolphin-paper on green-porpoise's
   linopy model (a `runs.yaml` and run store of green-porpoise's own, D3 of the plan), in a session
   in green-porpoise (opening prompt of 1 December). The tables of water delivery alone, site
   factor alone, `site`, `site+finance` and `site+finance` at 20 % were exported again on
   3 December (`networks_20261203_v1`, on ARC), with the water pipeline at each cell's rate, as
   green-serval-paper's figures have it; green-porpoise's `runs.yaml` still names those of
   29 November for these five networks, and still has its networks with Ameli et al.'s rates
   (dropped on 2 December); once it is updated, those old tables can be deleted (above, Cleanup).
   `base`, `base` at 20 % and `finance` keep the tables of 29 November. In the finance
   cases the network's own assets are to take country rates too (Carlo, 1 December): a port's
   tanks the rate of the port's country, a pipeline that of its supplier's country, also when it
   runs to a port in another country (the simplest rule for the code), each the country's rate
   for PV and onshore wind; in the uniform cases the case's 5 %, as the plants. For a session in
   green-porpoise.
2. **green-serval-paper**: the finance `\todo`s were resolved there on 1 December. The runs of
   the site factors are in (3 December, above): `scripts/make_figures.py` reads them by run id
   through the run store, unchanged, so its figures and numbers can be made again, without the
   lines of Ameli et al.'s rates (its decision 14), whose results were deleted on 3 December, and
   with water costs per tonne of water (above, Names).
3. **Development notes elsewhere**: from 27 November they are tracked in Carlo's own repositories
   (his global instructions). green-caribou-paper, green-condor-paper, green-porpoise,
   green-serval-paper, tartan-tortoise and yellow-cat-confirmation still ignore theirs; clean each
   up and track it in a session there. mu-star and the PyPSA-Earth clones keep theirs untracked.

## Luke

He agreed on 27 November to publish his values with the paper's data, citing his Zenodo dataset
(doi:10.5281/zenodo.15227849). The email of 26 November asked him for no more data. The questions
still open with him, and Carlo's other open actions (such as the Zotero entries), are in
`CARLO_OPEN.md`, untracked, beside these notes (from 3 December).

## Deferred

- Zotero's export setting for items with both a DOI and a URL.
- The sheet Countries of the form.
- One figure style for the two papers.

## Files to read first

- `model/finance_template.py` (`read_form`, `real_rates`, `finance_table`, `land_rents`,
  `write_tables`) and `inputs/README.md` (finance);
- `model/land_rent.py` and `model/sea_cells.py` (`sea_finance_table`);
- `model/suppliers.py` (`export`, `covering_countries`, `derive_land_share`, `combine_costs`,
  `combine_surfaces`);
- `arc/manifest.py` and `arc/qa.py` (the cost scopes);
- `runs.yaml` (the `..._hatton_...` runs).
