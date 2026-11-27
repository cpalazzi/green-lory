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
- No case pays a land rent (Carlo, 27 November: "zero base"). The land rent sensitivity charges US
  rents by land-cover class everywhere (below, Land rent).
- Construction keeps the Danish Energy Agency's Danish wages as the baseline (26 November).

**Built (27 November, uncommitted).**

- `python -m model.finance_template tables` (`write_tables`, `finance_table`, `land_rents`) writes
  `inputs/finance/hatton2026_wacc_by_country.csv` (the land plants; tracked),
  `hatton2026_wacc_sea_cells.csv` (the sea plants; gitignored, as tables by cell are) and
  `hatton2026_land_rent_by_country.csv`.
- The land rent sensitivity, `model/land_rent.py`: each cell's share of PV's and wind's land in
  each land-cover group (`inputs/site_costs/land_cover_shares.csv`) and each plant's rent per tonne
  (`rent_per_tonne`). It works on a run's results, so no run pays a rent.
- `runs.yaml` has the `..._hatton_...` runs: finance and all, on land and at sea, their 100 %
  variants and the 20 % sea variant of all. Their `run_store.csv` rows are `planned`. The
  `..._amelired_...` runs are relabelled as sensitivities.
- 299 tests pass, 9 of them new.

**Checks.**

- The land-cover shares match the October land table's class availabilities to within 2e-13 on
  its 19,238 cells with land.
- Luke's rents charged only on land that is not barren (the rule built first, on 26 November,
  then dropped) would have cost the lowest-cost 2,051 Mt/yr of `site` 0.73 EUR2020/t, weighted by
  potential, against 8.71 on all of their land; Egypt 3.20 against 46.24.
- A week's solve at three cells (the Atacama, the Nile valley near Beni Suef, the Delta edge near
  Alexandria) and the wrapper's dry runs of the four runs pass, and so does the QA gate on those
  results.

## Land rent (27 November 2026)

No case pays a land rent. The sensitivity charges every plant the US rent of each land-cover class
its PV and wind take up (`land_rent` in `inputs/parameters.yaml`), after the solve, which a rent does
not change:

- cropland (IGBP 12, 14; wind only): 161 USD/acre a year, and rangeland (shrublands, savannas and
  grasslands, 6 to 10): 15.50, USDA NASS's US averages of cash rents for 2025;
- barren land (16) at the pasture rent, as the US Bureau of Land Management charges solar and wind
  on its desert land at the state's pasture rent (43 CFR 2806.52(a); 1.96 USD/acre in Arizona to
  13.00 in California in 2025, BLM IM 2026-003, att. 1);
- urban land (13, rooftop PV) at the cropland rent;
- PV on all of its land, wind on a tenth of its spacing area: the Bureau's encumbrance factors,
  "100 percent for solar energy" and "for wind energy ... not less than 10 percent" (43 CFR
  2806.52(a)(1)(ii), as amended on 1 August 2025). This is the US federal rule. Leases on private
  land are paid per turbine, per MW or as a share of revenue instead: about 3.5 to 5 % of a
  turbine's revenue in Germany, about 2,000 EUR/MW a year in a French example, 5,000 to 8,000
  USD/MW a year in the US (industry sources, not checked further).

The rent adds 0.17 EUR2020/t on average (weighted by potential) to the lowest-cost 2,051 Mt/yr of
`site`, at most 0.41, and a median 0.28 EUR/t over the plants that can make 1 Mt/yr (95th
percentile 1.49), so land rent at farmland prices does not matter. What US solar developers pay
farmers is far more: at 1,000 USD/acre a year on all land, 10.4 EUR/t for the lowest-cost supply
and a median 17.4 EUR/t (scratch check, 27 November).

Before the US rents, Carlo suggested a cultural value from a US study of solar on tribal land,
scaled by each country's farmland value; no such study was found (his Zotero, and web searches on 27
November), and scaling by Luke's farmland values would make Egypt's rent 517 times the US one.

## Open

1. **Runs on ARC**: finance and all, on land and at sea (global runs need Carlo's go-ahead).
   Commit after review, stage a release, run the smoke, diagnostic and global stages, derive the
   100 % variants, and export the supplier tables.
2. **green-serval-paper**: the finance `\todo`s, listed in its development notes, with Ameli et
   al.'s two series in an appendix, and the land rent sensitivity in a sentence. Sources for
   Zotero if the paper cites them: USDA NASS, Land Values 2025 Summary and the 2025 cash rents;
   43 CFR 2806.52; BLM IM 2026-003.
3. **Development notes elsewhere**: from 27 November they are tracked in Carlo's own repositories
   (his global instructions). green-caribou-paper, green-condor-paper, green-porpoise,
   green-serval-paper, tartan-tortoise and yellow-cat-confirmation still ignore theirs; clean each
   up and track it in a session there. mu-star and the PyPSA-Earth clones keep theirs untracked.

## Luke

He agreed on 27 November to publish his values with the paper's data, citing his Zenodo dataset
(doi:10.5281/zenodo.15227849). The email of 26 November asked him for no more data. Still open with
him:

- a flag on the 36 median-filled rents (no run uses his rents now);
- what the battery, hydrogen and ammonia premiums rest on.

## Zotero (Carlo)

- Delete the automatic export to `green-dolphin-paper/paper/Energy references.bib`, then the file.
- Tidy the IRENA entries: the cost-of-financing title ends in ", International Renewable Energy
  Agency", and the 2023 cost report has no institution or URL.

## Deferred

- Zotero's export setting for items with both a DOI and a URL.
- Water on its own: the formula and its pipeline caveat.
- Rates for the network's assets (pipelines, tanks and ports take 7 % over 25 years in
  green-porpoise).
- The sheet Countries of the form.
- One figure style for the two papers.

## Files to read first

- `model/finance_template.py` (`read_form`, `real_rates`, `finance_table`, `land_rents`,
  `write_tables`) and `inputs/README.md` (finance);
- `model/land_rent.py` and `model/sea_cells.py` (`sea_finance_table`);
- `arc/manifest.py` and `arc/qa.py` (the cost scopes);
- `runs.yaml` (the `..._hatton_...` runs).
