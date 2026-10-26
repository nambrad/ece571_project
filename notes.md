\# Project Notes



\## Environment

\- Python version: 3.13.14

\- OS: Windows 11, Git Bash

\- Repo: github.com/nambrad/ece571\_project (private)



\## Block 1: Data inspection (Mon Oct 26)

\- Sheets loaded: 9 (names in results/sheet\_summary.txt)

\- Amherst actual years: 2018-2020

\- Missing Output Power rows (which sheet, how many): Amherst, 4 rows

\- Other NaNs: no other nans

\- Output Power max per city: Davis 262.8, Huron 77, Santa Barbara 76.7, La Jolla 72.3, Amherst 132

\- Rows per year complete? Any short years? Each year has about \~4000 rows

\- Cloud Type codes present: 0,1,2,3,4,6,7,8,9,10,12

\- Surprises / questions to resolve: none



\## Block 3: EDA



1. Temporal Structure

   * 2,192 days × 11 slots = 24,112 rows, which is exactly six full years with no gaps or duplicates.
   * The day runs 10:00–15:00 (11 slots), not 14:30
   * consecutive rows aren’t always 30 minutes apart. Every 10:00 row follows the previous day’s 15:00 row, 19 hours earlier. So a “t-1” lag at 10:00 is yesterday afternoon, and a K=12 window always spans two days.
2. Power By Sheet (Fig 1)

   * 3 and 6 year sheets of the same city have the same scale
3. \& Time Series (Fig 2)

   * errors will probably come from seasons
   * strong annual seasonality, summers means around 235-240kW while winters are down to 100kW
   * No trends across years, very similar
   * add a t-11 lag (same slot, previous day) as a feature in Block 3
   * 3 year test split has no spring days?
4. Cloud Types (Fig 3)

   * Amherst has a different climate

     * Codes 5 and 11 never appear
     * Codes 9, 10, 12 are almost completely absent (only 0.0-0.5%)

       * Could be merged into a single "other" category
     * Only 36% clear (Code 0) compared to 55-65% for other cities
     * Large shares of Code 4 and Code 7
     * Amherst is 2018-2020, does not share any years with other cities
5. Correlations (Fig 4)

   * GHI almost determines the output power

     * r = 0.971, so even a plain linear regression on GHI will score well. Use this as baseline
     * Ignore -0.576 for cloud type. Categorical code, so number is meaningless
     * Surface Albedo at 0.697 is oddly high. Proxy for season?
     * DHI r is approx. 0. Makes sense because diffuse light rises under thin clouds while total output falls, so it is not linearly related to power
6. Leakage (Fig 5)

   * R^2 = 1.0000 means DHI + DNI\*cos(zenith) is GHI
   * exclude GHI, DHI, DNI, Clear sky GHI, and output power in problem 1

     * Keep clear sky DHI/DNI and zenith

       * They describe the sun geometry and season but carry no info about clouds
7. Class Balance (Fig 6)

   * No k > 1 values at all, no edge cases to handle in block 6
   * Clear sky makes up 71-78% of the four western/plains cities but only 42% in Amherst
   * Overcast is rare at 5-9%, probably will be hardest class



\## Decisions log

(date: decision, and why)



date: 10/26/26

decision: using GitHub CLI



date: 10/26/26

decisions:

* Day = 11 slots (10:00–15:00), and data is complete. Lags and windows cross overnight gaps; decide handling in Block 3.
* Cloud Type uses a fixed category list across all cities; merge 9, 10, and 12 into “other.”
* P1 sky-condition features exclude GHI, DHI, DNI, Clearsky GHI, and Output Power (leakage proven: R² = 1.0). Run with and without Cloud Type.
* P2 baseline to beat: linear regression on GHI (r = 0.97).
* Amherst is 2018–2020 and much cloudier: domain shift for P5.
* Metric for P1 is balanced accuracy; overcast (5–9%) is the minority class.

