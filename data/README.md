# Data

These are the exact input files the results in `results/` were produced from. `scripts/download_data.py`
fetches fresh copies from the original sources into `data/latest/`.

| File | Contents | Source | Coverage |
|---|---|---|---|
| `industry_returns.csv` | Daily average value weighted returns of the 49 industry portfolios, in decimals. One column per industry, `Date` index. | Kenneth R. French Data Library, "49 Industry Portfolios [Daily]" | 1993-01-04 to 2026-09-30, 8,494 trading days |
| `fred.csv` | `yield_2y` (DGS2), `yield_10y` (DGS10), `vix` (VIXCLS). Blank on market holidays. | FRED, Federal Reserve Bank of St. Louis | 1993-01-01 to 2026-10-29 |
| `fomc_dates.csv` | Dates of scheduled FOMC policy statements | Federal Reserve Board, FOMC meeting calendars and historical pages | 1994-02-04 to 2026-10-28, 263 rows |

## How each file was collected

* **Industry returns.** Downloaded from the Data Library in October 2026 (dataset
  `49_Industry_Portfolios_daily`). The "Average Value Weighted Returns, Daily" table was kept and divided by
  100. There are no missing values in this date range.
* **FRED.** The three series were downloaded as CSV from FRED and joined on date. They are identical to a
  December 2026 download.
* **FOMC dates.** Collected from the Federal Reserve's FOMC calendar page and the yearly historical pages,
  using the date the policy statement was released (the last day of each meeting). Unscheduled meetings and
  conference calls are excluded, so 2020 has seven dates and the March 15, 2020 emergency cut is not included.

## Processing (in `src/fed_signals/data.py`)

* FRED values are aligned to stock market trading days. Bond market holidays take the last known value, so a
  value is never taken from a later date.
* The calendar lists both 2003-09-15 and 2003-09-16 for the same meeting. The loader drops 2003-09-15, leaving
  262 announcements, 261 of which fall inside the return data.
* All indicators, outcomes and baselines are computed in `src/fed_signals/signals.py` from these files alone.

## Data vintage

The French Data Library rebuilds its portfolios from each new CRSP release, which revises some historical
returns. The December 2026 file (built from the 202610 CRSP database) differs from the study's file in 26,843
of 416,206 cells over this date range, with a median absolute revision of 0.01 percentage points. Rerunning the
study on it leaves every Holm adjusted conclusion unchanged; see the main README.

## Sources and terms of use

* **Kenneth R. French Data Library**, Tuck School of Business at Dartmouth,
  https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html. Portfolio returns are built by
  Kenneth French from CRSP data. They are included here with attribution, for research and reproducibility.
* **FRED, Federal Reserve Bank of St. Louis**, https://fred.stlouisfed.org. DGS2 and DGS10 are public domain
  (Board of Governors of the Federal Reserve System, H.15). VIXCLS is copyrighted by the Chicago Board Options
  Exchange, and FRED lists it as "citation required": CBOE Volatility Index: VIX [VIXCLS], retrieved from FRED,
  Federal Reserve Bank of St. Louis.
* **Federal Reserve Board**, Meeting calendars and information,
  https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm. United States government information.

Anyone reusing these files should cite the original sources above and follow their terms.
