# Which Trading Signals Can You Trust Around the Fed?

[![tests](https://github.com/mtrinkner/fomc-trading-signals/actions/workflows/tests.yml/badge.svg)](https://github.com/mtrinkner/fomc-trading-signals/actions/workflows/tests.yml)
![Python 3.13](https://img.shields.io/badge/python-3.13-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

An event study of four classic technical trading signals in the days before scheduled FOMC announcements:
**27,045 signals on 49 US industry portfolios, 261 Fed announcements, 1994 to 2026.**

📄 [Full research paper (PDF)](reports/fed_signals_report.pdf) · 📓 [Walkthrough notebook](notebooks/walkthrough.ipynb)

## Project overview

Technical signals turn past prices into a buy or sell call. Scheduled FOMC announcements are some of the
largest planned events in the market, so if signals behave differently anywhere, it should be in the days
leading up to a Fed decision. The study asks three questions:

1. Do moving average crossovers, 52 week highs and lows, 12 month momentum or RSI predict 5 day industry
   returns better than chance, and does that change before an FOMC announcement?
2. Can a model tell in advance which signals will work?
3. Does trading only the model's picks beat simply taking every buy signal?

**Why it matters.** Signal performance is usually quoted as a raw hit rate. In a market that trends up, and
that historically rose into Fed announcements, a raw hit rate mixes real skill with plain market exposure.
This project scores every signal against a benchmark built only from information available at the time,
and it uses inference that accounts for overlapping outcomes and for testing eight signals at once.

## Key findings

**1. Before 2016, the market rose into Fed announcements, and that drift explains most of the signal edge.**
The equal weighted market earned 0.31% more on announcement days than on other days before 2016 (p<0.001).
Those days, about eight a year, produced 29% of the market's total return over the period. After 2016 the
premium was gone (−0.08%, p=0.515), and the change is significant after correction (Holm p=0.037), matching
Lucca and Moench (2015) and Kurov, Wolfe and Gilbert (2021). Trend following buys gained 9.9 percentage
points of accuracy in the Fed window before 2016 (p=0.004). Taking the announcement day return out of each
signal's outcome cuts that to 3.5 points (p=0.315).

**2. Overbought RSI sell signals reversed after 2016.** Their Fed window effect improved by 19.5 percentage
points after 2016 (Holm p=0.008), the only change across periods that survives the multiple testing
correction. Unlike the buy side, the drift does not account for it: the pooled sell change only shrinks from
14.6 points (p=0.004) to 11.6 (p=0.017) when the announcement day is removed.

**3. Raw accuracy overstates signal skill.** No signal's win rate beats its own baseline after the Holm
correction. The closest are the 52 week low sell (+7.0 points, p=0.008) and the RSI sell (+2.8 points,
p=0.009), both at Holm p=0.061. Measured by return instead, the RSI sell beats its baseline by 0.20% per
trade (Holm p=0.009). Across the full sample, an upcoming announcement has no significant effect on any
signal (largest: +6.0 points for the moving average buy, p=0.142, Holm p=1.000), and the result holds for
1, 3, 5 and 10 day windows.

**4. The models learned buys versus sells, not which signals work.** On the 2015 to 2026 test set, the
random forest (+3.2 points, p=0.014) and gradient boosting (+2.4 points, p=0.020) beat the 51.0% accuracy
of always predicting a win. Within buys or within sells, no model beats the naive guess, and the gap between
training accuracy (58.4% and 60.8%) and test accuracy (54.2% and 53.4%) points to overfitting. Trading the
models' picks does not beat taking every buy signal (−0.10%, 0.00% and +0.04% per trade; p=0.050, 0.982 and
0.812).

| Result | Estimate | p | Holm p | Survives correction |
|---|---:|---:|---:|:---:|
| Market return on announcement days, 1994 to 2015 | +0.31% per day | <0.001 | | ✅ |
| Change in that premium after 2016 | −0.39% per day | 0.012 | 0.037 | ✅ |
| RSI sell: Fed window effect, change after 2016 | +19.5 pp | 0.001 | 0.008 | ✅ |
| RSI sell: excess return over baseline | +0.20% per trade | 0.001 | 0.009 | ✅ |
| 52 week low sell: win rate over baseline | +7.0 pp | 0.008 | 0.061 | ❌ |
| RSI sell: win rate over baseline | +2.8 pp | 0.009 | 0.061 | ❌ |
| Moving average buy: Fed window effect, 1994 to 2015 | +13.2 pp | 0.007 | 0.053 | ❌ |
| Largest Fed window effect, full sample | +6.0 pp | 0.142 | 1.000 | ❌ |
| Best model's picks vs every buy, 2015 to 2026 | +0.04% per trade | 0.812 | | ❌ |

pp = percentage points of win rate. Holm adjusts across the eight signals (or the three market windows).
Rows without a Holm p are single tests.

## Methodology

**Signals.** Each of four indicators has a buy and a sell version, computed daily for every industry from
closing prices only.

| Signal | Buy | Sell |
|---|---|---|
| Moving average cross | 50 day average crosses above the 200 day | crosses below |
| 52 week extreme | new 52 week high (first in 21 days) | new 52 week low |
| Momentum | 12 month return turns positive | turns negative |
| RSI (Wilder 1978, 14 day) | falls below 30 | rises above 70 |

**Outcome and baseline.** A signal wins if the industry moves the predicted way over the next 5 trading days.
Industries drift up, so a buy signal wins more often than a coin flip by default. Each signal is therefore
compared with its industry's historical chance of moving that way, estimated only from 5 day windows that had
already ended on the signal date. A unit test confirms that changing future prices never changes a past
signal, indicator or baseline.

**Fed window.** A signal is in the Fed window if a scheduled FOMC statement falls within the next 5 trading
days. The Fed effect is the difference in excess win rate between Fed window signals and all others, with
1, 3 and 10 day windows as robustness checks. The sample is also split at the start of 2016.

**Inference.**
* Several signals often fire on the same day, industries move together, and 5 day outcomes overlap, so
  signals are not independent. Standard errors are clustered by calendar month.
* A month block bootstrap (50,000 draws, resampling whole months) gives a second set of p-values and the
  intervals for the model comparisons.
* Eight signals means eight tests per question, so p-values are adjusted with the Holm (1979) step down
  procedure.
* Daily market regressions use HC3 robust standard errors.

**Drift test.** Following Lucca and Moench (2015), the equal weighted market return on the announcement day
and the day before is compared with other days. To test whether the drift drives the signal results, each
Fed window signal's outcome is recomputed with the announcement day return removed.

**Models.** Logistic regression (benchmark), random forest and gradient boosting predict whether a signal
wins from 16 inputs known at the close: signal type, Fed window, indicator levels, recent volatility, VIX,
yield curve slope, the 20 day change in the 2 year yield, and how many of the other indicators agree.
* Training uses signals whose outcome ended before 2015; testing uses 2015 to 2026. Training stops 6 trading
  days before the split so no training outcome overlaps the test period.
* Features are standardized with training data only.
* All settings were fixed in advance and never tuned on the test period.
* Each model is compared with always guessing the more common training outcome for that group, and its picks
  are compared with taking every buy signal.

## Data

| Data | Source | Coverage |
|---|---|---|
| Daily value weighted returns, 49 industry portfolios | [Kenneth R. French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html) | 1993 to Sep 2026 |
| 2 and 10 year Treasury yields (DGS2, DGS10), VIX (VIXCLS) | [FRED, Federal Reserve Bank of St. Louis](https://fred.stlouisfed.org) | 1993 to Oct 2026 |
| Scheduled FOMC statement dates | [Federal Reserve Board](https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm) | 1994 to Oct 2026 |

The `data/` folder holds the exact files the results were produced from. The French Data Library rebuilds its
portfolios from each new CRSP release, so `scripts/download_data.py` fetches fresh copies into `data/latest/`
rather than overwriting the study's vintage. [`data/README.md`](data/README.md) documents processing, file
formats and the terms of each source.

**Data vintage check.** Rerunning the study on the December 2026 download, where 26,843 historical return
cells were revised (median revision 0.01 percentage points), changes none of the Holm adjusted conclusions.
The one result that moves is the gradient boosting accuracy gain, which falls from +2.4 points (p=0.020) to
+1.4 points (p=0.210).

## Visualizations

**The drift before Fed announcements, and what happens to the signal effect without it**

![Pre FOMC drift](figures/fig4_pre_fomc_drift.svg)

**Fed window effect before and after 2016**

![Fed effect before and after 2016](figures/fig3_pre_post_2016.svg)

**Out of sample model accuracy and trading the model picks**

![Model accuracy](figures/fig5_model_accuracy.svg)

More figures: [accuracy by industry](figures/fig1_industry_heatmap.svg) ·
[Fed window effect, all years](figures/fig2_fed_vs_nonfed.svg)

## Repository structure

```
├── run_analysis.py          entry point: rebuilds every table in results/ and figure in figures/
├── src/fed_signals/
│   ├── config.py            fixed research choices (sample, horizon, windows, split, seed)
│   ├── data.py              loads and aligns the three input files
│   ├── signals.py           indicators, signal events, outcomes and look ahead free baselines
│   ├── inference.py         month clustered OLS, month block bootstrap, Holm correction
│   ├── analysis.py          signal accuracy, excess return and Fed window tests
│   ├── drift.py             announcement day market returns and the drift removal test
│   ├── models.py            time split training and evaluation of the three models
│   ├── figures.py           the five figures in the paper
│   └── pipeline.py          runs the steps in order and returns every table
├── data/                    input data (study vintage) and its documentation
├── scripts/download_data.py downloads fresh data from the original sources
├── results/                 every results table as CSV
├── figures/                 figures as SVG
├── notebooks/walkthrough.ipynb   reruns the study and shows the main tables and figures
├── reports/fed_signals_report.pdf   the research paper
└── tests/                   look ahead, inference and full reproduction tests
```

## Reproducing the results

Requires Python 3.11 or later; results were produced with Python 3.13 and the versions pinned in
`requirements.txt`.

```bash
git clone https://github.com/mtrinkner/fomc-trading-signals.git
cd fomc-trading-signals
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python run_analysis.py
```

`run_analysis.py` takes about 20 seconds and rewrites `results/` and `figures/`. Every number matches the
committed tables to within floating point rounding (about one part in a trillion across different math
libraries). To check everything:

```bash
pytest
```

The tests confirm there is no look ahead in the signals or baselines, check the Holm and bootstrap
implementations, and rerun the full study to compare every table with `results/`. They run on every push
through GitHub Actions.

To rerun on freshly downloaded data:

```bash
python scripts/download_data.py
python run_analysis.py --data data/latest --results results_latest --figures figures_latest
```

## Limitations

* **Daily closes only.** FOMC statements come out in the afternoon, so close to close returns cannot separate
  trading just before the statement from the reaction to it, or show the intraday path of the drift.
* **The 2016 break is assumed, not estimated.** It follows the literature on the drift's disappearance.
* **Limited power in the Fed window.** About 4,100 signals around 261 meetings leave wide confidence
  intervals, so moderate Fed effects cannot be ruled out.
* **No transaction costs.** Return comparisons are before costs, which would only weaken the strategies.
* **Industry portfolios are not directly tradable.** Each asset is a basket of stocks; sector ETFs would be
  the practical equivalent.
* **Scheduled meetings only.** Unscheduled and emergency announcements, such as those in March 2020, are not
  in the sample.

## Research paper

[**Which Trading Signals Can You Trust Around the Fed?**](reports/fed_signals_report.pdf) presents the
analysis, all tables and figures, and references in an 8 page paper.

## References

* Holm, S. (1979). A simple sequentially rejective multiple test procedure. *Scandinavian Journal of Statistics*, 6(2), 65–70.
* Kurov, A., Wolfe, M. H., & Gilbert, T. (2021). The disappearing pre-FOMC announcement drift. *Finance Research Letters*, 40, 101781.
* Lucca, D. O., & Moench, E. (2015). The pre-FOMC announcement drift. *Journal of Finance*, 70(1), 329–371.
* Wilder, J. W. (1978). *New Concepts in Technical Trading Systems*. Trend Research.

## Authors

Mason Trinkner and Anthony Sardina, UW Madison. The study began as the final project for
ECON 570 in Fall 2026.

## License

Code is released under the [MIT License](LICENSE). Data remain subject to their sources' terms; see
[`data/README.md`](data/README.md).
