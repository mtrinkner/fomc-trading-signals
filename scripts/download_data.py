"""Download the input data again from the original sources.

    python scripts/download_data.py                 # writes data/latest/, cut to the study's date range
    python scripts/download_data.py --all-dates     # keep every date the sources currently publish

The committed files in data/ are the exact vintage the study used. The Kenneth French Data Library
rebuilds its portfolios from each new CRSP release, so a fresh download revises some historical returns
and the results move slightly. FRED series are not revised. FOMC dates are not downloaded: the
committed data/fomc_dates.csv is copied, since the Federal Reserve publishes the calendar as web pages.
"""
import argparse
import io
import shutil
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FRENCH_URL = ('https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/'
              '49_Industry_Portfolios_daily_CSV.zip')
FRED_URL = 'https://fred.stlouisfed.org/graph/fredgraph.csv?id={}'
FRED_SERIES = {'DGS2': 'yield_2y', 'DGS10': 'yield_10y', 'VIXCLS': 'vix'}

# date ranges of the committed snapshot
RETURNS_RANGE = ('1993-01-04', '2026-09-30')
FRED_RANGE = ('1993-01-01', '2026-10-29')


def fetch(url):
    request = urllib.request.Request(url, headers={'User-Agent': 'python-urllib'})
    with urllib.request.urlopen(request, timeout=120) as response:
        return response.read()


def industry_returns():
    """Average value weighted daily returns of the 49 industry portfolios, in decimals."""
    archive = zipfile.ZipFile(io.BytesIO(fetch(FRENCH_URL)))
    lines = archive.read(archive.namelist()[0]).decode('latin-1').splitlines()
    start = next(i for i, line in enumerate(lines) if 'Average Value Weighted Returns -- Daily' in line) + 1
    end = next(i for i in range(start + 1, len(lines)) if not lines[i][:1].isdigit())
    table = pd.read_csv(io.StringIO('\n'.join(lines[start:end])), index_col=0)
    table.index = pd.to_datetime(table.index.astype(str).str.strip(), format='%Y%m%d')
    table.index.name = 'Date'
    table.columns = table.columns.str.strip()
    table = table.mask(table <= -99.99)     # the library's missing value codes
    return table / 100


def fred():
    """2 and 10 year Treasury yields and the VIX, one row per FRED observation date."""
    columns = []
    for series, name in FRED_SERIES.items():
        frame = pd.read_csv(io.BytesIO(fetch(FRED_URL.format(series))), index_col=0, parse_dates=True)
        columns.append(pd.to_numeric(frame[series], errors='coerce').rename(name))
    table = pd.concat(columns, axis=1)
    table.index.name = 'DATE'
    return table


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--out', default=ROOT / 'data' / 'latest', help='output folder')
    parser.add_argument('--all-dates', action='store_true', help='do not cut to the study date range')
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    returns, rates = industry_returns(), fred()
    if not args.all_dates:
        returns = returns.loc[RETURNS_RANGE[0]:RETURNS_RANGE[1]]
        rates = rates.loc[FRED_RANGE[0]:FRED_RANGE[1]]
    returns.to_csv(out / 'industry_returns.csv')
    rates.to_csv(out / 'fred.csv')
    shutil.copy(ROOT / 'data' / 'fomc_dates.csv', out / 'fomc_dates.csv')

    print(f'industry returns: {returns.index.min():%Y-%m-%d} to {returns.index.max():%Y-%m-%d}, {len(returns):,} days')
    print(f'FRED: {rates.index.min():%Y-%m-%d} to {rates.index.max():%Y-%m-%d}, {len(rates):,} rows')
    print(f'wrote {out}')


if __name__ == '__main__':
    main()
