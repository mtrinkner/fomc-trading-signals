"""Load the three input files and line them up on stock market trading days."""
import pandas as pd

from .config import DATA_DIR, DUPLICATE_FOMC_DATE


def load_data(data_dir=DATA_DIR):
    """Return industry returns, FRED series, FOMC dates and an announcement day indicator.

    ind      daily returns of the 49 industry portfolios, in decimals (days by industries)
    fred     2 and 10 year Treasury yields and the VIX, on the same trading days
    fomc     scheduled FOMC announcement dates
    fed_day  1 on announcement days, 0 otherwise
    """
    ind = pd.read_csv(f'{data_dir}/industry_returns.csv', parse_dates=['Date'], index_col='Date')

    fred = pd.read_csv(f'{data_dir}/fred.csv', parse_dates=['DATE'], index_col='DATE')
    fred = fred.reindex(ind.index).ffill()   # bond market holidays take the previous value, never a later one

    fomc = pd.read_csv(f'{data_dir}/fomc_dates.csv', parse_dates=['date'])
    fomc = fomc[fomc['date'] != DUPLICATE_FOMC_DATE]

    fed_day = pd.Series(ind.index.isin(fomc['date']), index=ind.index).astype(int)
    return ind, fred, fomc, fed_day
