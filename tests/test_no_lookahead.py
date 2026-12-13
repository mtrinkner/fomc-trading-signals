"""Changing future prices must not change any signal, indicator or baseline known before that date."""
import numpy as np
import pandas as pd
import pytest

from fed_signals.config import HORIZON
from fed_signals.signals import build_signals


def synthetic_market(seed=1):
    rng = np.random.default_rng(seed)
    days = pd.bdate_range('1992-01-01', '1999-12-31')
    ind = pd.DataFrame(rng.normal(0.0004, 0.012, size=(len(days), 6)), index=days,
                       columns=['A', 'B', 'C', 'D', 'E', 'F'])
    ind.index.name = 'Date'
    fred = pd.DataFrame({'yield_2y': 5 + rng.normal(0, 0.05, len(days)).cumsum(),
                         'yield_10y': 6 + rng.normal(0, 0.05, len(days)).cumsum(),
                         'vix': 18 + rng.normal(0, 0.5, len(days)).cumsum()}, index=days)
    fomc = pd.DataFrame({'date': pd.to_datetime(['1994-02-04']).append(days[(days > '1994-03-01')][::30])})
    fed_day = pd.Series(ind.index.isin(fomc['date']), index=ind.index).astype(int)
    return ind, fred, fomc, fed_day


@pytest.mark.parametrize('cutoff', ['1996-06-28', '1998-01-15'])
def test_signals_do_not_use_future_prices(cutoff):
    ind, fred, fomc, fed_day = synthetic_market()
    before = build_signals(ind, fred, fomc, fed_day)

    shocked = ind.copy()
    future = shocked.index > cutoff
    shocked.loc[future] = np.random.default_rng(99).normal(0, 0.03, size=(future.sum(), ind.shape[1]))
    after = build_signals(shocked, fred, fomc, fed_day)

    # a signal on day t is fully known once its 5 day outcome has ended, so compare rows up to cutoff - 5 days
    last_safe = ind.index[ind.index <= cutoff][-(HORIZON + 1)]
    a = before[before['date'] <= last_safe].reset_index(drop=True)
    b = after[after['date'] <= last_safe].reset_index(drop=True)
    assert len(a) > 100
    pd.testing.assert_frame_equal(a, b)


def test_baseline_only_uses_finished_windows():
    """The baseline on day t equals the share of up moves among 5 day windows that ended by day t."""
    ind, fred, fomc, fed_day = synthetic_market()
    s = build_signals(ind, fred, fomc, fed_day)
    row = s[s['buy'] == 1].iloc[len(s) // 4]

    prices = (1 + ind[row['ind']]).cumprod()
    fwd = prices.shift(-HORIZON) / prices - 1
    t = ind.index.get_loc(row['date'])
    finished = fwd.iloc[:t - HORIZON + 1]          # windows starting at or before t - 5 end by day t
    assert row['base_up'] == pytest.approx((finished > 0).mean())
