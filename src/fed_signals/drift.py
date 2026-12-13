"""The pre-FOMC announcement drift (Lucca and Moench 2015) and whether it explains the signal results."""
import numpy as np
import pandas as pd

from .config import POST_START, SAMPLE_START
from .inference import holm, regress


def market_drift(ind, fed_day):
    """Equal weighted market return (bp) on the announcement day, the day before, or both, minus other days.

    Uses HC3 standard errors (one row per trading day) and reports the full sample, the pre and post
    2016 periods, the change between them, and the share of the pre-2016 log return earned on those days.
    """
    mkt = pd.DataFrame({'r': ind.mean(axis=1) * 10000}).loc[SAMPLE_START:]
    mkt['post'] = (mkt.index >= POST_START).astype(int)
    mkt['day0'] = fed_day
    mkt['day_minus1'] = fed_day.shift(-1, fill_value=0)
    mkt['window_-1_0'] = ((mkt['day0'] + mkt['day_minus1']) > 0).astype(int)

    rows = []
    for w in ['day0', 'day_minus1', 'window_-1_0']:
        d = mkt.copy()
        d['f'] = d[w]
        row = {'window': w}
        for tag, sub in [('full', d), ('pre', d[d['post'] == 0]), ('post', d[d['post'] == 1])]:
            for key, value in regress(sub, 'r ~ f', 'f', hc3=True).items():
                row[tag + '_' + key] = value
        row['change_p'] = regress(d, 'r ~ f * post', 'f:post', hc3=True)['p']
        log_r = np.log1p(d.loc[d['post'] == 0, 'r'] / 10000)
        row['pre_share_of_total_return'] = log_r[d['f'] == 1].sum() / log_r.sum()
        rows.append(row)
    drift = pd.DataFrame(rows)
    drift['full_p_holm'] = holm(drift['full_p'])
    drift['change_p_holm'] = holm(drift['change_p'])
    return drift


def drift_mechanism(s, ind, fed_day):
    """Remove the announcement day return from each Fed window signal and redo the pre-2016 test.

    If the signals only looked good because they were long the market into the drift, the Fed effect
    should disappear once the announcement day return is taken out of the 5 day outcome.
    """
    fed_ret = ind * 0
    for j in range(1, 6):
        fed_ret = fed_ret + ind.shift(-j).mul(fed_day.shift(-j, fill_value=0), axis=0)
    fed_ret = fed_ret.stack().reset_index()
    fed_ret.columns = ['date', 'ind', 'fed_ret']
    s = pd.merge(s, fed_ret, on=['date', 'ind'], how='left')
    s['fed_ret'] = s['fed_ret'].fillna(0)
    fwd_ex = (1 + s['fwd']) / (1 + s['fed_ret']) - 1
    s['xwin_ex'] = (np.where(s['buy'] == 1, fwd_ex, -fwd_ex) > 0).astype(int) - s['base']

    groups = [('All buys', s[s['buy'] == 1]),
              ('Trend buys (MA cross, 52 week)', s[(s['buy'] == 1) & s['family'].isin(['MA cross', '52 week'])]),
              ('All sells', s[s['buy'] == 0]),
              ('RSI sell', s[(s['family'] == 'RSI') & (s['side'] == 'sell')])]
    rows = []
    for name, g in groups:
        for outcome, label in [('xwin', 'with announcement day'), ('xwin_ex', 'announcement day removed')]:
            row = {'group': name, 'outcome': label}
            for key, value in regress(g[g['post'] == 0], outcome + ' ~ fed', 'fed').items():
                row['pre_' + key] = value
            change = regress(g, outcome + ' ~ fed * post', 'fed:post')
            row['change_est'] = change['est']
            row['change_p'] = change['p']
            rows.append(row)
    mechanism = pd.DataFrame(rows)
    mechanism[['pre_est', 'pre_lo', 'pre_hi', 'change_est']] *= 100
    return mechanism
