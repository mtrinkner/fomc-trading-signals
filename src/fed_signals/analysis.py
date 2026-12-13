"""Signal level tests: accuracy against the baseline, excess return, and the Fed window effect.

Every estimate is in percentage points. Holm adjusts p-values across the eight signals.
"""
import pandas as pd

from .config import FED_WINDOWS
from .inference import bootstrap, holm, regress
from .signals import SIGNALS


def _group(s, fam, side):
    return s[(s['family'] == fam) & (s['side'] == side)]


def signal_accuracy(s):
    """Does each signal win more often than its baseline? Clustered OLS and month block bootstrap."""
    rows = []
    for fam, side in SIGNALS:
        g = _group(s, fam, side)
        row = {'family': fam, 'side': side, 'n': len(g), 'win_rate': g['win'].mean() * 100,
               'base_rate': g['base'].mean() * 100, 'mean_return_pct': g['sret'].mean() * 100}
        row.update(regress(g, 'xwin ~ 1', 'Intercept'))
        row['p_bootstrap'] = bootstrap(g['xwin'], g['month'])['p']
        rows.append(row)
    acc = pd.DataFrame(rows)
    acc[['est', 'lo', 'hi']] *= 100
    acc['p_holm'] = holm(acc['p'])
    acc['p_bootstrap_holm'] = holm(acc['p_bootstrap'])
    return acc


def signal_excess_return(s):
    """The same test on the 5 day return in excess of the industry's historical mean."""
    rows = []
    for fam, side in SIGNALS:
        row = {'family': fam, 'side': side}
        row.update(regress(_group(s, fam, side), 'xret ~ 1', 'Intercept'))
        rows.append(row)
    xret = pd.DataFrame(rows)
    xret[['est', 'lo', 'hi']] *= 100
    xret['p_holm'] = holm(xret['p'])
    return xret


def fed_effect(s):
    """Excess win rate in the 5 day Fed window minus on other days, for each signal."""
    rows = []
    for fam, side in SIGNALS:
        g = _group(s, fam, side)
        row = {'family': fam, 'side': side, 'n_fed': g['fed'].sum()}
        row.update(regress(g, 'xwin ~ fed', 'fed'))
        rows.append(row)
    fed = pd.DataFrame(rows)
    fed[['est', 'lo', 'hi']] *= 100
    fed['p_holm'] = holm(fed['p'])
    return fed


def fed_window_lengths(s):
    """Fed windows of 1, 3, 5 and 10 days, pooling buys and sells with signal family dummies."""
    rows = []
    for k in FED_WINDOWS:
        for side in ['buy', 'sell']:
            g = s[s['side'] == side]
            row = regress(g, f'xwin ~ fed{k} + C(family)', f'fed{k}')
            row.update({'window': k, 'side': side})
            rows.append(row)
    windows = pd.DataFrame(rows)
    windows[['est', 'lo', 'hi']] *= 100
    windows['p_holm'] = holm(windows['p'])
    return windows


def fed_effect_pre_post(s):
    """Fed effect before and after 2016, and the change (the fed:post interaction)."""
    groups = [(fam + ' ' + side, _group(s, fam, side)) for fam, side in SIGNALS]
    groups += [('All buys', s[s['buy'] == 1]), ('All sells', s[s['buy'] == 0])]
    rows = []
    for name, g in groups:
        row = {'group': name}
        for key, value in regress(g[g['post'] == 0], 'xwin ~ fed', 'fed').items():
            row['pre_' + key] = value
        for key, value in regress(g[g['post'] == 1], 'xwin ~ fed', 'fed').items():
            row['post_' + key] = value
        change = regress(g, 'xwin ~ fed * post', 'fed:post')
        row['change'] = change['est']
        row['change_p'] = change['p']
        rows.append(row)
    pre_post = pd.DataFrame(rows)
    cols = ['pre_est', 'pre_lo', 'pre_hi', 'post_est', 'post_lo', 'post_hi', 'change']
    pre_post[cols] *= 100
    pre_post.loc[:7, 'pre_p_holm'] = holm(pre_post.loc[:7, 'pre_p'])        # the 8 signals only
    pre_post.loc[:7, 'change_p_holm'] = holm(pre_post.loc[:7, 'change_p'])
    return pre_post


def industry_by_signal(s):
    """Excess win rate (pp) and signal count for every industry and signal."""
    by_ind = s.groupby(['ind', 'family', 'side'])['xwin'].agg(['mean', 'size']).reset_index()
    by_ind['mean'] *= 100
    return by_ind
