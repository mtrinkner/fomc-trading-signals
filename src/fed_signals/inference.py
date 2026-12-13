"""Regression with month clustered standard errors, Holm correction and a month block bootstrap."""
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests

from .config import N_BOOTSTRAP, SEED


def regress(df, formula, term, hc3=False):
    """OLS estimate of one coefficient with its 95% interval and p-value.

    Standard errors are clustered by calendar month, because signals on the same day or in the same
    month share market moves and their 5 day outcomes overlap. hc3=True uses heteroskedasticity
    robust errors instead (for the daily market regressions, which have one row per day).
    """
    if hc3:
        res = smf.ols(formula, data=df).fit(cov_type='HC3')
    else:
        res = smf.ols(formula, data=df).fit(cov_type='cluster', cov_kwds={'groups': df['month']})
    lo, hi = res.conf_int().loc[term]
    return {'est': res.params[term], 'lo': lo, 'hi': hi, 'p': res.pvalues[term]}


def holm(p):
    """Holm step down adjustment for a family of tests."""
    return multipletests(p, method='holm')[1]


def bootstrap(values, months, in_a=None, in_b=None, n=N_BOOTSTRAP, seed=SEED):
    """Mean of values (or mean in group a minus mean in group b), resampling whole months.

    Resampling months rather than rows keeps the dependence between signals in the same month.
    Returns the estimate and 95% percentile interval in percentage points and a two sided p-value.
    """
    values = np.asarray(values, dtype=float)
    a = np.ones(len(values)) if in_a is None else np.asarray(in_a, dtype=float)
    b = np.zeros(len(values)) if in_b is None else np.asarray(in_b, dtype=float)
    d = pd.DataFrame({'month': np.asarray(months), 'va': values * a, 'a': a, 'vb': values * b, 'b': b})
    m = d.groupby('month', sort=False).sum()   # totals for each month, so a draw just adds up months

    picks = np.random.default_rng(seed).integers(0, len(m), size=(n, len(m)))
    draws = []
    for pick in picks:
        draw = m['va'].values[pick].sum() / m['a'].values[pick].sum()
        if in_b is not None:
            draw = draw - m['vb'].values[pick].sum() / m['b'].values[pick].sum()
        draws.append(draw)
    draws = np.array(draws)

    est = values[a == 1].mean()
    if in_b is not None:
        est = est - values[b == 1].mean()
    # two sided p-value: how often a centered draw is as far from zero as the estimate
    p = max(np.mean(np.abs(draws - draws.mean()) >= abs(est)), 1 / n)
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return {'est': est * 100, 'lo': lo * 100, 'hi': hi * 100, 'p': p}
