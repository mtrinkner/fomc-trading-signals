import numpy as np
import pandas as pd
import pytest

from fed_signals.inference import bootstrap, holm, regress


def manual_holm(p):
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    adjusted = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        adjusted[i] = running
    return adjusted


def test_holm_matches_manual_step_down():
    p = [0.008, 0.009, 0.041, 0.2, 0.5, 0.01, 0.03, 0.9]
    np.testing.assert_allclose(holm(p), manual_holm(p))


def test_bootstrap_interval_covers_true_mean_and_detects_shift():
    rng = np.random.default_rng(0)
    months = np.repeat(np.arange(120), 20)
    noise = rng.normal(0, 1, len(months)) + np.repeat(rng.normal(0, 0.5, 120), 20)   # common month shock
    noise = noise - noise.mean()                       # sample mean exactly zero
    null = bootstrap(noise, months, n=4000)
    shifted = bootstrap(noise + 0.5, months, n=4000)
    assert null['lo'] < 0 < null['hi']                 # estimates are reported in percentage points
    assert null['p'] > 0.5
    assert shifted['p'] < 0.01
    assert shifted['est'] == pytest.approx(50)


def test_clustered_errors_are_wider_when_months_share_shocks():
    rng = np.random.default_rng(1)
    months = np.repeat(np.arange(60), 50)
    y = np.repeat(rng.normal(0, 1, 60), 50) + rng.normal(0, 1, len(months))
    df = pd.DataFrame({'y': y, 'month': months})
    clustered = regress(df, 'y ~ 1', 'Intercept')
    hc3 = regress(df, 'y ~ 1', 'Intercept', hc3=True)
    assert (clustered['hi'] - clustered['lo']) > 2 * (hc3['hi'] - hc3['lo'])
    assert clustered['est'] == pytest.approx(y.mean())
