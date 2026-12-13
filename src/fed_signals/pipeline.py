"""Run the whole study: data, signals, tests, drift, models. Returns every results table."""
import time
import warnings

from . import analysis, drift, models
from .data import load_data
from .signals import build_signals, sample_summary


def run(data_dir, verbose=True):
    warnings.filterwarnings('ignore')
    t0 = time.time()

    def log(msg):
        if verbose:
            print(f'[{time.time() - t0:5.1f}s] {msg}', flush=True)

    ind, fred, fomc, fed_day = load_data(data_dir)
    log(f'loaded {ind.shape[1]} industries, {len(ind):,} trading days, {int(fed_day.sum())} FOMC announcements')

    s = build_signals(ind, fred, fomc, fed_day)
    r = {'sample_summary': sample_summary(s, fed_day)}
    log(f'built {len(s):,} signals')

    r['signal_accuracy'] = analysis.signal_accuracy(s)
    r['signal_excess_return'] = analysis.signal_excess_return(s)
    r['fed_effect'] = analysis.fed_effect(s)
    r['fed_window_lengths'] = analysis.fed_window_lengths(s)
    r['fed_effect_pre_post_2016'] = analysis.fed_effect_pre_post(s)
    r['industry_by_signal'] = analysis.industry_by_signal(s)
    log('signal tests done')

    r['drift_market'] = drift.market_drift(ind, fed_day)
    r['drift_mechanism'] = drift.drift_mechanism(s, ind, fed_day)
    log('pre-FOMC drift tests done')

    train, test = models.fit_models(s, ind)
    r['ml_accuracy'] = models.model_accuracy(train, test)
    r['ml_vs_every_buy'] = models.model_trading(test)
    log(f'models trained on {len(train):,} signals and tested on {len(test):,}')
    return r


def save(results, results_dir):
    for name, table in results.items():
        table.to_csv(f'{results_dir}/{name}.csv', index=False)
