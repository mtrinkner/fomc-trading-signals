"""Technical indicators, the eight signal events, and the signal level dataset.

Every indicator uses prices up to and including the close of the signal day. The outcome is the
industry's return over the next 5 trading days.
"""
import numpy as np
import pandas as pd

from .config import FED_WINDOWS, HORIZON, MIN_HISTORY, POST_START, SAMPLE_START

SIGNALS = [('MA cross', 'buy'), ('MA cross', 'sell'), ('52 week', 'buy'), ('52 week', 'sell'),
           ('Momentum', 'buy'), ('Momentum', 'sell'), ('RSI', 'buy'), ('RSI', 'sell')]


def indicators(ind):
    """Price index, 5 day forward return and the four indicators for every industry."""
    prices = (1 + ind).cumprod()                       # value of $1 invested on the first day
    fwd = prices.shift(-HORIZON) / prices - 1          # outcome: return over the next 5 trading days

    ma_gap = prices.rolling(50).mean() / prices.rolling(200).mean() - 1
    high = prices.rolling(252).max()
    low = prices.rolling(252).min()
    r12 = prices / prices.shift(252) - 1

    # RSI with Wilder's smoothing (each new day gets weight 1/14)
    change = prices.diff()
    gain = change.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-change).clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    rsi = 100 - 100 / (1 + gain / loss)

    return {'prices': prices, 'fwd': fwd, 'ma_gap': ma_gap, 'high': high, 'low': low, 'r12': r12, 'rsi': rsi}


def _starts(cond):
    """True on the day a condition switches on."""
    return cond.astype(int).diff() == 1


def _first_in_21(cond):
    """A new high or low that is the only one in the last 21 trading days."""
    return cond & (cond.astype(int).rolling(21).sum() == 1)


def signal_events(x):
    """A True/False table (days by industries) for each of the eight signals."""
    p = x['prices']
    return {('MA cross', 'buy'): _starts(x['ma_gap'] > 0),
            ('MA cross', 'sell'): _starts(x['ma_gap'] < 0),
            ('52 week', 'buy'): _first_in_21(p >= x['high']),
            ('52 week', 'sell'): _first_in_21(p <= x['low']),
            ('Momentum', 'buy'): _starts(x['r12'] > 0),
            ('Momentum', 'sell'): _starts(x['r12'] < 0),
            ('RSI', 'buy'): _starts(x['rsi'] < 30),
            ('RSI', 'sell'): _starts(x['rsi'] > 70)}


def _to_long(table, family, side):
    """Turn a wide True/False table into one row per signal."""
    s = table.stack()
    s = s[s].reset_index()
    s.columns = ['date', 'ind', 'fired']
    s['family'] = family
    s['side'] = side
    return s[['date', 'ind', 'family', 'side']]


def build_signals(ind, fred, fomc, fed_day):
    """One row per signal with its outcome, baseline, Fed window flags and market conditions.

    A signal wins if the industry moves the predicted way over the next 5 days. Its baseline is the
    industry's historical chance of moving that way, estimated only from 5 day windows that had
    already ended on the signal date (the shift by HORIZON), so the baseline has no look ahead.
    """
    x = indicators(ind)
    fwd, prices = x['fwd'], x['prices']
    events = signal_events(x)
    s = pd.concat([_to_long(table, fam, side) for (fam, side), table in events.items()])

    base_up = (fwd > 0).astype(int).shift(HORIZON).expanding(MIN_HISTORY).mean()
    base_down = (fwd < 0).astype(int).shift(HORIZON).expanding(MIN_HISTORY).mean()
    base_mean = fwd.shift(HORIZON).expanding(MIN_HISTORY).mean()

    daily = pd.DataFrame({'fwd': fwd.stack(), 'ma_gap': x['ma_gap'].stack(),
                          'dist_hi': (prices / x['high'] - 1).stack(), 'dist_lo': (prices / x['low'] - 1).stack(),
                          'r12': x['r12'].stack(), 'rsi': x['rsi'].stack(), 'vol20': ind.rolling(20).std().stack(),
                          'base_up': base_up.stack(), 'base_down': base_down.stack(), 'base_mean': base_mean.stack()})
    daily.index.names = ['date', 'ind']
    s = pd.merge(s, daily.reset_index(), on=['date', 'ind'], how='left')

    # first to last announcement, with a full 5 day outcome
    s = s[(s['date'] >= SAMPLE_START) & (s['date'] <= fomc['date'].max())].dropna(subset=['fwd'])
    s = s.sort_values(['date', 'ind', 'family', 'side']).reset_index(drop=True)

    s['buy'] = (s['side'] == 'buy').astype(int)
    s['sret'] = np.where(s['buy'] == 1, s['fwd'], -s['fwd'])     # return from following the signal
    s['win'] = (s['sret'] > 0).astype(int)
    s['base'] = np.where(s['buy'] == 1, s['base_up'], s['base_down'])
    s['xwin'] = s['win'] - s['base']                                 # win minus baseline win probability
    s['xret'] = s['sret'] - np.where(s['buy'] == 1, s['base_mean'], -s['base_mean'])
    s['month'] = s['date'].dt.year * 100 + s['date'].dt.month      # cluster for standard errors
    s['post'] = (s['date'] >= POST_START).astype(int)

    # Fed window: an announcement within the next k trading days
    for k in FED_WINDOWS:
        ahead = fed_day.rolling(k).sum().shift(-k) > 0
        s['fed' + str(k)] = s['date'].map(ahead).astype(int)
    s['fed'] = s['fed5']

    # market conditions on the signal day, used by the models
    s['vix'] = s['date'].map(fred['vix'])
    s['slope'] = s['date'].map(fred['yield_10y'] - fred['yield_2y'])
    s['dy2_20'] = s['date'].map(fred['yield_2y'].diff(20))

    # how many of the other three indicators agree (a signal always agrees with itself, so subtract 1)
    bull = (s['ma_gap'] > 0).astype(int) + (s['dist_hi'] > -0.05) + (s['r12'] > 0) + (s['rsi'] < 30)
    bear = (s['ma_gap'] < 0).astype(int) + (s['dist_lo'] < 0.05) + (s['r12'] < 0) + (s['rsi'] > 70)
    s['other_agree'] = np.where(s['buy'] == 1, bull, bear) - 1
    return s


def sample_summary(s, fed_day):
    return pd.DataFrame({'signals': [len(s)], 'signal_days': [s['date'].nunique()],
                         'first_year': [s['date'].min().year], 'last_year': [s['date'].max().year],
                         'fomc_in_sample': [fed_day.sum()], 'fed_window_signals': [s['fed'].sum()]})
