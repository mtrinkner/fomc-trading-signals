"""The five figures in the report, saved as SVG."""
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

from .models import MODELS
from .signals import SIGNALS

BUY, SELL, GREY, DARK = '#2b6cb0', '#c05621', '#a0aec0', '#2d3748'
PRE, POST = '#4a5568', '#d69e2e'
MODEL_COLORS = ['#2f855a', '#6b46c1', '#319795']


def _style():
    sns.set_theme(style='whitegrid', font_scale=0.8)
    matplotlib.rcParams['svg.hashsalt'] = 'fed-signals'   # stable SVG ids, so reruns give identical files


def _save(fig, path):
    fig.savefig(path, bbox_inches='tight', metadata={'Date': None})
    plt.close(fig)


def _dots(ax, y, est, lo, hi, color, label=None, marker='o', hollow=False):
    """Point estimates with 95% confidence intervals."""
    est, lo, hi = np.array(est, dtype=float), np.array(lo, dtype=float), np.array(hi, dtype=float)
    ax.errorbar(est, y, xerr=[est - lo, hi - est], fmt=marker, color=color, mfc='white' if hollow else color,
                ms=5, capsize=2.5, lw=1.2, label=label)


def industry_heatmap(by_ind, path):
    """Figure 1: excess win rate by industry and signal."""
    m = by_ind.pivot(index='ind', columns=['family', 'side'], values='mean')[SIGNALS]
    n = by_ind.pivot(index='ind', columns=['family', 'side'], values='size')[SIGNALS]
    m = m.where(n >= 20)   # hide cells with fewer than 20 signals
    m = m.loc[m.mean(axis=1).sort_values().index]
    short = {'MA cross': 'MA', '52 week': '52wk', 'Momentum': 'Mom', 'RSI': 'RSI'}
    m.columns = [short[fam] + '\n' + side for fam, side in SIGNALS]

    fig, ax = plt.subplots(figsize=(6.2, 9.5))
    ax.set_facecolor('#8a8f98')
    ax.grid(False)
    sns.heatmap(m, cmap='RdBu', vmin=-25, vmax=25, center=0, ax=ax,
                cbar_kws={'label': 'Win rate minus historical baseline (pp)', 'shrink': 0.5})
    ax.set_xlabel('')
    ax.set_ylabel('')
    ax.tick_params(axis='y', labelsize=7.5)
    ax.set_title('Signal accuracy by industry (grey: fewer than 20 signals)', fontweight='bold')
    _save(fig, path)


def fed_vs_nonfed(fed, path):
    """Figure 2: Fed window effect, all years."""
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    y = np.arange(8)[::-1]
    for i, r in fed.iterrows():
        _dots(ax, [y[i]], [r['est']], [r['lo']], [r['hi']], BUY if r['side'] == 'buy' else SELL)
    ax.axvline(0, color=DARK, lw=0.8)
    ax.set_yticks(y, [f"{r['family']} {r['side']}  (n Fed={r['n_fed']})" for i, r in fed.iterrows()])
    for i, r in fed.iterrows():
        ax.text(ax.get_xlim()[1], y[i], f"  Holm p={r['p_holm']:.3f}", va='center', fontsize=8, color=DARK)
    ax.set_xlabel('Fed window minus other days, win rate (pp), 95% CI')
    ax.set_title('Fed window effect on signal accuracy, 1994–2026', fontweight='bold')
    _save(fig, path)


def pre_post_2016(pre_post, path):
    """Figure 3: Fed window effect before and after 2016."""
    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    y = np.arange(10)[::-1] * 1.0
    _dots(ax, y + 0.17, pre_post['pre_est'], pre_post['pre_lo'], pre_post['pre_hi'], PRE, '1994–2015')
    _dots(ax, y - 0.17, pre_post['post_est'], pre_post['post_lo'], pre_post['post_hi'], POST, '2016–2026', marker='s')
    ax.axvline(0, color=DARK, lw=0.8)
    ax.set_yticks(y, pre_post['group'])
    for i, r in pre_post.iterrows():
        holm_text = f"Holm p={r['change_p_holm']:.3f}" if i < 8 else 'pooled, not in Holm family'
        ax.text(ax.get_xlim()[1], y[i], f"  change p={r['change_p']:.3f}\n  {holm_text}", va='center',
                fontsize=7.5, color=DARK)
    ax.set_xlabel('Fed effect on win rate (pp), 95% CI')
    ax.set_title('Fed effect before and after 2016', fontweight='bold')
    ax.legend(loc='lower right', fontsize=8)
    _save(fig, path)


def pre_fomc_drift(drift, mechanism, path):
    """Figure 4: market drift (left), signal effect with and without the announcement day (right)."""
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.8))

    ax = axes[0]
    y = np.arange(3)[::-1] * 1.0
    _dots(ax, y + 0.22, drift['pre_est'], drift['pre_lo'], drift['pre_hi'], PRE, '1994–2015')
    _dots(ax, y, drift['full_est'], drift['full_lo'], drift['full_hi'], GREY, 'All years')
    _dots(ax, y - 0.22, drift['post_est'], drift['post_lo'], drift['post_hi'], POST, '2016–2026', marker='s')
    ax.axvline(0, color=DARK, lw=0.8)
    ax.set_yticks(y, ['Announcement day', 'Day before', 'Both days (per day)'])
    ax.set_xlabel('Market return minus other days (bp), 95% CI')
    ax.set_title('Pre-FOMC drift, equal-weighted market', fontweight='bold')
    ax.legend(fontsize=8, loc='upper center', bbox_to_anchor=(0.5, -0.2), ncol=3)

    ax = axes[1]
    y = np.arange(4)[::-1] * 1.0
    w = mechanism[mechanism['outcome'] == 'with announcement day']
    wo = mechanism[mechanism['outcome'] == 'announcement day removed']
    _dots(ax, y + 0.15, w['pre_est'], w['pre_lo'], w['pre_hi'], PRE, 'with announcement day')
    _dots(ax, y - 0.15, wo['pre_est'], wo['pre_lo'], wo['pre_hi'], PRE, 'announcement day removed', marker='D',
          hollow=True)
    ax.axvline(0, color=DARK, lw=0.8)
    ax.set_yticks(y, ['All buys', 'Trend buys\n(MA cross, 52 week)', 'All sells', 'RSI sell'], fontsize=8)
    ax.set_xlabel('Fed effect on win rate before 2016 (pp), 95% CI')
    ax.set_title('Does the drift explain the signal effect?', fontweight='bold')
    ax.legend(fontsize=8, loc='upper center', bbox_to_anchor=(0.5, -0.2), ncol=1)
    fig.tight_layout()
    _save(fig, path)


def model_accuracy(ml_acc, ml_bench, path):
    """Figure 5: model accuracy vs the naive guess (left), model picks vs every buy (right)."""
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.6))

    ax = axes[0]
    y = np.arange(3)[::-1] * 1.0
    for i, model in enumerate(MODELS):
        g = ml_acc[ml_acc['model'] == model]
        _dots(ax, y + [0.22, 0, -0.22][i], g['model_minus_naive'], g['lo'], g['hi'], MODEL_COLORS[i], model)
    ax.axvline(0, color=DARK, lw=0.8)
    ax.set_yticks(y, ['All signals', 'Buys only', 'Sells only'])
    ax.set_xlabel('Test accuracy minus naive guess (pp), 95% CI')
    ax.set_title('Out-of-sample accuracy, 2015–2026', fontweight='bold')
    ax.legend(fontsize=8, loc='upper center', bbox_to_anchor=(0.5, -0.2), ncol=1)

    ax = axes[1]
    picks = ml_bench.iloc[2:].reset_index(drop=True)
    y = np.arange(3)[::-1]
    for i, r in picks.iterrows():
        _dots(ax, [y[i]], [r['diff_vs_buys_pct']], [r['diff_lo']], [r['diff_hi']], MODEL_COLORS[i])
    ax.axvline(0, color=DARK, lw=0.8)
    for i, r in picks.iterrows():
        ax.text(ax.get_xlim()[1], y[i], f"  p={r['diff_p']:.3f}", va='center', fontsize=8, color=DARK)
    ax.set_yticks(y, MODELS)
    ax.set_xlabel('Model picks minus every buy,\nmean return per trade (%), 95% CI')
    ax.set_title('Trading the model picks', fontweight='bold')
    fig.tight_layout()
    _save(fig, path)


def make_all(r, figures_dir):
    """Draw every figure from the results dictionary returned by pipeline.run."""
    _style()
    industry_heatmap(r['industry_by_signal'], f'{figures_dir}/fig1_industry_heatmap.svg')
    fed_vs_nonfed(r['fed_effect'], f'{figures_dir}/fig2_fed_vs_nonfed.svg')
    pre_post_2016(r['fed_effect_pre_post_2016'], f'{figures_dir}/fig3_pre_post_2016.svg')
    pre_fomc_drift(r['drift_market'], r['drift_mechanism'], f'{figures_dir}/fig4_pre_fomc_drift.svg')
    model_accuracy(r['ml_accuracy'], r['ml_vs_every_buy'], f'{figures_dir}/fig5_model_accuracy.svg')
