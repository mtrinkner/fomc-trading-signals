"""Can a model pick which signals will work? A time split test of three classifiers.

Models train on signals whose 5 day outcome ends before 2015 and are tested on 2015 onward. All
settings were fixed in advance and never tuned on the test period.
"""
import pandas as pd
from sklearn import preprocessing
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from .config import HORIZON, TEST_START
from .inference import bootstrap

MODELS = ['Logistic regression', 'Random forest', 'Gradient boosting']
FEATURES = ['buy', 'fed', 'fed_x_buy', 'fam_52 week', 'fam_Momentum', 'fam_RSI', 'ma_gap', 'dist_hi',
            'dist_lo', 'r12', 'rsi', 'vol20', 'vix', 'slope', 'dy2_20', 'other_agree']   # MA cross is the base family


def fit_models(s, ind):
    """Fit the three models on the training period and attach predictions to train and test rows."""
    s = s.copy()
    s['fed_x_buy'] = s['fed'] * s['buy']
    s = pd.concat([s, pd.get_dummies(s['family'], prefix='fam', dtype=int)], axis=1)

    # split by date, not at random. Training stops 6 trading days before 2015 so every outcome ends in 2014
    usable = s[FEATURES].notna().all(axis=1)
    last_train_day = ind.index[ind.index < TEST_START][-(HORIZON + 1)]
    train = s[usable & (s['date'] <= last_train_day)].copy()
    test = s[usable & (s['date'] >= TEST_START)].copy()

    # standardize with the training data only, so nothing leaks from the test period
    X_train, y_train = train[FEATURES], train['win']
    scaler = preprocessing.StandardScaler().fit(X_train)

    logit = LogisticRegression(max_iter=1000).fit(scaler.transform(X_train), y_train)
    forest = RandomForestClassifier(n_estimators=500, max_depth=6, min_samples_leaf=50, random_state=0,
                                    n_jobs=-1).fit(X_train.values, y_train)
    boost = GradientBoostingClassifier(n_estimators=200, max_depth=3, learning_rate=0.05, subsample=0.8,
                                       random_state=0).fit(X_train.values, y_train)

    for df in [train, test]:
        df['Logistic regression'] = logit.predict(scaler.transform(df[FEATURES]))
        df['Random forest'] = forest.predict(df[FEATURES].values)
        df['Gradient boosting'] = boost.predict(df[FEATURES].values)
    return train, test


def model_accuracy(train, test):
    """Test accuracy of each model against always guessing the more common training outcome."""
    rows = []
    for model in MODELS:
        for scope, tr, te in [('all', train, test),
                              ('buys only', train[train['buy'] == 1], test[test['buy'] == 1]),
                              ('sells only', train[train['buy'] == 0], test[test['buy'] == 0])]:
            guess = int(tr['win'].mean() >= 0.5)   # 1 = always guess win, 0 = always guess loss
            model_right = (te[model] == te['win']).astype(int)
            guess_right = (te['win'] == guess).astype(int)
            boot = bootstrap(model_right - guess_right, te['month'])
            rows.append({'model': model, 'scope': scope, 'n_test': len(te),
                         'train_accuracy': (tr[model] == tr['win']).mean() * 100,
                         'test_accuracy': model_right.mean() * 100, 'naive_guess': 'win' if guess else 'loss',
                         'naive_accuracy': guess_right.mean() * 100, 'model_minus_naive': boot['est'],
                         'lo': boot['lo'], 'hi': boot['hi'], 'p': boot['p']})
    return pd.DataFrame(rows)


def model_trading(test):
    """Mean 5 day return from trading each model's picks, compared with taking every buy signal."""
    is_buy = test['buy'] == 1
    everything = pd.Series(True, index=test.index)
    strategies = [('Every signal', everything), ('Every buy signal', is_buy)]
    strategies += [(model + ' picks (predicted to win)', test[model] == 1) for model in MODELS]
    rows = []
    for name, chosen in strategies:
        row = {'strategy': name, 'n': chosen.sum(), 'win_rate': test.loc[chosen, 'win'].mean() * 100,
               'mean_sret_pct': test.loc[chosen, 'sret'].mean() * 100, 'buy_share': test.loc[chosen, 'buy'].mean()}
        if name != 'Every buy signal':
            boot = bootstrap(test['sret'], test['month'], chosen, is_buy)
            row.update({'diff_vs_buys_pct': boot['est'], 'diff_lo': boot['lo'], 'diff_hi': boot['hi'],
                        'diff_p': boot['p']})
        rows.append(row)
    return pd.DataFrame(rows)
