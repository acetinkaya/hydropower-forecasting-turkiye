"""Sensitivity of the capacity-factor results to the capacity normalisation (Section II-B of the paper).

Main analysis: effective capacity = mean of consecutive year-end values.
Test here:     capacity known at the start of the year = previous year-end value.
SVR, ridge regression and LightGBM are re-run with the notebook's settings and walk-forward protocol.

Usage: python capacity_sensitivity.py turkiye_hes_aylik.csv installed_capacity_hydro_teias.csv
"""
import sys, warnings
import numpy as np, pandas as pd, lightgbm as lgb
from scipy import stats
from sklearn.compose import TransformedTargetRegressor
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
warnings.filterwarnings('ignore')

df = pd.read_csv(sys.argv[1], index_col=0, parse_dates=True).asfreq('MS')
cap = pd.read_csv(sys.argv[2]).set_index('yil')
HORIZONS, N_TEST, n = (1, 3, 6, 12), 24, len(df)
CLIMATE = ['total_precipitation_sum', 'runoff_sum', 'snowfall_sum', 'snow_depth_water_equivalent',
           'temperature_2m', 'total_evaporation_sum', 'volumetric_soil_water_layer_1']

year_end = cap.barajli_yilsonu_MW + cap.akarsu_yilsonu_MW
start = year_end.shift(1)
start[2016] = 2 * (cap.barajli_MW[2016] + cap.akarsu_MW[2016]) - year_end[2016]    # year-end 2015
df['CF_main'] = df.hes_GWh * 1e3 / ((df.barajli_MW + df.akarsu_MW) * df.saat)
df['CF_start'] = df.hes_GWh * 1e3 / (df.index.year.map(start) * df.saat)
d = 100 * (df.CF_start / df.CF_main - 1).abs()
print(f'Change of the monthly CF: mean {d.mean():.2f}%, range {d.min():.2f}-{d.max():.2f}%, r = {df.CF_start.corr(df.CF_main):.4f}')
a = df.CF_main[:'2025'].groupby(df[:'2025'].index.year).mean()
k = stats.kendalltau(a.index, a.values)
print(f'Trend of annual mean CF 2016-2025: Kendall tau = {k.statistic:.2f}, p = {k.pvalue:.2f}')

MODELS = {
    'SVR': lambda: TransformedTargetRegressor(make_pipeline(StandardScaler(), SVR(C=3.0, epsilon=0.05)), transformer=StandardScaler()),
    'Ridge': lambda: make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 3, 25))),
    'LightGBM': lambda: lgb.LGBMRegressor(n_estimators=400, num_leaves=15, learning_rate=0.03, min_child_samples=5, subsample=0.8,
                                          subsample_freq=1, colsample_bytree=0.8, random_state=42, verbose=-1)}

def features(tg):
    y = df[tg]
    X = {f'y_lag{L}': y.shift(L) for L in range(12)}
    X.update({f'y_ort{w}': y.rolling(w).mean() for w in (3, 6, 12)})
    X.update({f'{c}_lag{L}': df[c].shift(L) for c in CLIMATE for L in range(4)})
    X['yagis_top6'] = df['total_precipitation_sum'].rolling(6).sum()
    return pd.DataFrame(X)

def with_month(X, pos):
    m = df.index[pos].month
    return X.assign(ay_sin=np.sin(2 * np.pi * m / 12), ay_cos=np.cos(2 * np.pi * m / 12))

def nse(o, p): return 1 - np.sum((o - p) ** 2) / np.sum((o - o.mean()) ** 2)

rows = []
for tg in ('CF_main', 'CF_start'):
    X, y = features(tg), df[tg].values
    ok = X.notna().all(axis=1).values
    for h in HORIZONS:
        pred = {m: [] for m in MODELS}
        for t in range(n - N_TEST - h, n - h):
            s = np.array([i for i in range(t - h + 1) if ok[i]])
            A, B = with_month(X.iloc[s], s + h), with_month(X.iloc[[t]], np.array([t + h]))
            for m in MODELS: pred[m].append(MODELS[m]().fit(A, y[s + h]).predict(B)[0])
        rows += [{'capacity': tg, 'model': m, 'h': h, 'NSE': nse(y[-N_TEST:], np.array(p))} for m, p in pred.items()]
T = pd.DataFrame(rows).pivot_table(index=['model', 'h'], columns='capacity', values='NSE')
T['difference'] = T.CF_start - T.CF_main
print(T.round(3).to_string())
