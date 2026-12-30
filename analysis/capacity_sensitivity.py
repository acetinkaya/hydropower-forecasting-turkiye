"""Sensitivity of the capacity-factor results to the capacity normalisation (Section II-B and Table S5 of the paper).

Main analysis: effective capacity = mean of consecutive year-end values (uses the year-end of the current year).
Test here:     capacity known in real time = previous year-end value, in the target, the target lags and the rolling means.
All statistical and machine-learning models, the causal VMD-LightGBM hybrid and the monthly climatology are re-run with the
settings and the walk-forward protocol of the notebook. Deep-learning, foundation, fuzzy and ensemble models are not covered.

Usage: python capacity_sensitivity.py turkiye_hes_aylik.csv installed_capacity_hydro_teias.csv [output folder]
"""
import os, sys, warnings
import numpy as np, pandas as pd, lightgbm as lgb, xgboost as xgb
from catboost import CatBoostRegressor
from scipy import stats
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel
from sklearn.linear_model import RidgeCV
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX
from vmdpy import VMD
warnings.filterwarnings('ignore')

OUT = sys.argv[3] if len(sys.argv) > 3 else 'results'
os.makedirs(OUT, exist_ok=True)
df = pd.read_csv(sys.argv[1], index_col=0, parse_dates=True).asfreq('MS')
cap = pd.read_csv(sys.argv[2]).set_index('yil')
HORIZONS, N_TEST, n, SEED = (1, 3, 6, 12), 24, len(df), 42
CLIMATE = ['total_precipitation_sum', 'runoff_sum', 'snowfall_sum', 'snow_depth_water_equivalent',
           'temperature_2m', 'total_evaporation_sum', 'volumetric_soil_water_layer_1']

year_end = cap.barajli_yilsonu_MW + cap.akarsu_yilsonu_MW
start = year_end.shift(1)
start[2016] = 2 * (cap.barajli_MW[2016] + cap.akarsu_MW[2016]) - year_end[2016]    # year-end 2015
df['CF_main'] = df.hes_GWh * 1e3 / ((df.barajli_MW + df.akarsu_MW) * df.saat)
df['CF_start'] = df.hes_GWh * 1e3 / (df.index.year.map(start) * df.saat)
d = 100 * (df.CF_start / df.CF_main - 1).abs()
print(f'Change of the monthly CF: mean {d.mean():.2f}%, range {d.min():.2f}-{d.max():.2f}%, r = {df.CF_start.corr(df.CF_main):.4f}')
print(f'Test period: mean change {d[-N_TEST:].mean():.2f}%, max {d[-N_TEST:].max():.2f}%')
print('Mean change by year (%):', d.groupby(d.index.year).mean().round(2).to_dict())
a = df.CF_main[:'2025'].groupby(df[:'2025'].index.year).mean()
k = stats.kendalltau(a.index, a.values)
print(f'Trend of annual mean CF 2016-2025: Kendall tau = {k.statistic:.2f}, p = {k.pvalue:.2f}')

def scaled(m): return TransformedTargetRegressor(make_pipeline(StandardScaler(), m), transformer=StandardScaler())
def lgbm(): return lgb.LGBMRegressor(n_estimators=400, num_leaves=15, learning_rate=0.03, min_child_samples=5, subsample=0.8,
                                     subsample_freq=1, colsample_bytree=0.8, random_state=SEED, verbose=-1)
ML = {
    'SVR': lambda: scaled(SVR(C=3.0, epsilon=0.05)),
    'RF': lambda: RandomForestRegressor(n_estimators=400, min_samples_leaf=2, random_state=SEED, n_jobs=-1),
    'XGBoost': lambda: xgb.XGBRegressor(n_estimators=400, max_depth=3, learning_rate=0.03, subsample=0.8, colsample_bytree=0.8,
                                        random_state=SEED, n_jobs=-1),
    'LightGBM': lgbm,
    'Ridge': lambda: make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 3, 25))),
    'KNN': lambda: scaled(KNeighborsRegressor(n_neighbors=7, weights='distance')),
    'ExtraTrees': lambda: ExtraTreesRegressor(n_estimators=500, min_samples_leaf=2, random_state=SEED, n_jobs=-1),
    'CatBoost': lambda: CatBoostRegressor(iterations=500, depth=4, learning_rate=0.03, random_seed=SEED, verbose=0, allow_writing_files=False),
    'GPR': lambda: scaled(GaussianProcessRegressor(kernel=ConstantKernel(1.0) * RBF(length_scale=10.0) + WhiteKernel(0.1),
                                                   normalize_y=False, n_restarts_optimizer=2, random_state=SEED)),
    'MLP': lambda: scaled(MLPRegressor(hidden_layer_sizes=(32, 16), alpha=1e-2, learning_rate_init=3e-3, max_iter=2000, random_state=SEED)),
}

def snaive(y, H): return np.array([y[-12 + ((j - 1) % 12)] for j in range(1, H + 1)])
def sarima(y, H):
    try: return SARIMAX(y, order=(1, 0, 1), seasonal_order=(1, 1, 1, 12), enforce_stationarity=False,
                        enforce_invertibility=False).fit(disp=False).forecast(H)
    except Exception: return snaive(y, H)
def ets(y, H):
    try: return ExponentialSmoothing(y, trend=None, seasonal='add', seasonal_periods=12).fit().forecast(H)
    except Exception: return snaive(y, H)
def climatology(y, H): return np.array([np.mean(y[(len(y) - 1 + h) % 12::12]) for h in range(1, H + 1)])
UNI = {'Naive': lambda y, H: np.repeat(y[-1], H), 'Seasonal naive': snaive, 'SARIMA': sarima, 'ETS': ets, 'Climatology': climatology}

def vmd_last(y):
    if len(y) % 2: y = y[1:]
    return VMD(y - y.mean(), 2000, 0., 4, 0, 1, 1e-7)[0][:, -1]

def features(tg, vmd=False):
    y = df[tg]
    X = {f'y_lag{L}': y.shift(L) for L in range(12)}
    X.update({f'y_ort{w}': y.rolling(w).mean() for w in (3, 6, 12)})
    X.update({f'{c}_lag{L}': df[c].shift(L) for c in CLIMATE for L in range(4)})
    X['yagis_top6'] = df['total_precipitation_sum'].rolling(6).sum()
    X = pd.DataFrame(X)
    if vmd:
        V = np.full((n, 4), np.nan)
        for s in range(24, n): V[s] = vmd_last(y.values[:s + 1])          # data up to month s only
        V = pd.DataFrame(V, index=df.index)
        for L in range(3): X[[f'vmdC{j}_l{L}' for j in range(4)]] = V.shift(L).values
    return X

def with_month(X, pos):
    m = df.index[pos].month
    return X.assign(ay_sin=np.sin(2 * np.pi * m / 12), ay_cos=np.cos(2 * np.pi * m / 12))

rows = []
for tg in ('CF_main', 'CF_start'):
    y = df[tg].values
    origins = sorted({t for h in HORIZONS for t in range(n - N_TEST - h, n - h)})
    for name, f in UNI.items():
        P = {t: f(y[:t + 1], 12) for t in origins}
        rows += [(tg, name, h, t, y[t + h], P[t][h - 1]) for h in HORIZONS for t in range(n - N_TEST - h, n - h)]
    F = features(tg); FV = features(tg, vmd=True)
    for name, make in {**ML, 'VMD-LightGBM': lgbm}.items():
        X = FV if name.startswith('VMD') else F
        ok = X.notna().all(axis=1).values
        for h in HORIZONS:
            for t in range(n - N_TEST - h, n - h):
                s = np.array([i for i in range(t - h + 1) if ok[i]])
                A, B = with_month(X.iloc[s], s + h), with_month(X.iloc[[t]], np.array([t + h]))
                rows.append((tg, name, h, t, y[t + h], float(np.ravel(make().fit(A, y[s + h]).predict(B))[0])))
        print(tg, name, 'done', flush=True)
P = pd.DataFrame(rows, columns=['capacity', 'model', 'h', 't', 'observed', 'forecast'])
P.insert(4, 'month', df.index[P.t + P.h].strftime('%Y-%m'))
P.to_csv(os.path.join(OUT, 'capacity_sensitivity_forecasts.csv'), index=False)

def dm(e1, e2, h):
    """Diebold-Mariano test with the HLN correction (squared error), as in the notebook."""
    d = np.asarray(e1) ** 2 - np.asarray(e2) ** 2; m = len(d); b = d.mean()
    g = [np.sum((d[j:] - b) * (d[:m - j] - b)) / m for j in range(h)]
    v = g[0] + 2 * sum(g[1:])
    if v <= 0: v = g[0] + 2 * sum((1 - j / h) * g[j] for j in range(1, h))
    s = b / np.sqrt(v / m) * np.sqrt((m + 1 - 2 * h + h * (h - 1) / m) / m)
    return s, 2 * stats.t.sf(abs(s), m - 1)

P['e'] = P.forecast - P.observed
out = []
for (c, h), q in P.groupby(['capacity', 'h']):
    E = q.pivot(index='t', columns='model', values='e'); o = q.groupby('t')['observed'].first()
    for m in E:
        r = {'capacity': c, 'h': h, 'model': m, 'RMSE': np.sqrt((E[m] ** 2).mean()), 'NSE': 1 - (E[m] ** 2).sum() / ((o - o.mean()) ** 2).sum()}
        if m != 'Climatology': r['DM_clim'], r['p_clim'] = dm(E[m], E['Climatology'], h)
        out.append(r)
T = pd.DataFrame(out); T.to_csv(os.path.join(OUT, 'capacity_sensitivity_metrics.csv'), index=False)
W = T.pivot(index=['model', 'h'], columns='capacity', values=['RMSE', 'NSE', 'DM_clim', 'p_clim'])
D = (W['NSE'].CF_start - W['NSE'].CF_main).unstack()
print('\nNSE difference (real-time minus main):'); print(D.round(3).to_string())
print('\nLargest |difference| by horizon:', D.abs().max().round(3).to_dict(), '| median:', D.abs().median().round(3).to_dict())
R = T[T.model != 'Climatology'].groupby(['capacity', 'model']).RMSE.mean().unstack(0)
rk = R.rank(); rk['shift'] = (rk.CF_start - rk.CF_main).abs()
print('\nMean RMSE and rank:'); print(R.round(4).join(rk, rsuffix='_rank').sort_values('CF_main').to_string())
print(f"Spearman rank correlation of mean RMSE: {stats.spearmanr(R.CF_main, R.CF_start).statistic:.3f}")
for c in ('CF_main', 'CF_start'):
    z = T[(T.capacity == c) & ~T.model.isin(['Climatology', 'Seasonal naive'])]
    print(c, 'significant improvement on climatology (p<0.05), models of', z.model.nunique(), ':',
          {h: int(((g.p_clim < .05) & (g.DM_clim < 0)).sum()) for h, g in z.groupby('h')}, '| max p at h=1:', round(z[z.h == 1].p_clim.max(), 4),
          '| min p at h=3, 6:', round(z[z.h == 3].p_clim.min(), 3), round(z[z.h == 6].p_clim.min(), 3))
    A = P[(P.capacity == c) & (P.model != 'Climatology')].assign(ae=lambda x: x.e.abs()).pivot(index=['h', 't'], columns='model', values='ae')
    kk, N = A.shape[1], len(A); mr = A.rank(axis=1).mean().sort_values()
    CD = stats.studentized_range.ppf(.95, kk, np.inf) / np.sqrt(2) * np.sqrt(kk * (kk + 1) / (6 * N))
    nn = mr.drop(['Naive', 'Seasonal naive'])
    print(f'   Nemenyi k={kk}, N={N}, CD={CD:.2f}; range of mean ranks among non-naive models = {nn.max() - nn.min():.2f}')
