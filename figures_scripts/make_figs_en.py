"""English 300-dpi manuscript figures built from the tabulated notebook outputs (run of 2026-12-27, corrected BiLSTM) and TEİAŞ statistics.
Usage: python make_figs_en.py [output folder]. Figs. 8 and 9 are written by the notebook itself."""
import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

import os, sys
OUT = os.path.join(sys.argv[1] if len(sys.argv) > 1 else 'figures', ''); os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({'font.family': 'DejaVu Serif', 'font.size': 9, 'axes.spines.top': False,
                     'axes.spines.right': False, 'savefig.dpi': 300, 'savefig.bbox': 'tight'})
FAM = {'Statistical': '#7f7f7f', 'ML': '#1f77b4', 'DL': '#d62728', 'Foundation': '#2ca02c',
       'Fuzzy': '#bc8f00', 'Hybrid': '#9467bd', 'Ensemble': '#000000'}
def save(fig, name):
    fig.savefig(OUT + name + '.png'); fig.savefig(OUT + name + '.pdf'); plt.close(fig)

# ---------------- results (Session 2 v2, real data) ----------------
H = [1, 3, 6, 12]
CF = {  # model: (family, rmse h1,h3,h6,h12)
 'SVR': ('ML', .0464, .0660, .0865, .1148), 'Ensemble-Median': ('Ensemble', .0446, .0741, .0931, .1077),
 'Transformer': ('DL', .0436, .0872, .1017, .0939), 'CatBoost': ('ML', .0477, .0763, .0917, .1109),
 'GPR': ('ML', .0467, .0727, .0887, .1203), 'Chronos-Bolt': ('Foundation', .0474, .0771, .1004, .1063),
 'Ridge': ('ML', .0467, .0766, .0896, .1184), 'BiLSTM': ('DL', .0494, .0801, .0876, .0875),
 'ANFIS': ('Fuzzy', .0592, .0613, .1078, .1081), 'XGBoost': ('ML', .0462, .0809, .0955, .1144),
 'ExtraTrees': ('ML', .0513, .0775, .0973, .1116), 'SARIMA': ('Statistical', .0551, .0832, .1005, .1027),
 'RF': ('ML', .0481, .0838, .1002, .1106), 'LSTM': ('DL', .0469, .0681, .1044, .1233),
 'LightGBM': ('ML', .0454, .0813, .1032, .1148), 'MLP': ('ML', .0555, .0680, .0905, .1332),
 'VMD-LightGBM': ('Hybrid', .0461, .0821, .1012, .1179), 'CNN-LSTM': ('DL', .0463, .0755, .1008, .1261),
 'GRU': ('DL', .0560, .0777, .0936, .1268), 'VMD-LSTM': ('Hybrid', .0493, .0761, .1048, .1241),
 'KNN': ('ML', .0663, .0899, .0970, .1033), 'ETS': ('Statistical', .0502, .0735, .1001, .1409),
 'TCN': ('DL', .0496, .0823, .1109, .1430), 'Naive': ('Statistical', .0601, .1234, .1713, .1409),
 'Seasonal naive': ('Statistical', .1409, .1409, .1409, .1409)}
GWH = {'LSTM': (791.5, 1715.3, 2271.4, 2762.4), 'GPR': (1185.3, 1918.6, 2181.3, 2566.1), 'BiLSTM': (1181.8, 1601.2, 2144.4, 2270.7),
 'SVR': (1222.2, 1832.9, 2150.0, 2694.7), 'Chronos-Bolt': (1048.9, 1875.8, 2431.2, 2557.9), 'Ensemble-Median': (1102.6, 1883.6, 2282.8, 2618.3),
 'Ridge': (1133.8, 1939.8, 2180.9, 2772.4), 'Transformer': (1205.2, 2067.5, 2241.8, 2547.1), 'CNN-LSTM': (1069.9, 1813.8, 2517.0, 2725.3),
 'CatBoost': (1244.1, 1930.5, 2197.4, 2780.3), 'SARIMA': (1186.4, 1899.4, 2486.6, 2673.4), 'VMD-LSTM': (1149.9, 1866.3, 2548.5, 2691.3),
 'VMD-LightGBM': (1256.7, 2063.5, 2392.0, 2603.5), 'GRU': (1159.4, 1838.1, 2397.3, 2959.3), 'XGBoost': (1218.1, 2048.3, 2364.6, 2813.5),
 'ExtraTrees': (1348.7, 2035.0, 2363.9, 2706.3), 'ETS': (1099.8, 1719.2, 2363.7, 3305.5), 'MLP': (1385.6, 1729.5, 2411.8, 2979.1),
 'KNN': (1692.2, 2216.5, 2317.2, 2400.7), 'RF': (1324.0, 2202.7, 2434.6, 2724.8), 'LightGBM': (1136.0, 2138.4, 2540.0, 2874.5),
 'TCN': (989.4, 2086.0, 2602.2, 3070.3), 'ANFIS': (1650.7, 2198.4, 2480.3, 2725.1), 'Naive': (1370.4, 2891.8, 4029.5, 3305.5),
 'Seasonal naive': (3305.5, 3305.5, 3305.5, 3305.5)}
# NSE = 1 - RMSE^2 / var(obs); test-set variance recovered from reported pairs (SVR h1 CF; LSTM h1 GWh)
VCF = .0865 ** 2 / (1 - .4422); VGW = 791.4974 ** 2 / (1 - .9156)
RANK = {'SVR': 11.12, 'GPR': 11.18, 'BiLSTM': 11.29, 'Ensemble-Median': 11.38, 'Ridge': 11.40, 'Chronos-Bolt': 11.45, 'VMD-LSTM': 12.02, 'CatBoost': 12.13, 'XGBoost': 12.32, 'Transformer': 12.56, 'ETS': 12.57, 'LSTM': 12.60, 'CNN-LSTM': 12.63, 'SARIMA': 13.03, 'MLP': 13.06, 'GRU': 13.15, 'KNN': 13.21, 'VMD-LightGBM': 13.22, 'RF': 13.44, 'ExtraTrees': 13.53, 'LightGBM': 13.64, 'TCN': 13.71, 'ANFIS': 13.83, 'Naive': 16.60, 'Seasonal naive': 19.95}
CD = 2.748
CLIM = {'CF': .1045, 'GWh': 2596.6}   # RMSE of the monthly climatology reference (same at every horizon)

# ---------- Fig 1: study framework ----------
fig = plt.figure(figsize=(6.94, 3.75)); ax = fig.add_axes([0, 0, 1, 1]); ax.axis('off'); ax.set_xlim(0, 100); ax.set_ylim(0, 60)
def box(x,y,w,h,t,b,c):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.3,rounding_size=1.2',fc=c,ec='#333',lw=.8))
    ax.text(x+w/2,y+h-1.3,t,ha='center',va='top',fontsize=7.6,weight='bold')
    ax.text(x+w/2,y+h-5.2,b,ha='center',va='top',fontsize=6.5,linespacing=1.32)
def arr(a,b,c,d):ax.annotate('',(c,d),(a,b),arrowprops=dict(arrowstyle='-|>',lw=1,color='#333'))
w=30.4;X=[1,34.8,68.6]
box(X[0],38,w,20.5,'1  Monthly data, 2016–2026','EPİAŞ real-time generation\n(dam-type, run-of-river, total)\nTEİAŞ installed capacity\nERA5-Land: precipitation, runoff,\nSWE, snowfall, 2 m temperature,\nevaporation, soil moisture','#e8f0fb')
box(X[1],38,w,20.5,'2  Validation and targets','EPİAŞ vs. TEİAŞ (r = 0.9998)\nCF = E / (C·N)  (primary)\nE in GWh  (secondary)\nLagged predictors, s + h ≤ t','#eaf6ea')
box(X[2],38,w,20.5,'3  Leakage-free protocol','Expanding-window walk-forward\nDirect strategy, h = 1, 3, 6, 12\nTest: Dec 2024 – Nov 2026\nScalers, PCA and VMD fitted\non past data only','#fff4e0')
box(X[2],2,w,30.5,'4  25 models, 7 families','Statistical: naive, seasonal naive,\nSARIMA, ETS\nML: SVR, Ridge, KNN, GPR, MLP, RF,\nExtraTrees, XGBoost, LightGBM,\nCatBoost\nDL: LSTM, GRU, BiLSTM, CNN-LSTM,\nTCN, Transformer\nFoundation: Chronos-Bolt (zero-shot)\nFuzzy: TSK-ANFIS\nHybrid: VMD-LightGBM, VMD-LSTM\nEnsemble: median of 20 members','#f3eafa')
box(X[1],2,w,30.5,'5  Evaluation','RMSE, MAE, MAPE, NSE, KGE\nDiebold–Mariano (HLN)\nFriedman and Nemenyi CD\n\nControlled leakage experiment:\ncausal vs. full-series VMD','#fde9e9')
box(X[0],2,w,30.5,'6  Explanation and projection','SHAP (h = 1, 6)\nAblation of predictor groups\n\nCMIP6 (C3S CDS, 6 GCMs)\nQuantile delta mapping\nSSP2-4.5 / SSP5-8.5\nprojections to 2100','#eef3f3')
arr(31.9,48,34.3,48);arr(65.7,48,68.1,48);arr(83.8,37.4,83.8,33.2);arr(68.1,17,65.7,17);arr(34.3,17,31.9,17)
save(fig, 'Fig01_framework')

# ---------- Fig 2: TEİAŞ context and validation ----------
yrs = np.arange(2015, 2026)
cap = {'Thermal': [41903.0, 44411.6, 46926.3, 46908.6, 47663.0, 47793.7, 48228.3, 49724.8, 49840.8, 49225.7, 48527.7],
       'Hydro': [25867.8, 26681.1, 27273.1, 28291.4, 28503.0, 30983.9, 31492.6, 31571.5, 31962.4, 32203.0, 32298.7],
       'Wind': [4503.2, 5751.3, 6516.2, 7005.4, 7591.2, 8832.4, 10607.0, 11396.2, 11806.1, 12870.8, 14792.1],
       'Solar': [248.8, 832.5, 3420.7, 5062.8, 5995.2, 6667.4, 7815.6, 9425.4, 15613.4, 20232.1, 25926.7],
       'Geothermal': [623.9, 820.9, 1063.7, 1282.5, 1514.7, 1613.2, 1676.2, 1691.3, 1691.3, 1733.5, 1757.8]}
vy = np.arange(2019, 2026)
teias = np.array([88.82, 78.09, 55.93, 66.80, 64.00, 74.85, 57.44]); epias = np.array([88.61, 77.83, 55.47, 66.61, 63.66, 74.57, 57.22])
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.9))
cols = {'Thermal': '#8c8c8c', 'Hydro': '#1f77b4', 'Wind': '#17becf', 'Solar': '#ffbf00', 'Geothermal': '#d62728'}
bot = np.zeros(len(yrs))
for k, v in cap.items():
    ax[0].bar(yrs, np.array(v) / 1e3, bottom=bot, color=cols[k], label=k, width=.75); bot += np.array(v) / 1e3
ax[0].set_ylabel('Installed capacity (GW)'); ax[0].set_title('(a) Installed capacity by source (TEİAŞ)', fontsize=9)
ax[0].legend(fontsize=6.5, frameon=False, ncol=2, loc='upper left'); ax[0].set_xticks(yrs[::2])
w = .38
ax[1].bar(vy - w / 2, teias, w, color='#1f3864', label='TEİAŞ official'); ax[1].bar(vy + w / 2, epias, w, color='#6fa8dc', label='EPİAŞ (this study)')
for x, a, b in zip(vy, teias, epias): ax[1].text(x, max(a, b) + 1.5, f'{100 * (b - a) / a:+.2f}%', ha='center', fontsize=6.3)
ax[1].set_ylim(0, 112); ax[1].set_ylabel('Hydropower generation (TWh)'); ax[1].set_xticks(vy)
ax[1].set_title('(b) Annual hydropower: official vs. this study', fontsize=9); ax[1].legend(fontsize=6.5, frameon=False, loc='upper right', bbox_to_anchor=(1, .93))
ax[1].text(2022, 104, 'monthly r = 0.9998;  mean |diff| = 0.54%', fontsize=6.5, ha='center')
fig.tight_layout(); save(fig, 'Fig02_context_validation')

# ---------- Fig 3: annual generation, precipitation, CF ----------
ay = np.arange(2016, 2027)
twh = [66.95, 58.12, 59.72, 88.61, 77.83, 55.47, 66.61, 63.66, 74.57, 57.22, 99.15]
pr = [734, 647, 793, 718, 613, 655, 560, 416, 615, 548, 934]
cfd = [.29, .24, .23, .36, .30, .20, .23, .21, .27, .20, .40]; cfr = [.30, .26, .28, .34, .29, .21, .28, .27, .24, .22, .33]
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8))
b = ax[0].bar(ay, twh, color=['#1f77b4'] * 10 + ['#9ecae1'], width=.7); ax[0].set_ylabel('Hydropower generation (TWh)')
a2 = ax[0].twinx(); a2.plot(ay, pr, 'o-', color='#d62728', ms=3.5, lw=1.2); a2.set_ylabel('ERA5-Land precipitation (mm)', color='#d62728')
a2.spines['top'].set_visible(False); ax[0].set_xticks(ay[::2]); ax[0].set_title('(a) Generation and precipitation', fontsize=9)
ax[0].text(2026, 101, 'Jan–Nov', ha='center', fontsize=6)
ax[1].plot(ay, cfd, 's-', ms=3.5, label='Dam-type'); ax[1].plot(ay, cfr, 'o--', ms=3.5, label='Run-of-river')
ax[1].set_ylabel('Annual mean capacity factor'); ax[1].set_xticks(ay[::2]); ax[1].legend(frameon=False, fontsize=7)
ax[1].set_title('(b) Capacity factor (official capacity)', fontsize=9)
fig.tight_layout(); save(fig, 'Fig03_annual_series')

# ---------- Fig S1: peak lagged correlation ----------
lc = [('Runoff', .65, 1), ('Precipitation', .56, 3), ('Soil moisture', .53, 3), ('Snow water eq.', .50, 2), ('Temperature', .46, 4), ('Snowfall', .42, 4)]
fig, ax = plt.subplots(figsize=(4.6, 2.5))
ax.barh([x[0] for x in lc][::-1], [x[1] for x in lc][::-1], color='#4a7fb5')
for i, (n, r_, l) in enumerate(lc[::-1]): ax.text(r_ + .01, i, f'{r_:.2f} (lag {l})', va='center', fontsize=7)
ax.set_xlim(0, .8); ax.set_xlabel('Peak |Pearson r| with dam-type CF, lags 0–6 months')
save(fig, 'FigS1_lag_correlation')

# ---------- Fig S2: RMSE heatmap CF ----------
order = sorted([m for m in CF], key=lambda m: np.mean(CF[m][1:]))
M = np.array([CF[m][1:] for m in order]); Mn = M / M.min(0)
fig, ax = plt.subplots(figsize=(5.2, 4.7))
im = ax.imshow(Mn, cmap='Blues', vmin=1, vmax=1.6, aspect='auto')
for i in range(len(order)):
    for j in range(4): ax.text(j, i, f'{M[i, j]:.4f}', ha='center', va='center', fontsize=7, color='w' if Mn[i, j] > 1.4 else 'k')
ax.set_xticks(range(4)); ax.set_xticklabels([f'h = {h}' for h in H]); ax.set_yticks(range(len(order)))
ax.set_yticklabels([f'{m}  [{CF[m][0]}]' for m in order], fontsize=7.2); ax.tick_params(length=0)
cb = fig.colorbar(im, ax=ax, fraction=.04, pad=.02); cb.set_label('RMSE / best RMSE at horizon', fontsize=7); cb.ax.tick_params(labelsize=7)
for s in ax.spines.values(): s.set_visible(False)
save(fig, 'FigS2_rmse_heatmap')

# ---------- Fig 4: NSE vs horizon, best per family ----------
MK = dict(zip(FAM, 'osD^vPX'))
fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.5))
for k, (D, V, ttl) in enumerate([(CF, VCF, '(a) Capacity factor'), (GWH, VGW, '(b) Generation')]):
    for fam in FAM:
        ms = [m for m in CF if CF[m][0] == fam and m not in ('Naive', 'Seasonal naive')]
        if not ms: continue
        best = min(ms, key=lambda m: np.mean(D[m][1:] if D is CF else D[m]))
        r_ = np.array(D[best][1:] if D is CF else D[best]); nse = 1 - r_ ** 2 / V
        ax[k].plot(H, nse, MK[fam] + '-', color=FAM[fam], ms=4, lw=1.2, label=f'{best} ({fam})')
    sn = np.array(D['Seasonal naive'][1:] if D is CF else D['Seasonal naive']); ax[k].plot(H, 1 - sn ** 2 / V, 'k:', lw=1, label='Seasonal naive')
    ax[k].axhline(1 - (CLIM['CF'] if D is CF else CLIM['GWh']) ** 2 / V, color='k', ls='--', lw=1.1, label='Monthly climatology')
    ax[k].axhline(0, color='#999', lw=.6); ax[k].set_xticks(H); ax[k].set_xlabel('Forecast horizon (months)'); ax[k].set_ylabel('NSE')
    ax[k].set_title(ttl, fontsize=9); ax[k].set_ylim(-.6, 1)
for a in ax: a.legend(fontsize=7, frameon=False, ncol=2, loc='upper center', bbox_to_anchor=(.5, -.27), columnspacing=1, handlelength=1.8)
fig.tight_layout(); save(fig, 'Fig04_nse_horizon')

# ---------- Fig 6: critical difference ----------
rk = sorted(RANK.items(), key=lambda x: x[1]); fam_of = {m: CF[m][0] for m in CF}
fig, ax = plt.subplots(figsize=(7.2, 3.2))
y = np.arange(len(rk))[::-1]
ax.axvspan(rk[0][1], rk[0][1] + CD, color='#cfe2f3', alpha=.7, label=f'Nemenyi CD = {CD} from best')
ax.scatter([r for _, r in rk], y, c=[FAM[fam_of[m]] for m, _ in rk], s=22, zorder=3)
for yy, (m, r_) in zip(y, rk): ax.text(r_ + .15, yy, f'{m} ({r_:.2f})', va='center', fontsize=7.2)
ax.set_yticks([]); ax.spines['left'].set_visible(False); ax.set_xlabel('Average Friedman rank (lower is better)')
ax.set_xlim(10.5, 22.5)
from matplotlib.lines import Line2D
h_ = [Line2D([], [], marker='o', ls='', color=c, label=f) for f, c in FAM.items()]
ax.legend(handles=h_ + [plt.Rectangle((0, 0), 1, 1, color='#cfe2f3', label=f'CD = {CD}')], fontsize=7.2, frameon=False, loc='upper right')
save(fig, 'Fig06_critical_difference')

# ---------- Fig 7: leakage ----------
LK = {('CF', 'VMD-LSTM'): ([.049, .076, .105, .124], [.037, .055, .073, .114]),
      ('CF', 'VMD-LightGBM'): ([.046, .082, .101, .118], [.042, .070, .085, .105]),
      ('GWh', 'VMD-LSTM'): ([1149.9, 1866.3, 2548.5, 2691.3], [734.5, 1442.6, 1799.5, 2567.1]),
      ('GWh', 'VMD-LightGBM'): ([1256.7, 2063.5, 2392.0, 2603.5], [976.8, 1701.1, 2012.0, 2313.1])}
# artificial improvement (%) from unrounded RMSE values
AI = {('CF', 'VMD-LSTM'): (25.9, 28.0, 30.2, 8.5), ('CF', 'VMD-LightGBM'): (9.5, 14.2, 16.4, 10.6),
      ('GWh', 'VMD-LSTM'): (36.1, 22.7, 29.4, 4.6), ('GWh', 'VMD-LightGBM'): (22.3, 17.6, 15.9, 11.2)}
fig, ax = plt.subplots(1, 4, figsize=(7.4, 2.5), sharex=True)
for a, ((tg, m), (c, l)) in zip(ax, LK.items()):
    x = np.arange(4); a.bar(x - .2, c, .4, color='#1f77b4', label='Causal (leakage-free)'); a.bar(x + .2, l, .4, color='#ff7f0e', label='Leaky (full-series VMD)')
    for i in range(4): a.text(i, max(c[i], l[i]) * 1.03, f'−{AI[(tg, m)][i]:.0f}%', ha='center', fontsize=6)
    a.set_xticks(x); a.set_xticklabels([f'h{h}' for h in H], fontsize=7); a.set_title(f'{m}\n{"CF" if tg == "CF" else "GWh"}', fontsize=7.5)
    a.set_ylim(0, max(c) * 1.2); a.tick_params(labelsize=6.5)
ax[0].set_ylabel('Test RMSE'); h1_, l1_ = ax[0].get_legend_handles_labels()
fig.legend(h1_, l1_, fontsize=7, frameon=False, ncol=2, loc='upper center', bbox_to_anchor=(.5, 1.07))
fig.tight_layout(); save(fig, 'Fig07_leakage')

# Figs. 8 (test-period forecasts) and 9 (SHAP) come from notebook cells 2.14 and 2.14c (fig/makale/).

# ---------- Fig 5: family-level distribution of mean RMSE ----------
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.7))
for a, (D, ttl, sl) in zip(ax, [(CF, '(a) Capacity factor', slice(1, None)), (GWH, '(b) Generation (GWh)', slice(0, None))]):
    fams = [f for f in FAM]
    for i, f in enumerate(fams):
        ms = [m for m in CF if CF[m][0] == f and m not in ('Naive', 'Seasonal naive')]
        v = [np.mean(D[m][sl]) for m in ms]
        a.scatter([i] * len(v), v, color=FAM[f], s=18, zorder=3)
        if len(v) > 1: a.plot([i - .25, i + .25], [np.median(v)] * 2, color=FAM[f], lw=1.5)
    a.set_xticks(range(len(fams))); a.set_xticklabels(fams, rotation=30, fontsize=7); a.set_ylabel('Mean test RMSE over horizons')
    a.set_title(ttl, fontsize=9)
fig.tight_layout(); save(fig, 'Fig05_family_spread')
print('ok')
