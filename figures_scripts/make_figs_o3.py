"""English 300-dpi figures for Section 4.7, built from the verified 'OTURUM 3 ÖZETİ' output (6 GCMs × 4 models)."""
import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
OUT = '/home/claude/figen/'
plt.rcParams.update({'font.family': 'DejaVu Serif', 'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False,
                     'savefig.dpi': 300, 'savefig.bbox': 'tight'})
C = {'SSP2-4.5': '#1f77b4', 'SSP5-8.5': '#d62728'}
P = ['2021–2050', '2041–2070', '2071–2100']
def save(fig, n): fig.savefig(OUT + n + '.png'); fig.savefig(OUT + n + '.pdf'); plt.close(fig)

# Notebook figures (QDM check, projected time series) — to be replaced by the 300-dpi Drive versions
for src, dst in [('c21_1', 'Fig13_bias_correction'), ('c21_2', 'Fig14_cf_projection')]:
    im = Image.open(f'/home/claude/fig3/{src}.png').convert('RGB'); im = im.resize((im.width * 2, im.height * 2), Image.LANCZOS)
    im.save(OUT + dst + '.png')

# Fig 15 — CF change (TAM set, GCM × model): median and 10–90 % range
chg = {'SSP2-4.5': [(0.8, -2.9, 4.3), (-0.7, -4.2, 2.7), (-2.1, -7.2, 4.2)],
       'SSP5-8.5': [(-0.5, -5.8, 2.4), (-4.3, -7.4, -2.0), (-8.9, -16.4, -3.7)]}
dec = {'SSP2-4.5': [36.7, 53.3, 70.0], 'SSP5-8.5': [53.3, 100, 100]}
fig, ax = plt.subplots(figsize=(5.6, 2.9)); x = np.arange(3)
for i, (s, v) in enumerate(chg.items()):
    m = np.array([a[0] for a in v]); lo = np.array([a[1] for a in v]); hi = np.array([a[2] for a in v])
    xx = x + (i - .5) * .3
    ax.bar(xx, m, .28, color=C[s], alpha=.8, label=s)
    ax.errorbar(xx, m, yerr=[m - lo, hi - m], fmt='none', ecolor='k', capsize=3, lw=.9)
    for xi, mi, d in zip(xx, m, dec[s]): ax.text(xi, (hi.max() + .8) if False else 5.4, f'{d:.0f}%', ha='center', fontsize=6.5, color=C[s])
ax.axhline(0, color='#555', lw=.8); ax.set_xticks(x); ax.set_xticklabels(P); ax.set_ylim(-18, 6.5)
ax.set_ylabel('Change in mean CF vs. 2016–2025 (%)'); ax.legend(frameon=False, fontsize=7, loc='lower left')
ax.text(2.45, 5.4, '← share of\n   decreasing runs', fontsize=6, va='center')
save(fig, 'Fig15_cf_change')

# Fig 16 — climate drivers (bias-corrected, median and 10–90 % over GCMs)
D = {'Precipitation': {'SSP2-4.5': [(1.9, -1.6, 5.0), (0.9, -2.7, 2.9), (-1.8, -8.0, 3.1)], 'SSP5-8.5': [(1.1, -6.0, 3.2), (-5.6, -10.0, -3.4), (-12.3, -22.3, -4.9)]},
     'Runoff': {'SSP2-4.5': [(2.9, -12.4, 11.4), (-4.2, -10.7, 5.2), (-12.0, -24.7, 8.5)], 'SSP5-8.5': [(5.0, -8.5, 9.5), (-18.7, -22.7, -9.5), (-36.3, -42.8, -28.3)]},
     'Snowfall': {'SSP2-4.5': [(-2.3, -14.3, 0.1), (-16.6, -22.3, -8.8), (-30.4, -39.2, -15.2)], 'SSP5-8.5': [(-10.5, -21.7, -2.3), (-34.8, -38.8, -20.0), (-53.3, -63.6, -47.2)]},
     'Snow water eq.': {'SSP2-4.5': [(-30.5, -50.1, -4.4), (-40.6, -55.4, -22.5), (-60.8, -67.9, -27.8)], 'SSP5-8.5': [(-20.0, -35.3, -1.3), (-48.9, -64.7, -33.1), (-78.7, -87.5, -73.3)]},
     'Soil moisture': {'SSP2-4.5': [(0.7, -2.8, 1.0), (-1.4, -3.1, -0.6), (-4.9, -5.2, -1.2)], 'SSP5-8.5': [(-1.0, -3.5, -0.5), (-5.2, -6.5, -4.2), (-9.9, -11.4, -7.6)]},
     'Temperature (°C)': {'SSP2-4.5': [(0.6, 0.4, 0.9), (1.2, 0.9, 1.6), (2.0, 1.4, 2.7)], 'SSP5-8.5': [(0.8, 0.5, 1.1), (2.0, 1.6, 2.7), (4.0, 3.4, 5.6)]}}
fig, axs = plt.subplots(2, 3, figsize=(7.2, 4.4)); axs = axs.ravel()
for a, (k, dd) in zip(axs, D.items()):
    for i, (s, v) in enumerate(dd.items()):
        m = np.array([q[0] for q in v]); lo = np.array([q[1] for q in v]); hi = np.array([q[2] for q in v]); xx = np.arange(3) + (i - .5) * .3
        a.bar(xx, m, .28, color=C[s], alpha=.8, label=s); a.errorbar(xx, m, yerr=[m - lo, hi - m], fmt='none', ecolor='k', capsize=2, lw=.7)
    a.axhline(0, color='#555', lw=.6); a.set_xticks(range(3)); a.set_xticklabels(['2021–50', '2041–70', '2071–00'], fontsize=6.5)
    a.set_title(k + ('' if '°C' in k else ' (%)'), fontsize=8.5); a.tick_params(labelsize=6.5)
axs[0].legend(frameon=False, fontsize=6.5)
fig.tight_layout(); save(fig, 'Fig16_climate_drivers')

# Fig 17 — seasonal cycle (Ensemble, GCM median)
REF45 = [.248, .278, .326, .361, .364, .329, .291, .252, .206, .192, .195, .220]; F45 = [.253, .278, .328, .356, .356, .322, .286, .239, .196, .179, .189, .223]
REF85 = [.255, .287, .331, .365, .363, .328, .288, .248, .207, .192, .202, .229]; F85 = [.245, .272, .314, .337, .326, .294, .251, .210, .177, .168, .178, .210]
fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.6), sharey=True)
for a, (s, r, f) in zip(ax, [('SSP2-4.5', REF45, F45), ('SSP5-8.5', REF85, F85)]):
    a.plot(range(1, 13), r, 'k-o', ms=3, label='2016–2025'); a.plot(range(1, 13), f, '-o', ms=3, color=C[s], label='2071–2100')
    a.fill_between(range(1, 13), r, f, color=C[s], alpha=.12)
    a.set_xticks(range(1, 13)); a.set_xticklabels('JFMAMJJASOND'); a.set_title(s, fontsize=9); a.legend(frameon=False, fontsize=7)
ax[0].set_ylabel('Mean capacity factor'); fig.tight_layout(); save(fig, 'Fig17_seasonal_cycle')

# Fig 18 — uncertainty partition
U = {'Scenario': [4.9, 36.6, 35.9], 'Climate model (GCM)': [64.9, 33.4, 37.8], 'Forecasting model': [4.1, 12.0, 9.4], 'Interaction': [26.1, 18.0, 16.9]}
cc = ['#9467bd', '#1f77b4', '#ff7f0e', '#bbbbbb']
fig, ax = plt.subplots(figsize=(4.8, 2.6)); b = np.zeros(3)
for (k, v), c in zip(U.items(), cc):
    ax.bar(P, v, bottom=b, color=c, label=k, width=.6)
    for i, vi in enumerate(v):
        if vi > 6: ax.text(i, b[i] + vi / 2, f'{vi:.0f}%', ha='center', va='center', fontsize=6.5, color='w' if c != '#bbbbbb' else 'k')
    b += np.array(v)
ax.set_ylim(0, 100); ax.set_ylabel('Share of variance (%)'); ax.legend(frameon=False, fontsize=6.5, bbox_to_anchor=(1, 1), loc='upper left')
save(fig, 'Fig18_uncertainty')
print('ok')
