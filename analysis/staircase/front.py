"""front figure of the paper: unigram weight against bigram weight for sgd, adam and plain muon at the tuned rates.
thin line = one seed, cut as in phase.py (step 0 to the first save with a_2 >= 0.8, else all saves). bold line = mean
over the 10 seeds of (a_1, a_2) at each save step that every seed has, cut by the same rule on the mean.
reads the cache written by phase_fig.py: .venv/bin/python local/analysis/staircase/front.py"""
from phase_fig import C, ROOT, path, cut
import numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import matplotlib.patheffects as pe

ARMS = [('sgd', 'SGD', '#1f77b4'), ('adam', 'Adam', '#ff7f0e'), ('muon', 'plain Muon', '#2ca02c')]

def mean_path(arm):
    """saves differ across seeds after step 20, so the mean uses the save steps all 10 seeds share, uncut"""
    steps = [C[f'{arm}_seed{s}/step'] for s in range(10)]
    common = sorted(set.intersection(*(set(st.tolist()) for st in steps)))
    a = np.mean([C[f'{arm}_seed{s}/a'][np.searchsorted(st, common)] for s, st in enumerate(steps)], 0)
    return cut(common, a)

plt.rcParams.update({'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False})
fig, ax = plt.subplots(figsize=(3.3, 2.6))
ax.plot([0, 1], [0, 1], color='k', lw=0.6, ls='--')
ax.text(0.83, 0.88, 'equal weights', fontsize=7, rotation=38, ha='center', va='bottom')
X = np.concatenate([path(arm, s)[1][:, 0] for arm, _, _ in ARMS for s in range(10)])
xmax = min(np.percentile(X, 99), 1.3)
for arm, name, c in ARMS:
    for s in range(10): ax.plot(*path(arm, s)[1].T, color=c, lw=0.5, alpha=0.15)
for arm, name, c in ARMS:
    st, a = mean_path(arm)
    ax.plot(a[:, 0], a[:, 1], color=c, lw=2.2, label=name, zorder=4, path_effects=[pe.Stroke(linewidth=3.4, foreground='white'), pe.Normal()])
    i = list(st).index(1); ax.plot(a[i, 0], a[i, 1], 'o', color=c, ms=7, mec='k', mew=0.7, zorder=5)
    if arm == 'muon': ax.annotate('step 1', (a[i, 0], a[i, 1]), xytext=(-30, 6), textcoords='offset points', fontsize=7)
ax.set_xlim(-0.05, xmax); ax.set_ylim(-0.15, 0.95)
ax.set_xlabel('weight on the unigram model'); ax.set_ylabel('weight on the bigram model')
ax.tick_params(labelsize=7.5); ax.legend(loc='upper left', fontsize=7.5, frameon=False)
fig.tight_layout(pad=0.3); fig.savefig(f'{ROOT}/analysis/out/fig_front.pdf')
print('x limit', xmax.round(3), 'points outside x', ((X < -0.05) | (X > xmax)).sum(), 'of', len(X))
for arm, _, _ in ARMS: st, a = mean_path(arm); print(arm, 'mean path saves', len(st), 'last step', st[-1], 'step 1', a[list(st).index(1)].round(3))
