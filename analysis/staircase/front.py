"""front figure of the paper: unigram weight against bigram weight for sgd, adam and plain muon at the tuned rates, one
panel per optimizer.
thin line = one seed, cut as in phase.py (step 0 to the first save with a_2 >= 0.8, else all saves). bold line = mean
over the 10 seeds of (a_1, a_2) at each save step that every seed has, cut by the same rule on the mean.
reads the cache written by phase_fig.py: python analysis/staircase/front.py"""
from phase_fig import C, ROOT, path, mean_path
import numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import matplotlib.patheffects as pe

ARMS = [('sgd', 'SGD', '#1f77b4'), ('adam', 'Adam', '#ff7f0e'), ('muon', 'Muon', '#2ca02c')]

plt.rcParams.update({'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False})
X = np.concatenate([path(arm, s)[1][:, 0] for arm, _, _ in ARMS for s in range(10)])
xmax = min(np.percentile(X, 99), 1.3)
fig, axs = plt.subplots(1, 3, figsize=(6.75, 2.0), sharex=True, sharey=True)
for ax, (arm, name, c) in zip(axs, ARMS):
    ax.plot([0, 1], [0, 1], color='k', lw=0.6, ls='--')
    for s in range(10): ax.plot(*path(arm, s)[1].T, color=c, lw=0.6, alpha=0.45)
    st, a = mean_path(arm, range(10))
    ax.plot(a[:, 0], a[:, 1], color=c, lw=2.0, zorder=4, path_effects=[pe.Stroke(linewidth=3.0, foreground='white'), pe.Normal()])
    ax.set_xlim(-0.05, xmax); ax.set_ylim(-0.15, 0.95); ax.set_title(name, fontsize=8.5, color=c, fontweight='bold'); ax.tick_params(labelsize=7.5)
axs[1].set_xlabel('weight on the unigram model'); axs[0].set_ylabel('weight on the bigram model')
fig.tight_layout(pad=0.3); fig.savefig(f'{ROOT}/analysis/out/fig_front.pdf')
print('x limit', xmax.round(3), 'points outside x', ((X < -0.05) | (X > xmax)).sum(), 'of', len(X))
for arm, _, _ in ARMS: st, a = mean_path(arm, range(10)); print(arm, 'mean path saves', len(st), 'last step', st[-1], 'step 1', a[list(st).index(1)].round(3))
