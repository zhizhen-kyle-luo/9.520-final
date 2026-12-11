"""copy of phase.py that caches the uncut (a_1, a_2) path of every save for the arms in the figure, then redraws the
phase figure for the paper in 2 rows with the paper's arm names. content as in phase.py: same seeds, same range
(step 0 to the first save with a_2 >= 0.8, or the last save), same marks
run once: bash local/analysis/heavy.sh .venv/bin/python local/analysis/staircase/phase_fig.py
later runs read phase_paths.npz and only plot"""
import sys, os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '../r3_order'))
import numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '../..'))
CACHE = f'{ROOT}/analysis/out/phase_paths.npz'
PANELS = [('sgd', 'SGD'), ('adam', 'Adam'), ('muon', 'plain Muon'), ('muon2', 'Muon, half rate'),
          ('ns0_0.6', 'Muon without Newton Schulz\niterations (rate 0.6)')]

if not os.path.exists(CACHE):
    from lib import run, NGL, NV, S10, S6
    steps_ng = np.vstack([np.full(NV, np.log(65)), NGL[:, :NV]])
    PINV = np.linalg.pinv((steps_ng[:-1] - steps_ng[1:]).T)
    Z = np.load(f'{ROOT}/analysis/out/ns0long_read.npz')
    def coef(loss): return ((np.log(65) - loss[:, :NV].astype(np.float64)) @ PINV.T)[:, :2]
    out = {}
    for arm, ss in {'sgd': S10, 'adam': S10, 'muon': S10, 'muon2': S6}.items():
        for s in ss: r = run(arm, s, ('save_step', 'loss')); out[f'{arm}_seed{s}/step'] = r['save_step']; out[f'{arm}_seed{s}/a'] = coef(r['loss'])
    for s in range(5):
        k = f'muonns0long_lr0.6_seed{s}'; out[f'ns0_0.6_seed{s}/step'] = Z[k + '/save_step']; out[f'ns0_0.6_seed{s}/a'] = coef(Z[k + '/loss'])
    np.savez(CACHE, **out)

C = np.load(CACHE)
SEEDS = {'sgd': range(10), 'adam': range(10), 'muon': range(10), 'muon2': range(6), 'ns0_0.6': range(5)}

def cut(step, a):
    """as phase.py: keep saves up to the first with a_2 >= 0.8, else all"""
    end = np.argmax(a[:, 1] >= 0.8) + 1 if (a[:, 1] >= 0.8).any() else len(a)
    return np.asarray(step)[:end], a[:end]

def path(arm, s): return cut(C[f'{arm}_seed{s}/step'], C[f'{arm}_seed{s}/a'])

if __name__ == '__main__':
    plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, axs = plt.subplots(2, 3, figsize=(7, 4.6), sharex=True, sharey=True)
    ax = axs.ravel()
    for k, (arm, name) in enumerate(PANELS):
        ax[k].plot([0, 1], [0, 1], color='k', lw=0.5, ls='--')
        for s in SEEDS[arm]:
            st, a = path(arm, s); c = plt.cm.tab10(s % 10)
            ax[k].plot(a[:, 0], a[:, 1], '-o', color=c, lw=0.5, ms=2, alpha=0.7)
            i = list(st).index(1); ax[k].plot(a[i, 0], a[i, 1], 'o', color=c, ms=5, mec='k', mew=0.5)
        ax[k].set_title(name, fontsize=9); ax[k].tick_params(labelsize=8, labelbottom=True)
        ax[k].set_xlim(-0.1, 1.15); ax[k].set_ylim(-0.15, 0.95)
        ax[k].set_xlabel('unigram weight', fontsize=9)
        if k % 3 == 0: ax[k].set_ylabel('bigram weight', fontsize=9)
    ax[5].axis('off')
    ax[5].text(0.05, 0.5, 'one dot per save\none line per seed\nlarge dot = step 1\ndashed = equal weights', fontsize=9, va='center', transform=ax[5].transAxes)
    fig.tight_layout(); fig.savefig(f'{ROOT}/analysis/out/fig_phase.pdf')
