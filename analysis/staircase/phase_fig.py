"""copy of phase.py that caches the uncut (a_1, a_2) path of every save for the arms in the figure, then redraws the
phase figure for the paper: the 2 muon variants, drawn like the front figure (thin line = one seed, bold line = mean,
large dot = mean at step 1). same seeds and range as phase.py (step 0 to the first save with a_2 >= 0.8, or the last save)
run once: python analysis/staircase/phase_fig.py
later runs read phase_paths.npz and only plot"""
import sys, os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '../r3_order'))
import numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '../..'))
CACHE = f'{ROOT}/analysis/out/phase_paths.npz'
PANELS = [('muon2', 'Half rate Muon', '#2ca02c'), ('ns0_0.6', 'Muon without Newton Schulz iterations', '#9467bd')]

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

def mean_path(arm, seeds):
    """saves differ across seeds after step 20, so the mean uses the save steps every seed shares, uncut"""
    steps = [C[f'{arm}_seed{s}/step'] for s in seeds]
    common = sorted(set.intersection(*(set(st.tolist()) for st in steps)))
    a = np.mean([C[f'{arm}_seed{s}/a'][np.searchsorted(st, common)] for s, st in zip(seeds, steps)], 0)
    return cut(common, a)

if __name__ == '__main__':
    import matplotlib.patheffects as pe
    plt.rcParams.update({'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, axs = plt.subplots(1, 2, figsize=(6.75, 2.2), sharex=True, sharey=True)
    for ax, (arm, name, c) in zip(axs, PANELS):
        ax.plot([0, 1], [0, 1], color='k', lw=0.6, ls='--')
        for s in SEEDS[arm]: ax.plot(*path(arm, s)[1].T, color=c, lw=0.6, alpha=0.45)
        st, a = mean_path(arm, SEEDS[arm]); i = list(st).index(1)
        ax.plot(a[:, 0], a[:, 1], color=c, lw=2.0, zorder=4, path_effects=[pe.Stroke(linewidth=3.0, foreground='white'), pe.Normal()])
        ax.plot(a[i, 0], a[i, 1], 'o', color=c, ms=6, mec='k', mew=0.8, zorder=5)
        ax.set_xlim(-0.05, 1.15); ax.set_ylim(-0.15, 0.95); ax.set_title(name, fontsize=8.5, color=c, fontweight='bold'); ax.tick_params(labelsize=7.5)
        ax.set_xlabel('weight on the unigram model')
        print(arm, 'step 1 mean', a[i].round(3), 'saves outside x', sum(((path(arm, s)[1][:, 0] < -0.05) | (path(arm, s)[1][:, 0] > 1.15)).sum() for s in SEEDS[arm]))
    axs[0].set_ylabel('weight on the bigram model')
    fig.tight_layout(pad=0.3); fig.savefig(f'{ROOT}/analysis/out/fig_phase.pdf')
