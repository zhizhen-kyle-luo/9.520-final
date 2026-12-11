"""a reviewer asked whether muon's missing unigram stage is a different path (bigram weight rises with the unigram
weight) or the same path in bigger steps. this removes time and loss: bigram coefficient a_2 against unigram
coefficient a_1 (as in coef.py), one point per actual save, no interpolation, from step 0 to the first save with
a_2 >= 0.8 (or the last save). common support (c): for each muon save, the sgd and adam saves (all seeds, same cutoff)
with a_1 within 0.1; difference = muon a_2 minus their mean a_2. a_1 near 1 does not pin down where a run is on the
path (sgd sits at a_1 ~ 1 while a_2 goes 0 to 0.8), so (c) is also given with only saves of a_1 < 0.9
run: bash local/analysis/heavy.sh .venv/bin/python local/analysis/staircase/phase.py > local/analysis/staircase/phase.out"""
import sys, os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '../r3_order'))
from lib import *
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
ARMS = {'sgd': S10, 'adam': S10, 'muon': S10, 'sgd2': S6, 'adam2': S6, 'muon2': S6, 'emb': S6, 'mom09': S6}
NS0 = [0.1, 0.2, 0.4, 0.6, 1.0]
steps_ng = np.vstack([np.full(NV, np.log(65)), NGL[:, :NV]])
PINV = np.linalg.pinv((steps_ng[:-1] - steps_ng[1:]).T)
Z = np.load(f'{ROOT}/analysis/out/ns0long_read.npz')

def path(step, loss):
    """save steps and (a_1, a_2) per save, cut after the first save with a_2 >= 0.8"""
    a = ((np.log(65) - loss[:, :NV].astype(np.float64)) @ PINV.T)[:, :2]
    end = np.argmax(a[:, 1] >= 0.8) + 1 if (a[:, 1] >= 0.8).any() else len(a)
    return np.asarray(step)[:end], a[:end]

P = {}
for arm, ss in ARMS.items():
    for s in ss: r = run(arm, s, ('save_step', 'loss')); P[arm, s] = path(r['save_step'], r['loss'])
for lr in NS0:
    for s in range(5): k = f'muonns0long_lr{lr}_seed{s}'; P[f'ns0_{lr}', s] = path(Z[k + '/save_step'], Z[k + '/loss'])
SEEDS = {**ARMS, **{f'ns0_{lr}': list(range(5)) for lr in NS0}}

def stat(v): v = np.asarray(v, float); v = v[~np.isnan(v)]; return f'{v.mean():+.3f} ({v.min():+.3f}, {v.max():+.3f}) n={len(v)}' if len(v) else 'none'

def a2_at(a, lv): return a[np.argmax(a[:, 0] >= lv), 1] if (a[:, 0] >= lv).any() else np.nan

def drop(a): return np.max(np.maximum.accumulate(a[:, 0]) - a[:, 0])          # largest fall of a_1 below its running maximum

REF = np.vstack([P[arm, s][1] for arm in ('sgd', 'adam') for s in S10])     # sgd and adam saves pooled

def gap(a, cap):
    d = [p[1] - REF[np.abs(REF[:, 0] - p[0]) <= 0.1, 1].mean() for p in a if p[0] < cap and (np.abs(REF[:, 0] - p[0]) <= 0.1).any()]
    return (np.mean(d), len(d)) if d else (np.nan, 0)

print('a_1 = unigram step coefficient, a_2 = bigram step coefficient. saves from step 0 to the first with a_2 >= 0.8. mean over seeds (lowest, highest seed)')
print('\n== step 1 (a_1, a_2) and a_2 at the first save with a_1 >= 0.5, 0.8, 0.95; largest a_1 while a_2 < 0.1; largest fall of a_1 before the cutoff')
for arm, ss in SEEDS.items():
    A = [P[arm, s][1] for s in ss]; i1 = [list(P[arm, s][0]).index(1) for s in ss]
    print(f'  {arm}')
    print(f'    step 1  a_1 {stat([a[i, 0] for a, i in zip(A, i1)])}   a_2 {stat([a[i, 1] for a, i in zip(A, i1)])}')
    for lv in (0.5, 0.8, 0.95): print(f'    a_2 at a_1 >= {lv}: {stat([a2_at(a, lv) for a in A])}')
    print(f'    max a_1 with a_2 < 0.1: {stat([a[a[:, 1] < 0.1, 0].max() if (a[:, 1] < 0.1).any() else np.nan for a in A])}')
    print(f'    a_1 fall: {stat([drop(a) for a in A])}   saves used: {stat([len(a) for a in A])}')

print('\n== (c) muon a_2 minus mean a_2 of sgd and adam saves with a_1 within 0.1, per seed mean over matched saves')
for arm in ('muon', 'muon2', 'emb', 'mom09', 'sgd2', 'adam2', 'ns0_0.6'):
    for cap in (np.inf, 0.9):
        g = [gap(P[arm, s][1], cap) for s in SEEDS[arm]]
        print(f'  {arm:8s} {"all saves" if cap == np.inf else "a_1 < 0.9":9s} {stat([x[0] for x in g])}  matched saves per seed {stat([x[1] for x in g])}')
print('\n== sgd and adam saves with 0.15 < a_1 < 0.9 (how much of their path is observed between step 0 and the plateau)')
for arm in ('sgd', 'adam', 'muon', 'muon2', 'ns0_0.6'):
    print(f'  {arm:8s} {stat([((a[:, 0] > 0.15) & (a[:, 0] < 0.9)).sum() for a in (P[arm, s][1] for s in SEEDS[arm])])}')

PANELS = [('sgd', 'SGD'), ('adam', 'Adam'), ('muon', 'Muon'), ('muon2', 'Muon, half rate'), ('ns0_0.6', 'Muon, no flattening')]
fig, ax = plt.subplots(1, 5, figsize=(7, 2.1), sharex=True, sharey=True)
for k, (arm, name) in enumerate(PANELS):
    ax[k].plot([0, 1], [0, 1], color='k', lw=0.4, ls='--')
    for s in SEEDS[arm]:
        st, a = P[arm, s]; c = plt.cm.tab10(s % 10)
        ax[k].plot(a[:, 0], a[:, 1], '-o', color=c, lw=0.4, ms=1.5, alpha=0.7)
        i = list(st).index(1); ax[k].plot(a[i, 0], a[i, 1], 'o', color=c, ms=4, mec='k', mew=0.4)
    ax[k].set_title(name, fontsize=8); ax[k].set_xlabel('unigram weight', fontsize=7); ax[k].tick_params(labelsize=6)
    ax[k].set_xlim(-0.1, 1.15); ax[k].set_ylim(-0.15, 0.95)
ax[0].set_ylabel('bigram weight', fontsize=7)
fig.text(0.5, 0.005, 'one dot per save, line per seed, large dot = step 1, dashed = equal weights', ha='center', fontsize=6)
fig.tight_layout(rect=(0, 0.04, 1, 1)); fig.savefig(f'{ROOT}/analysis/out/fig_phase.png', dpi=200)
