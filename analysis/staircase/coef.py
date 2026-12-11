"""the staircase picture of the guest lecture (a learner picks up the lowest order part of the target first, waits,
then the next), measured on the saved nanoGPT runs. the counting models give the best predictor that uses 0, 1, 2, 3, 4
previous characters, so the step from the (n-1)-gram to the n-gram model is the part of the target that needs one more
character of context. per save we regress, over the 4,096 test characters and without intercept,
    log 65 - loss_model = sum_n a_n * (loss_{n-1} - loss_n),   loss_0 = log 65
a_n is a regression weight, not a fraction learned (a 25% unigram and bigram mixture reads a_2 = 0.44): a model equal to the k-gram model has a_1..a_k = 1, rest 0
overlap_n = mean a_{n+1} when a_n first passes 0.2, 0.3, ..., 0.8: near 0 if step n+1 waits for step n, near 0.5 if
they rise together. it compares progress on one step with progress on the next, so it does not depend on speed
predictions written before the run (2026-12-04): sgd and adam overlap_1 below 0.1 and overlap_2 below 0.2; muon
overlap_1 above 0.2 and above both; at training loss 2.5 muon has smaller a_2 and larger a_3 than sgd and adam
run: bash local/analysis/heavy.sh .venv/bin/python local/analysis/staircase/coef.py > local/analysis/staircase/coef.out"""
import sys, os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '../r3_order'))
from lib import *
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
np.set_printoptions(linewidth=200, precision=3, suppress=True)
ARMS = {'sgd': S10, 'adam': S10, 'muon': S10, 'sgd2': S6, 'adam2': S6, 'muon2': S6, 'emb': S6, 'mom09': S6}
steps_ng = np.vstack([np.full(NV, np.log(65)), NGL[:, :NV]])          # loss of uniform, then of the 5 counting models
G = (steps_ng[:-1] - steps_ng[1:]).T                                  # [4096, 5] gain of each step per character
PINV = np.linalg.pinv(G)
LEVELS = np.arange(0.2, 0.81, 0.1)

def coefs(arm, seed):
    r = run(arm, seed, ('save_step', 'save_train', 'loss'))
    return r['save_step'], r['save_train'], (np.log(65) - r['loss'][:, :NV].astype(np.float64)) @ PINV.T   # [saves, 5]

def overlap(a, n):
    """mean of a[:, n+1] at the first passage of a[:, n] through each level, interpolated between saves; nan if a level is never reached"""
    out = []
    for lv in LEVELS:
        i = np.argmax(a[:, n] >= lv)
        if a[i, n] < lv: return np.nan
        if i == 0: out.append(a[0, n + 1]); continue
        w = (lv - a[i - 1, n]) / (a[i, n] - a[i - 1, n]); out.append(a[i - 1, n + 1] + w * (a[i, n + 1] - a[i - 1, n + 1]))
    return np.mean(out)

C = {(arm, s): coefs(arm, s) for arm, ss in ARMS.items() for s in ss}
print('check: regression on the counting models themselves (rows 1-gram to 5-gram, should be a staircase of ones)')
print((np.log(65) - NGL[:, :NV]) @ PINV.T)
print('\n== overlap_n: mean a_{n+1} while a_n passes 0.2 to 0.8. mean over seeds ± standard error, (seeds above 0.1)')
for arm, ss in ARMS.items():
    line = f'  {arm:6s}'
    for n in range(2):   # a_3 never reaches 0.8, so 3->4 has no reading
        v = np.array([overlap(C[arm, s][2], n) for s in ss]); m, se, _, k = seed_stats(v)
        line += f' | {n + 1}->{n + 2}: {m:+.3f} ± {se:.3f} ({int((v > 0.1).sum())}/{k})'
    print(line)
print('\n== a_1..a_5 at the save nearest each training loss (mean over seeds)')
for T in [3.2, 2.8, 2.6, 2.5, 2.4, 2.2, 2.0, 1.8, 1.5, 1.26]:
    print(f'  loss {T}')
    for arm, ss in ARMS.items():
        v = np.array([C[arm, s][2][np.abs(C[arm, s][1] - T).argmin()] for s in ss if np.abs(C[arm, s][1] - T).min() <= 0.02])
        if len(v): print(f'    {arm:6s} {v.mean(0)}  ({len(v)} seeds)')
print('\n== first 20 steps, a_1 a_2 a_3 (mean over seeds)')
for arm in MAIN:
    print(f'  {arm}')
    for st in [1, 2, 3, 5, 8, 12, 16, 20]:
        v = np.array([C[arm, s][2][list(C[arm, s][0]).index(st)] for s in ARMS[arm] if st in C[arm, s][0]])
        l = np.mean([C[arm, s][1][list(C[arm, s][0]).index(st)] for s in ARMS[arm] if st in C[arm, s][0]])
        print(f'    step {st:2d} loss {l:.2f}  {v.mean(0)[:3]}')

print('\n== readings without interpolation, mean over seeds (lowest seed, highest seed)')
for arm, ss in ARMS.items():
    first = np.array([C[arm, s][2][np.argmax(C[arm, s][2][:, 0] >= 0.95), 1] for s in ss])    # a_2 at the first save with a_1 >= 0.95
    step1 = np.array([C[arm, s][2][list(C[arm, s][0]).index(1), 1] for s in ss])
    a3 = np.array([C[arm, s][2][np.abs(C[arm, s][1] - 2.2).argmin(), 2] for s in ss])
    print(f'  {arm:6s} a_2 when a_1 first reaches 0.95: {first.mean():.3f} ({first.min():.3f}, {first.max():.3f}) | a_2 after step 1: {step1.mean():.3f} ({step1.min():.3f}, {step1.max():.3f}) | a_3 at loss 2.2: {a3.mean():.3f} ({a3.min():.3f}, {a3.max():.3f})')

# above 3.2 some runs have no save near the loss
grid = np.linspace(3.2, 1.25, 200); COL = ['tab:gray', 'tab:blue', 'tab:orange', 'tab:green', 'tab:red']
fig, ax = plt.subplots(1, 3, figsize=(10, 2.9), sharey=True)
for k, arm in enumerate(MAIN):
    curves = []
    for s in ARMS[arm]:
        _, tr, a = C[arm, s]; o = np.argsort(tr); curves.append(np.stack([np.interp(grid, tr[o], a[o, n]) for n in range(5)]))
    m = np.mean(curves, 0)
    for n in range(4): ax[k].plot(grid, m[n], color=COL[n], label=['unigram', 'bigram', 'trigram', '4-gram'][n])
    ax[k].set_title({'sgd': 'SGD', 'adam': 'Adam', 'muon': 'Muon'}[arm]); ax[k].invert_xaxis(); ax[k].set_xlabel('training loss'); ax[k].axhline(1, color='k', lw=0.3)
ax[0].set_ylabel('coefficient on each step'); ax[0].legend(fontsize=7); fig.tight_layout()
fig.savefig(f'{ROOT}/analysis/out/fig_coef.png', dpi=150)
