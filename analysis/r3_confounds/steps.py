# exposure at matched loss: step of the save assigned to each loss target (first crossing, nearer of the two checks),
# per arm, with the number of passes over the training text. cache.pkl only (json fields), no predictions
import numpy as np, sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '../audit'))
from lib import *
C = cache()
NTRAIN = int(0.9 * 1115394); PER_STEP = 64 * 256; PASS = NTRAIN / PER_STEP
print(f'training text {NTRAIN} characters, {PER_STEP} character positions per step, one pass = {PASS:.2f} steps')
ALL = ['sgd', 'adam', 'muon', 'sgd2', 'adam2', 'muon2', 'emb', 'mom09']
LOSSES = [2.5, 2.2, 2.0, 1.8, 1.5]
def step_at(arm, s, t, tol=None):
    """step of the save nearest in training loss to target t (same rule as the analysis); nan if none within tol"""
    c = C[arm, s]; i = np.abs(c['save_train'] - t).argmin()
    if tol is not None and abs(c['save_train'][i] - t) > tol: return np.nan
    return c['save_step'][i]
def first_below(arm, s, t):
    c = C[arm, s]; i = np.flatnonzero(c['save_train'] <= t)
    return c['save_step'][i[0]] if len(i) else np.nan
print('\n== step at matched loss (nearest save, any distance), mean [min, max] over seeds, passes = mean step / %.2f, share of text seen at least once = 1 - exp(-passes)' % PASS)
ST = {}
for arm in ALL:
    seeds = list(ARMS[arm][1])
    for t in LOSSES:
        v = np.array([step_at(arm, s, t) for s in seeds], float); ST[arm, t] = v
        mis = np.array([C[arm, s]['save_train'][np.abs(C[arm, s]['save_train'] - t).argmin()] - t for s in seeds])
        print(f'  {arm:6s} n={len(seeds):2d} loss {t:.1f}: step {v.mean():7.1f} [{v.min():5.0f}, {v.max():5.0f}] sd {v.std(ddof=1):6.1f}  passes {v.mean() / PASS:6.2f} [{v.min() / PASS:.2f}, {v.max() / PASS:.2f}]  seen once {1 - np.exp(-v.mean() / PASS):.2f}  worst mismatch {np.abs(mis).max():.3f}')
print('\n== ratios of mean steps at matched loss, 10 seeds (main arms)')
for t in LOSSES:
    s, a, m = ST['sgd', t].mean(), ST['adam', t].mean(), ST['muon', t].mean()
    print(f'  loss {t:.1f}: sgd/adam {s / a:.1f}  adam/muon {a / m:.1f}  sgd/muon {s / m:.1f}')
print('\n== half rate over picked rate, steps at matched loss, same 6 seeds (paired ratio, mean and range over seeds); rate x steps ratio = 0.5 x that')
for o in ['sgd', 'adam', 'muon']:
    for t in LOSSES:
        r = ST[o + '2', t] / ST[o, t][:6]
        print(f'  {o:5s} loss {t:.1f}: steps half/picked {r.mean():.2f} [{r.min():.2f}, {r.max():.2f}]   picked {ST[o, t][:6].mean():7.1f} half {ST[o + "2", t].mean():7.1f}')
print('\n== muon arms over plain muon, steps at matched loss, same 6 seeds')
for a in ['emb', 'mom09']:
    for t in LOSSES:
        r = ST[a, t] / ST['muon', t][:6]
        print(f'  {a:6s} loss {t:.1f}: steps arm/plain {r.mean():.2f} [{r.min():.2f}, {r.max():.2f}]   plain {ST["muon", t][:6].mean():6.1f} arm {ST[a, t].mean():6.1f}')
print('\n== per seed steps, main arms (sgd seeds 4, 6, 8 are the ones with loss spikes)')
for o in ['sgd', 'adam', 'muon']:
    for t in [2.6] + LOSSES + [1.3]:
        print(f'  {o:5s} loss {t:.1f}: ' + ' '.join(f'{step_at(o, s, t):5.0f}' for s in range(10)))
print('\n== step where the last matched target (1.26) is reached and where the run ended, per arm (mean)')
for arm in ALL:
    seeds = list(ARMS[arm][1])
    print(f'  {arm:6s}: loss 1.26 at step {np.mean([step_at(arm, s, 1.26) for s in seeds]):7.1f} = {np.mean([step_at(arm, s, 1.26) for s in seeds]) / PASS:6.1f} passes; run end {np.mean([C[arm, s]["step"][-1] for s in seeds]):7.1f}')
