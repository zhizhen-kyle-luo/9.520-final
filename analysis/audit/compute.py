# distance matrices per loss target under several matchings, one target at a time (mmap, low memory)
import numpy as np, torch, pickle, time, sys
from lib import *
C = cache()
RUNS = [(a, s) for a, (_, seeds) in ARMS.items() for s in seeds]            # 78 runs, main 30 first
MAIN = RUNS[:30]
TJ = np.flatnonzero(G < 2.81); T = len(TJ)

def dists(runs, sel):
    """js (float32 math) and squared hellinger per window: [n, n, 20]"""
    P = torch.from_numpy(stack(runs, sel, slice(0, 20))).float().log_softmax(-1).view(len(runs), 20, 256, 65)
    E = P.exp(); n = len(P); J = np.zeros((n, n, 20), dtype=np.float32)
    for a in range(n - 1):
        M = (0.5 * (E[a] + E[a + 1:])).log()
        J[a, a + 1:] = (0.5 * ((E[a] * (P[a] - M)).sum(-1) + (E[a + 1:] * (P[a + 1:] - M)).sum(-1))).mean(-1).numpy()
    S = (0.5 * P).exp().permute(1, 0, 2, 3).reshape(20, n, -1)
    H = (1 - (S @ S.transpose(1, 2)) / 256).permute(1, 2, 0).numpy()
    return J + J.transpose(1, 0, 2), H, E

val16 = lambda c: c['win_nll'][:, :16].mean(1)
VARIANTS = {'train01': (RUNS, lambda c: c['save_train'], 0.01), 'train02': (MAIN, lambda c: c['save_train'], 0.02),
            'train005': (MAIN, lambda c: c['save_train'], 0.005),
            'val01': (MAIN, lambda c: c['save_val'], 0.01), 'val02': (MAIN, lambda c: c['save_val'], 0.02),
            'win01': (MAIN, val16, 0.01), 'win02': (MAIN, val16, 0.02)}
out = {}
t0 = time.time()
for name, (runs, f, tol) in VARIANTS.items():
    n = len(runs); sel = np.stack([match(f(C[r]), tol, G[TJ]) for r in runs])          # n x T
    J = np.full((T, n, n, 20), np.nan, dtype=np.float32); H = J.copy()
    meanjs = np.full((T, 3, 3), np.nan)       # js between seed averaged predictions of the 3 optimizers, val windows
    for t in range(T):
        v = np.flatnonzero(sel[:, t] >= 0)
        if len(v) < 2: continue
        j, h, E = dists([runs[i] for i in v], sel[v, t])
        J[t][np.ix_(v, v)] = j; H[t][np.ix_(v, v)] = h
        if name == 'train01':
            means = []
            for o in range(3):
                g = [k for k, i in enumerate(v) if o * 10 <= i < o * 10 + 10]
                means.append(E[g][:, :16].mean(0) if len(g) == 10 else None)
            for a in range(3):
                for b in range(a + 1, 3):
                    if means[a] is None or means[b] is None: continue
                    p, q = means[a].double(), means[b].double(); m = 0.5 * (p + q)
                    meanjs[t, a, b] = meanjs[t, b, a] = (0.5 * ((p * (p / m).log()).sum(-1) + (q * (q / m).log()).sum(-1))).mean().item()
        del E
    out[name] = dict(sel=sel, J=J, H=H, meanjs=meanjs, runs=runs)
    print(name, 'done', round(time.time() - t0), 's', flush=True)

# how far one run moves between its own saves 1 and 2 grid steps apart (train matching, tol 0.01), val windows
sel = out['train01']['sel'][:30]; step = np.full((30, T, 2), np.nan)
for r, run in enumerate(MAIN):
    lp = logp(*run)
    for t in range(T):
        for k in (1, 2):
            if t + k < T and G[TJ][t] < 2.69 and sel[r, t] >= 0 and sel[r, t + k] > sel[r, t]:
                step[r, t, k - 1] = js_matrix(np.stack([lp[sel[r, t], :16].flatten(0, 1).numpy(), lp[sel[r, t + k], :16].flatten(0, 1).numpy()]))[0, 1]
    del lp
out['step'] = step; out['TJ'] = TJ
pickle.dump(out, open(f'{HERE}/dist.pkl', 'wb'))
print('all done', round(time.time() - t0), 's')
