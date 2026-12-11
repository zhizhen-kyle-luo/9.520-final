"""is the muon gap just a shift along a common path? if equal training loss hid different progress (for example a
different amount of oscillation in the loss), muon at loss L would match adam or sgd at some other loss L'. for muon
at a few losses L this finds the excess js to the other optimizer at every loss L' near L, its minimum over L' and
where it sits. control: the same search for sgd against adam
run: bash local/analysis/heavy.sh .venv/bin/python local/analysis/r4/shift/shift.py > local/analysis/r4/shift/shift.out"""
import json, os, numpy as np, torch, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../../..')))
ROOT = os.path.join(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../..')), os.environ.get('RUNS', 'runs_v3'))
STEM = {'sgd': 'sgd_lr0.005', 'adam': 'adam_lr0.0003', 'muon': 'muon_lr0.03'}
SEEDS = range(10)
GRID = [round(2.68 - 0.02 * i, 2) for i in range(72)]   # 2.68 down to 1.26
TOL = 0.01

def nearest(save_train, t):
    d = np.abs(np.array(save_train) - t); i = int(d.argmin()); return i if d[i] <= TOL else -1

class Runs:
    """predictions on the 16 test windows of every seed at every grid loss, loaded once as log-probs"""
    def __init__(s, o):
        s.lp = {}
        for sd in SEEDS:
            log = json.load(open(f'{ROOT}/{STEM[o]}_seed{sd}.json'))
            P = torch.load(f'{ROOT}/{STEM[o]}_seed{sd}_logprobs.pt', weights_only=True)[:, :16]
            for t in GRID:
                i = nearest(log['save_train'], t)
                if i >= 0: s.lp[(sd, t)] = P[i].flatten(0, 1).float().log_softmax(-1)
    def ok(s, t): return all((sd, t) in s.lp for sd in SEEDS)
    def at(s, t): return [s.lp[(sd, t)] for sd in SEEDS]

def js(a, b):
    m = torch.logaddexp(a, b) - np.log(2)
    return (0.5 * ((a.exp() * (a - m)).sum(-1) + (b.exp() * (b - m)).sum(-1))).mean().item()

def within(X):
    return np.mean([js(X[i], X[j]) for i in range(len(X)) for j in range(i + 1, len(X))])
def between(X, Y):
    return np.mean([js(X[i], Y[j]) for i in range(len(X)) for j in range(len(Y)) if i != j])

R = {o: Runs(o) for o in STEM}
W = {}   # within group js, cached per optimizer and loss
def w(o, t):
    if (o, t) not in W: W[(o, t)] = within(R[o].at(t))
    return W[(o, t)]

def search(a, b, L, span=0.4):
    """excess of a at loss L against b at every loss within span of L"""
    out = []
    for t in GRID:
        if abs(t - L) > span + 1e-9 or not R[b].ok(t): continue
        out.append((t, between(R[a].at(L), R[b].at(t)) - 0.5 * (w(a, L) + w(b, t))))
    return out

for a, b, Ls in [('muon', 'adam', [2.4, 2.3, 2.2, 2.0, 1.8, 1.6]), ('muon', 'sgd', [2.3, 2.2, 2.0, 1.8]),
                 ('sgd', 'adam', [2.3, 2.0, 1.6])]:
    for L in Ls:
        if not R[a].ok(L): print(a, b, L, 'not matched in every seed'); continue
        res = search(a, b, L); ts, ex = np.array([r[0] for r in res]), np.array([r[1] for r in res])
        k = ex.argmin(); same = ex[np.argmin(np.abs(ts - L))]
        print(f'{a} at {L:.2f} vs {b}: excess at the same loss {same:.4f} | smallest over {b} losses {ts.min():.2f} to {ts.max():.2f}: '
              f'{ex[k]:.4f} at {ts[k]:.2f} ({ex[k] / same:.0%} of the same loss value) | within {a} {w(a, L):.4f}', flush=True)
        print('    ' + ' '.join(f'{t:.2f}:{e:.4f}' for t, e in res[::2]), flush=True)
