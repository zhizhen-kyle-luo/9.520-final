# audit helpers: own matching, own js, own excess and permutation test (independent of plot_results.py)
import json, pickle, os, itertools, numpy as np, torch
torch.set_num_threads(2)
ROOT = os.path.join(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')), os.environ.get('RUNS', 'runs_v3'))
HERE = os.path.abspath(os.path.join(os.path.dirname(__file__), '../out'))
G = np.array([round(4.1 - 0.1 * i, 2) for i in range(15)] + [round(2.68 - 0.02 * i, 2) for i in range(75)])
ARMS = {'sgd': ('sgd_lr0.005', range(10)), 'adam': ('adam_lr0.0003', range(10)), 'muon': ('muon_lr0.03', range(10)),
        'sgd2': ('sgd_lr0.0025', range(6)), 'adam2': ('adam_lr0.00015', range(6)), 'muon2': ('muon_lr0.015', range(6)),
        'emb': ('muonemb_lr0.03', range(6)), 'mom09': ('muonmom09_lr0.03', range(6))}
def path(arm, s): return f'{ROOT}/{ARMS[arm][0]}_seed{s}'
def logp(arm, s): return torch.load(path(arm, s) + '_logprobs.pt', weights_only=True, mmap=True)
def cache(): return pickle.load(open(f'{HERE}/cache.pkl', 'rb'))

def match(loss, tol=0.01, targets=G):
    """index of the save nearest in loss to each target, -1 if none within tol"""
    d = np.abs(np.asarray(loss)[None] - np.asarray(targets)[:, None]); i = d.argmin(1)
    return np.where(d[np.arange(len(targets)), i] <= tol + 1e-12, i, -1)

def js_matrix(P):
    """P [n, tokens, 65] log probs (any float). returns n x n mean js in nats, float64"""
    P = torch.as_tensor(np.asarray(P)).double().log_softmax(-1); E = P.exp(); n = len(P)
    J = np.zeros((n, n))
    for a in range(n - 1):
        M = (0.5 * (E[a] + E[a + 1:])).log()
        kl1 = (E[a] * (P[a] - M)).sum(-1); kl2 = (E[a + 1:] * (P[a + 1:] - M)).sum(-1)
        J[a, a + 1:] = (0.5 * (kl1 + kl2)).mean(-1).numpy()
    return J + J.T

def excess(Dm, n):
    """Dm 2n x 2n distances, group A = first n, B = last n, same order of seeds. returns excess, between, withinA, withinB
    same seed pairs left out of between"""
    A, B = np.arange(n), np.arange(n, 2 * n); off = ~np.eye(n, dtype=bool)
    b = Dm[np.ix_(A, B)][off].mean(); wa = Dm[np.ix_(A, A)][off].mean(); wb = Dm[np.ix_(B, B)][off].mean()
    return b - (wa + wb) / 2, b, wa, wb

def perm(Dms, n):
    """Dms [T, 2n, 2n]. mean over T of excess under every within-seed label swap. returns array of 2^n values, first is true"""
    out = []
    for sw in itertools.product([0, 1], repeat=n):
        idx = np.array([i + n * s for i, s in enumerate(sw)] + [i + n * (1 - s) for i, s in enumerate(sw)])
        out.append(np.mean([excess(D[np.ix_(idx, idx)], n)[0] for D in Dms]))
    return np.array(out)

def stack(arms_seeds, sel, win=slice(0, 16)):
    """arms_seeds list of (arm, seed), sel list of save indices. returns float16 array [n, tokens, 65]"""
    return np.stack([logp(a, s)[i, win].flatten(0, 1).numpy() for (a, s), i in zip(arms_seeds, sel)])
