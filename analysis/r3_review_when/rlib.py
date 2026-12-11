# reviewer's own helpers (round 3, review of r3_when). nothing is imported from wlib.py, audit/lib.py or plot_results.py
import json, os, numpy as np, torch
torch.set_num_threads(2)
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')); RUNS = os.path.join(ROOT, os.environ.get('RUNS', 'runs_v3')); HERE = f'{ROOT}/analysis/out'
STEM = dict(sgd='sgd_lr0.005', adam='adam_lr0.0003', muon='muon_lr0.03', sgd2='sgd_lr0.0025', adam2='adam_lr0.00015',
            muon2='muon_lr0.015', emb='muonemb_lr0.03', mom09='muonmom09_lr0.03')
NSEED = dict(sgd=10, adam=10, muon=10, sgd2=6, adam2=6, muon2=6, emb=6, mom09=6)
GRID = np.array([round(4.1 - 0.1 * i, 2) for i in range(15)] + [round(2.68 - 0.02 * i, 2) for i in range(75)])

def build_meta():
    out = {}
    for arm, n in NSEED.items():
        for s in range(n):
            L = json.load(open(f'{RUNS}/{STEM[arm]}_seed{s}.json'))
            for k in ('save_step', 'save_train', 'save_val', 'grid_save'): out[f'{arm}|{s}|{k}'] = np.asarray(L[k], dtype=float)
            del L
    np.savez(f'{HERE}/meta.npz', **out)

def meta():
    """json fields of every run: M[arm, seed] = dict(step, train, val, grid). train = loss on the 4 fixed training batches"""
    if not os.path.exists(f'{HERE}/meta.npz'): build_meta()
    z = np.load(f'{HERE}/meta.npz'); M = {}
    for arm, n in NSEED.items():
        for s in range(n):
            M[arm, s] = dict(step=z[f'{arm}|{s}|save_step'].astype(int), train=z[f'{arm}|{s}|save_train'], val=z[f'{arm}|{s}|save_val'], grid=z[f'{arm}|{s}|grid_save'].astype(int))
    return M

def preds(arm, s): return torch.load(f'{RUNS}/{STEM[arm]}_seed{s}_logprobs.pt', weights_only=True, mmap=True)

def to_p(x16, dtype=torch.float32):
    """saved float16 log probs [..., 65] -> probabilities, renormalised"""
    return torch.softmax(torch.as_tensor(np.ascontiguousarray(x16)).to(dtype), -1)

def js_pair(p, q):
    """mean over tokens of the Jensen Shannon divergence (nats), written as the average of two KL terms to the mixture"""
    m = 0.5 * (p + q)
    return (0.5 * torch.xlogy(p, p / m).sum(-1) + 0.5 * torch.xlogy(q, q / m).sum(-1)).double().mean().item()

def js_one_many(p, Q):
    """p [T, 65] against Q [n, T, 65] -> n values"""
    m = 0.5 * (p[None] + Q)
    return (0.5 * torch.xlogy(p[None], p[None] / m).sum(-1) + 0.5 * torch.xlogy(Q, Q / m).sum(-1)).double().mean(-1).numpy()

def js_all(P):
    n = len(P); J = np.zeros((n, n))
    for a in range(n - 1): J[a, a + 1:] = js_one_many(P[a], P[a + 1:])
    return J + J.T

def hell_all(P):
    """squared hellinger distance, 1 - sum sqrt(p q), mean over tokens"""
    S = P.double().sqrt().flatten(1); return 1 - (S @ S.T).numpy() / P.shape[1]

def exc(D, A, B, keep=None):
    """between minus mean within, different seed pairs only. A[i], B[i] share seed i. returns excess, between, within A, within B"""
    A, B = np.asarray(A), np.asarray(B); n = len(A); k = np.ones(n, bool) if keep is None else np.asarray(keep)
    i = np.flatnonzero(k); off = i[:, None] != i[None]
    b = D[np.ix_(A[i], B[i])][off].mean(); wa = D[np.ix_(A[i], A[i])][off].mean(); wb = D[np.ix_(B[i], B[i])][off].mean()
    return np.array([b - (wa + wb) / 2, b, wa, wb])

def jk(f, n=10):
    """leave one seed out. f(keep mask) -> array. returns value on all seeds, jackknife standard error, leave one out values"""
    full = np.asarray(f(np.ones(n, bool)), float); lo = np.array([np.asarray(f(np.arange(n) != i), float) for i in range(n)])
    return full, np.sqrt((n - 1) / n * ((lo - lo.mean(0)) ** 2).sum(0)), lo
