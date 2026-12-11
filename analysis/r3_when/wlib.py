# shared helpers of the WHEN agent (round 3): run index, fast js and squared hellinger between saved predictions
import numpy as np, torch, os
torch.set_num_threads(2)
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '../..'))
RUNS_DIR = os.path.join(ROOT, os.environ.get('RUNS', 'runs_v3')); HERE = f'{ROOT}/analysis/out'; ORDER_CACHE = f'{ROOT}/analysis/out/cache'
OPTS = ['sgd', 'adam', 'muon']; LR = {'sgd': 0.005, 'adam': 0.0003, 'muon': 0.03}
RUNS = [(o, s) for o in OPTS for s in range(10)]          # run index r = 10 * optimizer + seed
PAIRS = [(0, 1), (0, 2), (1, 2)]; PNAME = {(0, 1): 'sgd-adam', (0, 2): 'sgd-muon', (1, 2): 'adam-muon'}
def stem(o, s): return f'{o}_lr{LR[o]}_seed{s}'
def meta(o, s):
    """save_step and save_train (training loss on the 4 fixed training batches) of every save, from the order cache"""
    with np.load(f'{ORDER_CACHE}/{stem(o, s)}.npz') as z: return z['save_step'].astype(int), z['save_train'].astype(float)
def logp(o, s): return torch.load(f'{RUNS_DIR}/{stem(o, s)}_logprobs.pt', weights_only=True, mmap=True)

def prep(X16):
    """float16 log probs [k, tokens, 65] -> probabilities E (float32, renormalised) and sum p log p per token (float64)"""
    P = torch.from_numpy(np.ascontiguousarray(X16).astype(np.float32)).log_softmax(-1); E = P.exp()
    return E, (E * P).double().sum(-1)

def js_rows(E, negent, a, bs):
    """mean JS (nats) between model a and each model in bs: entropy of the mixture minus the mean entropy"""
    M = 0.5 * (E[a][None] + E[bs])
    hM = -(M * M.clamp_min(1e-30).log()).double().sum(-1)
    return (hM + 0.5 * (negent[a][None] + negent[bs])).mean(-1).numpy()

def js_full(E, negent):
    n = len(E); J = np.zeros((n, n))
    for a in range(n - 1): J[a, a + 1:] = js_rows(E, negent, a, torch.arange(a + 1, n))
    return J + J.T

def hell_full(E):
    """squared hellinger distance, mean over tokens: 1 - sum sqrt(p q). half the squared euclidean distance of sqrt p"""
    S = E.sqrt().flatten(1).double(); return 1 - (S @ S.T).numpy() / E.shape[1]

def excess(D, A, B, keep=None):
    """excess of group A against group B from a distance matrix D (runs x runs): mean distance across groups minus the
    average of the two within group means. only pairs of different seeds (A[i] and B[i] share seed i). keep = seeds used"""
    n = len(A); k = np.ones(n, bool) if keep is None else keep; off = ~np.eye(n, dtype=bool) & k[:, None] & k[None]
    b = D[np.ix_(A, B)][off].mean(); wa = D[np.ix_(A, A)][off].mean(); wb = D[np.ix_(B, B)][off].mean()
    return b - (wa + wb) / 2, b, wa, wb

def jack(f, n=10):
    """delete one seed jackknife: f(keep mask) -> value(s). returns full value, standard error, leave one out values"""
    full = np.asarray(f(np.ones(n, bool)), float); lo = np.array([f(np.arange(n) != i) for i in range(n)], float)
    return full, np.sqrt((n - 1) / n * ((lo - lo.mean(0)) ** 2).sum(0)), lo
