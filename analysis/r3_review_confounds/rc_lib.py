# reviewer's own helpers (no code from r3_confounds or audit): run table, matching, excess, jackknife
import json, os, numpy as np
ROOT = os.path.join(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')), os.environ.get('RUNS', 'runs_v3'))
HERE = os.path.abspath(os.path.join(os.path.dirname(__file__), '../out'))
STEM = {'sgd': 'sgd_lr0.005', 'adam': 'adam_lr0.0003', 'muon': 'muon_lr0.03', 'sgd2': 'sgd_lr0.0025', 'adam2': 'adam_lr0.00015',
        'muon2': 'muon_lr0.015', 'emb': 'muonemb_lr0.03', 'mom09': 'muonmom09_lr0.03'}
NSEED = {'sgd': 10, 'adam': 10, 'muon': 10, 'sgd2': 6, 'adam2': 6, 'muon2': 6, 'emb': 6, 'mom09': 6}
RUNS = [(a, s) for a in STEM for s in range(NSEED[a])]
RI = {r: i for i, r in enumerate(RUNS)}
# loss targets: 2.80, 2.70, then 2.68 down to 1.20 in steps of 0.02
TG = np.array([2.8, 2.7] + [round(2.68 - 0.02 * i, 2) for i in range(75)])
def stem(arm, s): return f'{ROOT}/{STEM[arm]}_seed{s}'
_J = {}
def log(arm, s):
    if (arm, s) not in _J:
        L = json.load(open(stem(arm, s) + '.json'))
        _J[arm, s] = {k: (np.array(L[k], float) if k in ('save_step', 'save_train', 'save_val', 'step', 'train', 'val', 'batch_loss') else L[k])
                      for k in ('save_step', 'save_train', 'save_val', 'step', 'train', 'val', 'batch_loss', 'grid_save', 'save_moved', 'adam_lr', 'lr', 'muon_mom')}
    return _J[arm, s]
def nearest(values, targets, tol):
    """index of the save whose value is nearest each target, -1 if further than tol"""
    d = np.abs(np.asarray(values)[None] - np.asarray(targets)[:, None]); i = d.argmin(1)
    return np.where(d[np.arange(len(targets)), i] <= tol + 1e-12, i, -1)
def ti(t): return int(np.abs(TG - t).argmin())
def band(lo, hi): return (TG >= lo - 1e-9) & (TG <= hi + 1e-9)

class Dist:
    """pairwise distances of one matching variant: J and H are [targets, runs, runs, 20 windows], nan where unmatched"""
    def __init__(s, name):
        z = np.load(f'{HERE}/dist_{name}.npz', allow_pickle=True)
        s.J, s.H, s.sel = z['J'].astype(float), z['H'].astype(float), z['sel']
        s.runs = [tuple(r) for r in z['runs'].tolist()]; s.runs = [(a, int(k)) for a, k in s.runs]; s.ri = {r: i for i, r in enumerate(s.runs)}
    def block(s, A, B, seeds, key='J', win=slice(0, 16)):
        """[targets, 2n, 2n] mean distance over the chosen windows; arm A first, then arm B, same seed order"""
        idx = [s.ri[A, k] for k in seeds] + [s.ri[B, k] for k in seeds]
        return getattr(s, key)[:, idx][:, :, idx][..., win].mean(-1)
    def ex(s, A, B, seeds, **kw):
        """excess per target: mean distance between arms over different seed pairs minus the mean of the two within arm means"""
        D = s.block(A, B, seeds, **kw); n = len(seeds); off = ~np.eye(n, dtype=bool)
        bt = D[:, :n, n:][:, off].mean(1); wa = D[:, :n, :n][:, off].mean(1); wb = D[:, n:, n:][:, off].mean(1)
        return bt - (wa + wb) / 2
    def parts(s, A, B, seeds, **kw):
        D = s.block(A, B, seeds, **kw); n = len(seeds); off = ~np.eye(n, dtype=bool)
        return D[:, :n, n:][:, off].mean(1), D[:, :n, :n][:, off].mean(1), D[:, n:, n:][:, off].mean(1)

def jack(f, seeds):
    """delete one seed jackknife of f(list of seeds): value on all seeds and standard error"""
    seeds = list(seeds); n = len(seeds); full = np.asarray(f(seeds), float)
    th = np.array([np.asarray(f([k for k in seeds if k != d]), float) for d in seeds])
    return full, np.sqrt((n - 1) / n * ((th - th.mean(0)) ** 2).sum(0))
