# how far one optimizer's predictions move along its own training, to express the gap between optimizers as an
# "equivalent training distance". for each optimizer and anchor loss L, the 10 x 10 JS matrix between the saves at
# L (rows) and at L - D or L + D (columns), 16 validation windows. the diagonal is one run against itself, the off
# diagonal is one seed at L against another seed at the other loss. saves are the audit's matched saves at
# tolerance 0.02 (dist.pkl, 'train02'), so the within terms of s2_shape.py are on the same saves. writes s3.npz
import sys, os, time, pickle, numpy as np, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '../r3_when'))
from wlib import *
X = pickle.load(open(f'{ROOT}/analysis/out/dist.pkl', 'rb'))
G = np.array([round(4.1 - 0.1 * i, 2) for i in range(15)] + [round(2.68 - 0.02 * i, 2) for i in range(75)]); g = G[X['TJ']]; sel = X['train02']['sel'][:30]
del X
ANCH = [2.64, 2.56, 2.52, 2.48, 2.40, 2.30, 2.20, 2.12, 2.00, 1.90, 1.80, 1.70, 1.60, 1.50, 1.40, 1.30, 1.26]
DS = [0.02, 0.04, 0.06, 0.08, 0.10, 0.12, 0.16, 0.20, 0.24, 0.30, 0.36, 0.44]
def tix(t): return int(np.abs(g - t).argmin())
C = np.full((3, len(ANCH), len(DS), 2, 10, 10), np.nan); t0 = time.time()
for o in range(3):
    need = sorted({tix(L) for L in ANCH} | {tix(L + s * d) for L in ANCH for d in DS for s in (-1, 1) if 1.2 - 1e-9 <= L + s * d <= 2.68 + 1e-9})
    P = {}
    for s in range(10):
        lp = logp(OPTS[o], s); idx = sel[10 * o + s, need]; assert (idx >= 0).all()
        P[s] = lp[torch.as_tensor(idx), :16].flatten(1, 2).numpy().copy(); del lp
    pos = {j: k for k, j in enumerate(need)}
    def at(j): return prep(np.stack([P[s][pos[j]] for s in range(10)]))
    for ai, L in enumerate(ANCH):
        Ea, na = at(tix(L))
        for di, d in enumerate(DS):
            for si, sg in enumerate((-1, 1)):          # 0: later in training (lower loss), 1: earlier (higher loss)
                L2 = L + sg * d
                if not (1.2 - 1e-9 <= L2 <= 2.68 + 1e-9): continue
                Eb, nb = at(tix(L2)); E = torch.cat([Ea, Eb]); ne = torch.cat([na, nb])
                for i in range(10): C[o, ai, di, si, i] = js_rows(E, ne, i, torch.arange(10, 20))
    del P; print(OPTS[o], 'done', round(time.time() - t0), 's', flush=True)
np.savez(f'{HERE}/s3.npz', C=C, anch=np.array(ANCH), ds=np.array(DS))
