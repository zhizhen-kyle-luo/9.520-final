# top guess disagreement between all 30 main runs at every loss target (tolerance 0.02 saves of the audit), from
# the order cache (top guess of every save at every character). 4,096 validation characters. writes s4.npz
import sys, os, pickle, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '../r3_when'))
from wlib import *
X = pickle.load(open(f'{ROOT}/analysis/out/dist.pkl', 'rb')); sel = X['train02']['sel'][:30]; T = sel.shape[1]; del X
TOP, PMAX, LOSSC = [], [], []
for o, s in RUNS:
    with np.load(f'{ORDER_CACHE}/{stem(o, s)}.npz') as z: TOP.append(z['top'][:, :4096].astype(np.int16)); PMAX.append(z['pmax'][:, :4096].astype(np.float32)); LOSSC.append(z['loss'][:, :4096].astype(np.float32))
Y = np.load(f'{ORDER_CACHE}/ngram.npz')['Y'].reshape(-1)[:4096]
D1 = np.full((T, 30, 30), np.nan); ACC = np.full((T, 30), np.nan); STEP1 = np.full((T, 30), np.nan)
for j in range(T):
    v = np.flatnonzero(sel[:, j] >= 0); t = np.stack([TOP[r][sel[r, j]] for r in v])
    D1[j][np.ix_(v, v)] = (t[:, None] != t[None]).mean(-1); ACC[j, v] = (t == Y[None]).mean(-1)
    if j + 1 < T:
        for r in v:
            if sel[r, j + 1] > sel[r, j]: STEP1[j, r] = (TOP[r][sel[r, j]] != TOP[r][sel[r, j + 1]]).mean()
np.savez(f'{HERE}/s4.npz', D1=D1, ACC=ACC, STEP1=STEP1)
print('done')
