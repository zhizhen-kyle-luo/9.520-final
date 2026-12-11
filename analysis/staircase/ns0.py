"""muon without flattening at longer steps (ns0_long.py), read against the predictions fixed in EXPLORE.md before the run
input: ns0long_read.npz, made on the cluster from the saved predictions (per character loss and JS to the unigram model
at every save). per rate, mean over the 5 seeds: U = closest approach to the unigram model in steps 0 to 20,
O = overlap of the unigram and bigram steps as in coef.py, loss after steps 1, 10, 20, and the bigram coefficient
after step 1 and when the unigram coefficient first reaches 0.95
run: bash local/analysis/heavy.sh .venv/bin/python local/analysis/staircase/ns0.py > local/analysis/staircase/ns0.out"""
import sys, os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '../r3_order'))
from lib import *
Z = np.load(f'{ROOT}/analysis/out/ns0long_read.npz')
steps_ng = np.vstack([np.full(NV, np.log(65)), NGL[:, :NV]])
PINV = np.linalg.pinv((steps_ng[:-1] - steps_ng[1:]).T)
LEVELS = np.arange(0.2, 0.81, 0.1)

def overlap(a):
    out = []
    for lv in LEVELS:
        i = np.argmax(a[:, 0] >= lv)
        if a[i, 0] < lv: return np.nan
        if i == 0: out.append(a[0, 1]); continue
        w = (lv - a[i - 1, 0]) / (a[i, 0] - a[i - 1, 0]); out.append(a[i - 1, 1] + w * (a[i, 1] - a[i - 1, 1]))
    return np.mean(out)

print('rate | U (lowest, highest seed) | O | loss after step 1, 10, 20, 100 | a_1, a_2 after step 1 | a_2 when a_1 first reaches 0.95 (seeds that reach it) | a_1, a_2 at step 100')
for lr in [0.1, 0.2, 0.4, 0.6, 1.0]:
    U, O, L, A1, F, END = [], [], [], [], [], []
    for seed in range(5):
        k = f'muonns0long_lr{lr}_seed{seed}'; st = list(Z[k + '/save_step']); tr = Z[k + '/save_train']
        a = (np.log(65) - Z[k + '/loss'].astype(np.float64)) @ PINV.T
        U.append(Z[k + '/js'][[i for i, s in enumerate(st) if s <= 20]].min()); O.append(overlap(a))
        L.append([tr[st.index(s)] for s in (1, 10, 20, 100)]); A1.append(a[st.index(1), :2]); END.append(a[st.index(100), :2])
        if (a[:, 0] >= 0.95).any(): F.append(a[np.argmax(a[:, 0] >= 0.95), 1])
    U = np.array(U)
    print(f'{lr:4} | {U.mean():.4f} ({U.min():.4f}, {U.max():.4f}) | {np.nanmean(O):+.3f} ({int(np.isnan(O).sum())} seeds never reach 0.8) | {np.round(np.mean(L, 0), 3)} | '
          f'{np.round(np.mean(A1, 0), 3)} | {np.mean(F) if F else np.nan:.3f} ({len(F)}) | {np.round(np.mean(END, 0), 3)}')
