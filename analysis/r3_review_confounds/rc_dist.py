# reviewer's own distance cache, straight from runs/v3/*_logprobs.pt and the json logs
# usage: rc_dist.py VARIANT   (tr01: all 60 runs matched on training loss within 0.01; tr02: main 30 within 0.02;
# va02: main and half rate arms matched on the validation batches' loss within 0.02)
import sys, time, numpy as np, torch
from rc_lib import *
torch.set_num_threads(2)
name = sys.argv[1]
MAIN = [r for r in RUNS if r[0] in ('sgd', 'adam', 'muon')]; HALF = [r for r in RUNS if r[0] in ('sgd2', 'adam2', 'muon2')]
runs, field, tol = {'tr01': (RUNS, 'save_train', 0.01), 'tr02': (MAIN, 'save_train', 0.02), 'va02': (MAIN + HALF, 'save_val', 0.02)}[name]
n, T = len(runs), len(TG)
sel = np.stack([nearest(log(*r)[field], TG, tol) for r in runs])                      # runs x targets
LP = {r: torch.load(stem(*r) + '_logprobs.pt', weights_only=True, mmap=True) for r in runs}
J = np.full((T, n, n, 20), np.nan, dtype=np.float32); H = J.copy(); t0 = time.time()
for t in range(T):
    v = np.flatnonzero(sel[:, t] >= 0); m = len(v)
    if m < 2: continue
    P = torch.stack([LP[runs[i]][int(sel[i, t])].float() for i in v]).log_softmax(-1).view(m, 20 * 256, 65)   # renormalised log probs
    E = P.exp(); negH = (E * P).sum(-1)                                                # sum p log p per position
    j = np.zeros((m, m, 20), dtype=np.float32)
    for a in range(m - 1):
        M = 0.5 * (E[a] + E[a + 1:]); mix = (M * M.clamp_min(1e-30).log()).sum(-1)      # sum m log m
        js = 0.5 * (negH[a] + negH[a + 1:]) - mix                                       # [m - a - 1, 5120]
        j[a, a + 1:] = js.view(-1, 20, 256).mean(-1).numpy()
    j = j + j.transpose(1, 0, 2)
    S = (0.5 * P).exp().view(m, 20, 256 * 65).permute(1, 0, 2)                          # sqrt p, [20, m, 16640]
    h = (1 - (S @ S.transpose(1, 2)) / 256).permute(1, 2, 0).numpy()                    # 1 - mean over positions of sum sqrt(p q)
    J[t][np.ix_(v, v)] = j; H[t][np.ix_(v, v)] = h
    if t % 10 == 0: print(f'target {TG[t]:.2f} matched {m} of {n} runs, {time.time() - t0:.0f} s', flush=True)
np.savez_compressed(f'{HERE}/dist_{name}.npz', J=J, H=H, sel=sel, runs=np.array(runs, dtype=object))
print('done', name, f'{time.time() - t0:.0f} s')
