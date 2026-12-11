# job 5: (a) what the "gain from context" numbers of K7 are made of, with my own code, and split into the gain from
#        the current character alone and the gain from everything before it
#        (b) seed averaged predictors of each optimizer by step, compared at equal loss OF THE AVERAGED PREDICTOR
#        (c) JS to the letter frequency model (my own counts from input.txt) and nearest point matching at Muon step 1
# 4,096 validation characters, 10 seeds, steps 0 to 20
import sys, os, time, numpy as np, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '../r3_review_when'))
from rlib import *
np.set_printoptions(precision=3, suppress=True, linewidth=250); t0 = time.time()
MT = meta(); ew = torch.load(f'{RUNS}/eval_windows.pt', weights_only=False); YE = ew['YE'].reshape(-1).long(); XE = ew['XE'].reshape(-1).long(); ar = torch.arange(4096)
text = open(f'{ROOT}/input.txt').read(); chars = sorted(set(text)); ntr = int(0.9 * len(text)); cnt = np.zeros(65)
for c in text[:ntr]: cnt[chars.index(c)] += 1
UNI = torch.tensor(cnt / cnt.sum(), dtype=torch.float32); print('letter frequency model: loss on the 4,096 validation characters', round(-UNI.log()[YE].mean().item(), 4), '| entropy', round(-(UNI * UNI.log()).sum().item(), 4))
OPT = ['sgd', 'adam', 'muon']; T = 21
P = {o: [[None] * T for _ in range(10)] for o in OPT}; TR = {o: np.zeros((10, T)) for o in OPT}
for o in OPT:
    for s in range(10):
        m = MT[o, s]; lp = preds(o, s)
        for t in range(T):
            i = int(np.flatnonzero(m['step'] == t)[0]); P[o][s][t] = to_p(lp[i, :16].flatten(0, 1).numpy()); TR[o][s, t] = m['train'][i]
        del lp
print('loaded', round(time.time() - t0), 's', flush=True)
def nll(p): return -p.clamp_min(1e-30).log()[ar, YE].double().mean().item()
ONE = torch.zeros(4096, 65); ONE[ar, XE] = 1.0                                   # one hot of the current character
def ctx(p):
    """loss, use (mean KL to the position average), total gain, gain from the current character, gain from the rest, js to letter frequencies"""
    m = p.mean(0, keepdim=True); l = nll(p); lm = -m.log()[0, YE].double().mean().item()
    cn = ONE.sum(0); mc = (ONE.T @ p) / cn.clamp_min(1)[:, None]; pc = mc[XE]                    # average prediction over the positions that share the current character
    lc = nll(pc); use = torch.xlogy(p, p / m).sum(-1).double().mean().item()
    return np.array([l, use, lm - l, lm - lc, lc - l, js_pair(p, UNI[None].expand_as(p))])
C = {o: np.array([[ctx(P[o][s][t]) for t in range(T)] for s in range(10)]) for o in OPT}
print('\n=== (a) per run, mean over 10 seeds (min..max for the total gain). gain = loss of an averaged prediction minus loss of the actual prediction')
print('    total = against the run\'s average over all 4,096 positions (the ledger\'s number); char = part explained by the current character alone; rest = part that needs earlier characters or the position')
for o in OPT:
    print(f'  {o}')
    for t in list(range(0, 13)) + [16, 20]:
        c = C[o][:, t]; print(f'    step {t:2d} train loss {TR[o][:, t].mean():.3f} | loss on val chars {c[:, 0].mean():.3f} | use {c[:, 1].mean():.3f} | gain total {c[:, 2].mean():+.3f} ({c[:, 2].min():+.3f}..{c[:, 2].max():+.3f}) = char {c[:, 3].mean():+.3f} + rest {c[:, 4].mean():+.3f} | loss of the position averaged prediction {c[:, 0].mean() + c[:, 2].mean():.3f} | JS to letter frequencies {c[:, 5].mean():.3f}')
print('  at matched training loss (first crossing of each Muon step 1 loss by the SGD and Adam runs of the other seeds, nearer of the two bracket saves, steps <= 20)')
def near_step(o, s, L):
    l = TR[o][s]; c = np.flatnonzero(l[1:] <= L)
    if not len(c): return None
    c = int(c[0]) + 1; return c if (l[c - 1] - L) >= (L - l[c]) else c - 1
rows = {o: [] for o in OPT}
for m in range(10):
    L = TR['muon'][m, 1]; rows['muon'].append(C['muon'][m, 1])
    for o in ('sgd', 'adam'):
        for s in range(10):
            if s != m and near_step(o, s, L) is not None: rows[o].append(C[o][s, near_step(o, s, L)])
for o in OPT:
    r = np.array(rows[o]); print(f'    {o:4s}: loss on val chars {r[:, 0].mean():.3f} | use {r[:, 1].mean():.4f} | gain total {r[:, 2].mean():+.3f} ({r[:, 2].min():+.3f}..{r[:, 2].max():+.3f}) = char {r[:, 3].mean():+.3f} + rest {r[:, 4].mean():+.3f} | loss of the position averaged prediction {(r[:, 0] + r[:, 2]).mean():.3f} | JS to letter frequencies {r[:, 5].mean():.3f} ({r[:, 5].min():.3f}..{r[:, 5].max():.3f})')
c0 = C['muon'][:, 0]; print(f'    start: loss {c0[:, 0].mean():.3f} | gain total {c0[:, 2].mean():+.3f} = char {c0[:, 3].mean():+.3f} + rest {c0[:, 4].mean():+.3f} | loss of the position averaged prediction {(c0[:, 0] + c0[:, 2]).mean():.3f}')
print('  share of the loss drop since the start (on the validation characters) that comes from the position averaged prediction getting better, per optimizer at that matched point')
for o in OPT:
    r = np.array(rows[o]); l0 = c0[:, 0].mean(); m0 = (c0[:, 0] + c0[:, 2]).mean(); drop = l0 - r[:, 0].mean(); dm = m0 - (r[:, 0] + r[:, 2]).mean()
    print(f'    {o:4s}: total drop {drop:.3f}; from the averaged prediction {dm:.3f} ({dm / drop:.0%}); from context {drop - dm:.3f} ({1 - dm / drop:.0%})')

print('\n=== (b) seed averaged predictor of each optimizer at each step (mean of the 10 runs\' probabilities)')
W = {o: np.zeros((T, 10, 10)) for o in OPT}
for o in OPT:
    for t in range(T): W[o][t] = js_all(torch.stack([P[o][s][t] for s in range(10)]))
def ens(o, t, k): return torch.stack([P[o][s][t] for s in np.flatnonzero(k)]).mean(0)
def wmean(o, t, k): i = np.flatnonzero(k); return W[o][t][np.ix_(i, i)][~np.eye(len(i), dtype=bool)].mean()
full = np.ones(10, bool); EL = {o: np.array([nll(ens(o, t, full)) for t in range(T)]) for o in OPT}; RL = {o: C[o][:, :, 0].mean(0) for o in OPT}
for o in OPT:
    print(f'  {o}: loss of the averaged predictor on the validation characters, steps 0..12: ' + ' '.join(f'{v:.3f}' for v in EL[o][:13]))
    print(f'  {o}: mean loss of the single runs,                              steps 0..12: ' + ' '.join(f'{v:.3f}' for v in RL[o][:13]))
    cc = [ctx(ens(o, t, full)) for t in range(13)]; print(f'  {o}: averaged predictor, gain from context total / char / rest, steps 0..12: ' + ' '.join(f'{c[2]:+.3f}/{c[3]:+.3f}/{c[4]:+.3f}' for c in cc))
print('  JS between the averaged Muon predictor at step 1 and the averaged SGD / Adam predictor at step t, minus the leftover seed noise (within / 2n each)')
def ens_js(x, t, k, tm=1):
    n = k.sum(); return js_pair(ens('muon', tm, k), ens(x, t, k)) - (wmean('muon', tm, k) + wmean(x, t, k)) / (2 * n)
for x in ('sgd', 'adam'):
    f, s, lo = jk(lambda k: np.array([ens_js(x, t, k) for t in range(1, T)])); j = int(np.argmin(f))
    print(f'    {x}: steps 1..20: ' + ' '.join(f'{v:.4f}' for v in f)); print(f'         smallest {f[j]:.4f}±{s[j]:.4f} at step {j + 1} (averaged {x} predictor loss there {EL[x][j + 1]:.3f}, single run loss {RL[x][j + 1]:.3f})')
    def matched(k):
        lm = nll(ens('muon', 1, k)); lx = np.array([nll(ens(x, t, k)) for t in range(T)]); c = int(np.flatnonzero(lx[1:] <= lm)[0]) + 1; w = (lx[c - 1] - lm) / (lx[c - 1] - lx[c])
        dh, dl = ens_js(x, c - 1, k), ens_js(x, c, k); mv = js_pair(ens(x, c - 1, k), ens(x, c, k)); return np.array([(1 - w) * dh + w * dl - w * (1 - w) * mv, dh, dl, c, lm])
    f, s, lo = jk(matched); print(f'         matched on the loss of the averaged predictors ({f[4]:.3f}): {x} first gets there at step {f[3]:.0f}; JS chord {f[0]:.4f}±{s[0]:.4f}, just above {f[1]:.4f}±{s[1]:.4f}, just below {f[2]:.4f}±{s[2]:.4f}')
print('  the same for SGD against Adam (averaged predictors): JS minus leftover noise, SGD step (rows 3..12) against the Adam step with the nearest averaged loss')
for ts in range(3, 13):
    ta = int(np.argmin(np.abs(EL['adam'][1:] - EL['sgd'][ts]))) + 1
    f, s, lo = jk(lambda k: js_pair(ens('sgd', ts, k), ens('adam', ta, k)) - (wmean('sgd', ts, k) + wmean('adam', ta, k)) / (2 * k.sum()))
    print(f'    sgd step {ts} (averaged loss {EL["sgd"][ts]:.3f}) vs adam step {ta} ({EL["adam"][ta]:.3f}): {f:.4f}±{s:.4f}')

print('\n=== (c) nearest point matching at Muon step 1 (squared hellinger, every save with step >= 1 up to the first save at or below 2.60)')
S = {}; ST = {}; LS = {}
for o in OPT:
    for s in range(10):
        m = MT[o, s]; below = np.flatnonzero(m['train'] <= 2.60); last = int(below[0]); keep = np.arange(1, last + 1)
        S[o, s] = to_p(preds(o, s)[torch.as_tensor(keep), :16].flatten(1, 2).numpy()).sqrt().flatten(1); ST[o, s] = m['step'][keep]; LS[o, s] = m['train'][keep]
def hd(a, b): return 1 - (a @ b.T).numpy() / 4096
A1 = {m: S['muon', m][0:1] for m in range(10)}
for x in ('sgd', 'adam'):
    near = {}; b = np.full((10, 10), np.nan); wa = np.full((10, 10), np.nan); wx = np.full((10, 10, 10), np.nan); st = []; ls = []
    XX = {(i, j): hd(S[x, i], S[x, j]) for i in range(10) for j in range(10) if i != j}
    for m in range(10):
        for r in range(10):
            if r == m: continue
            d = hd(A1[m], S[x, r])[0]; near[m, r] = int(d.argmin()); b[m, r] = d.min(); st.append(ST[x, r][near[m, r]]); ls.append(LS[x, r][near[m, r]])
            wa[m, r] = hd(A1[m], S['muon', r])[0].min()
        for r in range(10):
            for r2 in range(10):
                if r != m and r2 != m and r != r2: wx[m, r, r2] = XX[r, r2][near[m, r]].min()
    def f_(k):
        i = np.flatnonzero(k); v = []
        for m in i:
            o = i[i != m]; v.append([np.nanmean(b[m, o]), np.nanmean(wx[m][np.ix_(o, o)]), np.nanmean(wa[m, o])])
        v = np.mean(v, 0); return np.array([v[0] - (v[1] + v[2]) / 2, v[0], v[1], v[2], v[0] - max(v[1], v[2])])
    f, s, lo = jk(f_)
    print(f'  vs {x}: excess {f[0]:+.4f}±{s[0]:.4f}; between {f[1]:.4f}, within {x} {f[2]:.4f}, within muon {f[3]:.4f}; between minus the larger within {f[4]:+.4f}±{s[4]:.4f}; nearest {x} save at step median {np.median(st):.0f} ({min(st)}..{max(st)}), loss mean {np.mean(ls):.3f}')
print('done', round(time.time() - t0), 's')
