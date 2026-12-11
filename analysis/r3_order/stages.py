"""K10 rebuilt: how close each optimizer comes to each counting model, with yardsticks (distance between two seeds,
distance between counting models), with confidence removed (best temperature, top guess agreement), with other
smoothing, and with every early step of muon. caches plus, for the earliest saves only, the saved predictions (mmap).
run: bash local/analysis/heavy.sh .venv/bin/python local/analysis/r3_order/stages.py > local/analysis/r3_order/stages.out"""
import sys, os, itertools, torch; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '../r3_order'))
torch.set_num_threads(2)
from lib import *
np.set_printoptions(linewidth=250, precision=4, suppress=True)
ARMS = {'sgd': S10, 'adam': S10, 'muon': S10, 'sgd2': S6, 'adam2': S6, 'muon2': S6, 'emb': S6, 'mom09': S6}
NAMES = ['1 letter (frequencies)', '2 letter (pairs)', '3 letter', '4 letter', '5 letter']
def js(p, q):
    """p, q probabilities [..., 65] -> js in nats"""
    m = 0.5 * (p + q); return 0.5 * ((p * (np.log(p + 1e-30) - np.log(m + 1e-30))).sum(-1) + (q * (np.log(q + 1e-30) - np.log(m + 1e-30))).sum(-1))
Q = NGP[:, :NV]                                             # counting model predictions on the test characters
print('== yardsticks. mean JS between counting models on the 4,096 test characters (nats; the largest possible value is 0.693)')
print(np.array([[js(Q[a], Q[b]).mean() for b in range(5)] for a in range(5)]))
print('   JS between the uniform prediction and the 1 letter model:', round(float(js(np.full(65, 1 / 65), UNI)), 4))
print('   validation loss of the counting models on the 16 chunks:', NGL[:, :NV].mean(1).round(3))

R = {(a, s): run(a, s, ('save_step', 'save_train', 'js', 'top')) for a, ss in ARMS.items() for s in ss}
J = {k: r['js'][:, :NV].astype(np.float64).mean(1) for k, r in R.items()}             # [saves, 5]
print('\n== 1. closest approach to each counting model over ALL saves of a run: mean over seeds of the smallest JS (range over seeds),')
print('      then the median step and the mean training loss where it happens')
for n in range(5):
    print(f'  {NAMES[n]}')
    for a, ss in ARMS.items():
        mn = np.array([J[a, s][:, n].min() for s in ss]); i = [J[a, s][:, n].argmin() for s in ss]
        st = [R[a, s]['save_step'][k] for s, k in zip(ss, i)]; tl = [R[a, s]['save_train'][k] for s, k in zip(ss, i)]
        print(f'    {a:6s} {mn.mean():.4f} ({mn.min():.4f} to {mn.max():.4f}) at step {np.median(st):.0f} ({min(st)} to {max(st)}), loss {np.mean(tl):.2f} ({min(tl):.2f} to {max(tl):.2f})')
print('\n== 2. every early save of muon (it has one at every step 0 to 20): mean over 10 seeds of training loss, JS to the 1, 2, 3 letter models')
for a in ['muon', 'emb', 'muon2', 'adam', 'sgd']:
    ss = ARMS[a]; print(f'  {a}')
    for st in list(range(0, 21)) + [25, 30, 35, 40, 50, 60, 80, 100]:
        v = [(R[a, s]['save_train'][k], *J[a, s][k, :3]) for s in ss for k in np.where(R[a, s]['save_step'] == st)[0][:1]]
        if v: v = np.array(v); print(f'    step {st:3d} (n={len(v):2d}) loss {v[:, 0].mean():.3f} | JS to 1 letter {v[:, 1].mean():.4f} (min {v[:, 1].min():.4f}) | 2 letter {v[:, 2].mean():.4f} (min {v[:, 2].min():.4f}) | 3 letter {v[:, 3].mean():.4f}')

print('\n== 3. at the same training loss on the grid: JS to each model, mean over seeds ± se, and muon minus adam with seeds below 0')
G = [3.3, 3.2, 3.1, 3.0, 2.9, 2.8, 2.7, 2.64, 2.6, 2.56, 2.52, 2.5, 2.48, 2.46, 2.44, 2.4, 2.36, 2.3, 2.2, 2.1, 2.0, 1.9, 1.8, 1.7, 1.6, 1.5, 1.4, 1.3, 1.26]
def atg(a, s, v):
    i = match(R[a, s]['save_train'], G); o = v[np.maximum(i, 0)].astype(float); o[i < 0] = np.nan; return o
for n in range(5):
    print(f'  {NAMES[n]}')
    V = {a: np.array([atg(a, s, J[a, s][:, n]) for s in S10]) for a in MAIN}
    for j, t in enumerate(G):
        line = f'    {t:.2f} ' + ' '.join(f'{a} {np.nanmean(V[a][:, j]):.4f}±{np.nanstd(V[a][:, j], ddof=1) / np.sqrt((~np.isnan(V[a][:, j])).sum()):.4f}(n={(~np.isnan(V[a][:, j])).sum()})' if (~np.isnan(V[a][:, j])).sum() > 1 else f'{a} n<2' for a in MAIN)
        d = V['muon'][:, j] - V['adam'][:, j]; d = d[~np.isnan(d)]
        print(line + (f' | muon-adam {d.mean():+.4f} below 0 in {(d < 0).sum()}/{len(d)}' if len(d) else ''))
print('\n== 4. range means, own code. JS to the 3 letter model over training loss 2.30 to 1.80, per seed means')
W = [g for g in np.round(np.arange(2.30, 1.79, -0.02), 2)]
def rng(a, s, n, W=W):
    i = match(R[a, s]['save_train'], W); return J[a, s][i[i >= 0], n].mean()
for n, (lo, hi) in [(2, (1.8, 2.3)), (3, (1.6, 2.2)), (4, (1.5, 2.1)), (1, (2.44, 2.56))]:
    Wn = [g for g in np.round(np.arange(hi, lo - 0.01, -0.02), 2)]
    v = {a: np.array([rng(a, s, n, Wn) for s in ss]) for a, ss in ARMS.items()}
    print(f'  {NAMES[n]}, loss {hi} to {lo}: ' + ' '.join(f'{a} {v[a].mean():.4f}±{v[a].std(ddof=1) / np.sqrt(len(v[a])):.4f}' for a in ARMS))
    for a, b in [('muon', 'adam'), ('muon', 'sgd'), ('sgd', 'adam')]:
        d = v[a] - v[b]; print(f'      {a} minus {b}: {d.mean():+.4f}±{d.std(ddof=1) / np.sqrt(10):.4f}, below 0 in {(d < 0).sum()}/10')
    for a in ['muon2', 'emb', 'mom09']:
        d = v[a] - v['adam'][:6]; d0 = v['muon'][:6] - v['adam'][:6]; print(f'      {a} minus adam (seeds 0 to 5): {d.mean():+.4f}, that is {d.mean() / d0.mean():.0%} of muon minus adam on the same seeds ({d0.mean():+.4f})')
print('\n== 5. steps taken between training loss 2.56 and 2.44 (the plateau), median over seeds (range)')
for a, ss in ARMS.items():
    v = []
    for s in ss:
        i = match(R[a, s]['save_train'], [2.56, 2.44])
        if (i >= 0).all(): v.append(R[a, s]['save_step'][i[1]] - R[a, s]['save_step'][i[0]])
    print(f'  {a:6s} {np.median(v):.0f} ({min(v)} to {max(v)}), n={len(v)}')

print('\n== 6. confidence free check: how often the top guess of the network equals the top guess of the counting model (test characters)')
qtop = Q.argmax(-1)
GG = [2.56, 2.5, 2.46, 2.4, 2.3, 2.2, 2.1, 2.0, 1.9, 1.8, 1.6, 1.4]
for n in [0, 1, 2, 3]:
    print(f'  {NAMES[n]}')
    V = {a: np.array([(lambda i: np.where(i >= 0, (R[a, s]['top'][np.maximum(i, 0)][:, :NV] == qtop[n]).mean(1), np.nan))(match(R[a, s]['save_train'], GG)) for s in ss]) for a, ss in ARMS.items()}
    for j, t in enumerate(GG):
        d = V['muon'][:, j] - V['adam'][:, j]; d = d[~np.isnan(d)]
        print(f'    {t:.2f} ' + ' '.join(f'{a} {np.nanmean(V[a][:, j]):.3f}' for a in ARMS) + f' | muon-adam {d.mean():+.4f} above 0 in {(d > 0).sum()}/{len(d)}')

print('\n== 7. confidence removed: each network rescaled by the temperature that brings it CLOSEST to the counting model (full')
print('      distributions kept in the cache at 7 losses). JS raw -> JS at the best temperature (best temperature), mean over seeds')
KEEP = [2.6, 2.5, 2.4, 2.2, 2.0, 1.8, 1.4]; Ts = np.linspace(0.5, 1.6, 23)
def lsm(a): a = a - a.max(-1, keepdims=True); return a - np.log(np.exp(a).sum(-1, keepdims=True))
FULL = {}
res = {}
for a, ss in ARMS.items():
    for s in ss:
        f = run(a, s, ('full',))['full'][:, :NV].astype(np.float64); FULL[a, s] = f.astype(np.float32)
        for k in range(7):
            if np.isnan(f[k]).any(): continue
            for n in [1, 2, 3]:
                v = [js(np.exp(lsm(f[k] / T)), Q[n]).mean() for T in Ts]; res[a, s, k, n] = (js(np.exp(lsm(f[k])), Q[n]).mean(), min(v), Ts[int(np.argmin(v))])
for n in [1, 2, 3]:
    print(f'  {NAMES[n]}')
    for k, t in enumerate(KEEP):
        line = f'    loss {t}: '
        for a, ss in ARMS.items():
            v = np.array([res[a, s, k, n] for s in ss if (a, s, k, n) in res]); line += f'{a} {v[:, 0].mean():.4f}->{v[:, 1].mean():.4f} (T {v[:, 2].mean():.2f}) '
        dm = np.array([res['muon', s, k, n][1] - res['adam', s, k, n][1] for s in S10 if ('muon', s, k, n) in res and ('adam', s, k, n) in res])
        dr = np.array([res['muon', s, k, n][0] - res['adam', s, k, n][0] for s in S10 if ('muon', s, k, n) in res and ('adam', s, k, n) in res])
        print(line + f'| muon-adam raw {dr.mean():+.4f} ({(dr < 0).sum()}/{len(dr)} below 0), at best T {dm.mean():+.4f} ({(dm < 0).sum()}/{len(dm)} below 0)')
print('\n== 8. yardstick: JS between two seeds of the same optimizer at the same loss (mean over the 45 pairs), from the same kept distributions')
for k, t in enumerate(KEEP):
    line = f'    loss {t}: '
    for a in MAIN:
        P = [np.exp(lsm(FULL[a, s][k].astype(np.float64))) for s in S10 if not np.isnan(FULL[a, s][k]).any()]
        line += f'{a} {np.mean([js(P[i], P[j]).mean() for i, j in itertools.combinations(range(len(P)), 2)]):.4f} (n={len(P)}) '
    print(line)

print('\n== 9. other smoothing of the counting models (pseudo count 0.01, 0.1, 1.0; 0.1 is the one used everywhere else)')
sys.path.insert(0, f'{ROOT}/analysis/order'); import cache as C
text = open(f'{ROOT}/input.txt').read(); data = np.array([CHARS.index(c) for c in text]); train = data[:int(0.9 * len(data))]
tabs = C.ngram_tables(train, 65)
for sm in [0.01, 0.1, 1.0]:
    Qs = C.ngram_predict(tabs, X, 65, sm).reshape(5, 5120, 65)[:, :NV]
    if sm == 0.1: print('    check: largest difference from the cached counting models', float(np.abs(Qs - Q).max()))
    for n, ks in [(1, [1, 2]), (2, [3, 4, 5]), (3, [4, 5])]:
        out = []
        for k in ks:
            v = {a: np.array([js(np.exp(lsm(FULL[a, s][k].astype(np.float64))), Qs[n]).mean() for s in S10 if not np.isnan(FULL[a, s][k]).any()]) for a in MAIN}
            ok = [s for s in S10 if not np.isnan(FULL['muon', s][k]).any() and not np.isnan(FULL['adam', s][k]).any()]
            d = np.array([js(np.exp(lsm(FULL['muon', s][k].astype(np.float64))), Qs[n]).mean() - js(np.exp(lsm(FULL['adam', s][k].astype(np.float64))), Qs[n]).mean() for s in ok])
            out.append(f'loss {KEEP[k]}: sgd {v["sgd"].mean():.4f} adam {v["adam"].mean():.4f} muon {v["muon"].mean():.4f} (muon-adam {d.mean():+.4f}, {(d < 0).sum()}/{len(d)} below 0)')
        print(f'    smoothing {sm}, {NAMES[n]}: ' + ' | '.join(out))
del FULL

print('\n== 10. the first saves read from the saved predictions: JS to the 1 letter model raw and at the best temperature, and the JS between two seeds')
def logp(a, s): return torch.load(f'{os.path.join(ROOT, os.environ.get("RUNS", "runs_v3"))}/{STEM[a]}_seed{s}_logprobs.pt', weights_only=True, mmap=True)
Ts2 = np.linspace(0.3, 2.0, 35); close = {}
for a in MAIN:
    rows = {}
    for s in S10:
        lp = logp(a, s); k0 = int(J[a, s][:, 0].argmin())
        steps = [k0] + [int(np.where(R[a, s]['save_step'] == st)[0][0]) for st in ([1, 2, 3, 4, 5, 6, 8, 10] if a == 'muon' else [])]
        for jj, k in enumerate(steps):
            f = lsm(lp[k, :16].float().flatten(0, 1).numpy().astype(np.float64))
            raw = js(np.exp(f), UNI).mean(); v = [js(np.exp(lsm(f / T)), UNI).mean() for T in Ts2]
            rawb = js(np.exp(f), Q[1]).mean(); vb = [js(np.exp(lsm(f / T)), Q[1]).mean() for T in Ts2]
            rows.setdefault(jj, []).append((R[a, s]['save_step'][k], R[a, s]['save_train'][k], raw, min(v), Ts2[int(np.argmin(v))], rawb, min(vb), Ts2[int(np.argmin(vb))]))
            if jj == 0: close[a, s] = np.exp(f).astype(np.float32)
        del lp
    for jj, v in rows.items():
        v = np.array(v); tag = 'closest approach to the 1 letter model' if jj == 0 else f'step {int(v[0, 0])}'
        print(f'  {a} {tag}: step {np.median(v[:, 0]):.0f}, loss {v[:, 1].mean():.3f} | JS to 1 letter raw {v[:, 2].mean():.4f} (min {v[:, 2].min():.4f}), at best T {v[:, 3].mean():.4f} (T {v[:, 4].mean():.2f}) | JS to 2 letter raw {v[:, 5].mean():.4f}, at best T {v[:, 6].mean():.4f} (T {v[:, 7].mean():.2f})')
    w = np.mean([js(close[a, i].astype(np.float64), close[a, j].astype(np.float64)).mean() for i, j in itertools.combinations(S10, 2)])
    print(f'  {a}: JS between two seeds, each at its closest approach to the 1 letter model: {w:.4f}')
for a, b in [('sgd', 'adam'), ('adam', 'muon'), ('sgd', 'muon')]:
    print(f'  JS between {a} and {b}, each at its closest approach to the 1 letter model, different seeds: {np.mean([js(close[a, i].astype(np.float64), close[b, j].astype(np.float64)).mean() for i in S10 for j in S10 if i != j]):.4f}')
