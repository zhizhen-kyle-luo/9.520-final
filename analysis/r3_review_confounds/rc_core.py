# reviewer recomputation of K1, K2, K3 from own distance cache (dist_tr01 / tr02 / va02 built by rc_dist.py from raw predictions)
import pickle, itertools, numpy as np
from rc_lib import *
D = Dist('tr01'); S10 = list(range(10)); S6 = list(range(6)); PAIRS = [('sgd', 'adam'), ('sgd', 'muon'), ('adam', 'muon')]
R = band(1.26, 2.50)
def ok_(a, b, seeds=S10, d=D, mask=R, **kw): return mask & ~np.isnan(d.ex(a, b, seeds, **kw))
def mean_ex(a, b, seeds, ok, d=D, **kw): return d.ex(a, b, seeds, **kw)[ok].mean()

print('=== 0. does the audit distance file that r3_confounds used agree with distances recomputed from raw predictions?')
X = pickle.load(open(f'{HERE}/dist.pkl', 'rb')); TJ = X['TJ']
G = np.array([round(4.1 - 0.1 * i, 2) for i in range(15)] + [round(2.68 - 0.02 * i, 2) for i in range(75)])[TJ]
assert X['train01']['runs'] == D.runs and np.allclose(G, TG)
for k in 'JH':
    a, b = X['train01'][k].astype(float), getattr(D, k)
    print(f'  {k}: nan pattern equal {np.array_equal(np.isnan(a), np.isnan(b))}; largest |difference| {np.nanmax(np.abs(a - b)):.2e}; matched save index equal {np.array_equal(X["train01"]["sel"], D.sel)}')

print('\n=== 1. K1: excess, mean over targets 2.50..1.26 that every run of the pair matches (tolerance 0.01), 16 validation windows, 10 seeds')
for key, nm in [('J', 'JS'), ('H', 'sq Hellinger')]:
    for a, b in PAIRS:
        ok = ok_(a, b); v, se = jack(lambda s: mean_ex(a, b, s, ok, key=key), S10)
        bt, wa, wb = D.parts(a, b, S10, key=key)
        print(f'  {nm:12s} {a}-{b}: {v:.4f} +- {se:.4f} ({ok.sum()} targets; between {bt[ok].mean():.4f}, within {a} {wa[ok].mean():.4f}, within {b} {wb[ok].mean():.4f})')
print('  split half check of the seed standard error (126 splits of 10 seeds into 5 and 5)')
for a, b in PAIRS:
    ok = ok_(a, b); d2 = []
    for h in itertools.combinations(S10, 5):
        if 0 in h: d2.append((mean_ex(a, b, list(h), ok) - mean_ex(a, b, [s for s in S10 if s not in h], ok)) ** 2)
    print(f'    {a}-{b}: implied se of the 10 seed excess {np.sqrt(np.mean(d2) / 4):.5f}')
print('  permutation of optimizer labels within seed (all 1,024 swaps): rank of the true range mean')
for a, b in PAIRS:
    ok = ok_(a, b); B = D.block(a, b, S10)[ok]; n = 10; off = ~np.eye(n, dtype=bool); vals = []
    for sw in itertools.product([0, 1], repeat=n):
        idx = np.array([i + n * s for i, s in enumerate(sw)] + [i + n * (1 - s) for i, s in enumerate(sw)]); Bp = B[:, idx][:, :, idx]
        vals.append((Bp[:, :n, n:][:, off].mean(1) - (Bp[:, :n, :n][:, off].mean(1) + Bp[:, n:, n:][:, off].mean(1)) / 2).mean())
    vals = np.array(vals); print(f'    {a}-{b}: true {vals[0]:.4f}; swaps with a value at least as large: {(vals >= vals[0] - 1e-12).sum()} of 1024; largest other {np.sort(vals)[-3]:.4f}')

print('\n=== 2. error bars: seeds, test windows, and both (question g)')
print('  per window excess e[w] (range mean). seed jackknife pseudo values per window give a seed x window table;')
print('  total variance of the mean = var(seed) + var(window) - var(interaction), the last term being what a plain quadrature sum counts twice')
for a, b in PAIRS:
    ok = ok_(a, b); n, W = 10, 16
    full_w = np.array([mean_ex(a, b, S10, ok, win=slice(w, w + 1)) for w in range(W)])
    loo = np.array([[mean_ex(a, b, [k for k in S10 if k != d], ok, win=slice(w, w + 1)) for w in range(W)] for d in S10])   # seeds x windows
    ps = n * full_w[None] - (n - 1) * loo                                           # pseudo values, seeds x windows
    row, col, gm = ps.mean(1), ps.mean(0), ps.mean()
    v_seed = row.var(ddof=1) / n; v_win = col.var(ddof=1) / W
    resid = ps - row[:, None] - col[None] + gm; v_int = (resid ** 2).sum() / ((n - 1) * (W - 1)) / (n * W)
    se_seed_direct = jack(lambda s: mean_ex(a, b, s, ok), S10)[1]; se_win_direct = full_w.std(ddof=1) / np.sqrt(W)
    print(f'  {a}-{b}: se seeds {np.sqrt(v_seed):.5f} (direct jackknife {se_seed_direct:.5f}); se windows {np.sqrt(v_win):.5f} (direct {se_win_direct:.5f}); interaction {np.sqrt(v_int):.5f}; '
          f'quadrature sum {np.sqrt(v_seed + v_win):.5f}; with the interaction removed once {np.sqrt(max(v_seed + v_win - v_int, 0)):.5f}; windows min {full_w.min():.4f} max {full_w.max():.4f}; all 16 positive {bool((full_w > 0).all())}')

print('\n=== 3. K3: ratio of the Muon pairs to SGD-Adam on the targets all 30 runs match')
ok3 = R & ~np.isnan(D.ex('sgd', 'adam', S10)) & ~np.isnan(D.ex('sgd', 'muon', S10)) & ~np.isnan(D.ex('adam', 'muon', S10))
for key in 'JH':
    for a, b in PAIRS[1:]:
        f = lambda s: mean_ex(a, b, s, ok3, key=key) / mean_ex('sgd', 'adam', s, ok3, key=key)
        v, se = jack(f, S10); v2, se2 = jack(lambda s: np.sqrt(f(s)), S10)
        print(f'  {key} {a}-{b} over sgd-adam, range mean ({ok3.sum()} targets): {v:.2f} +- {se:.2f}; as a distance {v2:.2f} +- {se2:.2f}')
w = band(1.50, 2.30) & ok3
for a, b in PAIRS[1:]:
    r = D.ex(a, b, S10)[w] / D.ex('sgd', 'adam', S10)[w]; rj = [jack(lambda s: D.ex(a, b, s)[j] / D.ex('sgd', 'adam', s)[j], S10) for j in np.flatnonzero(w)]
    lo = min(rj, key=lambda x: x[0]); print(f'  per target, loss 2.30..1.50 ({w.sum()} targets), JS {a}-{b} over sgd-adam: min {r.min():.2f} at {TG[w][r.argmin()]:.2f} (se {float(lo[1]):.2f}), max {r.max():.2f} at {TG[w][r.argmax()]:.2f}; as a distance {np.sqrt(r.min()):.2f} to {np.sqrt(r.max()):.2f}')
print('  per loss: excess sa, sm, am (JS) with jackknife se | am/sa, sm/sa | share of seed noise sa, sm, am')
for t in [2.68, 2.64, 2.60, 2.56, 2.52, 2.50, 2.48, 2.46, 2.44, 2.40, 2.36, 2.30, 2.26, 2.20, 2.12, 2.10, 2.00, 1.90, 1.80, 1.70, 1.60, 1.50, 1.40, 1.30, 1.28, 1.26, 1.22, 1.20]:
    j = ti(t); e = {p: jack(lambda s: D.ex(p[0], p[1], s)[j], S10) for p in PAIRS}
    sh = []
    for a, b in PAIRS:
        bt, wa, wb = D.parts(a, b, S10); sh.append(D.ex(a, b, S10)[j] / ((wa[j] + wb[j]) / 2))
    sa, sm, am = [float(e[p][0]) for p in PAIRS]
    print(f'    {t:.2f}: ' + ' '.join(f'{float(e[p][0]):.4f}+-{float(e[p][1]):.4f}' for p in PAIRS) + f' | {am / sa:4.1f} {sm / sa:4.1f} | ' + ' '.join(f'{100 * x:3.0f}%' for x in sh))
print('  triangle (squared Hellinger, range mean on the common targets): cosine of the angle at each corner')
def cosat(c, p, q, s):
    cp, cq, pq = (mean_ex(c, p, s, ok3, key='H'), mean_ex(c, q, s, ok3, key='H'), mean_ex(p, q, s, ok3, key='H')); return (cp + cq - pq) / (2 * np.sqrt(cp * cq))
for c, p, q in [('adam', 'sgd', 'muon'), ('sgd', 'adam', 'muon'), ('muon', 'sgd', 'adam')]:
    v, se = jack(lambda s: cosat(c, p, q, s), S10); print(f'    at {c}: {v:+.2f} +- {se:.2f}')
print('  Muon pair over SGD-Adam, window by window (range mean)')
for a, b in PAIRS[1:]:
    r = np.array([mean_ex(a, b, S10, ok3, win=slice(k, k + 1)) / mean_ex('sgd', 'adam', S10, ok3, win=slice(k, k + 1)) for k in range(16)])
    print(f'    {a}-{b}: min {r.min():.2f} max {r.max():.2f}')
print('  the same per window ratio restricted to loss 2.30..1.50 and at single losses (how many of 16 windows above 2)')
for a, b in PAIRS[1:]:
    row = f'    {a}-{b}: '
    for t in [2.3, 2.0, 1.8, 1.6, 1.5, 1.4, 1.3, 1.26]:
        j = ti(t); r = np.array([D.ex(a, b, S10, win=slice(k, k + 1))[j] / D.ex('sgd', 'adam', S10, win=slice(k, k + 1))[j] for k in range(16)])
        row += f'{t}: min {r.min():.1f}, {int((r > 2).sum())}/16 | '
    print(row)

print('\n=== 4. K2 robustness')
D2 = Dist('tr02'); V = Dist('va02')
print('  tolerance 0.02 (2.50..1.26): ' + '  '.join(f'{a}-{b} {mean_ex(a, b, S10, ok_(a, b, d=D2), d=D2):.4f} ({ok_(a, b, d=D2).sum()})' for a, b in PAIRS))
print('  4 training windows:          ' + '  '.join(f'{a}-{b} {mean_ex(a, b, S10, ok_(a, b), win=slice(16, 20)):.4f}' for a, b in PAIRS))
s7 = [0, 1, 2, 3, 5, 7, 9]
print('  without SGD seeds 4, 6, 8:   ' + '  '.join(f'{a}-{b} {mean_ex(a, b, s7, ok_(a, b)):.4f}' for a, b in PAIRS))
mis = np.stack([np.where(D.sel[i] >= 0, np.abs(log(*r)['save_train'][D.sel[i]] - TG), np.nan) for i, r in enumerate(D.runs)])   # runs x targets
for a, b in PAIRS:
    idx = [D.ri[a, s] for s in S10] + [D.ri[b, s] for s in S10]; ok5 = R & (np.nan_to_num(mis[idx], nan=9).max(0) <= 0.005)
    print(f'  tolerance 0.005 {a}-{b}: {mean_ex(a, b, S10, ok5):.4f} on {ok5.sum()} targets; tolerance 0.01 on all {ok_(a, b).sum()} targets {mean_ex(a, b, S10, ok_(a, b)):.4f}')
R162 = band(1.62, 2.50)
print('  matched on the 4 validation batches (tolerance 0.02), targets 2.50..1.62, against training matching (0.01) on 2.50..1.62')
for a, b in PAIRS:
    okv = ok_(a, b, d=V, mask=R162); okt = ok_(a, b, mask=R162)
    v, se = jack(lambda s: mean_ex(a, b, s, okv, d=V), S10)
    print(f'    {a}-{b}: validation matched {v:.4f} +- {se:.4f} ({okv.sum()} targets); training matched {mean_ex(a, b, S10, okt):.4f} ({okt.sum()} targets)')
print('  half rates for both, seeds 0 to 5, targets 2.50..1.62: validation matched, and training matched on the targets all four arms match')
for a, b in PAIRS:
    okv = ok_(a + '2', b + '2', S6, d=V, mask=R162) & ok_(a, b, S6, d=V, mask=R162)
    okt = ok_(a + '2', b + '2', S6, mask=R162) & ok_(a, b, S6, mask=R162) & ok_(a, b + '2', S6, mask=R162) & ok_(a + '2', b, S6, mask=R162)
    print(f'    {a}-{b}: validation matched half-half {mean_ex(a + "2", b + "2", S6, okv, d=V):.4f} against picked-picked {mean_ex(a, b, S6, okv, d=V):.4f} ({okv.sum()} targets) | '
          f'training matched half-half {mean_ex(a + "2", b + "2", S6, okt):.4f}, picked-half {mean_ex(a, b + "2", S6, okt):.4f}, half-picked {mean_ex(a + "2", b, S6, okt):.4f}, picked-picked {mean_ex(a, b, S6, okt):.4f} ({okt.sum()} targets)')
