# job 2: the standard loss grid (K6, N2 ratios, N4, N5, N6, N7, N8) recomputed with my own excess and jackknife code
# distances: audit/dist.pkl (checked against raw predictions in j1_verify.out). 16 validation windows unless said
import sys, os, pickle, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '../r3_review_when'))
from rlib import *
np.set_printoptions(precision=4, suppress=True, linewidth=220)
X = pickle.load(open(f'{ROOT}/analysis/out/dist.pkl', 'rb')); g = GRID[X['TJ']]; MT = meta()
J = X['train02']['J'][..., :16].mean(-1).astype(float); H = X['train02']['H'][..., :16].mean(-1).astype(float)
JT = X['train02']['J'][..., 16:].mean(-1).astype(float); JW = X['train02']['J'].astype(float)
G3 = [np.arange(0, 10), np.arange(10, 20), np.arange(20, 30)]; PAIRS = [(0, 1), (0, 2), (1, 2)]; PN = {(0, 1): 'SA', (0, 2): 'SM', (1, 2): 'AM'}
def ti(t): return int(np.flatnonzero(np.isclose(g, t))[0])
def se_of(lo): n = len(lo); return np.sqrt((n - 1) / n * ((lo - lo.mean(0)) ** 2).sum(0))
def curve(D, p, keep=None): return np.array([exc(D[j], G3[p[0]], G3[p[1]], keep) for j in range(len(g))])     # [T, 4]
CU = {p: jk(lambda k, p=p: curve(J, p, k)) for p in PAIRS}; CH = {p: jk(lambda k, p=p: curve(H, p, k)) for p in PAIRS}
def share(c): return c[..., 0] / ((c[..., 2] + c[..., 3]) / 2)
fine = np.flatnonzero(g < 2.69); RANGE = np.flatnonzero((g <= 2.5 + 1e-9) & (g >= 1.26 - 1e-9))
print('are all 30 runs matched at every target from 2.70 down (tolerance 0.02):', bool((X['train02']['sel'][:, g < 2.71] >= 0).all()), '| targets in the range 2.50..1.26:', len(RANGE))

print('\n=== K6 table: JS excess ± jackknife se (share of seed noise)')
for t in [2.70, 2.64, 2.60, 2.56, 2.52, 2.48, 2.40, 2.30, 2.20, 2.12, 2.00, 1.80, 1.60, 1.40, 1.30, 1.28, 1.26, 1.24, 1.22, 1.20]:
    print(f'  {t:.2f} ' + ' | '.join(f'{PN[p]} {CU[p][0][ti(t), 0]:.4f}±{CU[p][1][ti(t), 0]:.4f} ({share(CU[p][0])[ti(t)]:.0%})' for p in PAIRS))
print('  range mean 2.50..1.26: ' + ' | '.join(f'{PN[p]} {CU[p][0][RANGE, 0].mean():.4f}±{se_of(CU[p][2][:, RANGE, 0].mean(1)):.4f}' for p in PAIRS))
print('  SA between 2.30 and 1.20: min', round(CU[0, 1][0][(g <= 2.3 + 1e-9), 0].min(), 4), 'max', round(CU[0, 1][0][(g <= 2.3 + 1e-9), 0].max(), 4), '| smallest SA anywhere below 2.70:', round(CU[0, 1][0][fine, 0].min(), 4), 'at', g[fine][CU[0, 1][0][fine, 0].argmin()])

def seed_contrib(D, p):
    """[10, T]: for seed i, its cross pairs (as A member and as B member) minus half of its within pairs. mean over seeds = excess"""
    A, B = G3[p[0]], G3[p[1]]; out = np.zeros((10, len(g)))
    for i in range(10):
        o = np.arange(10) != i
        out[i] = (D[:, A[i]][:, B[o]].mean(1) + D[:, B[i]][:, A[o]].mean(1)) / 2 - (D[:, A[i]][:, A[o]].mean(1) + D[:, B[i]][:, B[o]].mean(1)) / 2
    return out
print('\n=== the dip at the plateau')
for p in [(0, 2), (1, 2)]:
    f, s, lo = CU[p]; a, b = ti(2.64), ti(2.52); r = f[a, 0] / f[b, 0]; rl = lo[:, a, 0] / lo[:, b, 0]; sh = share(f); shl = share(lo); sc = seed_contrib(J, p)
    assert np.allclose(sc.mean(0)[fine], f[fine, 0])
    nw = sum((exc(JW[a, :, :, w], G3[p[0]], G3[p[1]])[0] > exc(JW[b, :, :, w], G3[p[0]], G3[p[1]])[0]) and (exc(JW[ti(2.2), :, :, w], G3[p[0]], G3[p[1]])[0] > exc(JW[b, :, :, w], G3[p[0]], G3[p[1]])[0]) for w in range(16))
    print(f'  {PN[p]}: 2.64 over 2.52 = {r:.2f}±{se_of(rl):.2f}; share of seed noise {sh[a]:.0%} -> {sh[b]:.0%}, drop {sh[a] - sh[b]:.0%}±{se_of(shl[:, a] - shl[:, b]):.0%}; seeds whose own curve is lower at 2.52 than at 2.64 and 2.20: {int(((sc[:, b] < sc[:, a]) & (sc[:, b] < sc[:, ti(2.2)])).sum())} of 10; windows: {nw} of 16')
    lowest = g[fine][np.argmin(f[fine, 0][g[fine] >= 2.40])]; print(f'       lowest excess between 2.68 and 2.40 at {lowest:.2f}; leave one out: {sorted(set(g[fine][np.argmin(l[fine, 0][g[fine] >= 2.40])] for l in lo))}')

print('\n=== the peak and the late shrink')
for p in [(0, 2), (1, 2), (0, 1)]:
    f, s, lo = CU[p]; jm = fine[np.argmax(f[fine, 0])]; lom = [g[fine[np.argmax(l[fine, 0])]] for l in lo]; sc = seed_contrib(J, p); scm = sorted(g[fine[np.argmax(c[fine])]] for c in sc)
    flat = [g[j] for j in fine if f[jm, 0] - f[j, 0] <= 2 * se_of(lo[:, jm, 0] - lo[:, j, 0])]
    sh = share(f); shl = share(lo); js_ = fine[np.argmax(sh[fine])]
    print(f'  {PN[p]}: highest JS excess {f[jm, 0]:.4f}±{s[jm, 0]:.4f} at {g[jm]:.2f}; leave one out peaks {min(lom):.2f}..{max(lom):.2f}; per seed curves peak at {scm}; within 2 se of the peak: {max(flat):.2f}..{min(flat):.2f}')
    print(f'       share of seed noise highest {sh[js_]:.0%} at {g[js_]:.2f} (below 2.69); at 2.70 {sh[ti(2.7)]:.0%}, 2.66 {sh[ti(2.66)]:.0%}, 2.20 {sh[ti(2.2)]:.0%}, 2.12 {sh[ti(2.12)]:.0%}')
    for t in (1.26, 1.20):
        j = ti(t); print(f'       peak / value at {t:.2f}: JS {f[jm, 0] / f[j, 0]:.2f}±{se_of(lo[:, jm, 0] / lo[:, j, 0]):.2f}; root of JS {np.sqrt(f[jm, 0] / f[j, 0]):.2f}; share of seed noise {sh[js_] / sh[j]:.2f}±{se_of(shl[:, js_] / shl[:, j]):.2f} (share at its own peak {g[js_]:.2f}); share at 2.20 over share at {t:.2f}: {sh[ti(2.2)] / sh[j]:.2f}; hellinger {CH[p][0][jm, 0] / CH[p][0][j, 0]:.2f}')
print('\n=== the last 0.1 nats: does the gap stop falling')
for p in PAIRS:
    f, s, lo = CU[p]; last = [ti(t) for t in (1.30, 1.28, 1.26, 1.24, 1.22, 1.20)]
    print(f'  {PN[p]} validation windows: ' + ' '.join(f'{g[j]:.2f} {f[j, 0]:.4f}±{s[j, 0]:.4f}' for j in last))
    for hi, lw in [(1.30, 1.20), (1.30, 1.26), (1.26, 1.20), (1.40, 1.30), (1.50, 1.40)]:
        d = f[ti(lw), 0] - f[ti(hi), 0]; dl = lo[:, ti(lw), 0] - lo[:, ti(hi), 0]; sc = seed_contrib(J, p); ns = int((sc[:, ti(lw)] > sc[:, ti(hi)]).sum())
        print(f'       change from {hi:.2f} to {lw:.2f}: {d:+.4f}±{se_of(dl):.4f} ({d / se_of(dl):+.1f} se); leave one out all same sign: {bool((np.sign(dl) == np.sign(d)).all())}; seeds whose own curve rises: {ns} of 10')
    fT, sT, loT = jk(lambda k, p=p: curve(JT, p, k))
    print(f'       training windows (1,024 characters): ' + ' '.join(f'{g[j]:.2f} {fT[j, 0]:.4f}±{sT[j, 0]:.4f}' for j in last) + f' | ratio train/val at 1.30 {fT[ti(1.3), 0] / f[ti(1.3), 0]:.2f}, 1.26 {fT[ti(1.26), 0] / f[ti(1.26), 0]:.2f}, 1.20 {fT[ti(1.2), 0] / f[ti(1.2), 0]:.2f}')
    print(f'       seed noise (mean within) at these targets: ' + ' '.join(f'{(f[j, 2] + f[j, 3]) / 2:.4f}' for j in last) + ' | between: ' + ' '.join(f'{f[j, 1]:.4f}' for j in last))

print('\n=== N2 ratios. Cortesi et al. define D as a ROOT distance (rms difference of predictions), W = mean D over seed pairs, C = mean D over cross pairs,')
print('    R = C / mean(W_A, W_B), R max = C / max(W_A, W_B), paired = same start cross distance / max(W). below: on JS (squared type, as the ledger) and on root JS')
def ratios(D, p, k):
    A, B = G3[p[0]], G3[p[1]]; i = np.flatnonzero(k); off = i[:, None] != i[None]; blk = D[np.ix_(A[i], B[i])]
    C = blk[off].mean(); Cs = np.diag(blk).mean(); wa = D[np.ix_(A[i], A[i])][off].mean(); wb = D[np.ix_(B[i], B[i])][off].mean()
    return np.array([C / ((wa + wb) / 2), C / max(wa, wb), Cs / ((wa + wb) / 2), Cs / max(wa, wb)])
for nm, D in (('JS (ledger)', J), ('root JS (as in the paper)', np.sqrt(J)), ('hellinger distance (root)', np.sqrt(np.maximum(H, 0)))):
    print(f'  {nm}: R | R max | same seed over mean W | same seed over max W')
    for p in PAIRS:
        row = f'    {PN[p]} '
        for t in (2.52, 2.20, 1.28, 1.20):
            f, s, lo = jk(lambda k: ratios(D[ti(t)], p, k)); row += f'{t:.2f}: ' + ' / '.join(f'{a:.2f}±{b:.2f}' for a, b in zip(f, s)) + ' | '
        f, s, lo = jk(lambda k: np.mean([ratios(D[j], p, k) for j in RANGE], 0)); row += 'range mean: ' + ' / '.join(f'{a:.2f}±{b:.2f}' for a, b in zip(f, s))
        print(row)

print('\n=== N4 geometry in squared hellinger (excess = squared distance between the mean embeddings)')
def geom(k, mask):
    e = {p: curve(H, p, k)[mask, 0].mean() for p in PAIRS}; sa, sm, am = e[0, 1], e[0, 2], e[1, 2]
    cosA = (sa + am - sm) / (2 * np.sqrt(sa * am)); t = (sa + sm - am) / (2 * sm); off = sa - t * t * sm
    return np.array([sa, sm, am, cosA, np.degrees(np.arccos(cosA)), t, off / sa])
for nm, mask in (('range 2.50..1.26', RANGE), ('2.70..2.52', np.flatnonzero((g <= 2.70 + 1e-9) & (g >= 2.52 - 1e-9))), ('2.30..1.80', np.flatnonzero((g <= 2.3 + 1e-9) & (g >= 1.8 - 1e-9))), ('at 1.20', np.array([ti(1.2)]))):
    f, s, lo = jk(lambda k: geom(k, mask))
    print(f'  {nm}: E(SA) {f[0]:.4f} E(SM) {f[1]:.4f} E(AM) {f[2]:.4f} | cos at Adam {f[3]:+.3f}±{s[3]:.3f}, angle {f[4]:.1f}±{s[4]:.1f} deg | position of Adam along SGD to Muon {f[5]:.3f}±{s[5]:.3f} | share of the squared SGD to Adam distance that is OFF that line {f[6]:.0%}±{s[6]:.0%}')
cw = [geom(np.ones(10, bool), RANGE)[3]]
for w in range(16):
    Hw = X['train02']['H'][..., w].astype(float); e = {p: np.mean([exc(Hw[j], G3[p[0]], G3[p[1]])[0] for j in RANGE]) for p in PAIRS}; cw.append((e[0, 1] + e[1, 2] - e[0, 2]) / (2 * np.sqrt(e[0, 1] * e[1, 2])))
print(f'  cos at Adam per validation window: min {min(cw[1:]):+.2f} max {max(cw[1:]):+.2f} mean {np.mean(cw[1:]):+.2f}')
d = np.array([CU[0, 2][0][j, 0] - CU[1, 2][0][j, 0] for j in range(len(g))]); print('  SM minus AM excess (JS) changes sign between', [(g[j], g[j + 1]) for j in range(len(g) - 1) if g[j] < 2.71 and d[j] * d[j + 1] < 0])

print('\n=== N5 seed noise per optimizer (JS within, different seeds)')
def wall(k, mask): i = np.flatnonzero(k); off = i[:, None] != i[None]; return np.array([np.mean([J[j][np.ix_(G3[o][i], G3[o][i])][off].mean() for j in mask]) for o in range(3)])
for nm, mask in (('2.50..1.26', RANGE), ('2.50..2.30', np.flatnonzero((g <= 2.5 + 1e-9) & (g >= 2.3 - 1e-9))), ('1.80..1.20', np.flatnonzero(g <= 1.8 + 1e-9))):
    f, s, lo = jk(lambda k: wall(k, mask)); r = lo[:, 2] / lo[:, 0]
    print(f'  {nm}: sgd {f[0]:.4f}±{s[0]:.4f} adam {f[1]:.4f}±{s[1]:.4f} muon {f[2]:.4f}±{s[2]:.4f}; muon over sgd {f[2] / f[0]:.2f}±{se_of(r):.2f}')

print('\n=== N6 same seed against different seed pairs across optimizers (JS): (different - same) / different')
for p in PAIRS:
    row = f'  {PN[p]} '
    for t in (2.80, 2.70, 2.60, 2.52, 2.40, 2.30, 2.20, 2.00, 1.60, 1.20):
        j = ti(t); blk = J[j][np.ix_(G3[p[0]], G3[p[1]])]
        if np.isnan(blk).any(): row += f'{t:.2f} n/a | '; continue
        def f_(k): i = np.flatnonzero(k); b = blk[np.ix_(i, i)]; return (b[~np.eye(len(i), dtype=bool)].mean() - np.diag(b).mean()) / b[~np.eye(len(i), dtype=bool)].mean()
        f, s, lo = jk(f_); row += f'{t:.2f} {f:+.0%}±{s:.0%} | '
    print(row)
    mask = np.flatnonzero((g <= 2.8 + 1e-9) & (g >= 2.52 - 1e-9)); ok = [j for j in mask if not np.isnan(J[j][np.ix_(G3[p[0]], G3[p[1]])]).any()]
    def f2(k): i = np.flatnonzero(k); v = [(lambda b: (b[~np.eye(len(i), dtype=bool)].mean() - np.diag(b).mean()) / b[~np.eye(len(i), dtype=bool)].mean())(J[j][np.ix_(G3[p[0]][i], G3[p[1]][i])]) for j in ok]; return np.mean(v)
    f, s, lo = jk(f2); print(f'       mean over the {len(ok)} targets from 2.80 to 2.52 where every run is matched: {f:+.0%}±{s:.0%}')

print('\n=== N7 arm with 3 times faster embeddings and output layer (seeds 0 to 5, tolerance 0.01, train01)')
R60 = X['train01']['runs']; RI = {r: i for i, r in enumerate(R60)}; J1 = X['train01']['J'][..., :16].mean(-1).astype(float)
def grp(a): return np.array([RI[a, s] for s in range(6)])
def band(lo_, hi_, pairs, k):
    """range means over the targets where all needed runs are matched: excess for each pair of arms"""
    need = sorted({a for p in pairs for a in p}); out = []; ok = []
    for j in np.flatnonzero((g <= hi_ + 1e-9) & (g >= lo_ - 1e-9)):
        idx = np.concatenate([grp(a) for a in need])
        if not np.isnan(J1[j][np.ix_(idx, idx)][~np.eye(len(idx), dtype=bool)]).any(): ok.append(j)
    return np.array([np.mean([exc(J1[j], grp(a), grp(b), k)[0] for j in ok]) for a, b in pairs]), len(ok)
for lo_, hi_ in [(2.52, 2.64), (2.44, 2.52), (2.30, 2.44), (1.80, 2.30), (1.26, 1.80), (1.26, 2.50)]:
    prs = [('adam', 'muon'), ('adam', 'emb'), ('sgd', 'muon'), ('sgd', 'emb'), ('muon', 'emb')]
    def f_(k):
        e, n = band(lo_, hi_, prs, k); return np.array([e[0], e[1], e[0] - e[1], (e[0] - e[1]) / e[0], e[2], e[3], e[2] - e[3], (e[2] - e[3]) / e[2], e[4]])
    f, s, lo = jk(f_, 6); n = band(lo_, hi_, prs, np.ones(6, bool))[1]
    print(f'  loss {hi_:.2f}..{lo_:.2f} ({n} targets): Adam gap, Muon {f[0]:.4f} -> arm {f[1]:.4f}: removed {f[2]:+.4f}±{s[2]:.4f} JS = {f[3]:.0%}±{s[3]:.0%} | SGD gap {f[4]:.4f} -> {f[5]:.4f}: removed {f[6]:+.4f}±{s[6]:.4f} = {f[7]:.0%}±{s[7]:.0%} | arm vs plain Muon excess {f[8]:.4f}±{s[8]:.4f}')
print('  steps of plain Muon and of the arm to reach a loss, median over seeds 0 to 5 (first save at or below the loss)')
for t in (2.64, 2.56, 2.52, 2.48, 2.44, 2.40, 2.30, 2.20):
    print(f'    {t:.2f}: ' + ' | '.join(f'{a} {np.median([MT[a, s]["step"][np.argmax(MT[a, s]["train"] <= t)] for s in range(6)]):.0f}' for a in ('muon', 'emb', 'adam', 'sgd')))

print('\n=== N8 validation loss (4 fixed validation batches, 65,536 characters) at matched training loss, same seed differences, se over 10 seeds')
def vat(a, s, t): m = MT[a, s]; i = m['grid'][int(np.flatnonzero(np.isclose(GRID, t))[0])]; return m['val'][i], m['train'][i]
for t in (2.70, 2.60, 2.52, 2.40, 2.20, 2.00, 1.80, 1.60, 1.40, 1.30, 1.26, 1.20):
    v = np.array([[vat(a, s, t)[0] - (vat(a, s, t)[1] - t) for s in range(10)] for a in ('sgd', 'adam', 'muon')])        # corrected for the small mismatch of the save
    row = f'  {t:.2f} val: sgd {v[0].mean():.3f} adam {v[1].mean():.3f} muon {v[2].mean():.3f} | '
    for nm, d in (('muon - sgd', v[2] - v[0]), ('adam - sgd', v[1] - v[0]), ('muon - adam', v[2] - v[1])): row += f'{nm} {d.mean():+.4f}±{d.std(ddof=1) / np.sqrt(10):.4f} ({int((d > 0).sum())}/10 positive) | '
    print(row)
m = np.flatnonzero((g <= 2.70 + 1e-9) & (g >= 2.52 - 1e-9)); d = np.mean([[vat('muon', s, t)[0] - vat('sgd', s, t)[0] for s in range(10)] for t in g[m]], 0)
print(f'  muon - sgd, mean over targets 2.70..2.52: {d.mean():+.4f}±{d.std(ddof=1) / np.sqrt(10):.4f}, positive in {int((d > 0).sum())} of 10 seeds')
