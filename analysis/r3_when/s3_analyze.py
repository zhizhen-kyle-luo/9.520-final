# effect size in three units, 10 seeds, jackknife over seeds. reads s3.npz (s3_compute.py), s4.npz (s4_compute.py)
# and the audit's dist.pkl (tolerance 0.02 saves)
#  1. share of seed noise (in s2_shape.out, repeated here at a few losses)
#  2. top guess disagreement between two models
#  3. equivalent training distance: the loss change D over which one optimizer's own AVERAGE prediction moves as far
#     as the gap between two optimizers. movement(L, D) = mean JS(seed i at L, seed j at L - D), i != j, minus the
#     average of the seed noise at L and at L - D: the same excess formula, between one optimizer at two losses
import sys, os, pickle, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '../r3_when'))
from wlib import *
X = pickle.load(open(f'{ROOT}/analysis/out/dist.pkl', 'rb'))
G = np.array([round(4.1 - 0.1 * i, 2) for i in range(15)] + [round(2.68 - 0.02 * i, 2) for i in range(75)]); g = G[X['TJ']]
J = X['train02']['J'][..., :16].mean(-1).astype(float); STEPJ = X['step']; del X
def tix(t): return int(np.abs(g - t).argmin())
S3 = np.load(f'{HERE}/s3.npz'); C, ANCH, DS = S3['C'], S3['anch'], S3['ds']; S4 = np.load(f'{HERE}/s4.npz'); D1, ACC, STEP1 = S4['D1'], S4['ACC'], S4['STEP1']
GR = [np.arange(10 * o, 10 * o + 10) for o in range(3)]; ON = ['sgd', 'adam', 'muon']
def jse(lo): return np.sqrt(0.9 * ((lo - lo.mean(0)) ** 2).sum(0))
def within(M, o, k): s = GR[o][k]; return M[np.ix_(s, s)][~np.eye(len(s), dtype=bool)].mean()
def move(o, ai, di, si, k):
    """movement of the average prediction of optimizer o between loss L and L -/+ D; also same run JS and seed noise at both ends"""
    c = C[o, ai, di, si]
    if np.isnan(c).any(): return np.full(5, np.nan)
    s = np.flatnonzero(k); cc = c[np.ix_(s, s)]; off = ~np.eye(len(s), dtype=bool); L = ANCH[ai]; L2 = L + (-1, 1)[si] * DS[di]
    w1, w2 = within(J[tix(L)], o, k), within(J[tix(L2)], o, k)
    return np.array([cc[off].mean() - (w1 + w2) / 2, np.diag(cc).mean(), cc[off].mean(), w1, w2])
def exc_pair(a, b, L, k): return excess(J[tix(L)], GR[a], GR[b], k)[0]

print('=== 1. movement of one optimizer along its own training: for anchor loss L and loss drop D (later in training)')
print('  columns per D: movement of the average prediction (the excess between the optimizer at L and itself at L - D) ± se | one run against itself | seed i at L against seed j at L - D')
for ai, L in enumerate(ANCH):
    for o in range(3):
        row = f'  L {L:.2f} {ON[o]:4s} (seed noise {within(J[tix(L)], o, np.ones(10, bool)):.4f}): '
        for di, d in enumerate(DS):
            if d not in (0.02, 0.04, 0.08, 0.12, 0.2, 0.3, 0.44): continue
            full, se, lo = jack(lambda k: move(o, ai, di, 0, k))
            if np.isnan(full[0]): continue
            row += f'D {d:.2f}: {full[0]:.4f}±{se[0]:.4f} | {full[1]:.4f} | {full[2]:.4f}   '
        print(row)

def equiv(o, ai, si, target, k):
    """loss change D at which the movement of optimizer o from the anchor equals target (linear interpolation, 0 at D = 0)"""
    xs, ys = [0.0], [0.0]
    for di, d in enumerate(DS):
        v = move(o, ai, di, si, k)[0]
        if np.isnan(v): break
        xs.append(d); ys.append(v)
    xs, ys = np.array(xs), np.maximum.accumulate(np.array(ys))
    if len(xs) < 2: return np.nan
    if target > ys[-1]: return np.inf
    return float(np.interp(target, ys, xs))
print('\n=== 2. equivalent training distance: the gap between two optimizers at loss L equals the movement of one optimizer over D nats')
print('  per pair: excess at L; then D in units of each of the two optimizers, looking later in training (to L - D) and earlier (to L + D). "> x" = more than the largest D measured')
def fmt(o, ai, si, a, b):
    L = ANCH[ai]; full, se, lo = jack(lambda k: equiv(o, ai, si, exc_pair(a, b, L, k), k))
    avail = [d for di, d in enumerate(DS) if not np.isnan(C[o, ai, di, si]).any()]
    if not avail: return 'n/a'
    if not np.isfinite(full): return f'> {max(avail):.2f}'
    if not np.isfinite(lo).all(): return f'{full:.3f} (se n/a)'
    return f'{full:.3f}±{se:.3f}'
for ai, L in enumerate(ANCH):
    for a, b in PAIRS:
        e = exc_pair(a, b, L, np.ones(10, bool))
        print(f'  L {L:.2f} {PNAME[a, b]:9s} excess {e:.4f}: ' + ' | '.join(f'{ON[o]} later {fmt(o, ai, 0, a, b)}, earlier {fmt(o, ai, 1, a, b)}' for o in (a, b)))

print('\n=== 3. top guess disagreement between two models on the 4,096 validation characters (tolerance 0.02 saves), jackknife se')
print('  loss | top guess correct sgd adam muon | two seeds of one optimizer: sgd adam muon | one run against itself 0.02 nats later: sgd adam muon | two optimizers (different seeds): sgd-adam sgd-muon adam-muon | excess of each pair ± se')
def top_row(j, k):
    w = [within(D1[j], o, k) for o in range(3)]; b = []; e = []
    for a, bb in PAIRS:
        ex, bt, wa, wb = excess(D1[j], GR[a], GR[bb], k); b.append(bt); e.append(ex)
    return np.array(w + b + e)
for t in [2.70, 2.64, 2.52, 2.40, 2.30, 2.20, 2.12, 2.00, 1.80, 1.60, 1.50, 1.40, 1.30, 1.26, 1.20]:
    j = tix(t); full, se, lo = jack(lambda k: top_row(j, k))
    print(f'  {t:.2f} | ' + ' '.join(f'{ACC[j, GR[o]].mean():.1%}' for o in range(3)) + ' | ' + ' '.join(f'{full[o]:.1%}' for o in range(3)) + ' | ' + ' '.join(f'{np.nanmean(STEP1[j, GR[o]]):.1%}' for o in range(3))
          + ' | ' + ' '.join(f'{full[3 + i]:.1%}' for i in range(3)) + ' | ' + ' '.join(f'{full[6 + i]:+.1%}±{se[6 + i]:.1%}' for i in range(3)))
RANGE = np.flatnonzero((g <= 2.5) & (g >= 1.26))
full, se, lo = jack(lambda k: np.mean([top_row(j, k) for j in RANGE], 0))
print('  range mean 2.50..1.26: two seeds ' + ' '.join(f'{ON[o]} {full[o]:.1%}±{se[o]:.1%}' for o in range(3)) + ' | two optimizers ' + ' '.join(f'{PNAME[p]} {full[3 + i]:.1%}±{se[3 + i]:.1%}' for i, p in enumerate(PAIRS))
      + ' | excess ' + ' '.join(f'{PNAME[p]} {full[6 + i]:+.2%}±{se[6 + i]:.2%}' for i, p in enumerate(PAIRS)))

print('\n=== 4. the three units side by side at selected losses: JS excess, share of seed noise, top guess excess (points), equivalent training distance (nats, in the first then the second optimizer of the pair, looking later)')
for t in [2.64, 2.52, 2.40, 2.30, 2.20, 2.12, 2.00, 1.80, 1.60, 1.40, 1.30, 1.26]:
    ai = int(np.abs(ANCH - t).argmin()); j = tix(t); row = f'  {t:.2f} '
    for i, (a, b) in enumerate(PAIRS):
        ex, bt, wa, wb = excess(J[j], GR[a], GR[b]); te = excess(D1[j], GR[a], GR[b])[0]
        row += f'| {PNAME[a, b]} {ex:.4f}, {ex / ((wa + wb) / 2):.0%}, {te:+.1%}, {fmt(a, ai, 0, a, b)} / {fmt(b, ai, 0, a, b)} '
    print(row)

print('\n=== 5. what the seed noise is made of: one run against itself D nats later, against another seed D nats later')
print('  persistence = (JS to another seed D later minus JS to itself D later) / mean seed noise at the two losses: the share of the seed to seed')
print('  distance that still belongs to the run after D nats. 100% at D = 0. jackknife se. also the steps that D takes (median over seeds)')
C_ = pickle.load(open(f'{ROOT}/analysis/out/cache.pkl', 'rb')); X_ = pickle.load(open(f'{ROOT}/analysis/out/dist.pkl', 'rb')); sel = X_['train02']['sel'][:30]; del X_
def steps_between(o, L, L2): return np.median([C_[ON[o], s]['save_step'][sel[10 * o + s, tix(L2)]] - C_[ON[o], s]['save_step'][sel[10 * o + s, tix(L)]] for s in range(10)])
def persist(o, ai, di, k):
    v = move(o, ai, di, 0, k); return np.array([(v[2] - v[1]) / ((v[3] + v[4]) / 2), v[1] / ((v[3] + v[4]) / 2)])
for ai, L in enumerate(ANCH):
    if L not in (2.64, 2.52, 2.40, 2.20, 2.00, 1.80, 1.60, 1.40, 1.30): continue
    for o in range(3):
        row = f'  L {L:.2f} {ON[o]:4s}: '
        for di, d in enumerate(DS):
            if d not in (0.02, 0.04, 0.08, 0.2, 0.44) or np.isnan(C[o, ai, di, 0]).any(): continue
            full, se, lo = jack(lambda k: persist(o, ai, di, k)); row += f'D {d:.2f} ({steps_between(o, L, L - d):.0f} steps): itself {full[1]:.0%} of seed noise, persistence {full[0]:.0%}±{se[0]:.0%} | '
        print(row)
