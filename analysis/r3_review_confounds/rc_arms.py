# reviewer recomputation of the rate control, the embedding and momentum arms, the geometry of the shifts and the
# "robust window" claim, from own distance cache. controls exist on seeds 0 to 5
import itertools, numpy as np
from rc_lib import *
D = Dist('tr01'); V = Dist('va02'); S6 = list(range(6)); R = band(1.26, 2.50)
E = {}
def ex(a, b, seeds=S6, key='J'):
    k = (a, b, tuple(seeds), key)
    if k not in E: E[k] = D.ex(a, b, seeds, key=key)
    return E[k]
def common(pairs, mask=R):
    ok = mask.copy()
    for a, b in pairs: ok &= ~np.isnan(ex(a, b))
    return ok
def step(arm, s): return np.where(D.sel[D.ri[arm, s]] >= 0, log(arm, s)['save_step'][D.sel[D.ri[arm, s]]], np.nan)
def msteps(arm): return np.nanmean([step(arm, s) for s in S6], 0)
def sratio(arm, base='muon'): return np.mean([step(arm, s) / step(base, s) for s in S6], 0)

print('=== A. what the arms are (from the json logs, seed 0): rate of the hidden matrices / rate of the Adam trained part / momentum')
for a in STEM: L = log(a, 0); print(f'  {a:6s} lr {L["lr"]:<8g} adam_lr {L["adam_lr"]}  muon_mom {L["muon_mom"]}')

print('\n=== B. own movement when the rate is halved (excess between the two rates of one optimizer), range mean 2.50..1.26')
for o in ['sgd', 'adam', 'muon']:
    ok = common([(o, o + '2')])
    for key in 'JH':
        v, se = jack(lambda s: ex(o, o + '2', s, key)[ok].mean(), S6); print(f'  {o} {key}: {v:.4f} +- {se:.4f} ({ok.sum()} targets)')

print('\n=== C. the gap with one or both rates halved, range mean on the targets all four arm pairs match')
def drop(p, q, a, b, ok, seeds, key='J'): return 1 - ex(p, q, seeds, key)[ok].mean() / ex(a, b, seeds, key)[ok].mean()
for a, b in [('adam', 'muon'), ('sgd', 'muon'), ('sgd', 'adam')]:
    combos = [(a, b), (a, b + '2'), (a + '2', b), (a + '2', b + '2')]; ok = common(combos + [(a, a + '2'), (b, b + '2')])
    for key in 'JH':
        row = f'  {key} {a}-{b} ({ok.sum()} targets): ' + ' | '.join(f'{p}-{q} {ex(p, q, S6, key)[ok].mean():.4f}' for p, q in combos) + ' || drop: '
        for p, q in combos[1:]:
            v, se = jack(lambda s: drop(p, q, a, b, ok, s, key), S6); v2, se2 = jack(lambda s: 1 - np.sqrt(1 - drop(p, q, a, b, ok, s, key)), S6)
            row += f'{p}-{q} {100 * v:+.1f}%+-{100 * se:.1f} (as a distance {100 * v2:+.1f}%+-{100 * se2:.1f}) '
        print(row)

print('\n=== D. per loss profile (JS): share of the gap to Adam and to SGD removed by halving Muon rate only, the other rate only, both; steps of half rate Muon over plain')
LOS = [2.64, 2.60, 2.56, 2.52, 2.50, 2.48, 2.46, 2.44, 2.42, 2.40, 2.30, 2.26, 2.20, 2.10, 2.00, 1.90, 1.80, 1.70, 1.60, 1.50, 1.40, 1.30, 1.26]
sr = sratio('muon2')
for o in ['adam', 'sgd']:
    for t in LOS:
        j = ti(t); row = f'  {o} {t:.2f}: plain {ex(o, "muon")[j]:.4f}'
        for p, q, nm in [(o, 'muon2', 'muon rate'), (o + '2', 'muon', f'{o} rate'), (o + '2', 'muon2', 'both')]:
            v, se = jack(lambda s: 1 - ex(p, q, s)[j] / ex(o, 'muon', s)[j], S6); row += f' | {nm} {100 * v:+4.0f}%+-{100 * se:.0f}'
        print(row + f' | steps x{sr[j]:.2f}')
print('  by band (ratio of band means): halving the OTHER optimizer rate, change of its gap to Muon')
BANDS = [(2.42, 2.64), (2.12, 2.30), (1.82, 2.10), (1.52, 1.80), (1.26, 1.50), (1.26, 2.50)]
for o in ['adam', 'sgd']:
    row = f'  {o} at half rate, gap to plain Muon: '
    for lo, hi in BANDS:
        ok = common([(o, 'muon'), (o + '2', 'muon')], band(lo, hi)); v, se = jack(lambda s: drop(o + '2', 'muon', o, 'muon', ok, s), S6); row += f'{hi}..{lo}: {100 * v:+.0f}%+-{100 * se:.0f} ({ok.sum()}) | '
    print(row)

print('\n=== E. embedding arm, momentum arm and half rate Muon by loss band: share of the gap removed (ratio of band means; in brackets the mean of per target shares)')
for arm in ['emb', 'mom09', 'muon2']:
    for o in ['adam', 'sgd']:
        row = f'  {o} vs {arm}: '
        for lo, hi in BANDS:
            ok = common([(o, 'muon'), (o, arm), ('muon', arm)], band(lo, hi))
            v, se = jack(lambda s: drop(o, arm, o, 'muon', ok, s), S6); pt = np.mean(1 - ex(o, arm)[ok] / ex(o, 'muon')[ok])
            row += f'{hi}..{lo}: {100 * v:+.0f}%+-{100 * se:.0f} [{100 * pt:+.0f}%] ({ok.sum()}) | '
        print(row)
    ok = common([('muon', arm)]); v, se = jack(lambda s: ex('muon', arm, s)[ok].mean(), S6); st = sratio(arm)
    print(f'    {arm} to plain Muon: {v:.4f} +- {se:.4f} ({ok.sum()} targets); steps arm / plain: ' + ' '.join(f'{t}: x{st[ti(t)]:.2f}' for t in [2.5, 2.48, 2.3, 2.2, 2.0, 1.8, 1.5, 1.4, 1.3, 1.26]))
print('  embedding arm at single losses, gap to Adam removed: ' + ' '.join(f'{t}: {100 * (1 - ex("adam", "emb")[ti(t)] / ex("adam", "muon")[ti(t)]):.0f}%' for t in [2.60, 2.56, 2.52, 2.50, 2.48, 2.46, 2.44, 2.42, 2.40, 2.30, 2.20]))
print('  how far the Adam trained parts moved at matched loss, ratio to plain Adam of the same seed (tok, pos, head)')
def moved(arm, s, t, k):
    i = D.sel[D.ri[arm, s], ti(t)]; return log(arm, s)['save_moved'][i][k] if i >= 0 else np.nan
for t in [2.5, 2.2, 1.8, 1.5, 1.3]:
    print(f'    loss {t}: ' + ' | '.join(f'{arm} ' + ' '.join(f'{np.nanmean([moved(arm, s, t, k) / moved("adam", s, t, k) for s in S6]):.2f}' for k in ['tok.weight', 'pos.weight', 'head.weight']) for arm in ['muon', 'muon2', 'emb', 'mom09', 'adam2']))

print('\n=== F. geometry in squared Hellinger (a squared euclidean distance between mean root probability vectors): gap, shift, new gap, cosine, share of the way')
def geo(o, arm, xo, seeds, ok, key='H'):
    a = ex(o, arm, seeds, key)[ok].mean(); b = ex(o, xo, seeds, key)[ok].mean(); c = ex(arm, xo, seeds, key)[ok].mean(); ip = (a + b - c) / 2
    return np.array([b, a, c, ip / np.sqrt(a * b), ip / b, np.sqrt(a / b), c / b - 1, np.sqrt(c / b) - 1])
for o, arm, xo in [('muon', 'muon2', 'adam'), ('muon', 'muon2', 'sgd'), ('muon', 'emb', 'adam'), ('muon', 'emb', 'sgd'), ('muon', 'mom09', 'adam'), ('adam', 'adam2', 'muon'), ('adam', 'adam2', 'sgd'), ('sgd', 'sgd2', 'muon'), ('sgd', 'sgd2', 'adam')]:
    ok = common([(o, arm), (o, xo), (arm, xo)])
    for key in 'HJ':
        v, se = jack(lambda s: geo(o, arm, xo, s, ok, key), S6)
        print(f'  {key} {arm} seen from {xo}: gap {v[0]:.4f} shift {v[1]:.4f} new gap {v[2]:.4f} | cos {v[3]:+.2f}+-{se[3]:.2f} | way {100 * v[4]:+.1f}%+-{100 * se[4]:.1f} | shift/gap as a distance {v[5]:.2f} | gap change {100 * v[6]:+.1f}%+-{100 * se[6]:.1f} squared, {100 * v[7]:+.1f}%+-{100 * se[7]:.1f} as a distance ({ok.sum()} targets)')
print('  cosine per target then averaged (instead of cosine of range means), half rate Muon toward Adam, Hellinger')
ok = common([('muon', 'muon2'), ('muon', 'adam'), ('muon2', 'adam')]); cs = []
for j in np.flatnonzero(ok):
    m = np.arange(len(TG)) == j; cs.append(geo('muon', 'muon2', 'adam', S6, m)[3])
print(f'    mean {np.mean(cs):+.2f}, min {np.min(cs):+.2f} at {TG[np.flatnonzero(ok)[int(np.argmin(cs))]]:.2f}, max {np.max(cs):+.2f} at {TG[np.flatnonzero(ok)[int(np.argmax(cs))]]:.2f}; by loss: ' + ' '.join(f'{t}: {geo("muon", "muon2", "adam", S6, np.arange(len(TG)) == ti(t))[3]:+.2f}' for t in [2.5, 2.44, 2.3, 2.2, 2.0, 1.8, 1.6, 1.5, 1.4, 1.3, 1.26]))
print('  are the half rate shift and the embedding shift the same direction? cosine between (muon -> muon2) and (muon -> emb), and with (muon -> mom09), Hellinger')
for x, y in [('muon2', 'emb'), ('muon2', 'mom09'), ('emb', 'mom09')]:
    ok = common([('muon', x), ('muon', y), (x, y)])
    def cc(s, ok=ok):
        a = ex('muon', x, s, 'H')[ok].mean(); b = ex('muon', y, s, 'H')[ok].mean(); c = ex(x, y, s, 'H')[ok].mean(); return (a + b - c) / 2 / np.sqrt(a * b)
    v, se = jack(cc, S6); print(f'    {x} and {y}: cos {v:+.2f} +- {se:.2f} ({ok.sum()} targets)')
    for lo, hi in BANDS[:-1]:
        okb = common([('muon', x), ('muon', y), (x, y)], band(lo, hi))
        if okb.sum(): print(f'       {hi}..{lo}: cos {cc(S6, okb):+.2f} ({okb.sum()} targets)')

print('\n=== G. the "robust window" 2.30..1.50: Muon pair excess over SGD-Adam excess for every combination of arms, per target (JS; root = as a distance)')
M_, A_, S_ = ['muon', 'muon2', 'emb', 'mom09'], ['adam', 'adam2'], ['sgd', 'sgd2']; W = band(1.50, 2.30); rows = []
for m_, a_, s_ in itertools.product(M_, A_, S_):
    ok = common([(a_, m_), (s_, m_), (s_, a_)], W); js = np.flatnonzero(ok)
    for nm, num in [('Adam pair', (a_, m_)), ('SGD pair', (s_, m_))]:
        r = ex(*num)[ok] / ex(s_, a_)[ok]; k = int(r.argmin()); j = js[k]
        v, se = jack(lambda s: ex(num[0], num[1], s)[j] / ex(s_, a_, s)[j], S6)
        rows.append((r.min(), f'  {nm} {num[0]}-{num[1]} over {s_}-{a_}: min {r.min():.2f} +- {se:.2f} at {TG[j]:.2f} (as a distance {np.sqrt(r.min()):.2f}), max {r.max():.2f}, band mean ratio {ex(*num)[ok].mean() / ex(s_, a_)[ok].mean():.2f}, targets below 2.0: {(r < 2).sum()} of {ok.sum()}'))
for _, r in sorted(rows): print(r)
print('  the same with every arm at its consistent setting, per target minimum in 2.30..1.50 and at the ends of the window')
for nm, (s_, a_, m_) in [('all picked', ('sgd', 'adam', 'muon')), ('all half', ('sgd2', 'adam2', 'muon2')), ('picked, fast embeddings', ('sgd', 'adam', 'emb')), ('picked, momentum 0.9', ('sgd', 'adam', 'mom09'))]:
    print(f'    {nm}: ' + ' '.join(f'{t}: am/sa {ex(a_, m_)[ti(t)] / ex(s_, a_)[ti(t)]:.2f} sm/sa {ex(s_, m_)[ti(t)] / ex(s_, a_)[ti(t)]:.2f} |' for t in [2.3, 2.2, 2.0, 1.8, 1.6, 1.52, 1.5, 1.4, 1.3, 1.26]))

print('\n=== H. half rate Muon where it takes the same or fewer steps than plain Muon')
for lo, hi, nm in [(0, 1.0, 'step ratio at most 1.00'), (1.0, 1.15, '1.00 to 1.15'), (1.15, 9, 'above 1.15')]:
    ok = common([('adam', 'muon'), ('adam', 'muon2'), ('sgd', 'muon'), ('sgd', 'muon2')]) & (sr > lo) & (sr <= hi)
    va, sa = jack(lambda s: drop('adam', 'muon2', 'adam', 'muon', ok, s), S6); vs, ss = jack(lambda s: drop('sgd', 'muon2', 'sgd', 'muon', ok, s), S6)
    print(f'  {nm}: {ok.sum()} targets, loss {TG[ok].max():.2f} to {TG[ok].min():.2f}, mean step ratio {sr[ok].mean():.2f}: gap to Adam removed {100 * va:.0f}%+-{100 * sa:.0f}, to SGD {100 * vs:.0f}%+-{100 * ss:.0f}')

print('\n=== I. statement 2: validation matched (tolerance 0.02), 2.50..1.62, seeds 0 to 5, SGD at its picked rate against the half rate arms')
R162 = band(1.62, 2.50)
for a, b in [('sgd', 'adam2'), ('sgd', 'muon2'), ('adam2', 'muon2'), ('sgd2', 'adam2'), ('sgd2', 'muon2')]:
    e = V.ex(a, b, S6); ok = R162 & ~np.isnan(e); print(f'  {a}-{b}: {e[ok].mean():.4f} ({ok.sum()} targets)')
