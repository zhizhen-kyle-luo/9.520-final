"""reads the slowed flat muon arm (slow_flat.py: plain muon, 5 newton-schulz steps, hidden rate 0.0005 and 0.001, adam
part 0.0003) against the rules fixed in EXPLORE.md before the run. 0.0005 is the rule's pick and the main reading,
0.001 the bracket. excess, ratio and jackknife are copied from arms.py so the numbers are comparable; a_1, a_2 and the
overlap are as in staircase/coef.py. memory: each run is read once, its markers computed, and only its saves matched
to a loss target are kept; the two new rates are held one after the other, so at most 50 runs are held (arms.py: 56)
gates printed first: plain muon Q 3.744, raw arm Qn 0.231, A over E 0.940 and the markers of arms.out
run: bash local/analysis/heavy.sh .venv/bin/python local/analysis/r4/arms/slowflat.py > local/analysis/r4/arms/slowflat.out"""
import sys, os, json, gc, numpy as np, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../r3_order'))
from lib import NGP, NGL, NV, yv
torch.set_num_threads(2)
ROOT = os.path.join(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../..')), os.environ.get('RUNS', 'runs_v3'))
BASE = {'sgd': 'sgd_lr0.005', 'adam': 'adam_lr0.0003', 'muon': 'muon_lr0.03', 'ns0': 'muonns0_lr0.03'}
NEW = {'f0005': 'muonslowflat_lr0.0005', 'f001': 'muonslowflat_lr0.001'}
STEM = {**BASE, 'slow': 'muonslow_lr0.03', **NEW}   # slow (tenth rate) is read for its markers only
NAME = {'f0005': 'rate 0.0005', 'f001': 'rate 0.001'}
S = range(10)
GRID = np.array([round(2.68 - 0.02 * i, 2) for i in range(72)])
BANDS = {'2.30-1.80': (2.30, 1.80), '2.60-2.40': (2.60, 2.40), '2.30-2.12': (2.30, 2.12), '2.10-1.80': (2.10, 1.80), '1.80-1.50': (1.80, 1.50)}
SPEED = [t for t in GRID if 1.80 - 1e-9 <= t <= 2.30 + 1e-9]   # the fixed acceptance check runs over these targets
NG = torch.tensor(NGP[:3, :NV]).log().float()   # unigram, bigram, trigram log-probs on the 4096 test characters
steps_ng = np.vstack([np.full(NV, np.log(65)), NGL[:, :NV]])
PINV = np.linalg.pinv((steps_ng[:-1] - steps_ng[1:]).T)
LEVELS = np.arange(0.2, 0.81, 0.1)
out = []; p = out.append

def js_rows(P, Qs):
    """mean js (nats) between one model P [tokens, vocab] and each model in Qs [k, tokens, vocab], all log-probs"""
    m = torch.logaddexp(P, Qs) - np.log(2)
    return (0.5 * ((P.exp() * (P - m)).sum(-1) + (Qs.exp() * (Qs - m)).sum(-1))).mean(-1)

def overlap(a):
    """mean a_2 at the first passage of a_1 through each level, interpolated between saves, as overlap(a, 0) in coef.py"""
    o = []
    for lv in LEVELS:
        i = np.argmax(a[:, 0] >= lv)
        if a[i, 0] < lv: return np.nan
        if i == 0: o.append(a[0, 1]); continue
        w = (lv - a[i - 1, 0]) / (a[i, 0] - a[i - 1, 0]); o.append(a[i - 1, 1] + w * (a[i, 1] - a[i - 1, 1]))
    return np.mean(o)

def near(tr, t): i = int(np.abs(tr - t).argmin()); return i if abs(tr[i] - t) <= 0.01 else None

def load(g, s, keep):
    """one run: markers from all saves, then only the saves matched to a loss target stay in memory (if keep)"""
    stem = f'{ROOT}/{STEM[g]}_seed{s}'; log = json.load(open(stem + '.json'))
    lp = torch.load(stem + '_logprobs.pt', weights_only=True)[:, :16].flatten(1, 2).float().log_softmax(-1)
    sv = torch.load(stem + '_spectra.pt', weights_only=True)['sv']
    st = list(log['save_step']); tr = np.array(log['save_train'])
    J = torch.stack([js_rows(q, NG) for q in lp]).numpy()   # saves x 3
    a = ((np.log(65) - -lp[:, torch.arange(NV), torch.tensor(yv)].double().numpy()) @ PINV.T)[:, :2]
    i20, i22 = near(tr, 2.0), near(tr, 2.2)
    r = dict(tr=tr, saves=len(st), last_step=log['step'][-1], last_train=log['train'][-1], last_save=tr[-1],
             ok=len(lp) == len(st) == len(sv) and bool(torch.isfinite(lp).all()) and bool(np.isfinite(tr).all()),
             u=J[[i for i, x in enumerate(st) if x <= 20], 0].min(), b=J[:, 1].min(), tri=J[i20, 2] if i20 is not None else np.nan,
             a1=a[st.index(1), 0], a2=a[st.index(1), 1], o=overlap(a), early=np.array([tr[st.index(x)] for x in range(1, 21)]),
             first={t: next((x for x, l in zip(st, tr) if l <= t), np.nan) for t in [2.4, 1.6, 1.4] + SPEED},
             moved={k: log['save_moved'][i22][k] if i22 is not None else np.nan for k in ['tok.weight', 'pos.weight', 'head.weight']},
             hid=sv[i22].double().pow(2).sum().sqrt().item() if i22 is not None else np.nan)
    if keep:
        rows = sorted({i for t in GRID if (i := near(tr, t)) is not None})
        r['row'] = {i: n for n, i in enumerate(rows)}; r['lp'] = lp[rows].clone()
    del lp, sv, log; gc.collect(); return r

def save_at(g, s, t): return near(runs[g, s]['tr'], t)

keys = [(g, s) for g in list(BASE) + list(NEW) for s in S]; K = len(keys)
D = np.full((len(GRID), K, K), np.nan)
def fill(new, old):
    """js between each run in new and every other run in new and old, at every grid loss where both are matched"""
    for j, t in enumerate(GRID):
        idx = [(k, i) for k in new + old if (i := save_at(*keys[k], t)) is not None]
        if len(idx) < 2: continue
        P = torch.stack([runs[keys[k]]['lp'][runs[keys[k]]['row'][i]] for k, i in idx])
        for a in range(min(sum(k in new for k, _ in idx), len(idx) - 1)):
            d = js_rows(P[a], P[a + 1:]).numpy()
            for b, v in zip(range(a + 1, len(idx)), d): D[j, idx[a][0], idx[b][0]] = D[j, idx[b][0], idx[a][0]] = v

def qmat(j, A, B):
    """n x n matrix whose off diagonal sum / (2 n (n-1)) is the excess between groups A and B (seed i of each)"""
    a = [keys.index((A, s)) for s in S]; b = [keys.index((B, s)) for s in S]; n = len(S); q = np.zeros((n, n))
    for i in range(n):
        for k in range(n):
            if i != k: q[i, k] = D[j, a[i], b[k]] + D[j, b[i], a[k]] - D[j, a[i], a[k]] - D[j, b[i], b[k]]
    return q

def ex(q, drop=None):
    keep = [i for i in range(q.shape[-1]) if i != drop]; n = len(keep)
    return q[..., keep, :][..., :, keep].sum((-1, -2)) / (2 * n * (n - 1))

def share(q):
    """[targets, seeds] the part of the excess that involves each seed; its mean over seeds is the excess"""
    return (q.sum(-1) + q.sum(-2)) / (4 * (q.shape[-1] - 1))

def mats(num, den, band):
    """qmat of pair num and of pair den at the targets of a loss band where all runs of all groups match, and the targets dropped"""
    hi, lo = BANDS[band]; groups = set(num) | set(den); qs, gone = [], []
    for j, t in enumerate(GRID):
        if not (lo - 1e-9 <= t <= hi + 1e-9): continue
        miss = [f'{g} seed {s}' for g in sorted(groups) for s in S if save_at(g, s, t) is None]
        if miss: gone.append(f'{t} ({", ".join(miss)})'); continue
        qs.append((qmat(j, *num), qmat(j, *den)))
    return np.array([x[0] for x in qs]), np.array([x[1] for x in qs]), gone

def ratio(num, den, band):
    """mean excess of pair num over mean excess of pair den in a loss band with a delete one seed jackknife, as arms.py;
    returns ratio, se, the two excesses, number of targets, per seed ratios of the shares, targets dropped"""
    qn, qd, gone = mats(num, den, band); n = len(S)
    r = ex(qn).mean() / ex(qd).mean()
    jk = np.array([ex(qn, d).mean() / ex(qd, d).mean() for d in range(n)])
    return r, np.sqrt((n - 1) / n * ((jk - jk.mean()) ** 2).sum()), ex(qn).mean(), ex(qd).mean(), len(qn), share(qn).mean(0) / share(qd).mean(0), gone

def show(label, num, den):
    res = {}
    for b in BANDS:
        r, se, a, d, n, ps, gone = res[b] = ratio(num, den, b)
        p(f'  {label} loss {b}: {r:.3f} ± {se:.3f} (sqrt {np.sqrt(max(r, 0)):.3f}) | numerator excess {a:.4f} denominator {d:.4f} | {n} targets'
          f' | per seed {ps.mean():.3f}, sd {ps.std(ddof=1):.3f}, lowest {ps.min():.3f}, highest {ps.max():.3f}')
    return res['2.30-1.80']

def col(g, k): return np.array([runs[g, s][k] for s in S], float)
def rng(v): return f'{np.nanmean(v):.4f} (lowest {np.nanmin(v):.4f}, highest {np.nanmax(v):.4f})'

runs = {(g, s): load(g, s, g in BASE) for g in list(BASE) + ['slow'] for s in S}
fill([k for k, (g, _) in enumerate(keys) if g in BASE], [])
p('== gate: arms.out gives plain muon Q 3.744 ± 0.230 (25 targets), raw arm Qn 0.231 ± 0.026 (26 targets), A over E 0.940 ± 0.023 (25 targets) at loss 2.30 to 1.80')
show('plain muon Q = excess(muon, adam) / excess(sgd, adam)', ('muon', 'adam'), ('sgd', 'adam'))
show('raw arm Qn = excess(ns0, adam) / excess(sgd, adam)', ('ns0', 'adam'), ('sgd', 'adam'))
show('raw arm A over E = excess(ns0, muon) / excess(adam, muon)', ('ns0', 'muon'), ('adam', 'muon'))

R = {}
for g in NEW:
    runs.update({(g, s): load(g, s, True) for s in S})
    new = [k for k, (h, _) in enumerate(keys) if h == g]; fill(new, [k for k, (h, _) in enumerate(keys) if h in BASE])
    p(f'\n== slowed flat arm, hidden {NAME[g]} (adam part 0.0003, 5 newton-schulz steps)')
    Q = show(f'Q = excess({g}, adam) / excess(sgd, adam)', (g, 'adam'), ('sgd', 'adam'))
    X = show(f'excess({g}, ns0) / excess(adam, muon)', (g, 'ns0'), ('adam', 'muon'))
    show(f'R = excess({g}, adam) / excess(muon, adam)', (g, 'adam'), ('muon', 'adam'))
    show(f'excess({g}, muon) / excess(adam, muon)', (g, 'muon'), ('adam', 'muon'))
    qa, qb, _ = mats((g, 'adam'), ('ns0', 'adam'), '2.30-1.80'); d = (share(qa) - share(qb)).mean(0)
    p(f'  paired by seed, loss 2.30-1.80: each seed\'s share of excess({g}, adam) minus its share of excess(ns0, adam): {d.mean():+.4f} nats'
      f' (lowest {d.min():+.4f}, highest {d.max():+.4f}), above 0 in {int((d > 0).sum())}/10 | Q per seed at or above 0.75 in {int((Q[5] >= 0.75).sum())}/10, at or below 0.4 in {int((Q[5] <= 0.4).sum())}/10')
    p(f'  targets, loss 2.30-1.80: Q uses {Q[4]} of {len(SPEED)}, dropped: {"; ".join(Q[6]) or "none"} | excess to the raw arm uses {X[4]}, dropped: {"; ".join(X[6]) or "none"}')
    R[g] = dict(Q=Q, X=X)
    for s in S: del runs[g, s]['lp']
    gc.collect()

p('\n== runs complete? last logged step and training loss, saves, last saved training loss; ok = all 3 files read, save counts agree, all values finite')
for g in NEW:
    for s in S:
        r = runs[g, s]; p(f'  {STEM[g]}_seed{s}: last step {r["last_step"]} loss {r["last_train"]:.4f} | {r["saves"]} saves, last saved loss {r["last_save"]:.4f} | {"ok" if r["ok"] else "NOT OK"}')

ARMS = ['sgd', 'adam', 'muon', 'slow', 'ns0'] + list(NEW)
first = lambda g, t: np.array([runs[g, s]['first'][t] for s in S])
p('\n== steps to each training loss, mean over seeds, and the new arms over the raw arm (ns0) and over adam; per seed range of the ratio to the same seed of the raw arm')
for t in [2.4, 2.3, 2.2, 2.1, 2.0, 1.9, 1.8, 1.6, 1.4]:
    m = {g: np.nanmean(first(g, t)) for g in ARMS}
    p(f'  {t}: ' + ' '.join(f'{g} {v:.0f}' for g, v in m.items()) + ' | ' + ' | '.join(
        f'{g}/ns0 {m[g] / m["ns0"]:.2f} ({(first(g, t) / first("ns0", t)).min():.2f} to {(first(g, t) / first("ns0", t)).max():.2f}) {g}/adam {m[g] / m["adam"]:.2f}' for g in NEW))
p('\n== fixed acceptance check: mean steps over 10 seeds within 25% of the raw arm at every 0.02 target from loss 2.30 to 1.80')
for g in NEW:
    v = np.array([np.nanmean(first(g, t)) / np.nanmean(first('ns0', t)) for t in SPEED]); bad = [f'{t} ({x:.2f})' for t, x in zip(SPEED, v) if abs(x - 1) > 0.25]
    c = np.array([np.nanmean(first(g, t)) / np.nanmean(first('ns0', t)) for t in [2.3, 2.2, 2.1, 2.0, 1.9, 1.8]])
    R[g]['speed'] = not bad; R[g]['ratio'] = v
    p(f'  {NAME[g]}: ratio {v.min():.2f} to {v.max():.2f}, mean {v.mean():.2f}; at 2.3 2.2 2.1 2.0 1.9 1.8: {" ".join(f"{x:.2f}" for x in c)}; outside 25% at {len(bad)} of {len(SPEED)} targets'
      f' -> {"matched" if not bad else "NOT matched: " + " ".join(bad)}')

p('\n== training loss after steps 1 to 20, mean over seeds')
p('  step | ' + ' | '.join(f'{g:>6s}' for g in ARMS))
for i in range(20): p(f'  {i + 1:4d} | ' + ' | '.join(f'{np.mean([runs[g, s]["early"][i] for s in S]):6.3f}' for g in ARMS))

p('\n== markers, mean over seeds (lowest, highest seed): U = closest approach to the unigram in steps 0 to 20, closest approach to the bigram over all saves, js to the trigram at loss 2.0')
p('   gate: arms.out gives U sgd 0.0159 adam 0.0082 muon 0.0954 slow 0.0539 ns0 0.0085; bigram 0.0196 0.0205 0.0398 0.0204 0.0290; trigram 0.0922 0.0959 0.0643 0.0797 0.0969')
for g in ARMS: p(f'  {g:5s} U {rng(col(g, "u"))} | bigram {np.mean(col(g, "b")):.4f} | trigram at 2.0 {np.nanmean(col(g, "tri")):.4f} ({int(np.isfinite(col(g, "tri")).sum())} seeds)')
p('\n== weights as in coef.py, mean over seeds (lowest, highest seed): unigram weight a_1 and bigram weight a_2 after step 1, overlap = mean a_2 while a_1 passes 0.2 to 0.8')
for g in ARMS: p(f'  {g:5s} a_1 {rng(col(g, "a1"))} | a_2 {rng(col(g, "a2"))} | overlap {rng(col(g, "o"))} ({int(np.isfinite(col(g, "o")).sum())} seeds)')

p('\n== how far the adam trained parameters moved since the start (save_moved) at loss 2.2, over adam and over the raw arm; hidden weight norm over muon; seeds matched within 0.01')
mv = lambda g, k: np.nanmean([runs[g, s]['moved'][k] for s in S])
for g in ['muon', 'slow', 'ns0'] + list(NEW):
    p(f'  {g:5s} ' + ' | '.join(f'{k} over adam {mv(g, k) / mv("adam", k):.2f} over ns0 {mv(g, k) / mv("ns0", k):.2f}' for k in ['tok.weight', 'pos.weight', 'head.weight'])
      + f' | hidden norm over muon {np.nanmean(col(g, "hid")) / np.nanmean(col("muon", "hid")):.2f} | {int(np.isfinite(col(g, "hid")).sum())} seeds')

def read_q(q, x, speed):
    if not speed: return 'partial'
    if q >= 0.75: return 'shape' if x >= 0.25 else 'partial'
    return 'gap gone' if q <= 0.4 else 'partial'
def read_u(u, speed):
    if not speed: return 'partial'
    return 'stage returns' if u < 0.03 else 'stage stays away' if u >= 0.05 else 'partial'
def bucket(v, hi, lo, ge): return f'at or above {hi}' if v >= hi else (f'below {lo}' if v < lo else f'at or below {lo}' if v <= lo and not ge else 'between')

for g in NEW: R[g]['u'] = col(g, 'u'); R[g]['rq'] = read_q(R[g]['Q'][0], R[g]['X'][0], R[g]['speed']); R[g]['ru'] = read_u(R[g]['u'].mean(), R[g]['speed'])
a, b = R['f0005'], R['f001']
fq = a['rq'] if a['rq'] == b['rq'] else 'partial (the two rates read differently)'; fu = a['ru'] if a['ru'] == b['ru'] else 'partial (the two rates read differently)'
free = {g: (read_q(R[g]["Q"][0], R[g]["X"][0], True), read_u(R[g]["u"].mean(), True)) for g in NEW}   # what the numbers alone would read if speed were matched, shown but not used
tok = {g: mv(g, 'tok.weight') / mv('adam', 'tok.weight') for g in ['ns0'] + list(NEW)}
print('UNCHECKED. slowed flat muon against the rules fixed in EXPLORE.md before the run; main reading = rate 0.0005 (the rule\'s pick), bracket = rate 0.001')
print(f'1 reading for Q: {fq} | reading for U: {fu}. by rate: ' + "; ".join(f'{NAME[g]} Q "{R[g]["rq"]}", U "{R[g]["ru"]}"' + ("" if R[g]["speed"] else f', speed not matched so only partial can be read (the numbers alone would give Q "{free[g][0]}", U "{free[g][1]}")') for g in NEW) + 
      ' (shape = a flat arm still predicts differently at the raw arm\'s speed; gap gone = the later gap goes with speed; stage returns = unigram stage is back)')
print('2 Q over loss 2.30 to 1.80 (plain muon 3.74, tenth rate 1.95, raw arm 0.23): ' + '; '.join(f'{NAME[g]} {R[g]["Q"][0]:.3f} ± {R[g]["Q"][1]:.3f}, per seed {R[g]["Q"][5].min():.2f} to {R[g]["Q"][5].max():.2f}, {R[g]["Q"][4]} targets, '
      f'excess to the raw arm {R[g]["X"][0]:.3f} ± {R[g]["X"][1]:.3f} of adam\'s excess to muon' for g in NEW))
print('3 U (plain muon 0.095, tenth rate 0.054, raw arm 0.0085, adam 0.0082): ' + '; '.join(f'{NAME[g]} {rng(R[g]["u"])}' for g in NEW)
      + ' | a_2 after step 1: ' + ', '.join(f'{NAME[g]} {col(g, "a2").mean():.3f}' for g in NEW) + f' (muon {col("muon", "a2").mean():.3f}, tenth rate {col("slow", "a2").mean():.3f}, raw arm {col("ns0", "a2").mean():.3f})')
print('4 speed, steps over the raw arm at the 26 targets from loss 2.30 to 1.80: ' + '; '.join(f'{NAME[g]} {R[g]["ratio"].min():.2f} to {R[g]["ratio"].max():.2f}, {"matched within 25%" if R[g]["speed"] else "NOT matched within 25%"}' for g in NEW)
      + ' | token embedding moved at loss 2.2 over adam: ' + ', '.join(f'{NAME[g]} {tok[g]:.2f}' for g in NEW) + f' (raw arm {tok["ns0"]:.2f})')
print(f'5 predictions at 0.0005: Q about 1.1, got {a["Q"][0]:.2f}, landed "{bucket(a["Q"][0], 0.75, 0.4, False)}" (given 50% at or above 0.75, 20% at or below 0.4, 30% between);'
      f' U about 0.02, got {a["u"].mean():.3f}, landed "{bucket(a["u"].mean(), 0.05, 0.03, True)}" (given 55% below 0.03, 15% at or above 0.05, 30% between).'
      ' both most likely outcomes occurred, but the Q guess was far off and in the wrong direction: Q rises as the rate falls below 0.003 (1.95, 2.17, 2.62 at 0.003, 0.001, 0.0005)')
print('6 other: overlap ' + ', '.join(f'{NAME[g]} {np.nanmean(col(g, "o")):.3f}' for g in NEW) + f' (muon {np.nanmean(col("muon", "o")):.3f}, tenth rate {np.nanmean(col("slow", "o")):.3f}, raw arm {np.nanmean(col("ns0", "o")):.3f})'
      + ' | trigram js at loss 2.0 ' + ', '.join(f'{NAME[g]} {np.nanmean(col(g, "tri")):.4f}' for g in NEW) + ' (muon 0.0643, tenth rate 0.0797, raw arm 0.0969)'
      + ' | loss after step 1, 5, 20: ' + ', '.join(f'{n} ' + ' '.join(f'{np.mean([runs[g, s]["early"][i] for s in S]):.2f}' for i in (0, 4, 19)) for g, n in {'ns0': 'raw arm', **NAME}.items()))
# lines 7 and 8 written after reading the output below
print('7 against: the speed miss at 0.0005 is small (1.27 against the limit 1.25, per seed 0.77 to 1.52) and decides the reading. the excess to adam is not muon like: both rates are further from plain muon than adam is (1.28 and 1.08 of adam\'s excess to muon),'
      ' trigram js at loss 2.0 is at the adam and raw arm level, and at 0.0005 the adam trained parameters moved 1.16 to 1.35 times adam\'s, so the gap may come from the adam part doing the early work, not from flat updates.'
      ' U: the first 20 steps are not matched to the raw arm (loss after step 1 4.06 against 3.60, after step 20 2.96 against 3.21; a_1 after step 1 0.13 against 0.74), and 0.0005 against 0.001 straddle the 0.03 line by 0.004 and 0.003')
print('8 not licensed (EXPLORE.md): a high Q challenges an explanation by step count alone, not every effect of rate. a low Q does not prove that speed carries the gap. in between establishes neither.'
      ' the hidden rate itself still differs from plain muon, and step length is not matched')
print()
print('\n'.join(out))
