"""muon with 1 to 4 newton-schulz steps (ns_dose.py), read against the rules fixed in EXPLORE.md before the run,
with the changes after the design review replacing the first readings where they differ
input: nsdose_read.npz, made on the cluster from the saved predictions (per character loss and js to the unigram model
at every save), 3 rates x 4 step counts x 5 seeds. per cell, mean over the 5 seeds: U = closest approach to the unigram
model in steps 0 to 20, B = a_2 after step 1, a_1 after step 1, O = overlap of the unigram and bigram steps as in
coef.py, loss after steps 1, 10, 20, 100. reference rows on seeds 0 to 4: 5 steps from the order cache, 0 steps from
ns0long_read.npz and from the raw prediction files of the 0 step arm at 0.03 (read one at a time as in first_steps.py)
rules in order: Switch if mean U at 1 step >= 0.08 at rate 0.03; else Graded if mean U and mean B are ordered
1 < 2 < 3 < 4 at each rate and U(4) - U(1) > 0 in at least 13 of the 15 seed and rate pairs; else inconclusive.
a run with loss above 4.0 after step 20 or not finite is unstable and not read
run: bash local/analysis/heavy.sh .venv/bin/python local/analysis/staircase/ns_dose_read.py > local/analysis/staircase/ns_dose_read.out"""
import sys, os, json, gc, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '../r3_order'))
from lib import *
torch.set_num_threads(2)
Z = np.load(f'{ROOT}/analysis/out/nsdose_read.npz')
L0 = np.load(f'{ROOT}/analysis/out/ns0long_read.npz')
steps_ng = np.vstack([np.full(NV, np.log(65)), NGL[:, :NV]])
PINV = np.linalg.pinv((steps_ng[:-1] - steps_ng[1:]).T)
LEVELS = np.arange(0.2, 0.81, 0.1)
RATES, NS, SEEDS = [0.01, 0.03, 0.1], [1, 2, 3, 4], range(5)

def overlap(a):
    out = []
    for lv in LEVELS:
        i = np.argmax(a[:, 0] >= lv)
        if a[i, 0] < lv: return np.nan
        if i == 0: out.append(a[0, 1]); continue
        w = (lv - a[i - 1, 0]) / (a[i, 0] - a[i - 1, 0]); out.append(a[i - 1, 1] + w * (a[i, 1] - a[i - 1, 1]))
    return np.mean(out)

def read(st, tr, loss, J):
    """U, a_1 and a_2 after step 1, O, losses after steps 1, 10, 20, 100, unstable flag of one run"""
    st = list(st); a = (np.log(65) - loss[:, :NV].astype(np.float64)) @ PINV.T
    L = [tr[st.index(s)] if s in st else np.nan for s in (1, 10, 20, 100)]
    bad = not (np.isfinite(tr).all() and np.isfinite(loss).all() and np.isfinite(J).all()) or not L[2] <= 4.0
    return dict(U=J[[i for i, s in enumerate(st) if s <= 20]].min(), A1=a[st.index(1), 0], B=a[st.index(1), 1], O=overlap(a), L=L, bad=bad)

def js(P, Q):
    m = torch.logaddexp(P, Q) - np.log(2); return (0.5 * ((P.exp() * (P - m)).sum(-1) + (Q.exp() * (Q - m)).sum(-1))).mean(-1)

def read_raw(s):
    """0 step arm at 0.03 from its raw prediction file, as in first_steps.py"""
    stem = f'{os.path.join(ROOT, os.environ.get("RUNS", "runs_v3"))}/muonns0_lr0.03_seed{s}'; log = json.load(open(stem + '.json'))
    lp = torch.load(stem + '_logprobs.pt', weights_only=True)[:, :16].flatten(1, 2).float().log_softmax(-1)
    loss = -lp[:, torch.arange(NV), torch.tensor(yv)].double().numpy()
    J = js(lp, torch.tensor(NGP[0, :NV]).log().float()[None]).numpy(); del lp; gc.collect()
    return read(log['save_step'], np.array(log['save_train']), loss, J)

def rng(v): v = np.asarray(v, float); return f'{np.nanmean(v):.4f} ({np.nanmin(v):.4f}, {np.nanmax(v):.4f})'

def row(R):
    """one table line from the readings of the stable runs of a cell"""
    ok = [r for r in R if not r['bad']]
    return (f'U {rng([r["U"] for r in ok])} | B {rng([r["B"] for r in ok])} | a_1 {np.mean([r["A1"] for r in ok]):.3f} | '
            f'O {np.nanmean([r["O"] for r in ok]):+.3f} | loss {np.round(np.mean([r["L"] for r in ok], 0), 3)} | unstable {len(R) - len(ok)}')

def rank(v): o = np.argsort(np.argsort(v)).astype(float); return np.array([o[v == x].mean() for x in v])   # average rank for ties

def spearman(x, y): return np.corrcoef(rank(np.asarray(x, float)), rank(np.asarray(y, float)))[0, 1]

key = lambda ns, lr, s: f'muonns{ns}dose_lr{lr}_seed{s}'
missing = [key(ns, lr, s) for ns in NS for lr in RATES for s in SEEDS if key(ns, lr, s) + '/loss' not in Z.files]
R = {(ns, lr, s): read(Z[key(ns, lr, s) + '/save_step'], Z[key(ns, lr, s) + '/save_train'], Z[key(ns, lr, s) + '/loss'], Z[key(ns, lr, s) + '/js'])
     for ns in NS for lr in RATES for s in SEEDS if key(ns, lr, s) + '/loss' in Z.files}
unstable = [key(*k) for k, r in R.items() if r['bad']]
M = {(ns, lr): {q: np.mean([R[ns, lr, s][q] for s in SEEDS if (ns, lr, s) in R and not R[ns, lr, s]['bad']]) for q in ('U', 'B')} for ns in NS for lr in RATES}
L10 = {(ns, lr): np.mean([R[ns, lr, s]['L'][1] for s in SEEDS if (ns, lr, s) in R and not R[ns, lr, s]['bad']]) for ns in NS for lr in RATES}

# fixed rules
U13 = M[1, 0.03]['U']
ordered = {lr: all(M[n, lr][q] < M[n + 1, lr][q] for n in NS[:-1] for q in ('U', 'B')) for lr in RATES}
pairs = [R[4, lr, s]['U'] - R[1, lr, s]['U'] for lr in RATES for s in SEEDS
         if (4, lr, s) in R and (1, lr, s) in R and not R[4, lr, s]['bad'] and not R[1, lr, s]['bad']]
k = int((np.array(pairs) > 0).sum())
if U13 >= 0.08: reading = 'Switch'
elif all(ordered.values()) and k >= 13: reading = 'Graded'
else: reading = 'inconclusive'
guess = {1: (0.02, 0.04), 2: (0.05, 0.07), 3: (0.08, np.inf), 4: (0.08, np.inf)}
held = {n: guess[n][0] <= M[n, 0.03]['U'] <= guess[n][1] for n in NS}
cells = [(ns, lr) for ns in NS for lr in RATES]
rho_ns = spearman([c[0] for c in cells], [M[c]['U'] for c in cells]); rho_l10 = spearman([L10[c] for c in cells], [M[c]['U'] for c in cells])

print(f'1 reading: {reading}. missing runs {len(missing)}/60, unstable runs {len(unstable)}')
print(f'2 Switch check: mean U at 1 step, rate 0.03 = {U13:.4f} (threshold 0.08). U and B ordered 1<2<3<4: '
      + ', '.join(f'rate {lr} {"yes" if ordered[lr] else "no"}' for lr in RATES) + f'. sign test U(4) - U(1) > 0 in {k}/{len(pairs)} (needs 13)')
print(f'3 mean U at rate 0.03 for 1, 2, 3, 4 steps: ' + ', '.join(f'{M[n, 0.03]["U"]:.4f}' for n in NS)
      + f' (0 steps 0.0085, 5 steps 0.095 in phase.out). rank correlation of cell U with step count {rho_ns:+.2f}, with loss after step 10 {rho_l10:+.2f}')
print(f'4 recorded guess: U 0.02-0.04, 0.05-0.07, >=0.08, >=0.08 at rate 0.03; held at ' + ', '.join(f'{n} steps {"yes" if held[n] else "no"}' for n in NS)
      + f'. Graded 55%, Switch 35%, no pattern 10%: the {reading} reading ' + ('was the 35% branch' if reading == 'Switch' else 'was the 55% branch' if reading == 'Graded' else 'was not a named branch'))
# lines 5 and 6 written after reading the output below
print('5 the only break is 3 vs 4 steps: U and B rise 1 < 2 < 3 at every rate, then 4 steps sits below 3 in U at 0.01 and 0.03 and in B at all 3 rates, '
      'inside the seed range each time; 1 step (U 0.040, 0.039, 0.017) lies between 0 steps (0.0087) and 5 steps (0.097) with no seed overlap at 0.01 and 0.03; at 0.1 its seeds (0.010 to 0.024) overlap the 0 step seeds (0.004 to 0.017)')
print('6 against: 3 steps already matches plain muon at 0.03 (U 0.097, B 0.27), so the curve saturates by 3 and "inconclusive" comes from a plateau, not noise in the rise; '
      'U tracks step count (+0.82) a bit more than speed (-0.69), but 4 steps is faster than 3 yet lower, and at 1 step the higher rate gives lower U (0.040, 0.039, 0.017); '
      'step count, speed and update length still move together, so none of this separates flattening from speed')
print('not licensed: flattening as a cause separate from speed; Switch means 1 step is enough for the threshold, not that any flattening is. '
      'update norm and stable rank at step 1: not computed (spectra files are not on this machine)')

print(f'\nmissing: {missing if missing else "none"}; unstable (loss above 4.0 after step 20 or not finite): {unstable if unstable else "none"}')
print('\n== 12 cells, mean over seeds 0 to 4 (lowest, highest seed). U = closest js to unigram in steps 0 to 20, B = a_2 after step 1, a_1 after step 1, '
      'O = overlap 1->2, loss after steps 1, 10, 20, 100')
for lr in RATES:
    for ns in NS: print(f'  {ns} steps, rate {lr:4} | ' + row([R[ns, lr, s] for s in SEEDS if (ns, lr, s) in R]))
print('\n== per seed U(4) - U(1), by rate')
for lr in RATES: print(f'  rate {lr:4}: ' + ' '.join(f'{R[4, lr, s]["U"] - R[1, lr, s]["U"]:+.4f}' for s in SEEDS))
print('\n== reference rows, seeds 0 to 4')
for arm, lab in (('muon', '5 steps, plain muon, rate 0.03'), ('muon2', '5 steps, muon2, rate 0.015 (nearest cached rate to 0.01)')):
    rr = []
    for s in SEEDS:
        r = run(arm, s, ('save_step', 'save_train', 'loss', 'js')); rr.append(read(r['save_step'], r['save_train'], r['loss'], r['js'][:, :NV, 0].astype(np.float64).mean(1)))
    print(f'  {lab} | ' + row(rr))
print(f'  0 steps, rate 0.03, raw prediction files | ' + row([read_raw(s) for s in SEEDS]))
for lr in [0.1, 0.2, 0.4, 0.6, 1.0]:
    print(f'  0 steps, long step rate {lr:4} | ' + row([read(L0[f'muonns0long_lr{lr}_seed{s}/save_step'], L0[f'muonns0long_lr{lr}_seed{s}/save_train'],
                                                          L0[f'muonns0long_lr{lr}_seed{s}/loss'], L0[f'muonns0long_lr{lr}_seed{s}/js']) for s in SEEDS]))
