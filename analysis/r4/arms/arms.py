"""the numbers fixed before the run in EXPLORE.md (last two sections) for the two new muon arms: muonslow (hidden rate
a tenth) and muonns0 (no newton-schulz steps). excess at matched training loss as compare() in plot_results.py,
ratios with a delete one seed jackknife, plus steps, embedding movement, hidden weight norms, the three n-gram markers
and update spectra. gates printed first: the half rate arm must give R 0.814 +- 0.013 (t2_pilot_ratio.out) and the
markers of the main runs must match stages.out
run: bash local/analysis/heavy.sh .venv/bin/python local/analysis/r4/arms/arms.py > local/analysis/r4/arms/arms.out"""
import sys, os, json, numpy as np, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../r3_order'))
from lib import NGP, NV
ROOT = os.path.join(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../..')), os.environ.get('RUNS', 'runs_v3'))
STEM = {'sgd': 'sgd_lr0.005', 'adam': 'adam_lr0.0003', 'muon': 'muon_lr0.03', 'muon2': 'muon_lr0.015',
        'slow': 'muonslow_lr0.03', 'ns0': 'muonns0_lr0.03'}
SEEDS = {g: range(6) if g == 'muon2' else range(10) for g in STEM}
GRID = np.array([round(2.68 - 0.02 * i, 2) for i in range(72)])
BANDS = {'2.30-1.80': (2.30, 1.80), '2.60-2.40': (2.60, 2.40), '2.30-2.12': (2.30, 2.12), '2.10-1.80': (2.10, 1.80), '1.80-1.50': (1.80, 1.50)}
NG = torch.tensor(NGP[:3, :NV]).log().float()   # unigram, bigram, trigram log-probs on the 4096 test characters

runs = {}
for g, ss in SEEDS.items():
    for s in ss:
        log = json.load(open(f'{ROOT}/{STEM[g]}_seed{s}.json'))
        lp = torch.load(f'{ROOT}/{STEM[g]}_seed{s}_logprobs.pt', weights_only=True)[:, :16].flatten(1, 2).float().log_softmax(-1)
        sp = torch.load(f'{ROOT}/{STEM[g]}_seed{s}_spectra.pt', weights_only=True)
        runs[g, s] = dict(log=log, tr=np.array(log['save_train']), lp=lp, sp=sp)

def js_rows(P, Qs):
    """mean js (nats) between one model P [tokens, vocab] and each model in Qs [k, tokens, vocab], all log-probs"""
    m = torch.logaddexp(P, Qs) - np.log(2)
    return (0.5 * ((P.exp() * (P - m)).sum(-1) + (Qs.exp() * (Qs - m)).sum(-1))).mean(-1)

def save_at(g, s, t):
    tr = runs[g, s]['tr']; i = int(np.abs(tr - t).argmin()); return i if abs(tr[i] - t) <= 0.01 else None

# js between every two runs at every grid loss where both are matched
keys = [(g, s) for g in STEM for s in SEEDS[g]]; K = len(keys)
D = np.full((len(GRID), K, K), np.nan)
for j, t in enumerate(GRID):
    idx = [(k, save_at(*key, t)) for k, key in enumerate(keys)]; idx = [(k, i) for k, i in idx if i is not None]
    if len(idx) < 2: continue
    P = torch.stack([runs[keys[k]]['lp'][i] for k, i in idx])
    for a in range(len(idx) - 1):
        d = js_rows(P[a], P[a + 1:]).numpy()
        for b, v in zip(range(a + 1, len(idx)), d): D[j, idx[a][0], idx[b][0]] = D[j, idx[b][0], idx[a][0]] = v

def qmat(j, A, B, S):
    """n x n matrix whose off diagonal sum / (2 n (n-1)) is the excess between groups A and B (seed i of each)"""
    a = [keys.index((A, s)) for s in S]; b = [keys.index((B, s)) for s in S]; n = len(S); q = np.zeros((n, n))
    for i in range(n):
        for k in range(n):
            if i != k: q[i, k] = D[j, a[i], b[k]] + D[j, b[i], a[k]] - D[j, a[i], a[k]] - D[j, b[i], b[k]]
    return q

def ex(q, drop=None):
    keep = [i for i in range(q.shape[-1]) if i != drop]; n = len(keep)
    return q[..., keep, :][..., :, keep].sum((-1, -2)) / (2 * n * (n - 1))

def ratio(num, den, band, S):
    """mean excess of pair num over mean excess of pair den in a loss band, targets where all runs of all groups match,
    with a delete one seed jackknife; returns ratio, se, the two excesses, number of targets"""
    hi, lo = BANDS[band]; groups = set(num) | set(den); qs = []
    for j, t in enumerate(GRID):
        if not (lo - 1e-9 <= t <= hi + 1e-9): continue
        if any(save_at(g, s, t) is None for g in groups for s in S): continue
        qs.append((qmat(j, *num, S), qmat(j, *den, S)))
    qn = np.array([x[0] for x in qs]); qd = np.array([x[1] for x in qs]); n = len(S)
    r = ex(qn).mean() / ex(qd).mean()
    jk = np.array([ex(qn, d).mean() / ex(qd, d).mean() for d in range(n)])
    return r, np.sqrt((n - 1) / n * ((jk - jk.mean()) ** 2).sum()), ex(qn).mean(), ex(qd).mean(), len(qs)

def show(label, num, den, S=range(10)):
    for b in BANDS:
        r, se, a, d, n = ratio(num, den, b, S)
        print(f'  {label} loss {b}: {r:.3f} ± {se:.3f} (sqrt {np.sqrt(max(r, 0)):.3f}) | numerator excess {a:.4f} denominator {d:.4f} | {n} targets', flush=True)

print('== gate: half rate muon against adam, seeds 0 to 5 (expected R 0.814 ± 0.013 at loss 2.30 to 1.80)')
show('R half rate', ('muon2', 'adam'), ('muon', 'adam'), range(6))
print('\n== slow arm (hidden rate 0.003, adam part 0.0003)')
show('R vs adam = excess(slow, adam) / excess(muon, adam)', ('slow', 'adam'), ('muon', 'adam'))
show('R vs sgd  = excess(slow, sgd) / excess(muon, sgd)', ('slow', 'sgd'), ('muon', 'sgd'))
show('Q = excess(slow, adam) / excess(sgd, adam)', ('slow', 'adam'), ('sgd', 'adam'))
show('plain muon, same units: excess(muon, adam) / excess(sgd, adam)', ('muon', 'adam'), ('sgd', 'adam'))
print('\n== no newton-schulz arm (rate 0.03)')
show('A over E = excess(ns0, muon) / excess(adam, muon)', ('ns0', 'muon'), ('adam', 'muon'))
show('Qn = excess(ns0, adam) / excess(sgd, adam)', ('ns0', 'adam'), ('sgd', 'adam'))
show('excess(ns0, sgd) / excess(sgd, adam)', ('ns0', 'sgd'), ('sgd', 'adam'))
show('excess(ns0, slow) / excess(adam, muon)', ('ns0', 'slow'), ('adam', 'muon'))

def first_step(g, s, t):
    log = runs[g, s]['log']; return next((st for st, l in zip(log['save_step'], log['save_train']) if l <= t), np.nan)
print('\n== steps to each training loss, mean over seeds, and ratios')
for t in [2.4, 2.2, 2.0, 1.8, 1.6, 1.4, 1.2]:
    m = {g: np.nanmean([first_step(g, s, t) for s in range(10)]) for g in ['sgd', 'adam', 'muon', 'slow', 'ns0']}
    print(f'  {t}: ' + ' '.join(f'{g} {v:.0f}' for g, v in m.items()) + f' | slow/muon {m["slow"] / m["muon"]:.2f} ns0/muon {m["ns0"] / m["muon"]:.2f} ns0/slow {m["ns0"] / m["slow"]:.2f} ns0/adam {m["ns0"] / m["adam"]:.2f}')

def at_loss(g, t, f):
    v = [f(g, s, i) for s in range(10) if (i := save_at(g, s, t)) is not None]; return np.mean(v), len(v)
print('\n== embedding movement since the start (token embedding, save_moved) and hidden weight norm at matched loss')
hid = lambda g, s, i: runs[g, s]['sp']['sv'][i].double().pow(2).sum().sqrt().item()
tok = lambda g, s, i: runs[g, s]['log']['save_moved'][i]['tok.weight']
for t in [2.2, 1.3]:
    r = {g: at_loss(g, t, tok)[0] for g in ['adam', 'muon', 'slow', 'ns0']}; h = {g: at_loss(g, t, hid)[0] for g in ['adam', 'muon', 'slow', 'ns0']}
    print(f'  loss {t}: token embedding moved, over adam: muon {r["muon"] / r["adam"]:.2f} slow {r["slow"] / r["adam"]:.2f} ns0 {r["ns0"] / r["adam"]:.2f}; slow over muon {r["slow"] / r["muon"]:.2f}'
          f' | hidden weight norm over muon: slow {h["slow"] / h["muon"]:.2f} ns0 {h["ns0"] / h["muon"]:.2f} (adam {h["adam"] / h["muon"]:.2f})')

print('\n== n-gram markers (mean over seeds): closest approach to the unigram in steps 0 to 20, closest approach to the bigram over all saves, js to the trigram at loss 2.0')
print('   gate: stages.out gives unigram sgd 0.0151 adam 0.0079 muon 0.0954; bigram sgd 0.0196 adam 0.0205 muon 0.0398; trigram at 2.0 sgd 0.0922 adam 0.0959 muon 0.0643')
for g in ['sgd', 'adam', 'muon', 'slow', 'ns0']:
    u, b, tri = [], [], []
    for s in range(10):
        R = runs[g, s]; J = torch.stack([js_rows(p, NG) for p in R['lp']]).numpy()   # saves x 3
        early = [i for i, st in enumerate(R['log']['save_step']) if st <= 20]
        u.append(J[early, 0].min()); b.append(J[:, 1].min())
        i = save_at(g, s, 2.0); tri.append(J[i, 2] if i is not None else np.nan)
    print(f'  {g:5s} unigram {np.mean(u):.4f} (range {min(u):.4f} to {max(u):.4f}) | bigram {np.mean(b):.4f} | trigram at 2.0 {np.nanmean(tri):.4f}', flush=True)

print('\n== update and momentum buffer spectra at loss 2.2 (new arms only): stable rank = sum of squared singular values over the largest squared, median over the 36 matrices, mean over seeds')
for g in ['slow', 'ns0']:
    for key in ['sv_upd', 'sv_buf']:
        v = []
        for s in range(10):
            i = save_at(g, s, 2.2)
            if i is None: continue
            sv = runs[g, s]['sp'][key][i].double(); v.append(((sv ** 2).sum(-1) / (sv[:, 0] ** 2 + 1e-30)).median().item())
        print(f'  {g:5s} {key}: {np.mean(v):.1f} ({len(v)} seeds)')

# figure for the paper and talk: excess to adam at each loss target for sgd, muon and the two new muon arms,
# with 2 jackknife standard errors; a target is drawn only where all 10 seeds of both groups are matched
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.size': 12, 'axes.spines.top': False, 'axes.spines.right': False})
fig, ax = plt.subplots(figsize=(7.2, 3.9)); S = range(10)
for g, lab, col, ls in [('muon', 'Muon', '#2ca02c', '-'), ('slow', 'Muon, hidden rate ÷ 10', '#2ca02c', '--'),
                        ('ns0', 'Muon, no flattening', '#d62728', '-'), ('sgd', 'SGD', '#1f77b4', '-')]:
    m, se = np.full(len(GRID), np.nan), np.full(len(GRID), np.nan)
    for j, t in enumerate(GRID):
        if any(save_at(h, s, t) is None for h in (g, 'adam') for s in S): continue
        q = qmat(j, g, 'adam', S); jk = np.array([ex(q, d) for d in S]); m[j] = ex(q)
        se[j] = np.sqrt(9 / 10 * ((jk - jk.mean()) ** 2).sum())
    ax.plot(GRID, m, color=col, ls=ls, lw=1.8, label=lab); ax.fill_between(GRID, m - 2 * se, m + 2 * se, color=col, alpha=0.15, lw=0)
ax.axhline(0, color='gray', lw=0.6); ax.invert_xaxis(); ax.set_xlabel('training loss (models compared at the same loss)')
ax.set_ylabel('excess JS to Adam (nats)'); ax.legend(frameon=False, loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=2)
plt.tight_layout(); plt.savefig(os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../out/fig_arms_curve.pdf')); plt.close()
