import torch, json, sys, os, itertools, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from train import LOSS_GRID, SEEDS, SEEDS_LR2

OUT = sys.argv[1] if len(sys.argv) > 1 else 'runs'
OPTS = ['sgd', 'adam', 'muon']
NAME = {'sgd': 'SGD', 'adam': 'Adam', 'muon': 'Muon'}
COLOR = {'sgd': 'tab:blue', 'adam': 'tab:orange', 'muon': 'tab:green'}
PAIR_COLOR = {('sgd', 'adam'): 'tab:purple', ('sgd', 'muon'): 'tab:brown', ('adam', 'muon'): 'black'}
# a run is used at a target only if it has a save within this many nats of it: half a grid step, or 0.02 under
# the fallback rule of ANALYSIS_PLAN.md (second argument)
MAX_MISMATCH = float(sys.argv[2]) if len(sys.argv) > 2 else 0.01
RANGE = (2.5, 1.26)   # loss range of the one test per optimizer pair, fixed before seeing the new runs
ALPHA = 0.05 / 3      # 3 optimizer pairs; JS is the primary distance, top guess disagreement is descriptive
LRS = json.load(open(f'{OUT}/lrs.json'))
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
x = np.array(LOSS_GRID); T = len(x)

# muon arms: embeddings and output layer at 3 times adam's rate, momentum 0.9, the hidden rate at a tenth, and no
# newton-schulz steps (at its own picked rate).
# files carry the picked muon rate in their name
ARMS = {'emb': 'muonemb', 'mom09': 'muonmom09', 'slow': 'muonslow', 'ns0': 'muonns0'}
def load(o, which, s):
    path = f'{OUT}/{ARMS[which]}_lr{LRS[o]["best"]}_seed{s}' if which in ARMS else f'{OUT}/{o}_lr{LRS[o][which]}_seed{s}'
    if not os.path.exists(path + '.json'): return None
    log = json.load(open(path + '.json'))
    if log['diverged']: print('skipping diverged run', path); return None
    return log, torch.load(path + '_logprobs.pt', weights_only=True)[:, :16].clone()   # the 16 val windows; 4 train windows follow

# a run is keyed (optimizer, 'best' or 'second', seed); missing runs are skipped so partial results can be plotted
runs = {(o, w, s): r for o in OPTS for w, seeds in [('best', SEEDS), ('second', SEEDS_LR2)] + [(a, SEEDS) for a in ARMS if o == 'muon']
        for s in seeds if (r := load(o, w, s)) is not None}
keys = list(runs); R = len(keys)
def group(o, w, seeds): return [keys.index((o, w, s)) for s in seeds]
def common(*ows): return sorted(set.intersection(*[{k[2] for k in keys if k[:2] == ow} for ow in ows]))
seeds = common(*[(o, 'best') for o in OPTS])
print('runs loaded', R, 'seeds with all three optimizers', seeds)
assert len(seeds) >= 2, 'need 2 seeds with all three optimizers'

# save[r, j] is the save of run r whose training loss is nearest to grid target j, on either side, or -1 if none is
# within MAX_MISMATCH. nearest rather than first-below keeps the mismatch centred on 0 for every optimizer. a
# target is used for an optimizer pair only if every run of both optimizers is matched there, so a run that
# jumped over a target removes it for its pairs, but not for the pair it is not part of
save = np.full((R, T), -1); mism = np.full((R, T), np.nan)
for r, k in enumerate(keys):
    d = np.array(runs[k][0]['save_train'])[None] - x[:, None]      # T x saves
    i = np.abs(d).argmin(1); m = d[np.arange(T), i]
    ok = np.abs(m) <= MAX_MISMATCH; save[r, ok] = i[ok]; mism[r, ok] = m[ok]

def pairwise(P):
    """js divergence (nats) and top guess disagreement between every two of the models in P [models, tokens, vocab],
    mean over held-out tokens. log-probs are renormalised because they were stored as float16"""
    P = P.float().log_softmax(-1); E = P.exp(); negent = (E * P).sum(-1); top = P.argmax(-1)
    J = torch.zeros(len(P), len(P)); D1 = torch.zeros(len(P), len(P))
    for a in range(len(P) - 1):
        m = torch.logaddexp(P[a], P[a + 1:]) - np.log(2)
        J[a, a + 1:] = (0.5 * (negent[a] + negent[a + 1:] - ((E[a] + E[a + 1:]) * m).sum(-1))).mean(-1)
        D1[a, a + 1:] = (top[a] != top[a + 1:]).float().mean(-1)
    return (J + J.T).numpy(), (D1 + D1.T).numpy()

# D[metric][j] is the R x R distance matrix at target j, nan for runs without a matched save there
# step[metric][r, j] is the distance between run r's own saves for targets j and j+1: how far one model moves in 0.02 nats
D = {'js': np.full((T, R, R), np.nan), 'top1': np.full((T, R, R), np.nan)}
step = {'js': np.full((R, T), np.nan), 'top1': np.full((R, T), np.nan)}
def preds(r, i): return runs[keys[r]][1][i].flatten(0, 1).to(DEVICE)
for j in range(T):
    v = np.flatnonzero(save[:, j] >= 0)
    if len(v) < 2: continue
    for key, d in zip(D, pairwise(torch.stack([preds(r, save[r, j]) for r in v]))): D[key][j][np.ix_(v, v)] = d
    for r in v:
        if j + 1 < T and x[j] < 2.69 and save[r, j + 1] > save[r, j]:   # only where the grid step is 0.02
            d = pairwise(torch.stack([preds(r, save[r, j]), preds(r, save[r, j + 1])]))
            step['js'][r, j], step['top1'][r, j] = d[0][0, 1], d[1][0, 1]

def compare(D, A, B):
    """do two groups of runs (A[i] and B[i] share seed i) differ beyond seed noise: once over RANGE, and where it starts
    excess = mean distance across groups minus the average of the two within-group means, different-seed pairs only.
    for js this estimates the squared distance between the groups' mean predictions, so it is 0 when the groups
    differ only in how noisy they are. se is the delete-one-seed jackknife
    seed i of both groups shares init and data order, so labels are swapped only inside seed pairs, all 2^n ways;
    the all-swapped labelling equals the true one, so the smallest p is 2/2^n (7 seeds needed for 0.05/3)
    p_mean tests the mean excess over RANGE. p_adj compares each target with the largest excess anywhere on the curve
    under each swap, each target first divided by its spread over swaps so noisy targets do not set the bar; the
    chance of any false positive along the curve is then at most the level used, which makes the onset a valid claim
    onset is the first (highest loss) target with p_adj below ALPHA, searched on the fine part of the grid only:
    above 2.7 every run is still passing through unigram and bigram statistics and targets are 0.1 apart. requiring every later target to pass as well
    was tried on synthetic curves and lost most real onsets, because seed noise grows as loss falls"""
    n = len(A)
    def sub(a, b): return D[:, a][:, :, b]
    Q = (sub(A, B) + sub(B, A) - sub(A, A) - sub(B, B)) * (1 - np.eye(n))           # T x n x n
    S = np.array(list(itertools.product([1, -1], repeat=n)))                        # 2^n x n, row 0 is the true labels
    gaps = np.einsum('pa,tab,pb->tp', S, Q, S) / (2 * n * (n - 1))                  # T x 2^n
    keep = 1 - np.eye(n)
    jack = np.array([(Q * keep[i][:, None] * keep[i][None]).sum((1, 2)) for i in range(n)]) / max(2 * (n - 1) * (n - 2), 1)
    if n < 3: jack[:] = np.nan   # no error bar from 2 seeds
    ok = ~np.isnan(gaps[:, 0]) & (x < 2.69); in_range = ok & (x <= RANGE[0]) & (x >= RANGE[1])
    p_adj = np.full(T, np.nan); p_mean = onset = np.nan
    if ok.any():
        z = gaps[ok] / np.maximum(gaps[ok].std(1, keepdims=True), 1e-12)
        p_adj[ok] = (z.max(0)[None] >= z[:, :1]).mean(1)
        if (p_adj < ALPHA).any(): onset = x[np.argmax(p_adj < ALPHA)]
    if in_range.any(): m = gaps[in_range].mean(0); p_mean = (m >= m[0]).mean()
    return dict(excess=gaps[:, 0], se=np.sqrt((n - 1) / n * ((jack - jack.mean(0)) ** 2).sum(0)), jack=jack, n=n,
                within=(sub(A, A) + sub(B, B)).sum((1, 2)) / (2 * n * (n - 1)), p_adj=p_adj, p_mean=p_mean, onset=onset,
                mean=gaps[in_range, 0].mean() if in_range.any() else np.nan, in_range=in_range)

res = {}
for key in D:
    c = res[key] = {'opt': {}, 'lr': {}}
    for o1, o2 in itertools.combinations(OPTS, 2):
        c['opt'][o1, o2] = compare(D[key], group(o1, 'best', seeds), group(o2, 'best', seeds))
    for o in OPTS:   # lr control: the same comparison between one optimizer's two learning rates
        s2 = common((o, 'best'), (o, 'second'))
        if len(s2) >= 2: c['lr'][o] = compare(D[key], group(o, 'best', s2), group(o, 'second', s2))

def mean_runs(a, o):
    a = a[group(o, 'best', seeds)]; n = (~np.isnan(a)).sum(0)
    return np.where(n > 0, np.nansum(a, 0) / np.maximum(n, 1), np.nan)
# drawn at printed size (full page width, 7 in) so text is not shrunk in the pdf
plt.rcParams.update({'font.size': 9, 'axes.titlesize': 9, 'legend.fontsize': 7.5})
def excess_panel(a, key, title):
    a.axhline(0, color='gray', lw=0.5)
    for (o1, o2), c in res[key]['opt'].items():
        line, = a.plot(x, c['excess'], lw=1.5, color=PAIR_COLOR[o1, o2], label=f'{NAME[o1]} vs {NAME[o2]}')
        a.fill_between(x, c['excess'] - 2 * c['se'], c['excess'] + 2 * c['se'], color=line.get_color(), alpha=0.2, lw=0)
    for o, c in res[key]['lr'].items(): a.plot(x, c['excess'], color=COLOR[o], ls=':', lw=1.2, label=f'{NAME[o]}: full rate against half rate')
    a.set(title=title, xlabel='training loss (models compared at the same loss)'); a.invert_xaxis()

# main figure: how fast each optimizer trains, and how far apart their predictions are at the same loss
fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.4), gridspec_kw={'width_ratios': [1, 1.25]})
for k in keys:
    if k[1] != 'best': continue
    log = runs[k][0]; st = np.array(log['save_step']); ok = st >= 1   # training loss at every save, log axis needs step >= 1
    ax[0].plot(st[ok], np.array(log['save_train'])[ok], color=COLOR[k[0]], lw=0.7, alpha=0.7, label=NAME[k[0]] if k[2] == seeds[0] else None)
ax[0].set(xscale='log', xlabel='training step (log scale)', ylabel='training loss (nats)', title='(a) Training loss, 10 seeds per optimizer'); ax[0].legend(frameon=False)
excess_panel(ax[1], 'js', '(b) Excess JS between optimizers (nats)')
# the bigram plateau, referred to throughout the write up
ax[0].axhline(2.5, color='gray', ls='--', lw=0.7); ax[0].text(1.2, 2.3, 'plateau', fontsize=7, color='gray', va='top')
ax[1].axvline(2.5, color='gray', ls='--', lw=0.7); ax[1].text(2.48, ax[1].get_ylim()[1] * 0.95, 'plateau', fontsize=7, color='gray', ha='right', va='top')
fig.legend(*ax[1].get_legend_handles_labels(), loc='lower right', ncol=3, frameon=False, bbox_to_anchor=(1, 0))
plt.tight_layout(pad=0.4, rect=(0, 0.11, 1, 1)); plt.savefig(f'{OUT}/figure.pdf'); plt.savefig(f'{OUT}/figure.png', dpi=300); plt.close()

# appendix figure: seed noise and how far one run moves per grid step (a check on matching), and the top guess version
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.9))
for o in OPTS:
    g = group(o, 'best', seeds); w = D['js'][:, g][:, :, g].sum((1, 2)) / (len(g) * (len(g) - 1))
    ax[0].plot(x, w, color=COLOR[o], lw=1.2, label=f'{NAME[o]}, two seeds')
    ax[0].plot(x, mean_runs(step['js'], o), color=COLOR[o], ls=':', lw=1.2, label=f'{NAME[o]}, one run 0.02 nats later')
ax[0].set(title='(a) JS between two seeds of one optimizer (nats)', xlabel='training loss'); ax[0].invert_xaxis(); ax[0].legend(frameon=False, fontsize=6)
excess_panel(ax[1], 'top1', '(b) Top guess differs, beyond seed noise')
fig.legend(*ax[1].get_legend_handles_labels(), loc='lower right', ncol=3, frameon=False, bbox_to_anchor=(1, 0))
plt.tight_layout(pad=0.4, rect=(0, 0.11, 1, 1)); plt.savefig(f'{OUT}/figure_appendix.pdf'); plt.savefig(f'{OUT}/figure_appendix.png', dpi=300); plt.close()

# numbers for the write-up
print('lrs', LRS)
print(f'loss mismatch at matched saves: largest {np.nanmax(np.abs(mism)):.4f}; mean signed per optimizer (a difference '
      'between optimizers is what could fake an effect) '
      + ' '.join(f'{o}={np.nanmean(mism[group(o, "best", seeds)]):+.4f}' for o in OPTS))
for key in res:
    c = res[key]; tested = key == 'js'   # top guess disagreement is descriptive, only js is tested
    print(key, f'(one sided tests at level {ALPHA:.4f} per pair, tolerance {MAX_MISMATCH})' if tested else '(descriptive, not tested)')
    for (o1, o2), r in c['opt'].items():
        ok = np.flatnonzero(~np.isnan(r['excess']))
        if len(ok) == 0: print(f'  {o1} vs {o2}: no target where every run has a matched save'); continue
        n_range = ((x <= RANGE[0]) & (x >= RANGE[1])).sum()
        line = (f'  {o1} vs {o2}: {r["n"]} seeds, {len(ok)} targets from {x[ok[0]]:.2f} to {x[ok[-1]]:.2f}; mean excess over '
                f'{r["in_range"].sum()} of the {n_range} targets in {RANGE} {r["mean"]:+.4f}')
        if tested:   # test 2 (split point) is read only if test 1 rejects
            line += f', test 1 p {r["p_mean"]:.4f}; split point '
            if not r['p_mean'] < ALPHA: line += 'not read, test 1 did not reject'
            elif np.isnan(r['onset']): line += 'not found'
            else: line += f'at loss {r["onset"]:.2f}, {(r["p_adj"][x <= r["onset"]] < ALPHA).sum()} of {(ok >= np.argmax(x == r["onset"])).sum()} targets from there on pass'
        print(line)
        for o in (o1, o2):   # is the optimizer excess larger than the lr excess: mean of the difference over shared targets, same seeds
            if o not in c['lr']: continue
            s2 = common((o, 'best'), (o, 'second'), (o1, 'best'), (o2, 'best')); n = len(s2)
            l = compare(D[key], group(o, 'best', s2), group(o, 'second', s2)); b = compare(D[key], group(o1, 'best', s2), group(o2, 'best', s2))
            both = b['in_range'] & l['in_range']
            if not both.any(): continue
            dj = (b['jack'] - l['jack'])[:, both].mean(1)
            print(f'    minus {o} two rates excess, mean over {both.sum()} shared targets in range: {(b["excess"] - l["excess"])[both].mean():+.4f} '
                  f'(jackknife se {np.sqrt((n - 1) / n * ((dj - dj.mean()) ** 2).sum()):.4f}, {n} seeds; {o} two rates excess {l["excess"][both].mean():+.4f})')
    for j in range(0, T, 5):
        row = [f'{a[0]}{b[0]}={r["excess"][j]:+.4f}±{r["se"][j]:.4f} ({r["excess"][j] / r["within"][j]:+.0%} of within' + (f', p_adj={r["p_adj"][j]:.3f})' if tested else ')')
               for (a, b), r in c['opt'].items() if not np.isnan(r['excess'][j])]
        if not row: continue
        print(f'  loss {x[j]:.2f}  ' + ' '.join(row) + '  lr ' + ' '.join(f'{o[0]}={r["excess"][j]:+.4f}' for o, r in c['lr'].items())
              + '  one run 0.02 on ' + ' '.join(f'{o[0]}={mean_runs(step[key], o)[j]:.4f}' for o in OPTS))

# muon arms (ANALYSIS_PLAN.md, momentum control and slow embeddings): how far the arm is from plain muon, and whether
# the excess of muon over another optimizer shrinks when the arm replaces plain muon; same seeds, shared targets
def se_jack(d, n): return np.sqrt((n - 1) / n * ((d - d.mean()) ** 2).sum())
for arm in ARMS:
    s2 = common(*[(o, 'best') for o in OPTS], ('muon', arm)); n = len(s2)
    if n < 3: continue
    a = compare(D['js'], group('muon', 'best', s2), group('muon', arm, s2))
    print(f'{ARMS[arm]} ({n} seeds): excess against plain muon {a["mean"]:+.4f} over {a["in_range"].sum()} targets '
          f'(jackknife se {se_jack(a["jack"][:, a["in_range"]].mean(1), n):.4f})')
    for o in ['adam', 'sgd']:
        b = compare(D['js'], group(o, 'best', s2), group('muon', 'best', s2)); c = compare(D['js'], group(o, 'best', s2), group('muon', arm, s2))
        both = b['in_range'] & c['in_range']; plain, with_arm = b['excess'][both].mean(), c['excess'][both].mean()
        print(f'  {o} vs muon {plain:+.4f}, {o} vs {ARMS[arm]} {with_arm:+.4f}: drop {plain - with_arm:+.4f} = {(plain - with_arm) / plain:+.0%} '
              f'(jackknife se {se_jack((b["jack"] - c["jack"])[:, both].mean(1), n):.4f}, {both.sum()} shared targets)')
    # movement of embeddings and output layer since the start, arm over plain muon, at matched losses in RANGE
    ratio = {}
    for seed in s2:
        r1, r2 = keys.index(('muon', 'best', seed)), keys.index(('muon', arm, seed))
        for j in np.flatnonzero((save[r1] >= 0) & (save[r2] >= 0) & (x <= RANGE[0]) & (x >= RANGE[1])):
            m1, m2 = runs[keys[r1]][0]['save_moved'][save[r1, j]], runs[keys[r2]][0]['save_moved'][save[r2, j]]
            for k in m1: ratio.setdefault(k, []).append(m2[k] / m1[k])
    print('  moved since start, arm / plain muon: ' + ' '.join(f'{k}={np.mean(v):.2f}' for k, v in ratio.items()))
