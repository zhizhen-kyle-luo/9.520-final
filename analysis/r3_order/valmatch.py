"""robustness: the main contrasts when the two models are matched on VALIDATION loss (the log's 4 fixed validation
batches) instead of training loss. saves were triggered by training loss, so this re-matches among the saved points.
run: bash local/analysis/heavy.sh .venv/bin/python local/analysis/r3_order/valmatch.py > local/analysis/r3_order/valmatch.out"""
import sys, os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '../r3_order'))
from lib import *
M = dict(np.load(f'{HERE}/classes_masks.npz')); F = {k[2:]: v for k, v in M.items() if k.startswith('F_')}
head, lp, ll, since, vis = F['head'] == 1, F['line_pos'], F['line_len'], F['since_nl'], F['vis'] == 1
nl, xnl = isin(yv, '\n'), isin(xv, '\n'); le = nl & ~xnl & ~(head & (lp == ll)); colon = M['P_colon that ends a speaker name']
boundary = colon | le | M['P_punctuation mark'] | M['P_space after punctuation']
inword3 = M['P_inside a word, 3rd letter'] | M['P_inside a word, 4th letter'] | M['P_inside a word, 5th letter or later']
gain = NGL[1, :NV] - NGL[3, :NV]; q = np.quantile(gain, [1 / 3, 2 / 3])
C = {'all': np.ones(NV, bool), 'boundary set': boundary, 'letters inside a word from the 3rd on': inword3, 'third where the 4 letter model beats the 2 letter model most': gain >= q[1],
     'third where it helps least': gain < q[0], 'line break, line has 40 or more characters': le & vis & (since >= 40), 'colon that ends a speaker name': colon}
R = {(o, s): run(o, s, ('save_train', 'save_val', 'loss')) for o in MAIN for s in S10}
for key, T in [('save_val', [2.3, 2.2, 2.1, 2.0, 1.9, 1.8, 1.7]), ('save_train', [2.3, 2.2, 2.1, 2.0, 1.9, 1.8, 1.7, 1.6])]:
    print(f'\nmatched on {key}, targets {T}: mean over the targets where both runs of a seed are matched, then mean ± se over seeds [chunk se] (seeds above 0)')
    for g, m in C.items():
        out = []
        for a, b in [('muon', 'adam'), ('sgd', 'adam')]:
            D = []
            for s in S10:
                ia, ib = match(R[a, s][key], T), match(R[b, s][key], T); ok = (ia >= 0) & (ib >= 0)
                if ok.any(): D.append((R[a, s]['loss'][ia[ok]][:, :NV].astype(np.float64) - R[b, s]['loss'][ib[ok]][:, :NV].astype(np.float64)).mean(0))
            D = np.array(D); mu, se, k, n = seed_stats(D[:, m].mean(1)); out.append(f'{a}-{b} {mu:+.3f}±{se:.3f}[{chunk_se(D.mean(0), m):.3f}]({k}/{n})')
        print(f'  {g:62s} n={m.sum():4d} ' + ' | '.join(out))
    print('  matched targets per seed (muon and adam both): ' + ' '.join(str(int(((match(R['muon', s][key], T) >= 0) & (match(R['adam', s][key], T) >= 0)).sum())) for s in S10))
