"""control arm numbers quoted in the ledger (K10a, K10b, correction 5, N2), from the reviewer's pass
run: bash local/analysis/heavy.sh .venv/bin/python local/analysis/r3_review_order/a12_ctrl.py > local/analysis/r3_review_order/a12_ctrl.out"""
import sys, os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '../r3_review_order'))
from rlib import *
for n, lab in [(0, 'letter frequencies'), (1, 'letter pairs')]:
    out = []
    for arm, seeds in [('sgd', S10), ('adam', S10), ('muon', S10), ('sgd2', S6), ('adam2', S6), ('muon2', S6), ('emb', S6), ('mom09', S6)]:
        v = np.array([load(arm, s, ('jsm',))['jsm'][:, n].min() for s in seeds]); out.append(f'{arm} {v.mean():.4f} ({v.min():.4f} to {v.max():.4f})')
    print(f'closest approach to the {lab} model: ' + ' | '.join(out))
a = np.mean([load('adam', s, ('jsm',))['jsm'][:, 1].min() for s in S6]); m = np.mean([load('muon', s, ('jsm',))['jsm'][:, 1].min() for s in S6]); e = np.mean([load('emb', s, ('jsm',))['jsm'][:, 1].min() for s in S6])
print(f'share of muon\'s extra distance to the pair model that the embedding arm removes, same 6 seeds: {(m - e) / (m - a):.0%} (ledger 62%)')
T = [2.3, 2.2, 2.1, 2.0, 1.9, 1.8, 1.7, 1.6]
L = {x: at(x, S10 if x in MAIN else S6, T) for x in ['adam', 'muon', 'muon2', 'emb', 'mom09', 'sgd']}
ref = np.nanmean(L['muon'][6:] - L['adam'][6:], (0, 1))
print('per character pattern of each arm minus adam (seeds 0 to 5) against muon minus adam on seeds 6 to 9, loss 2.3 to 1.6: correlation, slope')
for arm in ['muon', 'muon2', 'emb', 'mom09', 'sgd']:
    d = np.nanmean(L[arm][:6] - L['adam'][:6], (0, 1)); print(f'   {arm}: r {np.corrcoef(d, ref)[0, 1]:+.2f}, slope {((d - d.mean()) * (ref - ref.mean())).sum() / ((ref - ref.mean()) ** 2).sum():+.2f}')
for t in [2.2, 2.0, 1.8, 1.5]:
    r = []
    for s in S6:
        a_, b_ = load('muon', s, ('save_step', 'save_train')), load('muon2', s, ('save_step', 'save_train')); i, j = nearest(a_['save_train'], [t])[0], nearest(b_['save_train'], [t])[0]
        if i >= 0 and j >= 0: r.append(b_['save_step'][j] / a_['save_step'][i])
    print(f'steps of half rate muon over muon at training loss {t}: {np.mean(r):.2f}')
