"""N2 (steps to reach a class loss), N6 on the large validation sample of the logs, K10 headline numbers, the half rate
and embedding arms on the two sides. reviewer's own code on his own pass over the saved predictions.
run: bash local/analysis/heavy.sh .venv/bin/python local/analysis/r3_review_order/a6_steps_k10.py > local/analysis/r3_review_order/a6_steps_k10.out"""
import sys, os, itertools; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '../r3_review_order'))
from rlib import *
np.set_printoptions(linewidth=220, precision=4, suppress=True)
M = dict(np.load(f'{HERE}/masks.npz')); M2 = dict(np.load(f'{HERE}/masks2.npz')); colon, le, punct, spp, inword3, head, lp, ll, vis = [M[k] for k in ['colon', 'le', 'punct', 'spp', 'inword3', 'head', 'lp', 'll', 'vis']]
bound, top, bot, leL = M2['bound_L'], M2['top'], M2['bot'], M2['le_L']; ALL = np.ones(NV, bool)
C = {'all 4,096 characters': ALL, 'letters inside a word from the 3rd on': inword3, 'letters in the K11 top third': inword3 & top, 'the 430': bound, 'punctuation': M2['punct_L'], 'line breaks of speech': leL, 'line breaks after 40 or more characters': leL & vis & (lp >= 40), 'colon after a name': M2['colon_L']}
R = {(o, s): load(o, s, ('save_step', 'save_train', 'save_val', 'loss')) for o in MAIN for s in S10}

print('== N2. steps to reach the class loss adam has at a training loss. ledger (adam over muon at 2.2, 2.0, 1.8): all 6.6, 5.6, 5.2; letters 7.6, 6.3, 5.6; the 430 3.5, 3.0, 2.8; line breaks 2.2, 1.9')
print('   last save of each run: step (training loss), median over seeds: ' + ' '.join(f'{o} {np.median([R[o, s]["save_step"][-1] for s in S10]):.0f} ({np.median([R[o, s]["save_train"][-1] for s in S10]):.2f})' for o in MAIN))
def cl(o, s, m): return R[o, s]['loss'][:, :NV][:, m].astype(np.float64).mean(1)
def first_stay(steps, v, lvl):
    """first save from which the class loss is at or below the level at that save and the next one; nan if never"""
    ok = np.where((v[:-1] <= lvl) & (v[1:] <= lvl))[0]; return float(steps[ok[0]]) if len(ok) else np.nan
print('   (a) seed by seed (paired): level = adam\'s class loss at its save for the training loss; step = first save of the same seed\'s run at or below it (and at the next save)')
for g, m in C.items():
    out = []
    for t in [2.2, 2.0, 1.8, 1.6]:
        ra, rs, nm, lv = [], [], 0, []
        for s in S10:
            ia = nearest(R['adam', s]['save_train'], [t])[0]; lvl = cl('adam', s, m)[ia]; lv.append(lvl)
            sa = first_stay(R['adam', s]['save_step'], cl('adam', s, m), lvl); sm = first_stay(R['muon', s]['save_step'], cl('muon', s, m), lvl); ss = first_stay(R['sgd', s]['save_step'], cl('sgd', s, m), lvl)
            nm += np.isnan(sm); ra.append(sa / sm if not np.isnan(sm) else np.nan); rs.append(ss / sa if not np.isnan(ss) else np.nan)
        ra, rs = np.array(ra), np.array(rs); ok = ~np.isnan(ra)
        out.append(f'{t}: adam/muon {np.nanmedian(ra):.1f} ({np.nanmin(ra):.1f} to {np.nanmax(ra):.1f}), muon faster in {(ra[ok] > 1).sum()}/10, never reached by muon in {nm}/10 | sgd/adam {np.nanmedian(rs):.1f}')
    print(f'     {g} (n={m.sum()})\n        ' + '\n        '.join(out))
print('   (b) the ledger way (seed mean curve on a common grid of steps), to see where its missing entries come from')
SG = np.exp(np.linspace(np.log(10), np.log(6000), 500))
def curve(o, s, m):
    st = R[o, s]['save_step'].astype(float); v = cl(o, s, m); return np.where(SG <= st.max(), np.interp(np.log(SG), np.log(st[1:]), v[1:]), np.nan)
for g in ['line breaks of speech', 'line breaks after 40 or more characters', 'the 430']:
    m = C[g]; cm_ = np.nanmean([curve('muon', s, m) for s in S10], 0); ca = np.nanmean([curve('adam', s, m) for s in S10], 0)
    for t in [2.2, 2.0, 1.8, 1.6, 1.4]:
        lvl = np.mean([cl('adam', s, m)[nearest(R['adam', s]['save_train'], [t])[0]] for s in S10])
        fa = [first_stay(SG, c, lvl) for c in (ca, cm_)]
        print(f'     {g}, level of adam at {t} = {lvl:.3f}: adam step {fa[0]:.0f}, muon step {fa[1]:.0f} | lowest value the muon seed mean curve ever has {np.nanmin(cm_):.3f} (at step {SG[np.nanargmin(cm_)]:.0f}); muon at its last common step {cm_[~np.isnan(cm_)][-1]:.3f}')

print('\n== N6 on the validation loss of the logs (4 fixed validation batches = 65,536 characters), runs matched on training loss. muon minus adam, sgd minus adam')
for t in [2.64, 2.6, 2.5, 2.4, 2.3, 2.2, 2.1, 2.0, 1.9, 1.8, 1.7, 1.6, 1.5, 1.4, 1.3, 1.26]:
    v = {o: np.array([R[o, s]['save_val'][i] if (i := nearest(R[o, s]['save_train'], [t])[0]) >= 0 else np.nan for s in S10]) for o in MAIN}
    tr_ = {o: np.array([R[o, s]['save_train'][i] if (i := nearest(R[o, s]['save_train'], [t])[0]) >= 0 else np.nan for s in S10]) for o in MAIN}
    print(f'   {t}: muon-adam {fmt(v["muon"] - v["adam"], nd=4)} | sgd-adam {fmt(v["sgd"] - v["adam"], nd=4)} | training loss mismatch muon-adam {np.nanmean(tr_["muon"] - tr_["adam"]):+.4f}')

print('\n== K10. closest approach to the counting models over ALL saves of a run (mean JS on the 4,096 test characters, reviewer counting models)')
J = {(o, s): load(o, s, ('save_step', 'save_train', 'jsm', 'topeq', 'marg')) for o in MAIN for s in S10}
for n, nm in [(0, 'letter frequencies'), (1, 'letter pairs'), (2, '3 letters')]:
    for o in MAIN:
        mn = np.array([J[o, s]['jsm'][:, n].min() for s in S10]); k = [int(J[o, s]['jsm'][:, n].argmin()) for s in S10]
        print(f'   {nm}: {o} {mn.mean():.4f} ({mn.min():.4f} to {mn.max():.4f}) at step {np.median([J[o, s]["save_step"][i] for s, i in zip(S10, k)]):.0f}, loss {np.mean([J[o, s]["save_train"][i] for s, i in zip(S10, k)]):.2f}')
print('   ledger: frequencies adam 0.0079 (0.0040 to 0.0122, loss 3.25), sgd 0.0151 (0.0055 to 0.0210), muon 0.095 (0.081 to 0.104) at step 2; pairs sgd 0.0196, adam 0.0205 at 2.46, muon 0.0398 (0.0386 to 0.0408) at 2.51')
def jsd(p, q):
    m = 0.5 * (p + q); return 0.5 * ((p * (np.log(p + 1e-30) - np.log(m + 1e-30))).sum(-1) + (q * (np.log(q + 1e-30) - np.log(m + 1e-30))).sum(-1))
for o in ['adam', 'sgd']:
    for j, lab in [(0, 'frequencies'), (1, 'pairs')]:
        Pc = [np.exp(load(o, s, ('close',))['close'][j].astype(np.float64)) for s in S10]
        print(f'   {o}: two seeds, each at its closest approach to the {lab} model, are {np.mean([jsd(Pc[a], Pc[b]).mean() for a, b in itertools.combinations(range(10), 2)]):.4f} apart (ledger 0.0058 and 0.0094 for frequencies, 0.010 for pairs)')
print('   yardsticks: frequency to pair model %.3f, pair to 3 letter model %.3f (ledger 0.219, 0.141)' % (jsd(NG[0, :NV], NG[1, :NV]).mean(), jsd(NG[1, :NV], NG[2, :NV]).mean()))
print('   one prediction for every context? JS of the average prediction to the frequencies against the mean JS per character, by step')
for o in MAIN:
    for st in [2, 5, 8]:
        v = np.array([(jsd(J[o, s]['marg'][k].astype(np.float64) / J[o, s]['marg'][k].sum(), UNI), J[o, s]['jsm'][k, 0], J[o, s]['save_train'][k]) for s in S10 for k in np.where(J[o, s]['save_step'] == st)[0][:1]])
        print(f'      {o} step {st}: loss {v[:, 2].mean():.2f}, average prediction {v[:, 0].mean():.4f}, per character {v[:, 1].mean():.4f}')
print('   plateau, steps between training loss 2.56 and 2.44: ' + ' '.join(f'{o} {np.median(v):.0f} ({min(v)} to {max(v)})' for o in MAIN for v in [[int(J[o, s]["save_step"][i[1]] - J[o, s]["save_step"][i[0]]) for s in S10 for i in [nearest(J[o, s]["save_train"], [2.56, 2.44])] if (i >= 0).all()]]) + '  (ledger sgd 286 (267 to 455), adam 104 (86 to 116), muon 15 (14 to 16))')
print('   same first guess as the pair model at loss 2.46: ' + ' '.join(f'{o} {np.nanmean([J[o, s]["topeq"][i, 1] for s in S10 for i in nearest(J[o, s]["save_train"], [2.46]) if i >= 0]):.3f}' for o in MAIN) + ' (ledger 86 to 87% for sgd and adam)')
W = np.round(np.arange(2.30, 1.79, -0.02), 2)
def rng(o, s, n, W): i = nearest(J[o, s]['save_train'], W); return J[o, s]['jsm'][i[i >= 0], n].mean()
for n, lo, hi, led in [(2, 1.8, 2.3, 'muon 0.0791, adam 0.1028, sgd 0.1014, difference -0.0237 ± 0.0007'), (3, 1.6, 2.2, '-0.0177 ± 0.0004'), (4, 1.5, 2.1, '-0.0105 ± 0.0004')]:
    Wn = np.round(np.arange(hi, lo - 0.01, -0.02), 2); v = {o: np.array([rng(o, s, n, Wn) for s in S10]) for o in MAIN}
    print(f'   JS to the {n + 1} letter model, loss {hi} to {lo}: ' + ' '.join(f'{o} {v[o].mean():.4f}' for o in MAIN) + f' | muon-adam {fmt(v["muon"] - v["adam"], nd=4)} | sgd-adam {fmt(v["sgd"] - v["adam"], nd=4)}   <- ledger: {led}')
print('   first guess equal to the 3 letter model\'s at loss 2.2 (ledger muon 72.1%, adam 61.8%, sgd 60.8%): ' + ' '.join(f'{o} {np.mean([J[o, s]["topeq"][nearest(J[o, s]["save_train"], [2.2])[0], 2] for s in S10]):.3f}' for o in MAIN))
print('   and the first guess RIGHT (accuracy) at loss 2.2, all characters: ' + ' '.join(f'{o} {np.mean([(load(o, s, ("top",))["top"][nearest(J[o, s]["save_train"], [2.2])[0], :NV] == yv).mean() for s in S10]):.3f}' for o in MAIN) + f' | the 3 letter model itself {(NG[2, :NV].argmax(1) == yv).mean():.3f}, the pair model {(NG[1, :NV].argmax(1) == yv).mean():.3f}')
del R, J

print('\n== the two sides in the control arms (seeds 0 to 5), fine grid. ledger: at half rate muon keeps 77% of the gap on the 430 but 25% of the letter lead at 2.0 to 1.6')
FINE = np.round(np.arange(2.3, 1.59, -0.02), 2); ARMS = ['sgd', 'adam', 'muon', 'sgd2', 'adam2', 'muon2', 'emb', 'mom09']
LF = {a: at(a, S6, FINE) for a in ARMS}
def Dc(a, b, lo, hi):
    w = (FINE <= hi + 1e-9) & (FINE >= lo - 1e-9); return np.nanmean(LF[a][:, w] - LF[b][:, w], 1)
for tag, m in [('the 430', bound), ('letters inside a word from the 3rd on', inword3), ('letters in the K11 top third', inword3 & top), ('K11 top third', top), ('K11 bottom third', bot), ('line breaks after 40 or more characters', leL & vis & (lp >= 40)), ('all', ALL)]:
    print(f'   {tag} (n={m.sum()})')
    for lo, hi in [(2.1, 2.3), (1.6, 2.0)]:
        print(f'      loss {hi} to {lo}: ' + ' | '.join(f'{a}-{b} {fmt(Dc(a, b, lo, hi)[:, m].mean(1))}' for a, b in [('muon', 'adam'), ('muon2', 'adam2'), ('muon2', 'adam'), ('emb', 'adam'), ('mom09', 'adam'), ('sgd2', 'adam2')]))
