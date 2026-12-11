"""K11, K12b, N4, N5, N6 and the corrections, recomputed by the reviewer from his own pass over the saved predictions
and his own class masks. each line: what the ledger says, then the reviewer's number.
run: bash local/analysis/heavy.sh .venv/bin/python local/analysis/r3_review_order/a2_classes.py > local/analysis/r3_review_order/a2_classes.out"""
import sys, os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '../r3_review_order'))
from rlib import *
np.set_printoptions(linewidth=220, precision=3, suppress=True)
M = dict(np.load(f'{HERE}/masks.npz')); colon, le, punct, spp, inword3, head, lp, ll, vis = [M[k] for k in ['colon', 'le', 'punct', 'spp', 'inword3', 'head', 'lp', 'll', 'vis']]
F = features('val'); line = F['line']
nl, xnl = yv == CI['\n'], xv == CI['\n']
# the ledger's rule drops the heading LUCENTIO: that has no speech under it (chunk 12). rebuild its masks from mine
odd = head & (line == 'LUCENTIO:') & (F['j'] - lp == 66183)
colon_L = colon & ~odd; punct_L = punct | (colon & odd); le_L = le | (nl & odd & (lp == ll)); bound_L = colon_L | le_L | punct_L | spp; bound = colon | le | punct | spp
FINE = np.round(np.arange(2.68, 1.25, -0.02), 2)
LF = {o: at(o, S10, FINE) for o in MAIN}                      # [10, 72, 4096]
def D(a, b, lo, hi):
    """per seed, per character: a minus b averaged over the grid losses in [lo, hi]"""
    w = (FINE <= hi + 1e-9) & (FINE >= lo - 1e-9); return np.nanmean(LF[a][:, w] - LF[b][:, w], 1)
def show(tag, m, lo, hi, pairs=(('muon', 'adam'), ('sgd', 'adam')), ledger=''):
    out = []
    for a, b in pairs:
        d = D(a, b, lo, hi); out.append(f'{a}-{b} ' + fmt(d[:, m].mean(1), d.mean(0), m))
    print(f'  {tag} (n={m.sum()}), loss {hi} to {lo}: ' + ' | '.join(out) + (f'   <- ledger: {ledger}' if ledger else ''))

print('== K12b the 430 and the letters (fine grid of training losses, every 0.02)')
show('the 430, ledger rule', bound_L, 1.6, 2.3, ledger='muon +0.253 ± 0.006 [0.024], sgd +0.073 ± 0.007 [0.018]')
show('the 429, reviewer rule', bound, 1.6, 2.3)
show('letters inside a word from the 3rd on', inword3, 1.6, 2.3, ledger='muon -0.057 ± 0.004 [0.012], sgd -0.025 ± 0.005 [0.006]')
show('all characters', np.ones(NV, bool), 1.6, 2.3)
for tag, m, led in [('colon after a name (ledger 40)', colon_L, '+0.74 ± 0.07 [0.24]'), ('line break of speech (ledger 97)', le_L, '+0.30 ± 0.02 [0.08]'), ('punctuation (ledger 192)', punct_L, '+0.15 ± 0.03 [0.04]'), ('space after punctuation', spp, '+0.13 ± 0.02 [0.04]')]:
    show(tag, m, 1.6, 2.0, ledger=led)
print('  -- the punctuation class taken apart')
show('clause marks , . ; : ? !', punct & isin(yv, ',.;:?!'), 1.6, 2.0); show("apostrophes and hyphens (inside words)", punct & isin(yv, "'-"), 1.6, 2.0)
for c in ',.;:?!': show(f'   {c!r}', punct & (yv == CI[c]), 1.6, 2.0)
show('the 430 without spaces after punctuation and without apostrophes and hyphens', bound & ~spp & ~(punct & isin(yv, "'-")), 1.6, 2.3)
print('  -- a second opinion on the chunk standard error (resampling the 16 chunks) for the two headline numbers')
for tag, m in [('the 430', bound_L), ('letters', inword3)]:
    d = D('muon', 'adam', 1.6, 2.3).mean(0); print(f'     {tag}: jackknife {jack(d, m):.4f}, resampling {boot(d, m):.4f}; per chunk means ' + ' '.join(f'{d[m & (WIN == k)].mean():+.2f}' for k in range(16)))
print('  -- along the loss axis (single grid losses): muon minus adam on the 430 and on the letters, seeds above 0')
for t in [2.6, 2.5, 2.44, 2.4, 2.36, 2.3, 2.2, 2.0, 1.8, 1.6, 1.5, 1.4, 1.3, 1.26]:
    d = D('muon', 'adam', t, t); print(f'     {t}: the 430 {fmt(d[:, bound_L].mean(1), d.mean(0), bound_L)} | letters {fmt(d[:, inword3].mean(1), d.mean(0), inword3)}')
print('  -- share of characters where the 10 seed mean loss favours muon / adam, loss 2.3 to 1.6')
d = D('muon', 'adam', 1.6, 2.3).mean(0)
print(f'     letters: muon ahead on {(d[inword3] < 0).mean():.1%}; the 430: adam ahead on {(d[bound_L] > 0).mean():.1%}; all characters: muon ahead on {(d < 0).mean():.1%}')
print(f'     sd of the per character difference: all {d.std():.3f}, letters {d[inword3].std():.3f}, the 430 {d[bound_L].std():.3f}')
print('  -- bookkeeping at matched loss: total nats (class mean times class size) over loss 2.3 to 1.6')
rest = ~bound_L & ~inword3
print(f'     the 430: {d[bound_L].sum():+.1f} | letters: {d[inword3].sum():+.1f} | the other {rest.sum()}: {d[rest].sum():+.1f} (mean {d[rest].mean():+.4f}) | all: {d.sum():+.1f} (mean {d.mean():+.4f})')

print('\n== K11 thirds by the gain of the 4 letter over the 2 letter counting model')
gain = NGL[1, :NV] - NGL[3, :NV]; q = np.quantile(gain, [1 / 3, 2 / 3]); top, bot = gain >= q[1], gain < q[0]
show('top third', top, 1.6, 2.3, ledger='-0.108 ± 0.003 [0.014]'); show('bottom third', bot, 1.6, 2.3, ledger='+0.111 ± 0.003 [0.011]')
show('previous is a capital', isin(xv, CAP), 2.2, 2.3, ledger='+0.243 ± 0.017 [0.042]'); show('previous is a capital', isin(xv, CAP), 1.6, 1.8, ledger='-0.07 ± 0.03 [0.07] (8 of 10)')
print('  tenths of the gain, muon minus adam, loss 2.3 to 1.6: ' + ' '.join(f'{D("muon", "adam", 1.6, 2.3).mean(0)[(gain >= a) & (gain < b)].mean():+.3f}' for a, b in zip(np.r_[-np.inf, np.quantile(gain, np.arange(.1, 1, .1))], np.r_[np.quantile(gain, np.arange(.1, 1, .1)), np.inf])))
print('  how the K11 thirds overlap the classes: share of the 430 in the bottom third %.0f%%, in the top third %.0f%%; share of the letters in the top third %.0f%%, bottom third %.0f%%' % (100 * bot[bound_L].mean(), 100 * top[bound_L].mean(), 100 * top[inword3].mean(), 100 * bot[inword3].mean()))
show('bottom third WITHOUT the 430', bot & ~bound_L, 1.6, 2.3); show('top third without the letters class', top & ~inword3, 1.6, 2.3)
show('letters that are NOT in the top third', inword3 & ~top, 1.6, 2.3); show('letters in the top third', inword3 & top, 1.6, 2.3)
show('the 430 in the top third', bound_L & top, 1.6, 2.3); show('the 430 in the bottom third', bound_L & bot, 1.6, 2.3)

print('\n== corrections 2, 6, 8 and N5')
later = head & (lp > 0) & (lp < ll - 1)
for lo, hi in [(2.1, 2.3), (1.6, 2.0), (1.26, 1.5)]: show('letters of speaker names (2nd letter on)', later, lo, hi, ledger='-0.19 ± 0.04 [0.08] at 2.0 to 1.6' if lo == 1.6 else '')
rank = np.argsort(np.argsort(-UNI))[yv]; let = isin(yv, LOW + CAP); r1 = (rank >= 15) & (rank < 30)
show('next character of frequency rank 15 to 29, letters', r1 & let, 1.8, 2.3, ledger='-0.037 (10 of 10)'); show('rank 15 to 29, not letters', r1 & ~let, 1.8, 2.3); show('rank 30 and above, letters', (rank >= 30) & let, 1.8, 2.3)
show('previous is a vowel', isin(xv, 'aeiou'), 1.8, 2.3, ledger='-0.050 ± 0.003')
show('line break, 40 or more characters', le & vis & (lp >= 40), 2.0, 2.2, pairs=(('sgd', 'adam'),), ledger='sgd +0.33 at 2.2 to 2.0'); show('line break, 40 or more characters', le & vis & (lp >= 40), 1.26, 1.6, pairs=(('sgd', 'adam'),), ledger='gone by 1.6')

print('\n== N4 names. ledger: 16 colons after names "absent from the training text", muon minus adam +1.41 ± 0.12 [0.32] at 2.0 to 1.6, +1.35 ± 0.15 [0.32] at 1.5 to 1.26')
nm = np.array([l[:-1] if h else '' for l, h in zip(line, head)], dtype=object)
led_unseen = np.array([h and (('\n' + l + '\n') not in tr) for l, h in zip(line, head)]); cap_unseen = np.array([h and (l[:-1] not in tr) for l, h in zip(line, head)])
print(f'  ledger rule (the heading line alone is not in the training text): {int((colon_L & led_unseen).sum())} colons, names {sorted(set(nm[colon_L & led_unseen]))}')
print(f'  stricter rule (the capital name occurs nowhere in the training text): {int((colon & cap_unseen).sum())} colons, names {sorted(set(nm[colon & cap_unseen]))}')
print(f'  VINCENTIO: the training text has "DUKE VINCENTIO:" {tr.count("DUKE VINCENTIO:")} times, so the string VINCENTIO: was seen {tr.count("VINCENTIO:")} times')
for lo, hi in [(1.6, 2.0), (1.26, 1.5)]:
    show('colon, ledger rule unseen', colon_L & led_unseen, lo, hi); show('colon, capital name nowhere in training', colon & cap_unseen, lo, hi); show('colon, VINCENTIO only', colon & (nm == 'VINCENTIO'), lo, hi)
    show('colon, name seen as a heading in training (ledger 24)', colon_L & ~led_unseen, lo, hi, ledger='+0.05 late'); show('colon, name seen anywhere in capitals (with VINCENTIO and the LUCENTIO heading)', colon & ~cap_unseen, lo, hi)
print('  per name, muon minus adam on its colons, loss 2.0 to 1.6 | 1.5 to 1.26 (mean over seeds, seeds above 0), and sgd minus adam')
d1, d2, e1, e2 = D('muon', 'adam', 1.6, 2.0), D('muon', 'adam', 1.26, 1.5), D('sgd', 'adam', 1.6, 2.0), D('sgd', 'adam', 1.26, 1.5); per = {}
for name in sorted(set(nm[colon]), key=lambda s: (s in tr, s)):
    m = colon & (nm == name); per[name] = (d1[:, m].mean(), d2[:, m].mean(), m.sum())
    print(f'     {name:10s} n={m.sum()} in training (capitals) {tr.count(name):3d} | muon-adam {d1[:, m].mean():+.2f} ({int((d1[:, m].mean(1) > 0).sum())}) | {d2[:, m].mean():+.2f} ({int((d2[:, m].mean(1) > 0).sum())}) || sgd-adam {e1[:, m].mean():+.2f} | {e2[:, m].mean():+.2f}')
un = [k for k in per if k not in tr]
for j, lab in [(0, '2.0 to 1.6'), (1, '1.5 to 1.26')]:
    v = np.array([per[k][j] for k in un]); w = np.array([per[k][2] for k in un]); tot = (v * w).sum() / w.sum()
    loo = np.array([(v * w)[np.arange(len(v)) != i].sum() / w[np.arange(len(v)) != i].sum() for i in range(len(v))])
    print(f'  unseen names, loss {lab}: mean over the {w.sum()} colons {tot:+.2f}; mean of the {len(v)} name means {v.mean():+.2f}, se over names {v.std(ddof=1) / np.sqrt(len(v)):.2f}, names above 0: {(v > 0).sum()}/{len(v)}; leaving out one name at a time {loo.min():+.2f} to {loo.max():+.2f} (without PROSPERO {loo[un.index("PROSPERO")]:+.2f}); share of the total from PROSPERO {per["PROSPERO"][j] * 3 / (v * w).sum():.0%}')
print('  chance given to the colon (10 seed mean of exp(-loss)) at loss 1.4 and 2.0. ledger at 1.4: adam 0.61, sgd 0.50, muon 0.40 on its 16')
for t in [2.0, 1.4]:
    P = {o: np.exp(-at(o, S10, [t])[:, 0]) for o in MAIN}
    for tag, m in [('ledger 16', colon_L & led_unseen), ('14 truly unseen', colon & cap_unseen), ('seen', colon & ~cap_unseen)]:
        print(f'     loss {t}, {tag}: ' + ' '.join(f'{o} {P[o][:, m].mean():.2f}' for o in MAIN) + f' | seeds with muon below adam {(P["muon"][:, m].mean(1) < P["adam"][:, m].mean(1)).sum()}/10')

print('\n== N6 test loss at equal training loss, all 4,096 characters')
for t in [2.6, 2.5, 2.4, 2.3, 2.2, 2.1, 2.0, 1.9, 1.8, 1.6, 1.4, 1.26]:
    d = D('muon', 'adam', t, t); e = D('sgd', 'adam', t, t); al = np.ones(NV, bool); print(f'  {t}: muon-adam {fmt(d.mean(1), d.mean(0), al, nd=4)} | sgd-adam {fmt(e.mean(1), e.mean(0), al, nd=4)}')
np.savez(f'{HERE}/masks2.npz', bound_L=bound_L, colon_L=colon_L, le_L=le_L, punct_L=punct_L, top=top, bot=bot, led_unseen=led_unseen, cap_unseen=cap_unseen)
