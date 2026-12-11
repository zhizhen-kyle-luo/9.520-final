"""1. are the caches of local/analysis/order right? compared with the reviewer's own pass over the saved predictions
2. the reviewer's own class definitions against the ledger's masks (r3_order/classes_masks.npz), character by character
run: bash local/analysis/heavy.sh .venv/bin/python local/analysis/r3_review_order/a1_check.py > local/analysis/r3_review_order/a1_check.out"""
import sys, os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '../r3_review_order'))
from rlib import *
np.set_printoptions(linewidth=220, precision=4, suppress=True)
C = f'{ROOT}/analysis/out/cache'
cn = np.load(f'{C}/ngram.npz')
print('== 1. caches against the reviewer pass over the saved predictions')
print('  X, Y identical:', (cn['X'] == X).all(), (cn['Y'] == Y).all(), '| chars identical:', [str(c) for c in cn['chars']] == CHARS)
print('  counting models, largest absolute difference in any probability:', float(np.abs(cn['NG'].reshape(5, 5120, 65) - NG).max()))
print('  counting model loss on the 16 test chunks (mine):', NGL[:, :NV].mean(1).round(4))
STEM = {'sgd': 'sgd_lr0.005', 'adam': 'adam_lr0.0003', 'muon': 'muon_lr0.03', 'sgd2': 'sgd_lr0.0025', 'adam2': 'adam_lr0.00015', 'muon2': 'muon_lr0.015', 'emb': 'muonemb_lr0.03', 'mom09': 'muonmom09_lr0.03'}
worst = {}
for arm, stem in STEM.items():
    for s in (S10 if arm in MAIN else S6):
        mine = load(arm, s, ('save_step', 'save_train', 'loss', 'top', 'ent', 'jsm', 'grid_save'))
        with np.load(f'{C}/{stem}_seed{s}.npz') as z:
            assert (z['save_step'] == mine['save_step']).all() and np.allclose(z['save_train'], mine['save_train'])
            dl = np.abs(z['loss'].astype(np.float64) - mine['loss']).max(); de = np.abs(z['ent'].astype(np.float64) - mine['ent'].astype(np.float64)).max()
            dt = (z['top'] != mine['top']).mean(); dj = np.abs(z['js'][:, :NV].astype(np.float64).mean(1) - mine['jsm']).max()
        # the two matching rules: nearest save within 0.01 against the save the training script assigned to the grid target
        import importlib.util
        worst[arm, s] = (dl, de, dt, dj)
w = np.array(list(worst.values()))
print(f'  over all 60 runs and all saves: largest difference in a per character loss {w[:, 0].max():.4f} (the cache stores float16), in entropy {w[:, 1].max():.4f}, share of top guesses that differ {w[:, 2].max():.5f}, largest difference in a mean JS to a counting model {w[:, 3].max():.5f}')

print('\n== 1b. matching rule: nearest save within 0.01 (ledger) against the save the training script tied to each grid target')
sys.path.insert(0, ROOT)
from train import LOSS_GRID
G = np.array(LOSS_GRID)
for arm in MAIN:
    diff = tot = far = 0; mm = []
    for s in S10:
        r = load(arm, s, ('save_train', 'grid_save', 'save_step'))
        sel = (G <= 2.68 + 1e-9) & (G >= 1.26 - 1e-9); a = nearest(r['save_train'], G[sel]); b = r['grid_save'][sel]
        ok = (a >= 0) & (b >= 0); diff += (a[ok] != b[ok]).sum(); tot += ok.sum(); far += (a < 0).sum()
        mm.append(np.abs(r['save_train'][b[b >= 0]] - G[sel][b >= 0]).max())
    print(f'  {arm}: targets 2.68 to 1.26, {tot} matched pairs, the two rules pick another save in {diff}, no save within 0.01 for {far} targets, largest loss mismatch of a grid save {max(mm):.4f}')

print('\n== 2. reviewer classes against the ledger masks')
F = features('val'); M = dict(np.load(f'{ROOT}/analysis/out/classes_masks.npz', allow_pickle=True))
head = F['head'] == 1; lp, ll, vis = F['line_pos'], F['line_len'], F['vis'] == 1
nl, xnl = yv == CI['\n'], xv == CI['\n']
colon = head & (lp == ll - 1)
le = nl & ~xnl & ~(head & (lp == ll))
punct = isin(yv, PUNCT) & ~colon & ~xnl & ~head
spp = (yv == CI[' ']) & isin(xv, PUNCT) & ~head
lowx, lowy = isin(xv, LOW), isin(yv, LOW)
inword3 = lowx & lowy & (F['word_pos'] >= 2)
mine = {'colon that ends a speaker name': colon, 'line break that ends a line of speech': le, 'punctuation mark': punct, 'space after punctuation': spp}
for k, m in mine.items():
    led = M['P_' + k]; print(f'  {k}: mine {m.sum()}, ledger {led.sum()}, in mine only {(m & ~led).sum()}, in the ledger only {(led & ~m).sum()}')
    for i in np.where(m ^ led)[0][:8]:
        w, p = divmod(i, 256); s = ''.join(CHARS[c] for c in X[w]); print(f'      differs at chunk {w} position {p}: ...{s[max(0, p - 30):p + 1]!r} -> {CHARS[yv[i]]!r} (mine {bool(m[i])}, ledger {bool(led[i])})')
led3 = M['P_inside a word, 3rd letter'] | M['P_inside a word, 4th letter'] | M['P_inside a word, 5th letter or later']
print(f'  letters inside a word from the 3rd on: mine {inword3.sum()}, ledger {led3.sum()}, differ at {(inword3 ^ led3).sum()}')
print(f'  ledger since_nl against my line position where the line start is visible: differ at {((M["F_since_nl"] != lp) & vis & ~xnl).sum()} of {(vis & ~xnl).sum()}; ledger vis against mine differ at {((M["F_vis"] == 1) ^ vis).sum()}')
print(f'  speaker headings: mine {len(set(F["j"][head] - lp[head]))} heading lines touched, ledger {len(set((F["j"] - lp)[M["F_head"] == 1]))}')
hm = sorted(set((F['line'][i], int(F['j'][i] - lp[i])) for i in np.where(head ^ (M['F_head'] == 1))[0]), key=lambda t: t[1])
print('  heading lines on which the two rules disagree:', hm)
b = colon | le | punct | spp
print(f'\n  the 430: mine {b.sum()} = colon {colon.sum()} + line break {le.sum()} + punctuation {punct.sum()} + space after punctuation {spp.sum()}')
print('  what the 192 "punctuation marks" are: ' + ', '.join(f'{CHARS[c]!r} {n}' for c, n in zip(*np.unique(yv[punct], return_counts=True))))
inw = punct & isin(yv, "'-") ; print(f'  of these, apostrophes and hyphens (inside words, they end no clause): {inw.sum()}; clause marks (, . ; : ? !): {(punct & isin(yv, ",.;:?!")).sum()}')
print('  what comes before the 101 spaces after punctuation: ' + ', '.join(f'{CHARS[c]!r} {n}' for c, n in zip(*np.unique(xv[spp], return_counts=True))))
print(f'  line breaks of speech: start of the line visible {(le & vis).sum()}, of these under 30 characters {(le & vis & (lp < 30)).sum()}, 30 to 39 {(le & vis & (lp >= 30) & (lp < 40)).sum()}, 40 or more {(le & vis & (lp >= 40)).sum()}; previous is punctuation {(le & isin(xv, PUNCT)).sum()}, a letter {(le & isin(xv, LOW + CAP)).sum()}')
print('  line breaks of speech per chunk:', [int((le & (WIN == k)).sum()) for k in range(16)], '| 40 or more per chunk:', [int((le & vis & (lp >= 40) & (WIN == k)).sum()) for k in range(16)])
print('  colons after a name per chunk:', [int((colon & (WIN == k)).sum()) for k in range(16)])
names = {}
for i in np.where(colon)[0]: names.setdefault(F['line'][i][:-1], []).append(int(WIN[i]))
print('  names (chunks of their scored colons | heading in the training text | the capital word anywhere in training | any case anywhere in training):')
for nm, ws in sorted(names.items(), key=lambda t: -len(t[1])):
    print(f'      {nm:10s} chunks {ws} | heading {tr.count(chr(10) + nm + ":" + chr(10)):3d} | capitals {tr.count(nm):3d} | any case {tr.lower().count(nm.lower()):3d}')
np.savez(f'{HERE}/masks.npz', colon=colon, le=le, punct=punct, spp=spp, inword3=inword3, head=head, lp=lp, ll=ll, vis=vis, boundary=b, word_pos=F['word_pos'])
