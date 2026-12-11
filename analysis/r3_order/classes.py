"""who has the lower test loss on which kind of character, and with how much context. muon minus adam and sgd minus
adam of the same seed at the same training loss, by character class (several definitions) and by position in the
chunk, with the number of characters, the standard error over the 10 seeds and over the 16 test chunks.
run: bash local/analysis/heavy.sh .venv/bin/python local/analysis/r3_order/classes.py > local/analysis/r3_order/classes.out"""
import sys, os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '../r3_order'))
from lib import *
T = [2.3, 2.2, 2.1, 2.0, 1.9, 1.8, 1.7, 1.6, 1.5, 1.4, 1.3, 1.26]
BAND = {'2.3-2.1': [0, 1, 2], '2.0-1.6': [3, 4, 5, 6, 7], '1.5-1.26': [8, 9, 10, 11]}
L = {o: at_loss(o, S10, T) for o in MAIN}
F, lines, is_head = text_features()
head, lp, ll = F['head'] == 1, F['line_pos'], F['line_len']
nl = isin(yv, '\n'); xnl = isin(xv, '\n'); low_x, low_y = isin(xv, LOW), isin(yv, LOW); cap_x, cap_y = isin(xv, CAP), isin(yv, CAP)
pun_y = isin(yv, "!$&',-.3:;?"); pun_x = isin(xv, "!$&',-.3:;?"); sp_y, sp_x = isin(yv, ' '), isin(xv, ' ')
P = {}                                         # a partition of the 4096 test characters, first match wins
def add(name, m):
    taken = np.zeros(NV, bool)
    for v in P.values(): taken |= v
    P[name] = m & ~taken
add('speaker name, first letter', head & (lp == 0))
add('speaker name, later letters', head & (lp > 0) & (lp < ll - 1))
add('colon that ends a speaker name', head & (lp == ll - 1))
add('line break after that colon', head & (lp == ll))
add('blank line (line break after a line break)', nl & xnl)
add('line break that ends a line of speech', nl)
add('first character of a line of speech', xnl)
add('space that ends a word', sp_y & (low_x | cap_x))
add('punctuation mark', pun_y)
add('space after punctuation', sp_y)
add('first letter of a word, lowercase', (sp_x | pun_x) & low_y)
add('first letter of a word, capital', (sp_x | pun_x) & cap_y)
add('letter after a capital (not a speaker name)', cap_x)
for k, nm in [(1, '2nd'), (2, '3rd'), (3, '4th')]: add(f'inside a word, {nm} letter', low_x & low_y & (F['word_pos'] == k))
add('inside a word, 5th letter or later', low_x & low_y)
add('other', np.ones(NV, bool))
assert sum(v.sum() for v in P.values()) == NV
V = {  # the groups of the earlier scripts and one criterion at a time
    'ALL characters': np.ones(NV, bool),
    'K12 format (next is line break or punctuation, or previous is a capital or line break)': nl | pun_y | cap_x | xnl,
    'K12 inside a word (previous and next lowercase)': low_x & low_y,
    'next is a line break': nl, 'next is punctuation (no line break)': pun_y, 'previous is a capital': cap_x,
    'previous is a line break (first character of a line)': xnl, 'next is a space': sp_y, 'next is a capital': cap_y,
    'any speaker name character (letters, colon, line break after it)': head,
    'layout = speaker lines, line breaks, first character of a line': head | nl | xnl,
    'not layout': ~(head | nl | xnl)}
CTX = {'0-15': POS < 16, '16-63': (POS >= 16) & (POS < 64), '64-255': POS >= 64}

def cell(a, b, idx, m):
    """a minus b on the masked characters, mean over the band's losses: mean±seed se[chunk se](seeds above 0)"""
    if m.sum() == 0: return '      -      '
    d = np.nanmean(L[a][:, idx] - L[b][:, idx], 1)             # [seeds, 4096]
    mu, se, k, n = seed_stats(d[:, m].mean(1))
    return f'{mu:+.3f}±{se:.3f}[{chunk_se(d.mean(0), m):.3f}]({k})'

def table(groups, title):
    print(f'\n==== {title}\n     cells: mean ± se over seeds [se over test chunks] (seeds out of 10 with the first optimizer worse)')
    for a, b in [('muon', 'adam'), ('sgd', 'adam')]:
        print(f'  -- {a} minus {b}  (bands of training loss: ' + ', '.join(BAND) + ')')
        for g, m in groups.items():
            print(f'  {g} (n={m.sum()})')
            print(f'      any context          ' + ' | '.join(cell(a, b, idx, m) for idx in BAND.values()))
            for c, cm in CTX.items(): print(f'      positions {c:7s} n={(m & cm).sum():4d} ' + ' | '.join(cell(a, b, idx, m & cm) for idx in BAND.values()))
table(V, 'groups of the earlier scripts and single criteria')
table(P, 'partition of the test characters by line and word structure')

print('\n==== single losses for the main classes, any context: muon minus adam / sgd minus adam, mean±seed se(seeds above 0)')
KEY = {**{k: V[k] for k in ['ALL characters', 'layout = speaker lines, line breaks, first character of a line', 'not layout', 'next is a line break', 'next is punctuation (no line break)', 'previous is a capital']},
       **{k: P[k] for k in P}}
for g, m in KEY.items():
    print(f'  {g} (n={m.sum()})')
    for a, b in [('muon', 'adam'), ('sgd', 'adam')]:
        out = []
        for j, t in enumerate(T):
            mu, se, k, n = seed_stats((L[a][:, j] - L[b][:, j])[:, m].mean(1)); out.append(f'{t}: {mu:+.3f}±{se:.3f}({k})')
        print(f'      {a}-{b} ' + ' '.join(out))

print('\n==== the level of the loss per class (mean over seeds), so the differences can be read against it')
for g, m in {**V, **P}.items():
    print(f'  {g[:60]:60s} n={m.sum():4d} ' + ' '.join(f'{t}: ' + '/'.join(f'{np.nanmean(L[o][:, j][:, m]):.2f}' for o in MAIN) for j, t in enumerate(T) if t in (2.3, 2.0, 1.8, 1.5, 1.26)))
np.savez(f'{HERE}/classes_masks.npz', **{'P_' + k: v for k, v in P.items()}, **{'F_' + k: v for k, v in F.items()})
