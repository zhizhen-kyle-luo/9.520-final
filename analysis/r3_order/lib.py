"""shared helpers of the round 3 ORDER analysis. own loader, own matching, own text features. reads only the caches
in local/analysis/order/cache (per character loss, entropy, top guess, js to the counting models) and input.txt"""
import numpy as np, os, json
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '../..'))
CACHE = f'{ROOT}/analysis/out/cache'
HERE = f'{ROOT}/analysis/out'
STEM = {'sgd': 'sgd_lr0.005', 'adam': 'adam_lr0.0003', 'muon': 'muon_lr0.03', 'sgd2': 'sgd_lr0.0025', 'adam2': 'adam_lr0.00015',
        'muon2': 'muon_lr0.015', 'emb': 'muonemb_lr0.03', 'mom09': 'muonmom09_lr0.03'}
MAIN = ['sgd', 'adam', 'muon']; S10 = list(range(10)); S6 = list(range(6))
_ng = np.load(f'{CACHE}/ngram.npz')
X, Y, CHARS = _ng['X'], _ng['Y'], [str(c) for c in _ng['chars']]
NGP = _ng['NG'].reshape(5, 5120, 65).astype(np.float64); UNI = _ng['unigram'].astype(np.float64)
NV = 4096
xv, yv = X.reshape(-1)[:NV], Y.reshape(-1)[:NV]
POS = np.arange(NV) % 256; WIN = np.arange(NV) // 256
NGL = -np.log(NGP[:, np.arange(5120), Y.reshape(-1)])        # loss of each counting model on the true next character

def run(arm, seed, keys=('save_step', 'save_train', 'loss')):
    with np.load(f'{CACHE}/{STEM[arm]}_seed{seed}.npz') as z: return {k: z[k] for k in keys}

def match(save_train, targets, tol=0.01):
    """index of the save nearest in training loss to each target, -1 if none within tol (nats)"""
    d = np.abs(np.asarray(save_train)[None] - np.asarray(targets, dtype=float)[:, None]); i = d.argmin(1)
    return np.where(d[np.arange(len(i)), i] <= tol + 1e-12, i, -1)

def at_loss(arm, seeds, targets, key='loss', sl=slice(0, NV)):
    """[seeds, targets, ...] values of `key` at the matched save, nan where no save is within 0.01"""
    out = []
    for s in seeds:
        r = run(arm, s, ('save_train', key)); i = match(r['save_train'], targets)
        v = r[key][np.maximum(i, 0)][:, sl].astype(np.float32); v[i < 0] = np.nan; out.append(v)
    return np.stack(out)

def isin(a, chars): return np.isin(a, [CHARS.index(c) for c in chars if c in CHARS])
LOW = 'abcdefghijklmnopqrstuvwxyz'; CAP = LOW.upper(); PUNCT = "!$&',-.3:;?"

def seed_stats(v):
    """v [seeds] -> mean, standard error over seeds, number of seeds above 0, number of seeds"""
    v = np.asarray(v, dtype=float); v = v[~np.isnan(v)]
    return v.mean(), (v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else np.nan), int((v > 0).sum()), len(v)

def chunk_se(d, mask, stat=None):
    """standard error from leaving out one of the 16 test chunks. d [4096] (already averaged over seeds),
    mask [4096] bool. stat(d, mask) -> number, default the mean of d over the mask"""
    stat = stat or (lambda d, m: d[m].mean() if m.any() else np.nan)
    v = np.array([stat(d, mask & (WIN != k)) for k in range(16)]); v = v[~np.isnan(v)]; n = len(v)
    return np.sqrt((n - 1) / n * ((v - v.mean()) ** 2).sum()) if n > 1 else np.nan

def text_features():
    """line structure of the 16 test chunks, read from the full validation text so that a line cut by the chunk
    start is still classified correctly. all arrays [4096], indexed like the per character loss:
    entry i describes the prediction of yv[i] from the context that ends in xv[i]"""
    text = open(f'{ROOT}/input.txt').read(); n = int(0.9 * len(text)); va = text[n:]
    f = {k: np.zeros(NV, dtype=int) for k in ['line_pos', 'line_len', 'vis', 'since_nl', 'head', 'word_pos', 'start']}
    lines = va.split('\n'); starts = np.cumsum([0] + [len(l) + 1 for l in lines])[:-1]
    # a speaker heading: a line that ends in ':' and follows a blank line (or opens the text) and is short
    is_head = np.array([(len(l) > 0 and l.endswith(':') and (k == 0 or lines[k - 1] == '') and len(l) <= 30 and (k + 1 < len(lines) and lines[k + 1] != '')) for k, l in enumerate(lines)])
    line_of = np.repeat(np.arange(len(lines)), [len(l) + 1 for l in lines])[:len(va)]
    for w in range(16):
        s = ''.join(CHARS[c] for c in X[w]); st = va.find(s); assert st >= 0 and va.find(s, st + 1) < 0, w
        for p in range(256):
            j = st + p + 1                       # index in the validation text of the true next character
            ln = line_of[j]; i = w * 256 + p
            f['start'][i] = st
            f['line_pos'][i] = j - starts[ln]    # 0 = first character of its line; len(line) = the newline that ends it
            f['line_len'][i] = len(lines[ln])
            f['vis'][i] = starts[ln] - 1 >= st   # the newline before this line is inside the context
            f['head'][i] = is_head[ln]
            k = s.rfind('\n', 0, p + 1); f['since_nl'][i] = p - k if k >= 0 else -1   # characters seen since the last newline, -1 if none seen
            c = 0                                 # letters seen since the last character that is not a letter
            while p - c >= 0 and s[p - c].isalpha(): c += 1
            f['word_pos'][i] = c
    return f, lines, is_head
