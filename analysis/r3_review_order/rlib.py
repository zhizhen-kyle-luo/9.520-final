"""reviewer's own helpers. reads only r3_review_order/raw (made by raw.py from the saved predictions) and input.txt"""
import numpy as np, re, os
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')); HERE = f'{ROOT}/analysis/out'; RAW = f'{HERE}/raw'
_n = np.load(f'{RAW}/ngram.npz'); X, Y, CHARS, START = _n['X'], _n['Y'], [str(c) for c in _n['chars']], _n['start']
NG = _n['NG'].reshape(5, 5120, 65).astype(np.float64); UNI = _n['unigram']
NV = 4096; xv, yv = X.reshape(-1)[:NV], Y.reshape(-1)[:NV]; xt, yt = X.reshape(-1)[NV:], Y.reshape(-1)[NV:]
POS = np.arange(NV) % 256; WIN = np.arange(NV) // 256
NGL = -np.log(NG[:, np.arange(5120), Y.reshape(-1)])
text = open(f'{ROOT}/input.txt').read(); _c = int(0.9 * len(text)); tr, va = text[:_c], text[_c:]
MAIN = ['sgd', 'adam', 'muon']; S10 = list(range(10)); S6 = list(range(6))
LOW = 'abcdefghijklmnopqrstuvwxyz'; CAP = LOW.upper(); PUNCT = "!$&',-.3:;?"
CI = {c: i for i, c in enumerate(CHARS)}
def isin(a, s): return np.isin(a, [CI[c] for c in s])

def load(arm, seed, keys=('save_step', 'save_train', 'loss')):
    with np.load(f'{RAW}/{arm}_seed{seed}.npz') as z: return {k: z[k] for k in keys}

def nearest(save_train, targets, tol=0.01):
    """the save nearest in training loss to each target, -1 if none within tol"""
    d = np.abs(np.asarray(save_train)[None] - np.asarray(targets, float)[:, None]); i = d.argmin(1)
    return np.where(d[np.arange(len(i)), i] <= tol + 1e-12, i, -1)

def at(arm, seeds, targets, key='loss', sl=slice(0, NV)):
    """[seeds, targets, ...] of `key` at the matched save, nan where unmatched"""
    out = []
    for s in seeds:
        r = load(arm, s, ('save_train', key)); i = nearest(r['save_train'], targets)
        v = r[key][np.maximum(i, 0)][:, sl].astype(np.float64); v[i < 0] = np.nan; out.append(v)
    return np.stack(out)

def sstat(v):
    v = np.asarray(v, float); v = v[~np.isnan(v)]
    return v.mean(), v.std(ddof=1) / np.sqrt(len(v)), int((v > 0).sum()), len(v)

def jack(d, mask, stat=None, win=WIN, nwin=16):
    """leave one chunk out standard error of stat(d, mask)"""
    stat = stat or (lambda d, m: d[m].mean() if m.any() else np.nan)
    v = np.array([stat(d, mask & (win != k)) for k in range(nwin)]); v = v[~np.isnan(v)]; n = len(v)
    return np.sqrt((n - 1) / n * ((v - v.mean()) ** 2).sum()) if n > 1 else np.nan

def boot(d, mask, stat=None, B=2000, seed=0):
    """standard error from resampling the 16 chunks with replacement (a second opinion on the jackknife)"""
    stat = stat or (lambda d, m: d[m].mean() if m.any() else np.nan)
    rng = np.random.default_rng(seed); idx = [np.where(WIN == k)[0] for k in range(16)]; out = []
    for _ in range(B):
        ii = np.concatenate([idx[k] for k in rng.integers(0, 16, 16)]); out.append(stat(d[ii], mask[ii]))
    return np.nanstd(out)

def fmt(v, d=None, mask=None, stat=None, nd=3):
    """mean ± seed se [chunk se] (k of n above 0)"""
    m, se, k, n = sstat(v); s = f'{m:+.{nd}f} ± {se:.{nd}f}'
    if d is not None: s += f' [{jack(d, mask, stat):.{nd}f}]'
    return s + f' ({k}/{n} above 0)'

def features(split='val'):
    """line and word structure of every scored character, from the raw text. entry i is about the prediction of the
    true next character Y[i] after the visible text that ends in X[i]"""
    src = va if split == 'val' else tr; ws = range(16) if split == 'val' else range(16, 20); n = len(ws) * 256
    f = {k: np.zeros(n, int) for k in ['j', 'line_pos', 'line_len', 'vis', 'head', 'word_pos', 'prev_blank']}
    names = [''] * n
    for a, w in enumerate(ws):
        st = int(START[w]); s = src[st:st + 257]
        for p in range(256):
            i = a * 256 + p; j = st + p + 1                      # index of the true next character
            ls = src.rfind('\n', 0, j) + 1; le = src.find('\n', j); line = src[ls:le]
            prev_blank = ls == 0 or (ls >= 2 and src[ls - 2] == '\n')
            f['j'][i] = j; f['line_pos'][i] = j - ls; f['line_len'][i] = le - ls; f['vis'][i] = ls - 1 >= st
            f['prev_blank'][i] = prev_blank
            f['head'][i] = bool(prev_blank and re.fullmatch(r'[A-Z][A-Za-z ]*:', line))     # reviewer's own rule for a speaker heading
            names[i] = line
            c = 0
            while p - c >= 0 and s[p - c].isalpha(): c += 1
            f['word_pos'][i] = c
    f['line'] = np.array(names, dtype=object)
    return f
