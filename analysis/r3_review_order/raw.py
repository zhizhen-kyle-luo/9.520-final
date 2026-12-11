"""reviewer's own pass over the SAVED PREDICTIONS (runs/v3/*_logprobs.pt, eval_windows.pt, input.txt, the run logs).
nothing from local/analysis/order/cache or from r3_order is imported or read here, so a bug in those would show.
writes one npz per run into r3_review_order/raw/ and the reviewer's own counting models into raw/ngram.npz
run: bash local/analysis/heavy.sh .venv/bin/python local/analysis/r3_review_order/raw.py main|ctrl"""
import torch, json, numpy as np, sys, os, time
from collections import Counter
torch.set_num_threads(2)
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')); RUNS = os.path.join(ROOT, os.environ.get('RUNS', 'runs_v3')); HERE = f'{ROOT}/analysis/out'
os.makedirs(f'{HERE}/raw', exist_ok=True)
which = sys.argv[1] if len(sys.argv) > 1 else 'main'
ARMS = {'main': {'sgd': ('sgd_lr0.005', range(10)), 'adam': ('adam_lr0.0003', range(10)), 'muon': ('muon_lr0.03', range(10))},
        'ctrl': {'sgd2': ('sgd_lr0.0025', range(6)), 'adam2': ('adam_lr0.00015', range(6)), 'muon2': ('muon_lr0.015', range(6)),
                 'emb': ('muonemb_lr0.03', range(6)), 'mom09': ('muonmom09_lr0.03', range(6))}}[which]

# ---- text and windows, with the alignment checked against the raw text
ew = torch.load(f'{RUNS}/eval_windows.pt', weights_only=True)
chars = list(ew['chars']); V = len(chars)
X = torch.cat([ew['XE'], ew['XT']]).numpy(); Y = torch.cat([ew['YE'], ew['YT']]).numpy()
text = open(f'{ROOT}/input.txt').read(); n = int(0.9 * len(text)); tr, va = text[:n], text[n:]
assert chars == sorted(set(text)) and X.shape == (20, 256)
START = []
for w in range(20):
    src = va if w < 16 else tr; s = ''.join(chars[c] for c in X[w]); st = src.find(s)
    assert st >= 0 and src.find(s, st + 1) < 0, ('window not unique', w)
    assert all(chars[Y[w, p]] == src[st + p + 1] for p in range(256)), ('target is not the next character', w)
    assert all(Y[w, p] == X[w, p + 1] for p in range(255))
    START.append(st)
print('alignment ok: every window found once in its split, Y[w,p] is the character after X[w,p]. starts', START)

# ---- reviewer's counting models: plain python counters of n letter strings in the training text
S_ = 0.1
cnt = [Counter(tr[i:i + k] for i in range(len(tr) - k + 1)) for k in range(1, 6)]
def predict(ctx_text, order):
    """next letter distribution of the model with `order` letters given the visible text (at most order-1 letters used).
    counts plus 0.1 times the shorter model, an unseen or too short context falls back to the shorter model"""
    if order == 1:
        c = np.array([cnt[0][ch] for ch in chars], float); return (c + S_ / V) / (c.sum() + S_)
    lower = predict(ctx_text, order - 1)
    if len(ctx_text) < order - 1: return lower
    ctx = ctx_text[-(order - 1):]; c = np.array([cnt[order - 1][ctx + ch] for ch in chars], float)
    return (c + S_ * lower) / (c.sum() + S_)
t0 = time.time(); NG = np.zeros((5, 20, 256, V))
for w in range(20):
    s = ''.join(chars[c] for c in X[w])
    for p in range(256):
        for o in range(1, 6): NG[o - 1, w, p] = predict(s[:p + 1], o)
ngl = -np.log(np.take_along_axis(NG, Y[None, ..., None], -1)[..., 0])
print('own counting models: loss on the 16 test chunks', ngl[:, :16].mean((1, 2)).round(4), 'on the 4 training chunks', ngl[:, 16:].mean((1, 2)).round(4), f'({time.time() - t0:.0f}s)')
np.savez(f'{HERE}/raw/ngram.npz', NG=NG.astype(np.float32), X=X, Y=Y, chars=np.array(chars), start=np.array(START),
         unigram=np.array([cnt[0][ch] for ch in chars], float) / len(tr))
Q = torch.tensor(NG, dtype=torch.float32).reshape(5, 5120, V); logQ = Q.log(); qtop = Q.argmax(-1)
y = torch.tensor(Y).reshape(-1); ar = torch.arange(5120); NLc, COLc = chars.index('\n'), chars.index(':')
KEEP = [2.2, 2.0, 1.8, 1.4]

for arm, (stem, seeds) in ARMS.items():
    for seed in seeds:
        name = f'{stem}_seed{seed}'; t0 = time.time()
        log = json.load(open(f'{RUNS}/{name}.json')); st = np.array(log['save_train']); steps = np.array(log['save_step'])
        LP = torch.load(f'{RUNS}/{name}_logprobs.pt', weights_only=True, mmap=True); S = LP.shape[0]
        assert LP.shape[1:] == (20, 256, V) and S == len(st), (LP.shape, len(st))
        out = {k: [] for k in ['loss', 'pnl', 'pcol', 'top', 'ent', 'jsm', 'jsm_tr', 'marg', 'topeq', 'norm_err']}
        for k in range(S):
            raw = LP[k].float().reshape(5120, V); lp = raw.log_softmax(-1); p = lp.exp()
            out['norm_err'].append(raw.logsumexp(-1).abs().max())          # how far the stored float16 rows are from normalised
            out['loss'].append(-lp[ar, y]); out['pnl'].append(p[:, NLc]); out['pcol'].append(p[:, COLc])
            out['top'].append(p.argmax(-1)); out['ent'].append(-(p * lp).sum(-1))
            M = (0.5 * (p[None] + Q)).log(); js = 0.5 * ((p[None] * (lp[None] - M)).sum(-1) + (Q * (logQ - M)).sum(-1))   # [5, 5120]
            out['jsm'].append(js[:, :4096].mean(1)); out['jsm_tr'].append(js[:, 4096:].mean(1))
            out['marg'].append(p[:4096].mean(0)); out['topeq'].append((p.argmax(-1)[None, :4096] == qtop[:, :4096]).float().mean(1))
        r = {k: torch.stack(v).numpy() for k, v in out.items()}
        d = np.abs(st[None] - np.array(KEEP)[:, None]); ki = d.argmin(1); ki = np.where(d[np.arange(len(KEEP)), ki] <= 0.01, ki, -1)
        full = np.stack([LP[int(k)].float().reshape(5120, V).log_softmax(-1)[:4096].numpy().astype(np.float16) if k >= 0 else np.full((4096, V), np.nan, np.float16) for k in ki])
        c1, c2 = int(r['jsm'][:, 0].argmin()), int(r['jsm'][:, 1].argmin())
        close = np.stack([LP[c].float().reshape(5120, V).log_softmax(-1)[:4096].numpy().astype(np.float16) for c in (c1, c2)])
        np.savez(f'{HERE}/raw/{arm}_seed{seed}.npz', save_step=steps, save_train=st, save_val=np.array(log['save_val']), grid_save=np.array(log['grid_save']),
                 loss=r['loss'].astype(np.float32), pnl=r['pnl'].astype(np.float32), pcol=r['pcol'].astype(np.float16), top=r['top'].astype(np.uint8), ent=r['ent'].astype(np.float16),
                 jsm=r['jsm'], jsm_tr=r['jsm_tr'], marg=r['marg'], topeq=r['topeq'], keep=np.array(KEEP), keep_idx=ki, full=full, close_idx=np.array([c1, c2]), close=close)
        print(f'{name}: {S} saves, largest normalisation error of a stored row {r["norm_err"].max():.4f}, {time.time() - t0:.0f}s', flush=True); del LP
