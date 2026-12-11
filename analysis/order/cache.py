"""heavy pass: per save and per token statistics of every explore run, written to cache/ so the analysis needs no .pt
run as: bash local/analysis/heavy.sh .venv/bin/python local/analysis/order/cache.py [run folder] [seeds, e.g. 0-4]
the confirm step is the same command with runs/v3 and 5-9"""
import torch, json, sys, os, numpy as np
torch.set_num_threads(2)
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '../..'))
sys.path.insert(0, ROOT); os.chdir(ROOT)
from train import LOSS_GRID

HERE = f'{ROOT}/analysis/out'
OUT = sys.argv[1] if len(sys.argv) > 1 else os.environ.get('RUNS', 'runs_v3')
lo, hi = (sys.argv[2] if len(sys.argv) > 2 else '0-4').split('-'); SEEDS = range(int(lo), int(hi) + 1)
LRS = json.load(open(f'{OUT}/lrs.json'))
ORDERS = [1, 2, 3, 4, 5]          # letters per n gram model: 1 = letter frequencies, 2 = letter pairs, ...
SMOOTH = 0.1                      # pseudo count given to the shorter model's prediction; unseen context = pure back off
KEEP = [2.6, 2.5, 2.4, 2.2, 2.0, 1.8, 1.4]   # grid losses whose full distributions are kept
MAX_MISMATCH = 0.01

def ngram_tables(train, V):
    """counts of every context of 0 to 4 letters followed by each next letter, as sorted codes for lookup"""
    tabs = []
    for n in ORDERS:
        code = np.zeros(len(train) - n + 1, dtype=np.int64)
        for i in range(n): code = code * V + train[i:len(train) - n + 1 + i]
        tabs.append(np.unique(code, return_counts=True))
    return tabs

def ngram_predict(tabs, X, V, smooth=SMOOTH):
    """next letter distribution of each n gram model at every position of windows X [windows, length]
    returns [orders, windows, length, V]. position t sees only X[:t+1], like the network, so early positions use the
    shorter models. count + smooth * (shorter model's prediction), so an unseen context falls back exactly"""
    W, L = X.shape; out = np.zeros((len(ORDERS), W, L, V)); nxt = np.arange(V)
    for oi, n in enumerate(ORDERS):
        keys, cnt = tabs[oi]
        lower = out[oi - 1] if oi else np.full((W, L, V), 1 / V)
        ctx = np.zeros((W, L), dtype=np.int64)
        for i in range(n - 1): ctx[:, n - 2:] = ctx[:, n - 2:] * V + X[:, i:L - (n - 2) + i]   # position t: X[t-(n-2)..t]
        q = ctx[..., None] * V + nxt
        pos = np.searchsorted(keys, q).clip(max=len(keys) - 1)
        c = np.where(keys[pos] == q, cnt[pos], 0).astype(float)
        if n > 1: c[:, :n - 2] = 0                       # not enough context yet: back off
        out[oi] = (c + smooth * lower) / (c.sum(-1, keepdims=True) + smooth)
    return out

def main():
    os.makedirs(f'{HERE}/cache', exist_ok=True)
    ew = torch.load(f'{OUT}/eval_windows.pt', weights_only=True)
    chars = ew['chars']; V = len(chars)
    text = open('input.txt').read(); data = np.array([chars.index(c) for c in text]); train = data[:int(0.9 * len(data))]
    X = torch.cat([ew['XE'], ew['XT']]).numpy(); Y = torch.cat([ew['YE'], ew['YT']]).numpy()   # 16 val + 4 train windows
    tabs = ngram_tables(train, V)
    for s in [0.01, 0.1, 1.0]:
        ng = ngram_predict(tabs, X, V, s); l = -np.log(np.take_along_axis(ng, Y[None, ..., None], -1)[..., 0])
        print(f'smooth {s}: n gram loss on the 16 val windows', np.round(l[:, :16].mean((1, 2)), 4), 'on the 4 train windows', np.round(l[:, 16:].mean((1, 2)), 4))
    NG = ngram_predict(tabs, X, V)
    np.savez(f'{HERE}/cache/ngram.npz', NG=NG.astype(np.float32), X=X, Y=Y, chars=np.array(chars),
             unigram=np.bincount(train, minlength=V) / len(train))
    Q = torch.tensor(NG, dtype=torch.float32).flatten(1, 2)      # orders x 5120 x V
    logQ = Q.log(); y = torch.tensor(Y).flatten()
    grid = np.array(LOSS_GRID)
    # picked rate, half rate, and the two muon arms (embeddings at 3x adam's rate, momentum 0.9)
    stems = [f'{o}_lr{LRS[o][w]}' for o in ['sgd', 'adam', 'muon'] for w in ['best', 'second']] + [f'{a}_lr{LRS["muon"]["best"]}' for a in ['muonemb', 'muonmom09']]
    for stem in stems:
        for _ in [0]:
            for seed in SEEDS:
                name = f'{stem}_seed{seed}'; dst = f'{HERE}/cache/{name}.npz'
                if os.path.exists(dst) or not os.path.exists(f'{OUT}/{name}.json'): continue
                log = json.load(open(f'{OUT}/{name}.json'))
                LP = torch.load(f'{OUT}/{name}_logprobs.pt', weights_only=True)
                S = len(LP); r = {k: [] for k in ['loss', 'ent', 'pmax', 'top', 'js', 'kl_ng_m', 'kl_m_ng', 'marg']}
                for i in range(S):
                    P = LP[i].float().flatten(0, 1).log_softmax(-1); E = P.exp()   # renormalised: stored as float16
                    r['loss'].append(-P[torch.arange(len(y)), y]); r['ent'].append(-(E * P).sum(-1))
                    pm, top = E.max(-1); r['pmax'].append(pm); r['top'].append(top)
                    M = (0.5 * (E[None] + Q)).log()
                    r['js'].append(0.5 * ((E * (P - M)).sum(-1) + (Q * (logQ - M)).sum(-1)).T)     # 5120 x orders
                    # kl means over the val tokens and over the train tokens
                    a = (Q * (logQ - P)).sum(-1); b = (E * (P - logQ)).sum(-1)
                    r['kl_ng_m'].append(torch.stack([a[:, :4096].mean(1), a[:, 4096:].mean(1)]))
                    r['kl_m_ng'].append(torch.stack([b[:, :4096].mean(1), b[:, 4096:].mean(1)]))
                    r['marg'].append(E[:4096].mean(0))
                st = np.array(log['save_train']); d = st[None] - np.array(KEEP)[:, None]; i = np.abs(d).argmin(1)
                keep_idx = np.where(np.abs(d[np.arange(len(KEEP)), i]) <= MAX_MISMATCH, i, -1)
                full = np.stack([LP[k].float().flatten(0, 1).log_softmax(-1).numpy().astype(np.float16) if k >= 0
                                 else np.full((5120, V), np.nan, np.float16) for k in keep_idx])
                np.savez(dst, save_step=log['save_step'], save_train=st, save_val=log['save_val'],
                         step=log['step'], train=log['train'], val=log['val'], keep=np.array(KEEP), keep_idx=keep_idx, full=full,
                         **{k: torch.stack(v).numpy().astype(np.uint8 if k == 'top' else np.float32 if k in ('kl_ng_m', 'kl_m_ng', 'marg') else np.float16)
                            for k, v in r.items()})
                print('cached', name, S, 'saves', flush=True); del LP

if __name__ == '__main__': main()
