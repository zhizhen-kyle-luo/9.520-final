import torch, torch.nn as nn, torch.nn.functional as F, math, time, json, os, sys, urllib.request

# ---- setup from the plan: nanoGPT Shakespeare-char, batch 64, context 256, no dropout, no wd, no warmup, constant LR
DEVICE = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
torch.backends.cuda.matmul.allow_tf32 = True
OUT = sys.argv[1] if len(sys.argv) > 1 else 'runs'
CTX, BS, N_LAYER, N_HEAD, N_EMBD = 256, 64, 6, 6, 384
EVERY, EVAL_ITERS, CHECK_ITERS = 100, 10, 4
# step budgets differ because speeds differ about 30x: each run only needs to pass the lowest loss target, and
# training adam or muon further only memorizes the 1 MB training text
STEPS = {'sgd': 10000, 'adam': 3000, 'muon': 1500}
# lr sweep: a rate is scored by how many steps it needs to reach SWEEP_TARGET, a loss inside the analysed range.
# scoring by loss at step 1000 failed for sgd, whose runs were all still on the bigram plateau near 2.4 by then.
# the sweep seed is not one of the analysis seeds
SWEEP_STEPS = {'sgd': 5000, 'adam': 2000, 'muon': 800}
SWEEP_TARGET, SWEEP_SEED = 1.5, 100
SWEEP = {'sgd': [0.001, 0.002, 0.003, 0.005, 0.01, 0.03], 'adam': [1e-4, 3e-4, 1e-3, 3e-3, 1e-2], 'muon': [0.003, 0.01, 0.03, 0.1, 0.3]}
# 10 seeds at the picked rate, 6 at the second best rate (lr control). the permutation test swaps labels within
# seed pairs, so its smallest p is 2/2^n: 6 seeds is the fewest that can reach 0.05
SEEDS, SEEDS_LR2 = range(10), range(6)
# predictions are saved when training loss first crosses each target on this grid, so runs can be compared at nearly
# the same loss. the grid is fine from 2.68 down, where optimizers can differ, and ends at 1.20, about where adam
# and muon reach their best validation loss; above 2.7 every run passes through unigram then bigram statistics
# within a few steps, too fast to match by loss, so that phase is covered by the fixed STEP_SAVES instead
LOSS_GRID = [round(4.1 - 0.1 * i, 2) for i in range(15)] + [round(2.68 - 0.02 * i, 2) for i in range(75)]
STEP_SAVES = set(range(21)) | set(range(25, 101, 5))
def check_every(it): return 1 if it < 600 else 5 if it < 1500 else 20
# curvature along the optimizer's own step is measured on every run at the picked rate; one measurement costs
# about 6 training steps
def sharp_every(it): return 10 if it < 500 else 50
# full weights are kept where these losses are crossed, for the first WEIGHT_SEEDS seeds at the picked rate, so
# measurements thought of later (other sharpness definitions, switching optimizers) need no new training
WEIGHT_LOSSES, WEIGHT_SEEDS = [2.6, 2.4, 2.0, 1.6, 1.3], 4

# ---- data: same download and 90/10 split as nanoGPT data/shakespeare_char/prepare.py
URL = 'https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt'
if not os.path.exists('input.txt'): urllib.request.urlretrieve(URL, 'input.txt')
text = open('input.txt').read()
chars = sorted(set(text)); V = len(chars)
data = torch.tensor([chars.index(c) for c in text], dtype=torch.long, device=DEVICE)
n = int(0.9 * len(data)); train_data, val_data = data[:n], data[n:]
def batch(split, bs, g):
    d = train_data if split == 'train' else val_data
    ix = torch.randint(0, len(d) - CTX - 1, (bs,), generator=g).to(DEVICE)
    idx = ix[:, None] + torch.arange(CTX, device=DEVICE)
    return d[idx], d[idx + 1]
# fixed held-out set for prediction distances: 16 windows x 256 = 4096 val tokens
XE, YE = batch('val', 16, torch.Generator().manual_seed(123))
# 4 fixed training windows are saved after the 16 val windows, so distances on seen text can be checked later
XT, YT = batch('train', 4, torch.Generator().manual_seed(124))

# ---- nanoGPT-style model (no biases, as nanoGPT) with plain attention (fused attention has no double backward, needed later for sharpness)
class Attn(nn.Module):
    def __init__(s, d, h):
        super().__init__(); s.h = h; s.qkv = nn.Linear(d, 3*d, bias=False); s.proj = nn.Linear(d, d, bias=False)
    def forward(s, x):
        B, Tn, D = x.shape; q, k, v = s.qkv(x).split(D, -1)
        q, k, v = [t.view(B, Tn, s.h, D // s.h).transpose(1, 2) for t in (q, k, v)]
        a = (q @ k.transpose(-2, -1)) / math.sqrt(D // s.h)
        a = a.masked_fill(torch.triu(torch.ones(Tn, Tn, dtype=torch.bool, device=x.device), 1), float('-inf')).softmax(-1)
        return s.proj((a @ v).transpose(1, 2).reshape(B, Tn, D))
class Block(nn.Module):
    def __init__(s, d, h):
        super().__init__(); s.ln1 = nn.LayerNorm(d, bias=False); s.att = Attn(d, h)
        s.ln2 = nn.LayerNorm(d, bias=False); s.mlp = nn.Sequential(nn.Linear(d, 4*d, bias=False), nn.GELU(), nn.Linear(4*d, d, bias=False))
    def forward(s, x):
        x = x + s.att(s.ln1(x))
        return x + s.mlp(s.ln2(x))
class GPT(nn.Module):
    def __init__(s, d=N_EMBD, h=N_HEAD, L=N_LAYER):
        super().__init__(); s.tok = nn.Embedding(V, d); s.pos = nn.Embedding(CTX, d)
        s.blocks = nn.ModuleList([Block(d, h) for _ in range(L)]); s.ln = nn.LayerNorm(d, bias=False); s.head = nn.Linear(d, V, bias=False)
        # nanoGPT init: weights N(0, 0.02), and the 2L layers that add into the residual stream
        # scaled by 1/sqrt(2L) so the stream does not grow with depth
        for m in s.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)): nn.init.normal_(m.weight, std=0.02)
        for n, p in s.named_parameters():
            if n.endswith('att.proj.weight') or n.endswith('mlp.2.weight'): nn.init.normal_(p, std=0.02 / math.sqrt(2 * L))
    def forward(s, x):
        h = s.tok(x) + s.pos(torch.arange(x.size(1), device=x.device))
        for b in s.blocks: h = b(h)
        return s.head(s.ln(h))

# ---- Muon (Newton-Schulz orthogonalization of momentum for 2D hidden weights), AdamW for the rest
def ns_orth(G, steps=5):
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.bfloat16()
    X = X / (X.norm() + 1e-7)
    tr = X.size(0) > X.size(1)
    if tr: X = X.T
    for _ in range(steps):
        A = X @ X.T; B = b * A + c * A @ A; X = a * X + B @ X
    if tr: X = X.T
    return X.float()
class Muon:
    def __init__(s, params2d, lr, mom=0.95):
        s.p = list(params2d); s.lr = lr; s.mom = mom; s.buf = [torch.zeros_like(p) for p in s.p]
    def step(s):
        for p, b in zip(s.p, s.buf):
            if p.grad is None: continue
            b.mul_(s.mom).add_(p.grad)
            # the fused qkv weight is three stacked d x d matrices; they are orthogonalized one by one, as in the
            # reference muon (modded-nanogpt 2024-10-10 record) and the muon paper arXiv 2606.08388, since a joint
            # orthogonalization lets the largest of the three gradients take most of the step
            if p.size(0) == 3 * p.size(1): o = torch.cat([ns_orth(c) for c in b.chunk(3)])
            else: o = ns_orth(b) * max(1, p.size(0) / p.size(1)) ** 0.5
            p.data.add_(o, alpha=-s.lr)
    def zero_grad(s):
        for p in s.p: p.grad = None

def make_opt(name, model, lr, adam_lr=None):
    is_hidden = lambda n, p: p.ndim == 2 and n.startswith('blocks.')
    hidden = [p for n, p in model.named_parameters() if is_hidden(n, p)]
    rest = [p for n, p in model.named_parameters() if not is_hidden(n, p)]
    if name == 'sgd': return [torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9)]
    # beta2 0.99 as in nanoGPT shakespeare_char, since few tokens per step make the squared-gradient estimate noisy
    if name == 'adam': return [torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.99), weight_decay=0.0)]
    # plan: non-hidden params on AdamW at Adam's LR, so Adam and Muon differ only on the hidden matrices
    if name == 'muon': return [Muon(hidden, lr), torch.optim.AdamW(rest, lr=adam_lr, betas=(0.9, 0.99), weight_decay=0.0)]

@torch.no_grad()
def eval_loss(model, split, iters):
    # same batches at every call so loss values are comparable across checkpoints and runs
    g = torch.Generator().manual_seed(7)
    return sum(F.cross_entropy(model(x).view(-1, V), y.view(-1)).item()
               for x, y in (batch(split, BS, g) for _ in range(iters))) / iters

def hidden_mats(model):
    # the 2D weights inside blocks, with qkv split into q, k, v: 6 matrices per block, in the order
    # q, k, v, attention proj, mlp in, mlp out
    out = []
    for n, p in model.named_parameters():
        if p.ndim == 2 and n.startswith('blocks.'): out += list(p.chunk(3)) if n.endswith('qkv.weight') else [p]
    return out

def svals(mats):
    # singular values, largest first, as square roots of the eigenvalues of the small gram matrix in float64:
    # one batched call, where a separate svd per matrix would dominate the run time
    G = torch.stack([m.T @ m if m.size(0) >= m.size(1) else m @ m.T for m in (m.double() for m in mats)])
    return torch.linalg.eigvalsh(G).clamp(min=0).sqrt().flip(-1).float().cpu()

@torch.no_grad()
def spectra(model, W0, other0):
    """weight statistics at one save, for the norm check and for the spectral measures of the muon paper
    returns singular values of every hidden matrix and of its change since init (weights are not saved, so this
    cannot be computed later), the largest entry of both, and the size of embeddings and output layer and of
    their change since init"""
    W = [w.float() for w in hidden_mats(model)]
    D = [w - w0 for w, w0 in zip(W, W0)]
    other = {n: p.float() for n, p in model.named_parameters() if n in other0}
    return (svals(W), svals(D), [w.abs().max().item() for w in W], [d.abs().max().item() for d in D],
            {n: p.norm().item() for n, p in other.items()}, {n: (p - other0[n]).norm().item() for n, p in other.items()})

def step_curvature(model, x, y, old):
    """curvature of the batch loss along the step the optimizer just took, for the stability (break even) check
    the step d = new weights - old weights is whatever sgd, adam or muon actually did on batch (x, y), so one
    measurement serves all three. with g and H the gradient and hessian of that batch's loss at the old weights:
    gHg / gg is the batch sharpness of andreyev and beneventano (arXiv 2412.20553) for this one batch
    dHd / dd is the curvature along the step
    -dHd / gd is the ratio whose value 2 marks the edge of stability: to second order the batch loss changes by
    gd + dHd / 2, so above 2 the step raises the loss. for plain gradient descent it equals lr * gHg / gg
    weights are put back exactly, and tf32 is off so the second derivatives keep full float32 precision"""
    params = list(model.parameters())
    new = [p.detach().clone() for p in params]
    d = [n - o for n, o in zip(new, old)]
    tf32 = torch.backends.cuda.matmul.allow_tf32; torch.backends.cuda.matmul.allow_tf32 = False
    with torch.no_grad():
        for p, o in zip(params, old): p.copy_(o)
    grad = torch.autograd.grad(F.cross_entropy(model(x).view(-1, V), y.view(-1)), params, create_graph=True)
    g = [t.detach() for t in grad]
    Hg = torch.autograd.grad(grad, params, grad_outputs=g, retain_graph=True)
    Hd = torch.autograd.grad(grad, params, grad_outputs=d)
    with torch.no_grad():
        for p, n in zip(params, new): p.copy_(n)
    torch.backends.cuda.matmul.allow_tf32 = tf32
    dot = lambda a, b: sum((s * t).sum() for s, t in zip(a, b)).item()
    return dict(gg=dot(g, g), gHg=dot(g, Hg), dd=dot(d, d), dHd=dot(d, Hd), gd=dot(g, d))

def run(name, lr, seed, steps, adam_lr=None, save_logp=True, stop_at=None, sharp=False, keep_weights=False):
    """train one run and return its loss curve, plus held-out log-probs and weight spectra at every save
    a save happens where training loss first crosses each LOSS_GRID target and at the fixed early STEP_SAVES
    seed k fixes both init and data order, so seed k of every optimizer shares them (plan, seed control)
    grid_save[j] is the index of the save used for grid target j, or -1 if the run never reached it
    with stop_at (lr sweep) nothing is saved and the run ends at the first step whose loss is at or below it
    a run whose loss goes non-finite stops early and is marked diverged"""
    torch.manual_seed(seed); model = GPT().to(DEVICE); opts = make_opt(name, model, lr, adam_lr)
    g = torch.Generator().manual_seed(1000 + seed)
    W0 = [w.detach().float().clone() for w in hidden_mats(model)]
    other0 = {n: p.detach().float().clone() for n, p in model.named_parameters() if n in ('tok.weight', 'pos.weight', 'head.weight')}
    log = dict(name=name, lr=lr, seed=seed, adam_lr=adam_lr, step=[], train=[], val=[], diverged=False, reached=None,
               save_step=[], save_train=[], save_val=[], save_linf=[], save_linf_delta=[], save_norm=[], save_moved=[],
               grid_save=[-1] * len(LOSS_GRID), sharp=[], batch_loss=[], grad_norm=[])
    logps, svs, sv_deltas, weights, j = [], [], [], {}, 0   # j is the next grid target not yet crossed
    t0 = time.time()
    for it in range(steps + 1):
        if it % EVERY == 0 or it == steps:
            model.eval(); tl, vl = eval_loss(model, 'train', EVAL_ITERS), eval_loss(model, 'val', EVAL_ITERS); model.train()
            log['step'].append(it); log['train'].append(tl); log['val'].append(vl)
            if not math.isfinite(tl): log['diverged'] = True; break
        if stop_at is not None and it % 10 == 0 and eval_loss(model, 'train', CHECK_ITERS) <= stop_at:
            log['reached'] = it; break
        if save_logp and it % check_every(it) == 0 and (j < len(LOSS_GRID) or it in STEP_SAVES):
            model.eval(); tl = eval_loss(model, 'train', CHECK_ITERS)
            if not math.isfinite(tl): log['diverged'] = True; break
            if it in STEP_SAVES or (j < len(LOSS_GRID) and tl <= LOSS_GRID[j]):
                with torch.no_grad(): logps.append(F.log_softmax(model(torch.cat([XE, XT])), -1).half().cpu())
                sv, sv_delta, linf, linf_delta, norm, moved = spectra(model, W0, other0)
                svs.append(sv); sv_deltas.append(sv_delta)
                log['save_step'].append(it); log['save_train'].append(tl); log['save_val'].append(eval_loss(model, 'val', CHECK_ITERS))
                log['save_linf'].append(linf); log['save_linf_delta'].append(linf_delta); log['save_norm'].append(norm); log['save_moved'].append(moved)
                while j < len(LOSS_GRID) and tl <= LOSS_GRID[j]:
                    if keep_weights and LOSS_GRID[j] in WEIGHT_LOSSES:
                        weights[LOSS_GRID[j]] = dict(step=it, state={k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
                    log['grid_save'][j] = len(logps) - 1; j += 1
            model.train()
        if it == steps: break
        x, y = batch('train', BS, g)
        measure = sharp and it % sharp_every(it) == 0
        if measure: old = [p.detach().clone() for p in model.parameters()]
        for o in opts: o.zero_grad()
        loss = F.cross_entropy(model(x).view(-1, V), y.view(-1)); loss.backward()
        log['batch_loss'].append(loss.item())
        log['grad_norm'].append(math.sqrt(sum(p.grad.pow(2).sum() for p in model.parameters()).item()))
        for o in opts: o.step()
        if measure: log['sharp'].append(dict(step=it, **step_curvature(model, x, y, old)))
    print(f'{name} lr={lr} seed={seed} train {log["train"][-1]:.3f} val {log["val"][-1]:.3f} saves {len(logps)} '
          f'reached {log["reached"]} {"DIVERGED " if log["diverged"] else ""}time {time.time()-t0:.0f}s', flush=True)
    return log, (dict(logp=torch.stack(logps), sv=torch.stack(svs), sv_delta=torch.stack(sv_deltas), weights=weights) if save_logp else None)

def cached_run(path, *args, **kw):
    # colab can disconnect, so each finished run is saved and skipped on restart; the json is written last and
    # atomically, so a run counts as finished only when all its files are complete
    if os.path.exists(path + '.json'):
        log = json.load(open(path + '.json'))
        assert 'reached' in log, path + '.json is from an older train.py, use a fresh output folder'
        return log
    log, saved = run(*args, **kw)
    if saved is not None:
        torch.save(saved['logp'], path + '_logprobs.pt')
        torch.save({'sv': saved['sv'], 'sv_delta': saved['sv_delta']}, path + '_spectra.pt')
        if saved['weights']: torch.save(saved['weights'], path + '_weights.pt')
    json.dump(log, open(path + '.tmp', 'w')); os.replace(path + '.tmp', path + '.json')
    return log

def ranked_lrs(name, adam_lr=None):
    # rates ordered by steps needed to reach SWEEP_TARGET; rates that never reach it come last, by final loss.
    # like kunstner et al. 2023 this tunes on training loss because the question is optimizer behavior, not
    # generalization, but on speed to a fixed loss since the step budgets differ
    res = []
    for lr in SWEEP[name]:
        log = cached_run(f'{OUT}/lrsweep_{name}_lr{lr}', name, lr, SWEEP_SEED, SWEEP_STEPS[name], adam_lr=adam_lr,
                         save_logp=False, stop_at=SWEEP_TARGET)
        last = log['train'][-1] if not log['diverged'] else float('inf')
        res.append((log['reached'] if log['reached'] is not None else float('inf'), last, lr))
    print('sweep', name, '(steps to reach target, last loss, lr)', sorted(res), flush=True)
    return [lr for _, _, lr in sorted(res)]

if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    print('device', DEVICE, 'vocab', V, 'params', sum(p.numel() for p in GPT().parameters()), flush=True)
    ranked = {'sgd': ranked_lrs('sgd'), 'adam': ranked_lrs('adam')}
    ranked['muon'] = ranked_lrs('muon', adam_lr=ranked['adam'][0])   # muon's AdamW part needs adam's LR first
    lrs = {name: {'best': r[0], 'second': r[1]} for name, r in ranked.items()}
    json.dump(lrs, open(f'{OUT}/lrs.json', 'w'))
    # seeds outermost so a partial run still gives every optimizer the same seeds
    # and the order puts the most important runs first, so stopping early costs the least
    for which, seeds in [('best', SEEDS[:8]), ('second', SEEDS_LR2[:4]), ('best', SEEDS[8:]), ('second', SEEDS_LR2[4:])]:
        for seed in seeds:
            for name in ['sgd', 'adam', 'muon']:
                lr = lrs[name][which]
                cached_run(f'{OUT}/{name}_lr{lr}_seed{seed}', name, lr, seed, STEPS[name],
                           adam_lr=lrs['adam']['best'] if name == 'muon' else None,
                           sharp=which == 'best', keep_weights=which == 'best' and seed < WEIGHT_SEEDS)
