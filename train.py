import torch, torch.nn as nn, torch.nn.functional as F, math, time, json, os, sys, urllib.request, hashlib, shutil

# ---- setup from the plan: nanoGPT Shakespeare-char, batch 64, context 256, no dropout, no wd, no warmup, constant LR
DEVICE = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
torch.backends.cuda.matmul.allow_tf32 = True
OUT = sys.argv[1] if len(sys.argv) > 1 else 'runs'
# hash of this file, written into every run so results can be traced to the exact code
CODE = hashlib.sha1(open(__file__, 'rb').read()).hexdigest()
CTX, BS, N_LAYER, N_HEAD, N_EMBD = 256, 64, 6, 6, 384
EVERY, EVAL_ITERS, CHECK_ITERS = 100, 10, 4
# step budgets differ because speeds differ about 30x: each run only needs to pass the lowest loss target, and
# training adam or muon further only memorizes the 1 MB training text
STEPS = {'sgd': 10000, 'adam': 3000, 'muon': 1500}
# one more muon arm with its hidden rate divided by SLOW_FACTOR and its adam part unchanged. halving the rate
# shrank the muon gap by a fifth, so this shows how much of the gap is left at a far lower rate. in the sweep
# muon at 0.003 needed 1.7 to 3 times the steps of 0.03, so its step budget is larger. the largest eigenvalue is
# read every SLOW_STEPS // LAM_POINTS steps, so a budget far above the steps used would leave few readings
SLOW_FACTOR, SLOW_STEPS = 10, 2000
# lr sweep: a rate is scored by how many steps it needs to reach SWEEP_TARGET, a loss inside the analysed range.
# scoring by loss at step 1000 failed for sgd, whose runs were all still on the bigram plateau near 2.4 by then.
# the sweep seed is not one of the analysis seeds
SWEEP_STEPS = {'sgd': 5000, 'adam': 2000, 'muon': 800}
SWEEP_TARGET, SWEEP_SEED = 1.5, 100
# sweep runs go on to SWEEP_STOP so the pick can be checked at the other SWEEP_CHECKS targets; only SWEEP_TARGET picks
SWEEP_STOP, SWEEP_CHECKS = 1.4, [1.8, 1.7, 1.6, 1.5, 1.4]
SWEEP = {'sgd': [0.001, 0.002, 0.003, 0.005, 0.01, 0.03], 'adam': [1e-4, 3e-4, 1e-3, 3e-3, 1e-2], 'muon': [0.003, 0.01, 0.03, 0.1, 0.3]}
# muon with no newton-schulz steps: its update is the momentum normalized per matrix, with the same qkv split, shape
# factor and adam part, so only the flattening of singular values is removed. its rate is picked like the others on
# its own grid, which reaches higher because its update has norm 1 per matrix where muon's has about sqrt(384); it is
# expected to be slower, so its budgets are larger
SWEEP['muonns0'], SWEEP_STEPS['muonns0'], NS0_STEPS = [0.01, 0.03, 0.1, 0.3, 1.0, 3.0], 4000, 8000
# 10 seeds at the picked rate, 6 at half that rate (lr control, reported as an effect size). the permutation
# test swaps labels within seed pairs, so its smallest p is 2/2^n
SEEDS, SEEDS_LR2 = range(10), range(6)
# control for the slow embeddings explanation: muon with its AdamW part at EMB_FACTOR times adam's rate
EMB_FACTOR = 3
# predictions are saved when training loss first crosses each target on this grid, so runs can be compared at nearly
# the same loss. the grid is fine from 2.68 down, where optimizers can differ, and ends at 1.20, about where adam
# and muon reach their best validation loss; above 2.7 every run passes through unigram then bigram statistics
# within a few steps, too fast to match by loss, so that phase is covered by the fixed STEP_SAVES instead
LOSS_GRID = [round(4.1 - 0.1 * i, 2) for i in range(15)] + [round(2.68 - 0.02 * i, 2) for i in range(75)]
STEP_SAVES = set(range(21)) | set(range(25, 101, 5))
def check_every(it): return 1 if it < 600 else 5
# curvature along the optimizer's own step is measured on every run at the picked rate and on 3 seeds of each
# control; one measurement costs about 10 training steps. it is dense early because muon passes the loss range
# where optimizers split within about 100 steps
def sharp_every(it): return 5 if it < 200 else 10 if it < 500 else 50
# full weights are kept where these losses are crossed, for WEIGHT_SEEDS at the picked rate, so measurements
# thought of later (other sharpness definitions, switching optimizers) need no new training. two seeds are from
# the half used to explore causes (0 to 4) and two from the half used to confirm them (5 to 9)
WEIGHT_LOSSES, WEIGHT_SEEDS = [2.6, 2.4, 2.0, 1.6, 1.3], (0, 1, 5, 6)
# optimizer state (momentum, adam second moments) is kept with the weights at these losses and at the last step,
# so a run can be continued exactly and adam's preconditioner is known; it costs up to 2x the weights on disk
STATE_LOSSES = [2.6, 2.0]
# the largest hessian eigenvalue is estimated LAM_POINTS times per run with LAM_ITERS power iteration steps each
LAM_POINTS, LAM_ITERS = 15, 8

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
# fixed training batch for the largest hessian eigenvalue
XL, YL = batch('train', BS, torch.Generator().manual_seed(125))

# ---- nanoGPT-style model (no biases, as nanoGPT) with plain attention (fused attention has no double backward, needed later for sharpness)
class Attn(nn.Module):
    def __init__(s, d, h):
        super().__init__(); s.h = h; s.qkv = nn.Linear(d, 3*d, bias=False); s.proj = nn.Linear(d, d, bias=False)
    def probs(s, x):
        B, Tn, D = x.shape; q, k, v = s.qkv(x).split(D, -1)
        q, k, v = [t.view(B, Tn, s.h, D // s.h).transpose(1, 2) for t in (q, k, v)]
        a = (q @ k.transpose(-2, -1)) / math.sqrt(D // s.h)
        return a.masked_fill(torch.triu(torch.ones(Tn, Tn, dtype=torch.bool, device=x.device), 1), float('-inf')).softmax(-1), v
    def forward(s, x):
        a, v = s.probs(x)
        return s.proj((a @ v).transpose(1, 2).reshape(x.shape))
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
    def __init__(s, params2d, lr, mom=0.95, ns_steps=5):
        s.p = list(params2d); s.lr = lr; s.mom = mom; s.ns = ns_steps; s.buf = [torch.zeros_like(p) for p in s.p]
    def orth(s, p, b):
        # the fused qkv weight is three stacked d x d matrices; they are orthogonalized one by one, as in the
        # reference muon (modded-nanogpt 2024-10-10 record, train_gpt2.py line 96), since a joint
        # orthogonalization lets the largest of the three gradients take most of the step
        if p.size(0) == 3 * p.size(1): return torch.cat([ns_orth(c, s.ns) for c in b.chunk(3)])
        return ns_orth(b, s.ns) * max(1, p.size(0) / p.size(1)) ** 0.5
    def step(s):
        for p, b in zip(s.p, s.buf):
            if p.grad is None: continue
            b.mul_(s.mom).add_(p.grad)
            p.data.add_(s.orth(p, b), alpha=-s.lr)
    def state_dict(s): return {'buf': s.buf}
    @torch.no_grad()
    def spectra(s):
        # singular values of every momentum buffer and of the update built from it (before the rate), in the
        # order of hidden_mats. buffers are not saved at every loss, so this cannot be computed later. like the
        # kept optimizer state, a reading can be one loss check newer than the weights it is saved with
        return svals(parts(s.buf)), svals(parts([s.orth(p, b) for p, b in zip(s.p, s.buf)]))
    def zero_grad(s):
        for p in s.p: p.grad = None

def make_opt(name, model, lr, adam_lr=None, muon_mom=0.95, ns_steps=5):
    is_hidden = lambda n, p: p.ndim == 2 and n.startswith('blocks.')
    hidden = [p for n, p in model.named_parameters() if is_hidden(n, p)]
    rest = [p for n, p in model.named_parameters() if not is_hidden(n, p)]
    if name == 'sgd': return [torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9)]
    # beta2 0.99 as in nanoGPT shakespeare_char, since few tokens per step make the squared-gradient estimate noisy
    if name == 'adam': return [torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.99), weight_decay=0.0)]
    # plan: non-hidden params on AdamW at Adam's LR, so Adam and Muon differ only on the hidden matrices
    if name == 'muon': return [Muon(hidden, lr, muon_mom, ns_steps), torch.optim.AdamW(rest, lr=adam_lr, betas=(0.9, 0.99), weight_decay=0.0)]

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
    # singular values, largest first, as square roots of the eigenvalues of the small gram matrix in float64.
    # the eigenvalues are computed on cpu, where 36 matrices take about 0.25 s; cuda may loop over them slowly
    G = torch.stack([m.T @ m if m.size(0) >= m.size(1) else m @ m.T for m in (m.double() for m in mats)])
    return torch.linalg.eigvalsh(G.cpu()).clamp(min=0).sqrt().flip(-1).float()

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

def cpu(o):
    # detached cpu copy of nested weights or optimizer state
    if torch.is_tensor(o): return o.detach().cpu().clone()
    if isinstance(o, dict): return {k: cpu(v) for k, v in o.items()}
    return [cpu(v) for v in o] if isinstance(o, list) else o

def parts(ts):
    # per parameter tensors with qkv split into q, k, v, so curvature can be broken down by layer and role later
    return [c for t in ts for c in (t.chunk(3) if t.ndim == 2 and t.size(0) == 3 * t.size(1) else [t])]

@torch.no_grad()
def internals(model, x):
    """what the network does inside at one save, which saved predictions cannot give back
    returns the mean size of the residual stream entering each block and the last layernorm, and the mean entropy
    in nats of each head's attention, layer by layer"""
    res, ent, hooks = [], [], []
    for m in [*model.blocks, model.ln]: hooks.append(m.register_forward_hook(lambda m, i, o: res.append(i[0].norm(dim=-1).mean().item())))
    def entropy(m, i, o):
        a = m.probs(i[0])[0]; ent.append((-(a * (a + 1e-12).log()).sum(-1).mean((0, 2))).tolist())
    for b in model.blocks: hooks.append(b.att.register_forward_hook(entropy))
    model(x)
    for h in hooks: h.remove()
    return res, ent

def plain_step(model, opts):
    """the step each optimizer would take from the current gradient alone, with its momentum switched off
    this is the direction whose curvature the stability theory without momentum speaks about: the gradient for
    sgd, the gradient over the root of adam's second moment for adam (cohen et al. arXiv 2207.14484), and the
    orthogonalized gradient for muon (islamov et al. arXiv 2603.05002). called after the optimizer step, so
    adam's second moment already includes this gradient, as in adam's own update"""
    out = {}
    for o in opts:
        if isinstance(o, Muon): out.update({p: o.lr * o.orth(p, p.grad) for p in o.p})
        else:
            for gr in o.param_groups:
                for p in gr['params']:
                    v = o.state[p]['exp_avg_sq'] / (1 - gr['betas'][1] ** float(o.state[p]['step']))
                    out[p] = gr['lr'] * p.grad / (v.sqrt() + gr['eps'])
    return [out[p] for p in model.parameters()]

def top_curvature(model, v):
    """largest hessian eigenvalue of the loss on the fixed batch (XL, YL), the sharpness of cohen et al.
    (arXiv 2103.00065), by power iteration started from the direction v found at the previous call
    returns the curvature along the direction after every iteration, so convergence can be judged later, and
    the last direction"""
    params = list(model.parameters())
    tf32 = torch.backends.cuda.matmul.allow_tf32; torch.backends.cuda.matmul.allow_tf32 = False
    grad = torch.autograd.grad(F.cross_entropy(model(XL).view(-1, V), YL.view(-1)), params, create_graph=True)
    lam = []
    for _ in range(LAM_ITERS):
        Hv = torch.autograd.grad(grad, params, grad_outputs=v, retain_graph=True)
        lam.append(sum((s * t).sum() for s, t in zip(v, Hv)).item())
        norm = math.sqrt(sum(t.pow(2).sum() for t in Hv).item()); v = [t / norm for t in Hv]
    torch.backends.cuda.matmul.allow_tf32 = tf32
    return lam, v

def step_curvature(model, x, y, old, x2, y2, plain=None):
    """curvature of the batch loss along the step the optimizer just took, for the stability (break even) check
    the step d = new weights - old weights is whatever sgd, adam or muon actually did on batch (x, y), so one
    measurement serves all three. with g and H the gradient and hessian of that batch's loss at the old weights:
    gHg / gg is the batch sharpness of andreyev and beneventano (arXiv 2412.20553) for this one batch
    dHd / dd is the curvature along the step
    -dHd / gd is the ratio whose value 2 marks where the step stops lowering the batch loss: to second order the
    loss changes by gd + dHd / 2. for sgd without momentum it equals lr * gHg / gg and 2 is the edge of stochastic
    stability; with momentum, adam or muon, 2 is the same break even of the batch loss but not a proven limit
    also returned, from the same two hessian products plus one gradient and one forward pass:
    loss and loss_after, the batch loss before and after the step, to check the second order estimate
    g2, the gradient of an independent batch (x2, y2) at the old weights: gg2 estimates the squared size of the
    mean gradient and gg - gg2 the gradient noise; dg2 says whether the step also descends on fresh data
    n, the step without momentum (plain, see plain_step), with its own hessian product: nHn / gn has the limit 2
    by_param, every dot product split by parameter tensor (order of parts(model.parameters())); the scalars are
    the sums. a part of dHd is that tensor's share of the curvature term, cross terms with other tensors included
    weights are put back exactly, and tf32 is off so the second derivatives keep full float32 precision"""
    params = list(model.parameters())
    new = [p.detach().clone() for p in params]
    d = [n - o for n, o in zip(new, old)]
    tf32 = torch.backends.cuda.matmul.allow_tf32; torch.backends.cuda.matmul.allow_tf32 = False
    with torch.no_grad():
        for p, o in zip(params, old): p.copy_(o)
    loss = F.cross_entropy(model(x).view(-1, V), y.view(-1))
    grad = torch.autograd.grad(loss, params, create_graph=True)
    g = [t.detach() for t in grad]
    Hg = torch.autograd.grad(grad, params, grad_outputs=g, retain_graph=True)
    Hd = torch.autograd.grad(grad, params, grad_outputs=d, retain_graph=plain is not None)
    pairs = dict(gg=(g, g), gHg=(g, Hg), dd=(d, d), dHd=(d, Hd), gd=(g, d))
    if plain is not None:
        pairs.update(nn=(plain, plain), nHn=(plain, torch.autograd.grad(grad, params, grad_outputs=plain)), gn=(g, plain), nHd=(plain, Hd))
    g2 = torch.autograd.grad(F.cross_entropy(model(x2).view(-1, V), y2.view(-1)), params)
    pairs.update(g2g2=(g2, g2), gg2=(g, g2), dg2=(d, g2), g2Hg=(g2, Hg), g2Hd=(g2, Hd))
    with torch.no_grad():
        for p, n in zip(params, new): p.copy_(n)
        after = F.cross_entropy(model(x).view(-1, V), y.view(-1)).item()
    torch.backends.cuda.matmul.allow_tf32 = tf32
    by = {k: torch.stack([(s * t).sum() for s, t in zip(parts(a), parts(b))]).tolist() for k, (a, b) in pairs.items()}
    return dict({k: sum(v) for k, v in by.items()}, loss=loss.item(), loss_after=after, by_param=by)

def run(name, lr, seed, steps, adam_lr=None, save_logp=True, stop_at=None, sharp=False, keep_weights=False, muon_mom=0.95, ns_steps=5):
    """train one run and return its loss curve, plus held-out log-probs and weight spectra at every save
    a save happens where training loss first crosses each LOSS_GRID target and at the fixed early STEP_SAVES
    seed k fixes both init and data order, so seed k of every optimizer shares them (plan, seed control)
    grid_save[j] is the index of the save used for grid target j, or -1 if the run never reached it
    with stop_at (lr sweep) nothing is saved, the loss is logged every 10 steps in check, reached is the first step at or
    below SWEEP_TARGET, and the run ends at the first step at or below stop_at
    a run whose loss goes non-finite stops early and is marked diverged"""
    torch.manual_seed(seed); model = GPT().to(DEVICE); opts = make_opt(name, model, lr, adam_lr, muon_mom, ns_steps)
    g = torch.Generator().manual_seed(1000 + seed)
    # second batch stream for the noise estimate and start direction for the power iteration: own generators, so
    # the training batches stay the same with and without measuring
    g2 = torch.Generator().manual_seed(2000 + seed)
    top = [torch.randn(p.shape, generator=torch.Generator().manual_seed(seed)).to(DEVICE) for p in model.parameters()]
    W0 = [w.detach().float().clone() for w in hidden_mats(model)]
    other0 = {n: p.detach().float().clone() for n, p in model.named_parameters() if n in ('tok.weight', 'pos.weight', 'head.weight')}
    log = dict(name=name, lr=lr, seed=seed, adam_lr=adam_lr, muon_mom=muon_mom, ns_steps=ns_steps, check=[], step=[], train=[], val=[], diverged=False, reached=None,
               save_step=[], save_train=[], save_val=[], save_linf=[], save_linf_delta=[], save_norm=[], save_moved=[],
               grid_save=[-1] * len(LOSS_GRID), sharp=[], batch_loss=[], grad_norm=[], grad_dot=[], lam=[],
               save_resid=[], save_attn_ent=[], parts=[m for n, p in model.named_parameters() for m, _ in zip([n + c for c in ('.q', '.k', '.v')] if n.endswith('qkv.weight') else [n], parts([p]))],
               meta=dict(code=CODE, torch=torch.__version__, cuda=torch.version.cuda, date=time.strftime('%Y-%m-%d %H:%M:%S'),
                         gpu=torch.cuda.get_device_name() if DEVICE == 'cuda' else DEVICE, steps=steps, sharp=sharp,
                         cfg={k: v for k, v in globals().items() if k.isupper() and isinstance(v, (int, float, str, list, dict))}))
    logps, svs, sv_deltas, sv_bufs, sv_upds, weights, j = [], [], [], [], [], {}, 0   # j is the next grid target not yet crossed
    # the optimizer state kept with weights saved from the previous check is one check newer than the weights
    keep = lambda at, state: dict(step=at, state=cpu(model.state_dict()), **({'opt': cpu([o.state_dict() for o in opts])} if state else {}))
    def record(at, tl, ks, idx=None):
        # saves predictions and measurements of the model as it is now (unless idx says it was saved already)
        # and assigns that save to grid targets ks; returns the save index
        if idx is None:
            with torch.no_grad(): logps.append(F.log_softmax(model(torch.cat([XE, XT])), -1).half().cpu())
            sv, sv_delta, linf, linf_delta, norm, moved = spectra(model, W0, other0)
            svs.append(sv); sv_deltas.append(sv_delta)
            if name == 'muon': sv_buf, sv_upd = opts[0].spectra(); sv_bufs.append(sv_buf); sv_upds.append(sv_upd)
            log['save_step'].append(at); log['save_train'].append(tl); log['save_val'].append(eval_loss(model, 'val', CHECK_ITERS))
            log['save_linf'].append(linf); log['save_linf_delta'].append(linf_delta); log['save_norm'].append(norm); log['save_moved'].append(moved)
            resid, ent = internals(model, XE); log['save_resid'].append(resid); log['save_attn_ent'].append(ent)
            idx = len(logps) - 1
        for k in ks:
            log['grid_save'][k] = idx
            if keep_weights and LOSS_GRID[k] in WEIGHT_LOSSES: weights[LOSS_GRID[k]] = keep(at, LOSS_GRID[k] in STATE_LOSSES)
        return idx
    gprev, prev = None, None   # prev: step, loss, save index and weights at the previous loss check
    t0 = time.time()
    for it in range(steps + 1):
        if it % EVERY == 0 or it == steps:
            model.eval(); tl, vl = eval_loss(model, 'train', EVAL_ITERS), eval_loss(model, 'val', EVAL_ITERS); model.train()
            log['step'].append(it); log['train'].append(tl); log['val'].append(vl)
            if not math.isfinite(tl): log['diverged'] = True; break
        if stop_at is not None and it % 10 == 0:
            tl = eval_loss(model, 'train', CHECK_ITERS); log['check'].append([it, tl])
            if log['reached'] is None and tl <= SWEEP_TARGET: log['reached'] = it
            if tl <= stop_at: break
        if save_logp and it % check_every(it) == 0 and (j < len(LOSS_GRID) or it in STEP_SAVES):
            model.eval(); tl = eval_loss(model, 'train', CHECK_ITERS)
            if not math.isfinite(tl): log['diverged'] = True; break
            crossed = []
            while j < len(LOSS_GRID) and tl <= LOSS_GRID[j]: crossed.append(j); j += 1
            # each target crossed now is matched to the nearer of this check and the previous one, so a save is at
            # most half a check from its target (plan, matching); weights are swapped in place and restored exactly
            early = [k for k in crossed if prev and abs(prev['tl'] - LOSS_GRID[k]) < abs(tl - LOSS_GRID[k])]
            late = [k for k in crossed if k not in early]
            if early:
                now = {n: v.clone() for n, v in model.state_dict().items()}
                model.load_state_dict(prev['state']); record(prev['it'], prev['tl'], early, prev['idx']); model.load_state_dict(now)
            idx = record(it, tl, late) if late or it in STEP_SAVES else None
            prev = dict(it=it, tl=tl, idx=idx, state={n: v.clone() for n, v in model.state_dict().items()})
            model.train()
        # once the last loss target is passed nothing more is saved; 200 further steps show validation loss turning
        if it == steps or (save_logp and j == len(LOSS_GRID) and it >= log['save_step'][-1] + 200): break
        if sharp and it % max(1, steps // LAM_POINTS) == 0:
            lam, top = top_curvature(model, top); log['lam'].append(dict(step=it, lam=lam))
        x, y = batch('train', BS, g)
        measure = sharp and it % sharp_every(it) == 0
        if measure: old = [p.detach().clone() for p in model.parameters()]
        for o in opts: o.zero_grad()
        loss = F.cross_entropy(model(x).view(-1, V), y.view(-1)); loss.backward()
        log['batch_loss'].append(loss.item())
        log['grad_norm'].append(math.sqrt(sum(p.grad.pow(2).sum() for p in model.parameters()).item()))
        # dot product with the previous step's gradient (0 at the first step): negative values mean the gradient
        # flips from step to step, the sign of an oscillation
        log['grad_dot'].append(sum((p.grad * q).sum() for p, q in zip(model.parameters(), gprev)).item() if gprev else 0.0)
        gprev = [p.grad.clone() for p in model.parameters()]
        for o in opts: o.step()
        if measure: log['sharp'].append(dict(step=it, **step_curvature(model, x, y, old, *batch('train', BS, g2),
                                                                        plain_step(model, opts) if name != 'sgd' else None)))
    if keep_weights: weights['final'] = keep(it, True)
    log['seconds'] = time.time() - t0
    print(f'{name} lr={lr} seed={seed} train {log["train"][-1]:.3f} val {log["val"][-1]:.3f} saves {len(logps)} '
          f'reached {log["reached"]} {"DIVERGED " if log["diverged"] else ""}time {time.time()-t0:.0f}s', flush=True)
    muon_sv = dict(sv_buf=torch.stack(sv_bufs), sv_upd=torch.stack(sv_upds)) if sv_bufs else {}
    return log, (dict(logp=torch.stack(logps), sv=torch.stack(svs), sv_delta=torch.stack(sv_deltas), weights=weights, **muon_sv) if save_logp else None)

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
        torch.save({k: saved[k] for k in ('sv', 'sv_delta', 'sv_buf', 'sv_upd') if k in saved}, path + '_spectra.pt')
        if saved['weights']: torch.save(saved['weights'], path + '_weights.pt')
    json.dump(log, open(path + '.tmp', 'w')); os.replace(path + '.tmp', path + '.json')
    return log

def ranked_lrs(name, adam_lr=None, tag=None, ns_steps=5):
    # rates ordered by steps needed to reach SWEEP_TARGET; rates that never reach it come last, by final loss.
    # like kunstner et al. 2023 this tunes on training loss because the question is optimizer behavior, not
    # generalization, but on speed to a fixed loss since the step budgets differ
    res, logs = [], {}
    tag = tag or name   # a muon variant has its own grid and files
    for lr in SWEEP[tag]:
        log = logs[lr] = cached_run(f'{OUT}/lrsweep_{tag}_lr{lr}', name, lr, SWEEP_SEED, SWEEP_STEPS[tag], adam_lr=adam_lr,
                                    save_logp=False, stop_at=SWEEP_STOP, ns_steps=ns_steps)
        last = log['train'][-1] if not log['diverged'] else float('inf')
        res.append((log['reached'] if log['reached'] is not None else float('inf'), last, lr))
    res.sort()
    print('sweep', tag, '(steps to reach target, last loss, lr)', res, flush=True)
    for t in SWEEP_CHECKS:   # sensitivity check only: which rate would be fastest at another target
        steps_to = {lr: next((it for it, l in log['check'] if l <= t), float('inf')) for lr, log in logs.items()}
        best = min(steps_to, key=steps_to.get) if min(steps_to.values()) < float('inf') else None
        print(f'  fastest to {t}: lr {best}  steps {steps_to}', flush=True)
    # one sweep seed cannot separate rates within 10% of each other, so a near tie goes to the smaller rate,
    # whose loss falls less per step and is therefore matched more precisely
    if math.isfinite(res[1][0]) and res[1][0] <= 1.1 * res[0][0] and res[1][2] < res[0][2]: res[0], res[1] = res[1], res[0]
    return [lr for _, _, lr in res]

def main():
    os.makedirs(OUT, exist_ok=True)
    print('device', DEVICE, 'vocab', V, 'params', sum(p.numel() for p in GPT().parameters()), flush=True)
    ranked = {'sgd': ranked_lrs('sgd'), 'adam': ranked_lrs('adam')}
    ranked['muon'] = ranked_lrs('muon', adam_lr=ranked['adam'][0])   # muon's AdamW part needs adam's LR first
    for name, r in ranked.items():
        assert min(SWEEP[name]) < r[0] < max(SWEEP[name]), f'{name} best rate {r[0]} is at the edge of its grid: add the next half decade value to SWEEP and rerun (finished sweep runs are reused)'
    # the control rate is half the picked rate for every optimizer, a shift smaller than the sweep's resolution,
    # so the control shows what tuning uncertainty alone does to the function
    lrs = {name: {'best': r[0], 'second': r[0] / 2} for name, r in ranked.items()}
    json.dump(lrs, open(f'{OUT}/lrs.json', 'w'))
    torch.save(dict(XE=XE.cpu(), YE=YE.cpu(), XT=XT.cpu(), YT=YT.cpu(), XL=XL.cpu(), YL=YL.cpu(), chars=chars), f'{OUT}/eval_windows.pt')
    used = sum(os.path.getsize(f'{OUT}/{f}') for f in os.listdir(OUT))
    assert shutil.disk_usage(OUT).free + used > 12e9, 'the full plan writes about 10 GB: free space or choose another output folder'
    # seeds outermost so a partial run still gives every optimizer the same seeds, most important runs first,
    # so stopping early costs the least
    def main_runs(which, seeds):
        for seed in seeds:
            for name in ['sgd', 'adam', 'muon']:
                lr = lrs[name][which]
                cached_run(f'{OUT}/{name}_lr{lr}_seed{seed}', name, lr, seed, STEPS[name],
                           adam_lr=lrs['adam']['best'] if name == 'muon' else None,
                           sharp=which == 'best' or seed < 3, keep_weights=which == 'best' and seed in WEIGHT_SEEDS)
    main_runs('best', SEEDS[:8]); main_runs('second', SEEDS_LR2[:4])
    for seed in SEEDS_LR2:
        cached_run(f'{OUT}/muonemb_lr{lrs["muon"]["best"]}_seed{seed}', 'muon', lrs['muon']['best'], seed, STEPS['muon'],
                   adam_lr=EMB_FACTOR * lrs['adam']['best'], sharp=seed < 3)
    # muon remembers about 20 steps (momentum 0.95) and sgd and adam about 10 (0.9); this arm separates memory
    # length from orthogonalization
    for seed in SEEDS_LR2:
        cached_run(f'{OUT}/muonmom09_lr{lrs["muon"]["best"]}_seed{seed}', 'muon', lrs['muon']['best'], seed, STEPS['muon'],
                   adam_lr=lrs['adam']['best'], sharp=seed < 3, muon_mom=0.9)
    main_runs('best', SEEDS[8:]); main_runs('second', SEEDS_LR2[4:])
    # all seeds, with weights and curvature, since this arm is compared with the main runs directly
    for seed in SEEDS:
        cached_run(f'{OUT}/muonslow_lr{lrs["muon"]["best"]}_seed{seed}', 'muon', lrs['muon']['best'] / SLOW_FACTOR, seed, SLOW_STEPS,
                   adam_lr=lrs['adam']['best'], sharp=True, keep_weights=True)
    ns0 = ranked_lrs('muon', adam_lr=lrs['adam']['best'], tag='muonns0', ns_steps=0)
    assert min(SWEEP['muonns0']) < ns0[0] < max(SWEEP['muonns0']), f'muonns0 best rate {ns0[0]} is at the edge of its grid'
    # the plan reads an arm that never reaches the sweep target as not training, so no seed runs are spent on it
    if json.load(open(f'{OUT}/lrsweep_muonns0_lr{ns0[0]}.json'))['reached'] is None:
        print('muonns0 reaches no sweep target at any rate: not training in this budget, its seed runs are skipped', flush=True); return
    json.dump({**lrs, 'muonns0': ns0[0]}, open(f'{OUT}/lrs.json', 'w'))
    for seed in SEEDS:
        cached_run(f'{OUT}/muonns0_lr{lrs["muon"]["best"]}_seed{seed}', 'muon', ns0[0], seed, NS0_STEPS,
                   adam_lr=lrs['adam']['best'], sharp=True, keep_weights=True, ns_steps=0)

if __name__ == '__main__': main()
