# preflight for train.py, run on the gpu before the launch: python preflight.py
# times every part, reports peak gpu memory, checks every recorded field and projects the time of the whole plan
import sys, time, math, os, torch, torch.nn.functional as F
sys.argv = ['train.py', f'preflight_{int(time.time())}']
import train as T

N = 150
LR = {'sgd': 0.003, 'adam': 1e-3, 'muon': 0.03}
CUDA = T.DEVICE == 'cuda'

def timed(f, reps=3):
    f()   # warm up
    if CUDA: torch.cuda.synchronize()
    t = time.time()
    for _ in range(reps): f()
    if CUDA: torch.cuda.synchronize()
    return (time.time() - t) / reps

def all_finite(o, where):
    if isinstance(o, dict): [all_finite(v, f'{where}.{k}') for k, v in o.items()]
    elif isinstance(o, list): [all_finite(v, where) for v in o]
    elif isinstance(o, float): assert math.isfinite(o), where
    elif torch.is_tensor(o) and o.is_floating_point(): assert torch.isfinite(o).all(), where

def pieces(name):
    # seconds for one training step, loss check, save, curvature measurement and eigenvalue estimate
    torch.manual_seed(0); model = T.GPT().to(T.DEVICE); opts = T.make_opt(name, model, LR[name], LR['adam'])
    g = torch.Generator().manual_seed(0)
    W0 = [w.detach().float().clone() for w in T.hidden_mats(model)]
    other0 = {n: p.detach().float().clone() for n, p in model.named_parameters() if n in ('tok.weight', 'pos.weight', 'head.weight')}
    def step():
        x, y = T.batch('train', T.BS, g)
        for o in opts: o.zero_grad()
        F.cross_entropy(model(x).view(-1, T.V), y.view(-1)).backward()
        for o in opts: o.step()
        return x, y
    def save():
        with torch.no_grad(): F.log_softmax(model(torch.cat([T.XE, T.XT])), -1).half().cpu()
        T.spectra(model, W0, other0); T.eval_loss(model, 'val', T.CHECK_ITERS); T.internals(model, T.XE)
    def curvature():
        old = [p.detach().clone() for p in model.parameters()]; x, y = step()
        T.step_curvature(model, x, y, old, *T.batch('train', T.BS, g), T.plain_step(model, opts) if name != 'sgd' else None)
    top = [torch.randn_like(p) for p in model.parameters()]
    t = dict(step=timed(step, 20), check=timed(lambda: T.eval_loss(model, 'train', T.CHECK_ITERS)), save=timed(save))
    t['curvature'] = timed(curvature) - t['step']; t['lam'] = timed(lambda: T.top_curvature(model, top), 1)
    return t

def full(name):
    # one short run through the real code path with all recording on, then shape and finiteness checks
    if CUDA: torch.cuda.reset_peak_memory_stats()
    path = f'{T.OUT}/{name}'; t = time.time()
    log = T.cached_run(path, name, LR[name], 0, N, adam_lr=LR['adam'], sharp=True, keep_weights=True)
    wall = time.time() - t
    logp, sp, w = torch.load(path + '_logprobs.pt'), torch.load(path + '_spectra.pt'), torch.load(path + '_weights.pt')
    n, mats = len(log['save_step']), T.hidden_mats(T.GPT())
    assert not log['diverged'] and n >= len(T.STEP_SAVES), 'diverged or missing saves'
    assert logp.shape == (n, 20, T.CTX, T.V) and sp['sv'].shape == sp['sv_delta'].shape == (n, len(mats), min(mats[0].shape))
    for k in ('save_train', 'save_val', 'save_linf', 'save_linf_delta', 'save_norm', 'save_moved', 'save_resid', 'save_attn_ent'): assert len(log[k]) == n, k
    assert len(log['save_linf'][0]) == len(mats) and len(log['save_resid'][0]) == T.N_LAYER + 1
    assert all(len(l) == T.N_HEAD for l in log['save_attn_ent'][0]) and len(log['save_attn_ent'][0]) == T.N_LAYER
    for k in ('batch_loss', 'grad_norm', 'grad_dot'): assert len(log[k]) == N, k
    assert [m['step'] for m in log['sharp']] == [it for it in range(N) if it % T.sharp_every(it) == 0]
    keys = {'gg', 'gHg', 'dd', 'dHd', 'gd', 'g2g2', 'gg2', 'dg2', 'g2Hg', 'g2Hd'} | ({'nn', 'nHn', 'gn', 'nHd'} if name != 'sgd' else set())
    for m in log['sharp']:
        assert set(m) == keys | {'step', 'loss', 'loss_after', 'by_param'} and set(m['by_param']) == keys
        assert all(len(v) == len(log['parts']) for v in m['by_param'].values()) and m['gg'] > 0 and m['dd'] > 0
    assert [l['step'] for l in log['lam']] == list(range(0, N, N // T.LAM_POINTS)) and all(len(l['lam']) == T.LAM_ITERS for l in log['lam'])
    assert set(w) == set(T.WEIGHT_LOSSES) | {'final'}, f'weights kept at {set(w)}'
    assert all(('opt' in v) == (k == 'final' or k in T.STATE_LOSSES) for k, v in w.items())
    all_finite(log, name); all_finite(dict(logp=logp, sp=sp, w=w), name)
    m = log['sharp'][-1]
    print(f'{name}: {N} steps with all recording {wall:.0f}s | losses {log["train"][0]:.2f} -> {log["train"][-1]:.2f} | saves {n} | '
          f'last ratio -dHd/gd {-m["dHd"] / m["gd"]:.3f}, loss change {m["loss_after"] - m["loss"]:+.4f} vs second order {m["gd"] + m["dHd"] / 2:+.4f} | '
          f'lam {log["lam"][-1]["lam"][-3:]} | files MB ' + ' '.join(f'{e} {os.path.getsize(path + e) / 1e6:.1f}' for e in ('.json', '_logprobs.pt', '_spectra.pt', '_weights.pt')))
    if CUDA:
        peak, total = torch.cuda.max_memory_allocated() / 2**30, torch.cuda.get_device_properties(0).total_memory / 2**30
        print(f'{name}: peak gpu memory {peak:.1f} GB of {total:.1f} GB'); assert peak < 0.8 * total, 'too close to the memory limit'

def projected(name, t, steps, sharp):
    # upper bound on seconds for one full run: every scheduled check and every possible save happens
    its = range(steps)
    s = steps * t['step'] + sum(it % T.check_every(it) == 0 for it in its) * t['check'] + (len(T.LOSS_GRID) + len(T.STEP_SAVES)) * t['save']
    s += (steps / T.EVERY + 1) * 2 * T.EVAL_ITERS / T.CHECK_ITERS * t['check']
    if sharp: s += sum(it % T.sharp_every(it) == 0 for it in its) * t['curvature'] + (T.LAM_POINTS + 1) * t['lam']
    return s

if __name__ == '__main__':
    os.makedirs(T.OUT, exist_ok=True)
    T.WEIGHT_LOSSES, T.STATE_LOSSES = [3.5, 3.3], [3.3]   # losses every optimizer passes within N steps
    print('device', T.DEVICE, torch.cuda.get_device_name() if CUDA else '', 'torch', torch.__version__, flush=True)
    total = 0
    for name in ['sgd', 'adam', 'muon']:
        t = pieces(name); full(name)
        best, second = projected(name, t, T.STEPS[name], True), projected(name, t, T.STEPS[name], False)
        sweep = len(T.SWEEP[name]) * T.SWEEP_STEPS[name] * (t['step'] + t['check'] / 10)
        total += 10 * best + 3 * best + 3 * second + sweep + (2 * (3 * best + 3 * second) if name == 'muon' else 0)   # muon has two extra arms
        print(f'{name}: seconds per ' + ', '.join(f'{k} {v:.3f}' for k, v in t.items()) +
              f' | one full run {best / 60:.1f} min with curvature, {second / 60:.1f} without | sweep at most {sweep / 60:.1f} min', flush=True)
    print(f'ALL CHECKS PASSED. projected whole plan at most {total / 3600:.1f} hours')
