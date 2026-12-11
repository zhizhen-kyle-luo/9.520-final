import json
import os
import gc
import torch
import torch.nn.functional as F
import numpy as np

torch.set_num_threads(2)

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../..'))
RUNS = os.path.join(ROOT, os.environ.get('RUNS', 'runs_v3'))

STEMS = {
    'sgd': 'sgd_lr0.005',
    'adam': 'adam_lr0.0003',
    'muon': 'muon_lr0.03',
}
SEEDS = list(range(10))

# Full LOSS_GRID from train.py
LOSS_GRID = [round(4.1 - 0.1 * i, 2) for i in range(15)] + [round(2.68 - 0.02 * i, 2) for i in range(75)]

ANCHORS = [
    ('muon', 'adam', [2.30, 2.20, 2.00, 1.80, 1.60]),
    ('muon', 'sgd',  [2.30, 2.20, 2.00, 1.80]),
    ('sgd',  'adam', [2.30, 2.00, 1.60]),
]

def match_nearest(save_train, targets, tol=0.01):
    st = np.asarray(save_train, dtype=np.float64)
    tg = np.asarray(targets, dtype=np.float64)
    d = np.abs(st[None, :] - tg[:, None])
    idx = d.argmin(axis=1)
    err = d[np.arange(len(tg)), idx]
    return np.where(err <= tol + 1e-12, idx, -1)

def load_arm_probs_for_targets(arm, targets):
    stem = STEMS[arm]
    matches = {}
    probs = {}
    for s in SEEDS:
        with open(f'{RUNS}/{stem}_seed{s}.json') as f:
            j = json.load(f)
        idx = match_nearest(j['save_train'], targets, tol=0.01)
        matches[s] = idx
        uniq = sorted(set(int(i) for i in idx if i >= 0))
        lp = torch.load(f'{RUNS}/{stem}_seed{s}_logprobs.pt', map_location='cpu', weights_only=True)
        sub = lp[uniq, :16].reshape(len(uniq), 4096, 65).float()
        pr = F.softmax(sub, dim=-1).half()
        del lp, sub
        map_idx = {u: k for k, u in enumerate(uniq)}
        probs[s] = (pr, map_idx)
    return matches, probs

def entropy(p):
    return -(p * torch.log(p.clamp(min=1e-30))).sum(dim=-1)

def within_js_at_target(matches, probs, t_idx):
    if any(matches[s][t_idx] < 0 for s in SEEDS):
        return None
    P = [probs[s][0][probs[s][1][int(matches[s][t_idx])]].float() for s in SEEDS]
    H = [entropy(x) for x in P]
    W = np.zeros((10, 10), dtype=np.float64)
    for i in range(10):
        for j in range(i + 1, 10):
            M = 0.5 * (P[i] + P[j])
            js = (entropy(M) - 0.5 * (H[i] + H[j])).mean().item()
            W[i, j] = js
            W[j, i] = js
    return W

def between_js_pair(mA, pA, idxA, mB, pB, idxB):
    if any(mA[s][idxA] < 0 for s in SEEDS) or any(mB[s][idxB] < 0 for s in SEEDS):
        return None
    PA = [pA[s][0][pA[s][1][int(mA[s][idxA])]].float() for s in SEEDS]
    HA = [entropy(x) for x in PA]
    PB = [pB[s][0][pB[s][1][int(mB[s][idxB])]].float() for s in SEEDS]
    HB = [entropy(x) for x in PB]
    B = np.zeros((10, 10), dtype=np.float64)
    for i in range(10):
        for j in range(10):
            M = 0.5 * (PA[i] + PB[j])
            B[i, j] = (entropy(M) - 0.5 * (HA[i] + HB[j])).mean().item()
    return B

def compute_excess(W_A, W_B, B_AB, seed_mask):
    idx = np.where(seed_mask)[0]
    m = len(idx)
    off = ~np.eye(m, dtype=bool)
    wA = W_A[idx][:, idx][off].mean()
    wB = W_B[idx][:, idx][off].mean()
    bAB = B_AB[idx][:, idx][off].mean()
    return float(bAB - 0.5 * (wA + wB))

def jse(vals):
    v = np.asarray(vals, dtype=np.float64)
    n = len(v)
    return float(np.sqrt((n - 1) / n * np.sum((v - v.mean()) ** 2)))

# Collect all targets needed across all anchors (using 0.02 grid in [1.20, 2.70])
fine_targets = [t for t in LOSS_GRID if 1.20 - 1e-9 <= t <= 2.70 + 1e-9]
t_to_i = {t: i for i, t in enumerate(fine_targets)}

# Load arms pairwise and cache needed within/between matrices
within_cache = {}
probs_cache = {}
for arm in ['muon', 'adam', 'sgd']:
    m, p = load_arm_probs_for_targets(arm, fine_targets)
    probs_cache[arm] = (m, p)
    within_cache[arm] = {}
    for t in fine_targets:
        W = within_js_at_target(m, p, t_to_i[t])
        if W is not None:
            within_cache[arm][t] = W

# Note: 3 arms * ~75 saves * 4096 * 65 * 2 bytes = ~1.2 GB total in f16, well under 3 GB!
for step_grid_name, step_size in [('0.04 grid (in [1.26, 2.68])', 0.04), ('0.02 grid (in [1.26, 2.68])', 0.02), ('0.04 grid (full LOSS_GRID)', 0.04)]:
    print(f'================ SHIFTED-LOSS CHECK: {step_grid_name} ================')
    lo_bound = 1.20 if 'full' in step_grid_name else 1.26
    hi_bound = 2.70 if 'full' in step_grid_name else 2.68

    for armA, armB, Ls in ANCHORS:
        print(f'\n--- {armA} (L) vs {armB} (L\') ---')
        mA, pA = probs_cache[armA]
        mB, pB = probs_cache[armB]
        for L in Ls:
            if L not in within_cache[armA] or L not in within_cache[armB]:
                print(f'  L={L:.2f}: MISSING same-loss save')
                continue
            # Build candidate L'
            if step_size == 0.04:
                cands = [round(L + 0.04 * k, 2) for k in range(-10, 11)]
            else:
                cands = [round(L + 0.02 * k, 2) for k in range(-20, 21)]
            cands = [t for t in cands if t in t_to_i and lo_bound - 1e-9 <= t <= hi_bound + 1e-9]
            # Filter to targets where both arms have valid saves (A at L, B at L')
            valid_cands = []
            B_mats = {}
            for Lp in cands:
                if Lp not in within_cache[armB]:
                    continue
                B = between_js_pair(mA, pA, t_to_i[L], mB, pB, t_to_i[Lp])
                if B is not None:
                    valid_cands.append(Lp)
                    B_mats[Lp] = B
            assert L in B_mats, f'{armA} vs {armB} missing same-loss L={L}'

            full_mask = np.ones(10, dtype=bool)
            WA = within_cache[armA][L]
            same_ex = compute_excess(WA, within_cache[armB][L], B_mats[L], full_mask)
            curve = [(Lp, compute_excess(WA, within_cache[armB][Lp], B_mats[Lp], full_mask)) for Lp in valid_cands]
            best_Lp, min_ex = min(curve, key=lambda x: x[1])
            rem_frac = min_ex / same_ex

            # Delete-one-seed jackknife: (a) re-minimized over valid_cands per fold, (b) fixed best_Lp
            jk_min_remin, jk_frac_remin, jk_best_lps = [], [], []
            jk_min_fixed, jk_frac_fixed, jk_same = [], [], []
            for k in range(10):
                mk = np.ones(10, dtype=bool)
                mk[k] = False
                s_k = compute_excess(WA, within_cache[armB][L], B_mats[L], mk)
                jk_same.append(s_k)
                c_k = [(Lp, compute_excess(WA, within_cache[armB][Lp], B_mats[Lp], mk)) for Lp in valid_cands]
                lp_k, min_k = min(c_k, key=lambda x: x[1])
                jk_min_remin.append(min_k)
                jk_frac_remin.append(min_k / s_k)
                jk_best_lps.append(lp_k)

                min_f = compute_excess(WA, within_cache[armB][best_Lp], B_mats[best_Lp], mk)
                jk_min_fixed.append(min_f)
                jk_frac_fixed.append(min_f / s_k)

            print(f"  L={L:.2f} (n_L'={len(valid_cands)}, range [{min(valid_cands):.2f},{max(valid_cands):.2f}]): "
                  f"same={same_ex:.5f}+/-{jse(jk_same):.5f}  "
                  f"min={min_ex:.5f}+/-{jse(jk_min_remin):.5f} (fixed:{jse(jk_min_fixed):.5f})  "
                  f"best_L'={best_Lp:.2f} (shift={best_Lp - L:+.2f}, jk_L's={sorted(set(jk_best_lps))})  "
                  f"rem={rem_frac:.4f}+/-{jse(jk_frac_remin):.4f} (fixed:{jse(jk_frac_fixed):.4f})")
