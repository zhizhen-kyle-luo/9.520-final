# per run: the json fields the audit needs, plus the loss of every save on the 16 val and 4 train windows from the saved log probs
import json, pickle, numpy as np, torch, gc
from lib import *
ew = torch.load(f'{ROOT}/eval_windows.pt', weights_only=False)
Y = torch.cat([ew['YE'], ew['YT']]).long()
C = {}
for arm, (_, seeds) in ARMS.items():
    for s in seeds:
        L = json.load(open(path(arm, s) + '.json'))
        c = {k: np.array(L[k]) for k in ['save_step', 'save_train', 'save_val', 'grid_save', 'step', 'train', 'val']}
        c['diverged'] = L['diverged']; c['batch_loss'] = np.array(L['batch_loss'], dtype=np.float32)
        c['moved'] = L['save_moved']
        lp = logp(arm, s); nll = []; norm = []
        for i in range(len(lp)):
            x = lp[i].float()
            norm.append((x.exp().sum(-1) - 1).abs().max().item())
            x = x.log_softmax(-1); nll.append(-x.gather(-1, Y[..., None])[..., 0].mean(1).numpy())
        c['win_nll'] = np.array(nll)   # saves x 20 windows
        c['norm_err'] = np.array(norm); c['shape'] = tuple(lp.shape)
        C[arm, s] = c; del lp, L; gc.collect()
        print(arm, s, c['shape'], 'max |sum p - 1|', c['norm_err'].max(), flush=True)
pickle.dump(C, open(f'{HERE}/cache.pkl', 'wb'))
