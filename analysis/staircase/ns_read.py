"""ns0.py, ns_dose_read.py, phase.py and phase_fig.py read the 100 step runs through ns0long_read.npz and
nsdose_read.npz, which were made on the cluster by a script that was not kept. this rebuilds both from the run files
of ns0_long.py and ns_dose.py: per run, the per character loss on the 16 validation windows and the mean js to the
unigram model at every save, computed as read_raw in ns_dose_read.py does for the 0 step arm
run after order/cache.py: python analysis/staircase/ns_read.py"""
import sys, os, json, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '../r3_order'))
from lib import *
RUNS = os.path.join(ROOT, os.environ.get('RUNS', 'runs_v3'))
UNI_LOG = torch.tensor(NGP[0, :NV]).log().float()

def read(name):
    log = json.load(open(f'{RUNS}/{name}.json'))
    lp = torch.load(f'{RUNS}/{name}_logprobs.pt', weights_only=True)[:, :16].flatten(1, 2).float().log_softmax(-1)
    m = torch.logaddexp(lp, UNI_LOG) - np.log(2)
    js = (0.5 * ((lp.exp() * (lp - m)).sum(-1) + (UNI_LOG.exp() * (UNI_LOG - m)).sum(-1))).mean(-1)
    return {f'{name}/loss': -lp[:, torch.arange(NV), torch.tensor(yv)].numpy().astype(np.float16), f'{name}/js': js.numpy(),
            f'{name}/save_step': np.array(log['save_step']), f'{name}/save_train': np.array(log['save_train'])}

long = {}
for lr in [0.1, 0.2, 0.4, 0.6, 1.0]:
    for seed in range(5): long.update(read(f'muonns0long_lr{lr}_seed{seed}'))
np.savez(f'{HERE}/ns0long_read.npz', **long)
dose = {}
for ns in [1, 2, 3, 4]:
    for lr in [0.01, 0.03, 0.1]:
        for seed in range(5): dose.update(read(f'muonns{ns}dose_lr{lr}_seed{seed}'))
np.savez(f'{HERE}/nsdose_read.npz', **dose)
