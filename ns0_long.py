"""muon without newton-schulz steps at rates up to plain muon's step length, first 100 steps only. the muonns0 arm ran
at 0.03, where its update is about sqrt(384) times shorter than plain muon's, so it could not tell flattening from
step length. readings fixed in EXPLORE.md before the run
run: sbatch job.sh ns0_long.py runs_v3"""
import train as T
for seed in range(5):
    for lr in [0.1, 0.2, 0.4, 0.6, 1.0]:
        T.cached_run(f'{T.OUT}/muonns0long_lr{lr}_seed{seed}', 'muon', lr, seed, 100, adam_lr=0.0003, ns_steps=0)
        print('done', lr, seed, flush=True)
