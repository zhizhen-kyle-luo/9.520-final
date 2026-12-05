"""muon with flattening, slowed to the step count of the arm without flattening, to separate flattening from speed
pilot (python slow_flat.py runs_v3): seed 100, loss only, 4 hidden rates below the tenth rate arm's 0.003
main (python slow_flat.py runs_v3 <rate>): seeds 0 to 9 at the rate picked from the pilot by the rule in EXPLORE.md"""
import sys, train as T
if len(sys.argv) > 2:
    for seed in range(10):
        T.cached_run(f'{T.OUT}/muonslowflat_lr{sys.argv[2]}_seed{seed}', 'muon', float(sys.argv[2]), seed, 8000, adam_lr=0.0003, sharp=True, keep_weights=True)
        print('done', seed, flush=True)
else:
    for lr in [0.0003, 0.0005, 0.001, 0.002]:
        T.cached_run(f'{T.OUT}/slowflatpilot_lr{lr}', 'muon', lr, 100, 4000, adam_lr=0.0003, save_logp=False, stop_at=1.4)
        print('done', lr, flush=True)
