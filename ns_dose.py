"""muon with 1 to 4 newton-schulz steps at a third of, at, and 3 times muon's picked rate, 100 steps, predictions
saved at steps 0 to 20. the 3 rates bracket the change of step length that comes with the step count
0 and 5 steps exist already. tests whether the unigram stage fades gradually as the update is flattened more
run: python ns_dose.py runs_v3"""
import train as T
for seed in range(5):
    for lr in [0.03, 0.01, 0.1]:
        for ns in [1, 2, 3, 4]:
            T.cached_run(f'{T.OUT}/muonns{ns}dose_lr{lr}_seed{seed}', 'muon', lr, seed, 100, adam_lr=0.0003, ns_steps=ns)
            print('done', ns, lr, seed, flush=True)
