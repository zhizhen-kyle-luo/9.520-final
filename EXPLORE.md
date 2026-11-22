# Patterns found on seeds 0 to 4, to be checked on seeds 5 to 9

Written and committed before any script opened a file of seeds 5 to 9 for these signals (see `ANALYSIS_PLAN.md`).
Each pattern is one number per run and a direction. It is called replicated only if all 5 held out seeds agree.
The scripts are in `local/analysis/` (not tracked). The first 12 characters of their sha1 are listed so the check
can be shown to use the same code.

The split point of test 2 landed at the first tested loss (2.68 for SGD against Adam, 2.64 for the Muon pairs).
The plan's criteria for causes 1 and 2 compare against that split point, so they are reported as written but carry
little weight. The descriptive patterns below were chosen after looking at seeds 0 to 4.

## 1. Learning order (the pattern we expect to matter)

Number per run: mean JS in nats between the run's predictions on the 16 validation windows and the three letter
model of the training text, over grid losses 2.30 to 1.80 with a matched save within 0.01.

Direction: Muon lower than Adam of the same seed, and Muon lower than SGD of the same seed.

Seeds 0 to 4: SGD .1017 .1011 .1020 .1009 .1021. Adam .1033 .1029 .1036 .1025 .1023. Muon .0815 .0786 .0791 .0800 .0782.

Second number, same rule: the training loss at which a run becomes closer to the three letter model than to the
two letter model. Direction: Muon higher. Seeds 0 to 4 means: SGD 2.073, Adam 2.074, Muon 2.191.

Plan criterion as written: mean JS to the two letter model over the 0.2 nats below the split point. Direction:
Muon higher than Adam and than SGD. SGD against Adam has no consistent sign on seeds 0 to 4, so none is predicted.

Script: `local/analysis/order/order.py` (491d18278ec4), functions `pattern`, `crossover`, `plan_criterion`.
Cache built by `local/analysis/order/cache.py` (ec87f5bdb649).

## 2. Stability

Number per run: sum of dHd over sum of minus gd, over curvature readings with training loss between 1.3 and 2.5.

Direction: Muon lower than SGD, SGD lower than Adam, all below 2. The SGD against Adam part is weak (seed 1: 1.171
against 1.229).

Seeds 0 to 4: SGD 1.167 1.171 1.130 1.206 1.279. Adam 1.565 1.229 1.475 1.260 1.361. Muon 0.504 0.480 0.471 0.496 0.448.

Plan criterion as written: all 5 seeds are "after" for all three pairs. Expected on seeds 5 to 9: "after" for all.
By the plan this reads "stability not involved".

Script: `local/analysis/stability/stability.py` (7df5aa0d5ee8), functions `confirm_numbers`, `criterion`.

## 3. Update spectrum

Number per run: effective rank (exponential of the entropy of the singular values divided by their sum) of each
hidden matrix's change since the start, mean over the 36 matrices, then mean over matched grid losses 2.50 to 1.26.

Direction: Muon higher than Adam, Adam higher than SGD, within each seed.

Seeds 0 to 4: SGD 130.5 127.1 128.2 128.1 97.0. Adam 157.7 161.8 156.3 159.9 161.7. Muon 301.1 298.4 300.3 298.9 299.4.

Negative pattern, also to be checked: the Muon minus Adam gap in this number stays between 120 and 150 at losses
2.6, 2.5, 2.2, 1.8 and 1.28, with no peak near 2.2. It does not follow the excess JS curve.

Script: `local/analysis/spectrum/analyze.py` (b96caddc2a4b), function `run_number`, with
`local/analysis/spectrum/extract.py` (e80b3f2108f5) and `lib.py` (9980b66fd6ce).

## 4. Slow embeddings

Fixed by the plan on seeds 0 to 5, so it has no held out check. Result: excess against Adam falls from 0.0214 to
0.0179, a drop of 16% (jackknife standard error 0.0002). The embeddings of the arm moved about 2.5 times further.
The drop is below the half the plan requires, so slow embeddings are not the main cause.

## What these patterns do and do not show

Patterns 2 and 3 describe how Muon differs from the other two. On seeds 0 to 4 neither follows the shape of the
excess JS curve, so replication would confirm a description and not a cause. Pattern 1 is the only one that lines
up with where the predictions differ.
