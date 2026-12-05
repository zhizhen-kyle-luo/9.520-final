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

# Check on seeds 5 to 9

Run after the commit above, with the scripts at the listed hashes. Outputs are in `local/analysis/*/` as
`order_seeds5-9.out`, `confirm_seeds5-9.out`.

| Pattern | Seeds 5 to 9 | Verdict |
|---|---|---|
| 1. JS to the three letter model, Muon lower than Adam | differences -.0250 -.0221 -.0270 -.0265 -.0197 | replicated, 5 of 5 |
| 1. Same, Muon lower than SGD | -.0234 -.0212 -.0253 -.0248 -.0185 | replicated, 5 of 5 |
| 1. Second number, Muon leaves the two letter model at a higher loss | Muon 2.190 to 2.200, Adam 2.064 to 2.078, SGD 2.068 to 2.089 | replicated, 5 of 5 |
| 1. Plan criterion, Muon further from the two letter model at the plateau | +.0126 +.0134 +.0141 +.0131 +.0135 against Adam | replicated, 5 of 5 |
| 2. Step ratio, Muon lowest and all below 2 | Muon .477 .451 .440 .439 .447, SGD 1.126 1.246 1.124 1.514 1.223, Adam 1.257 1.258 1.495 1.357 1.290 | replicated, 5 of 5 |
| 2. Step ratio, SGD lower than Adam | fails in seed 8 (1.514 against 1.357) | not replicated, 4 of 5 |
| 2. Plan criterion | "after" in 5 of 5 seeds for all three pairs | by the plan, stability is not involved |
| 3. Effective rank of the change, Muon above Adam above SGD | Muon 299.6 296.4 299.8 297.5 301.6, Adam 161.3 160.9 159.4 158.8 158.7, SGD 128.6 108.6 123.8 92.4 129.0 | replicated, 5 of 5 |
| 3. Muon minus Adam rank gap has no peak near loss 2.2 | means 120, 125, 130, 149, 130 at losses 2.6, 2.5, 2.2, 1.8, 1.28 | holds. Single seeds fall slightly outside the stated band of 120 to 150 (114.6 to 151.4) |

The SGD against Adam ordering of the step ratio was marked weak before the check and did not replicate. Nothing is
claimed from it.

## 5. Character types (added before its held out check)

Written and committed before any script read these numbers for seeds 5 to 9. The cache of seeds 5 to 9 was built
earlier for pattern 1. A figure made then for seeds 5 to 9 (`fig2_splits_seeds5-9.png`) draws the curves behind
(i) to (iv). It was not opened before this commit.

Patterns (i) to (iv) share one number per seed. It is Muon's loss minus Adam's loss of the same seed on one group
of the 4,096 validation characters, as a mean over the grid losses of a window where both runs have a matched save
within 0.01. Below zero means Muon is better on that group. The groups and windows were fixed on seeds 0 to 4.

| Pattern | Group of validation characters | Window | Direction | Seeds 0 to 4 |
|---|---|---|---|---|
| (i) | third where the 4 letter model beats the 2 letter model most (1,366) | 2.30 to 1.60 | below 0, Muon better | -.1141 -.1293 -.1072 -.1084 -.0967 |
| (ii) | third where longer context helps least (1,365) | 2.30 to 1.60 | above 0, Muon worse | +.1042 +.1145 +.1190 +.1119 +.1230 |
| (iii) | last context character is a capital (445) | 2.30 to 2.20 | above 0, Muon worse | +.2947 +.2637 +.1849 +.2565 +.2041 |
| (iv) | next character is a newline or punctuation (409) | 2.30 to 1.60 | above 0, Muon worse | +.2351 +.2253 +.2426 +.2057 +.2562 |

(v) Number per seed: at loss 2.2, the share of the Adam against Muon excess JS carried by the top third of
characters minus the share carried by the bottom third. Characters are ranked by the JS between the 4 letter and
the 2 letter model. Excess JS needs pairs of different seeds, so the number of seed k uses every pair that contains
seed k, with the other seeds taken from the same group of 5. The 5 numbers of a group therefore share runs and are
not independent. This makes (v) a weaker check than (i) to (iv).

Direction: above 0. Seeds 0 to 4: +.3397 +.3251 +.3217 +.3400 +.3171. Pooled shares are 50% for the top third and
18% for the bottom third. SGD against Adam gives a similar number on seeds 0 to 4 (+.2915), so (v) says where
optimizers disagree and is not special to Muon.

Script: `local/analysis/order/tokens.py` (76f2725e59b4), functions `loss_gap` and `share_gap`. It reads only the
cache built by `local/analysis/order/cache.py` (ec87f5bdb649).

### Check on seeds 5 to 9

Run after the commit above with `tokens.py` unchanged (76f2725e59b4). Output is in
`local/analysis/order/tokens_seeds5-9.out`.

| Pattern | Seeds 5 to 9 | Verdict |
|---|---|---|
| (i) Muon better where the 4 letter model beats the 2 letter model most | -.1030 -.1086 -.1129 -.0927 -.1092 | replicated, 5 of 5 |
| (ii) Muon worse where longer context helps least | +.1101 +.1048 +.1123 +.0947 +.1168 | replicated, 5 of 5 |
| (iii) Muon worse after a capital, loss 2.30 to 2.20 | +.2620 +.1975 +.1597 +.3126 +.2962 | replicated, 5 of 5 |
| (iv) Muon worse when the next character is a newline or punctuation | +.2125 +.2486 +.2304 +.2517 +.2572 | replicated, 5 of 5 |
| (v) Top third carries more of the excess JS than the bottom third | +.3301 +.3285 +.2999 +.3235 +.3176 | replicated, 5 of 5. The 5 numbers share runs |

The sizes match seeds 0 to 4. Means on seeds 0 to 4 and then 5 to 9 are -.111 and -.105 for (i), +.115 and +.108
for (ii), +.241 and +.246 for (iii), +.233 and +.240 for (iv), +.329 and +.320 for (v).

No claim is attached to the following. SGD minus Adam on seeds 5 to 9 is near zero for (i) and (ii) with mixed
signs, negative in 4 of 5 for (iii), and positive in 5 of 5 for (iv) with mean +.086. The Muon arms at half rate,
with embeddings at 3 times the rate, and at momentum 0.9 show the same signs as plain Muon for (i) to (iv) in all
of seeds 0 to 5 (`tokens_seeds0-5.out`). The half rate arm is smaller in size for (i), about -.07 against -.11.

# Muon at a tenth of its hidden rate (written before the run, 2026-11-24)

Arm `muonslow`: Muon with the hidden matrix rate at 0.003 (a tenth of the pick), its AdamW part unchanged at 0.0003,
seeds 0 to 9, compared with the existing main runs at matched training loss (`compare()` of `plot_results.py`, pairs of
different seeds, jackknife over seeds). Design and reviews: `local/analysis/r4/`.

Numbers, each over loss 2.30 to 1.80 and also in the bands 2.60 to 2.40, 2.30 to 2.12, 2.10 to 1.80, 1.80 to 1.50:
1. R = excess(arm, Adam) / excess(Muon, Adam), and the same against SGD. Excess behaves like a squared distance, so
   the share of the distance that remains, the square root of R, is reported next to it.
2. Q = excess(arm, Adam) / excess(SGD, Adam). It is about 4 for plain Muon.
3. Steps to each loss, arm over plain Muon, and embedding movement since the start (`save_moved`), arm over plain Muon
   and over Adam, at loss 2.2 and 1.3. The embedding lag is measured, not assumed.
4. Weight norms of the hidden matrices, arm over plain Muon.
5. The three n-gram markers of items 14 to 16: closest approach to the unigram model in the first 20 steps, distance to
   the bigram model at the plateau, JS to the trigram model at loss 2.0.
6. Singular values of the momentum buffer and of the applied update at every save (new in this arm).

Prediction: R between 0.35 and 0.7 (from 0.814 at half rate, extended to a tenth); Q between 1.4 and 2.8.
Readings, fixed now:
- R at or above 0.5: most of the gap remains at a tenth of the rate. Muon stays the odd one out.
- R below 0.5: most of the gap goes away at a tenth of the rate. The headline must say the Muon gap depends strongly
  on its rate, and every claim is scoped to the tuned rate.
- Q at or below 1: at a tenth of the rate Muon is no further from Adam than SGD is. The headline becomes "the Muon
  gap is mainly a rate effect".
- In every case R is the joint effect of the lower rate, 2 to 3 times more steps and a smaller embedding lag. The
  arm cannot split them, so no sentence says a share of the gap "is set by the rate". No outcome supports a stability
  claim.
- Marker 5: if the arm shows a unigram stage like SGD and Adam, the "no unigram stage" result is about step size,
  not about orthogonalization, and the preconditioner interpretation is dropped.

# Muon without flattening (written before the run, 2026-11-24)

Arm `muonns0`: the same Muon (momentum 0.95, per matrix normalization, Q K V split, shape factor, AdamW part at
0.0003) with zero Newton Schulz steps, so each update is the momentum normalized per matrix and its singular values
are not flattened. Its rate is the fastest to training loss 1.5 on seed 100 from 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, then
seeds 0 to 9. Question: is the flattening of singular values what makes Muon a different predictor?

Numbers, with the same script, loss bands and units as the slow arm:
- E = excess(Adam, Muon), the gap the arm is measured against.
- A = excess(arm, Muon): how far the arm is from Muon.
- Qn = excess(arm, Adam) / excess(SGD, Adam): how far the arm is from Adam, in units of the SGD and Adam gap.
- Steps to each loss, arm over plain Muon and over the slow arm, and the embedding movement, as for the slow arm.
- The three n-gram markers and the buffer and update spectra, as for the slow arm.

Readings, fixed now:
- Qn at or below 1.5 and A at or above 0.75 E: without flattening Muon predicts like SGD and Adam. The flattening is
  what makes Muon different, directly or through the speed it gives.
- Qn at or above 3 (plain Muon is about 4): Muon stays different without flattening. Its difference comes from the
  rest of the recipe (per matrix normalization, momentum 0.95, the split with Adam).
- Anything between: partial. Report A, Qn and the markers, with no causal sentence.
- Speed: if the arm needs about as many steps as the slow arm, the two arms differ mainly in flattening at similar
  speed, and their difference is read directly. If the arm is much slower than the slow arm, say "flattening,
  directly or through speed".
- If no rate reaches loss 1.5 within the sweep budget, the arm is reported as "does not train in this budget" and
  nothing else is read from it.
- If the arm shows a unigram stage and plain Muon does not, the "no unigram stage" result comes from flattening.

# Muon without flattening at longer steps (written before the run, 2026-12-04)

Why: the `muonns0` arm ran at rate 0.03, like plain Muon. But its update has Frobenius norm 1 per matrix and plain
Muon's about sqrt(384), so its steps were about 20 times shorter. That arm therefore changed flattening and step
length together, and "the unigram stage returns without flattening" could be step length alone.

Run (`ns0_long.py`): the same arm at rates 0.1, 0.2, 0.4, 0.6 and 1.0, seeds 0 to 4, 100 steps, predictions saved at
steps 0 to 20 and every 5 to 100. Rate 0.6 matches plain Muon's Frobenius step length (0.03 x sqrt(384)); the others
bracket it. Nothing else changes.

Already known when this was written: the rate sweep on seed 100 logged the loss only. At rates 0.3 and 1.0 the arm
was at loss 3.38 and 3.40 after 10 steps and still above 3.2 after 70, where plain Muon was at 2.65 after 10. So
longer steps without flattening were not faster. No predictions were saved, so the unigram stage was not measured.

Numbers, per rate, mean over the 5 seeds:
- U = closest approach to the unigram model in steps 0 to 20 (JS, as for the other arms: plain Muon 0.095, Adam
  0.008, SGD 0.016, the arm at 0.03: 0.009).
- O = overlap of the unigram and bigram steps from `local/analysis/staircase/coef.py` (plain Muon 0.185, SGD 0.010,
  Adam -0.003).
- Loss after steps 1, 10 and 20, against plain Muon's 3.36 after step 1.

Readings, fixed now:
- U below 0.03 and O below 0.1 at every rate from 0.2 to 1.0: step length does not remove the unigram stage.
  Flattening does.
- U at or above 0.08 at the rate whose loss after step 1 is nearest plain Muon's: step length alone removes the
  stage. The flattening claim is withdrawn.
- U rising with the rate but below 0.08: partial. Report the numbers, no causal sentence.
- A rate whose loss is above 4.0 after step 20 or not finite is reported as unstable and not read.

Guess: 85% the first reading, 10% partial, 5% the second.

Result (2026-12-04, job 31682646, 25 runs, `local/analysis/staircase/ns0.out`). Mean over 5 seeds:

| rate | U (lowest, highest seed) | O | loss after step 1, 10, 20, 100 |
|---|---|---|---|
| 0.1 | 0.0045 (0.0031, 0.0055) | -0.026 | 3.63, 3.36, 3.33, 3.07 |
| 0.2 | 0.0060 (0.0044, 0.0100) | -0.038 | 3.64, 3.38, 3.33, 3.06 |
| 0.4 | 0.0097 (0.0056, 0.0174) | -0.043 | 3.66, 3.40, 3.33, 3.08 |
| 0.6 | 0.0060 (0.0035, 0.0073) | -0.045 | 3.67, 3.37, 3.32, 3.13 |
| 1.0 | 0.0070 (0.0053, 0.0084) | -0.053 | 3.74, 3.38, 3.33, 3.17 |

Reading: the first one. U is below 0.03 and O below 0.1 at every rate, in every seed (highest U 0.0174). No rate is
unstable. At rate 0.6, where the update has plain Muon's Frobenius length, the arm passes within 0.006 of the unigram
model, where plain Muon stays 0.095 away. Step length alone does not remove the unigram stage.

What this does not show: the arm is far slower in loss at every rate (3.06 to 3.17 after 100 steps, plain Muon 2.65
after 10), and no rate brings its loss after step 1 (3.63 to 3.74) near plain Muon's 3.36. So flattening is separated
from step length but not from training speed. The runs stop at step 100, so nothing is known past loss 3.0.

Correction: sqrt(384) is the norm of a fully flattened update. Plain Muon with 5 Newton Schulz steps falls short of it, so rate 0.6 is an upper bound on the matching rate, and the rates 0.1 to 1.0 bracket the true one. The reading does not change.

# Muon with 1 to 4 flattening steps (written before the run, 2026-12-04)

Why: flattening has only been tested all or nothing (0 or 5 Newton Schulz steps). With 0 steps the unigram stage is
there at every step length (section above); with 5 it is gone. If the stage fades gradually as steps are added, that
ties it to the amount of flattening more firmly than one on/off contrast.

Run (`ns_dose.py`): Muon at rate 0.03 with 1, 2, 3 and 4 Newton Schulz steps, seeds 0 to 4, 100 steps, predictions
saved at steps 0 to 20 and every 5 to 100. Nothing else changes. Compared with 0 steps (rate 0.03, 10 seeds, and the
long step runs) and 5 steps (plain Muon, 10 seeds).

Numbers, per step count, mean over 5 seeds with lowest and highest seed:
- U = closest approach to the unigram model in steps 0 to 20 (0 steps: 0.0085; 5 steps: 0.095).
- B = bigram coefficient after step 1 from `coef.py` (0 steps at long rates: -0.04 to -0.06; 5 steps: 0.26).
- F = how flat the first update is: stable rank of the update at step 1, averaged over hidden matrices, from the
  saved spectra. Loss after steps 1, 10, 20 as the speed reading.

Readings, fixed now:
- Graded: U and B both rise with the step count without a reversal larger than the seed range, and at least one of
  1 to 4 steps sits strictly between the 0 and 5 step values with no seed overlap on either side. Then the stage
  fades with the amount of flattening.
- Switch: U at 1 step is already at or above 0.08. Then any flattening removes the stage, and "amount" is not shown.
- No pattern: a reversal larger than the seed range. Report the numbers, no sentence about amount.
- In every case speed also rises with the step count, so this run cannot separate flattening from speed. It can
  only show whether the stage tracks the dose.
- A run with loss above 4.0 after step 20 or not finite is unstable and not read.

Guess: one Newton Schulz step multiplies small singular values by about 3.4, so even 1 step flattens a lot.
U about 0.02 to 0.04 at 1 step, 0.05 to 0.07 at 2, 0.08 or more at 3 and 4. Graded 55%, switch 35%, no pattern 10%.

Changes after a design review (GPT, before the run), which replace the readings above where they differ:
- The step count also changes the update length, and the long step result rules out length alone only at 0 steps.
  Matching the length per matrix needs a change to `train.py`, so each step count is instead run at rates 0.01, 0.03
  and 0.1 (60 runs). A reading counts only if it holds at all 3 rates.
- All comparisons use seeds 0 to 4, including the 0 step arm at 0.03 and plain Muon.
- Switch is checked first: mean U at 1 step at or above 0.08 at rate 0.03.
- Graded, if not Switch: mean U and mean B are both ordered 1 < 2 < 3 < 4 at each rate, and a sign test over the 15
  seed and rate pairs of U(4) minus U(1) is positive in at least 13. Anything else is inconclusive.
- Also reported: update norm and stable rank at step 1, the overlap from `coef.py`, losses, and any unstable run.
- Not licensed in any outcome: flattening as a cause separate from speed. Switch means 1 step is enough for the
  threshold, not that any flattening is.

# Flat Muon slowed to the speed of the arm without flattening (written before the run, 2026-12-04)

Design from a full reading of the project documents and prior work, then a GPT review. A one step replay was
considered and rejected by the review (one update at the start does not speak to the stage or the later gap).
Sources cited below by short names: ARMS = local/analysis/r4/arms/arms.out, RF = local/paper/src/results_full.tex,
PK = local/paper/PARKED.md, LOG = run logs.


Question. When a flat arm needs as many steps as the raw arm, does it still miss the unigram stage and still differ from Adam between loss 2.30 and 1.80?

Intervention. No change to `train.py`. A launch script that calls `cached_run(..., 'muon', lr, seed, 8000, adam_lr=0.0003, sharp=True, keep_weights=True)` with a hidden rate far below 0.003.
- Pilot on seed 100: rates 0.0003, 0.0005, 0.001, 0.002, sweep mode (`save_logp=False, stop_at=1.4`), 4,000 steps at most.
- Pick, fixed now: the rate whose steps to loss 1.5 are nearest 730, the raw arm's number on seed 100 (LOG. Muon needs 180, the slow arm's rate 340, Adam 660, PK:39-45). Accept if its steps to 2.2 and 1.8 are within 25% of the raw arm's. If none is, run the nearest and report "speed not matched".
- Then seeds 0 to 9 at the picked rate, with all the usual saves.

Measured, with `arms.py` unchanged. Excess to Adam over the SGD and Adam excess (Q), excess to the raw arm over Adam's excess to Muon, both over loss 2.30 to 1.80 and the four bands. U, a_2 after step 1, the overlap. Steps to each loss and token embedding movement, to confirm the match.

Cost. Pilot 4 runs of at most 260 s, 17 minutes. Main: 10 runs of 320 to 440 s if as long as the raw arm, 55 to 75 minutes. About 1.5 GPU hours.

Confounds. Removes: step count, and with it data seen, and the lag of the Adam part (to be confirmed by `save_moved`). The slow arm changed hidden rate, step count and embedding lag together (RF:125); C3 fixes the last two against the raw arm. Leaves: the hidden rate itself. In the flat family rate and speed are one knob. The hidden matrices move very little per step, so the Adam part does more of the early work. Step length is not matched and cannot be, since two updates equal in shape and length are the same update.

Predictions.
- Q. Each halving so far kept about 0.81 of the excess (ARMS:2,9: 0.814 at half, 0.522 at a tenth). Carried to a rate near 0.0005 that gives 0.29 of Muon's excess, Q about 1.1 (plain Muon 3.74, raw arm 0.23, ARMS:24,36). Q at or above 0.75: 50%. Q at or below 0.4: 20%. Between: 30%.
- U. 0.095, 0.082, 0.054 at rates 0.03, 0.015, 0.003. Carried on, about 0.02. U below 0.03: 55%. U at or above 0.05: 15%. Between: 30%.

Decision rules, fixed now.
- Q at or above 0.75 and excess to the raw arm at or above 0.25 of Adam's excess to Muon: at the raw arm's speed a flat arm still predicts differently. Shape matters apart from speed and data seen.
- Q at or below 0.4: at matched speed the later gap is gone. The paper says the gap goes with Muon's speed, and flattening is how Muon gets that speed.
- Between: partial, numbers only.
- U below 0.03: the unigram stage returns in a flat arm once it is slow. Then "no unigram stage" is a property of flat and fast together. U at or above 0.05: the stage stays away at matched speed. U between: partial.
- Q at or above 0.75 but excess to the raw arm below 0.25 of Adam's excess to Muon: partial.
- If speed is not matched within 25%, only "partial" can be read.

Paper sentence. First rule: "Slowed to the step count of the arm without Newton Schulz steps, Muon still has an excess to Adam of Q times the SGD and Adam excess." Second: "Slowed to that step count, Muon's excess to Adam falls to Q, so we attribute the gap to speed and not to flattening alone."

What could go wrong. No rate in the grid matches. At very low hidden rates the run may behave like training the embeddings and output layer alone. A fast Muon run thinned the matched targets in the pilot (0.009 to 0.011 nats per step near loss 2.2 at rate 0.01, `local/review/round3_launch/SUMMARY.md`:5). A slow arm is the easy case for matching. One more arm of numbers to verify.


Changes after the GPT review, fixed before the run:
- The step match is checked on the analysis seeds across loss 2.30 to 1.80, not only on the pilot seed. If it
  fails there, only "partial" can be read.
- Early loss per step (steps 1 to 20) is compared with the arm without flattening before U is interpreted.
- Paired seed uncertainty is reported, and how far the Adam trained parameters moved.
- Not licensed: a high Q challenges an explanation by step count alone, not every effect of rate. A low Q does
  not prove that speed carries the gap. In between establishes neither.
- Script: `slow_flat.py`. The arm without flattening is called the raw arm above.

# Flat against raw at the same step and loss, from saved runs (2026-12-04)

No new run. The tenth rate Muon arm (flat, slow) and the arm without Newton Schulz steps (raw) have the same mean
training loss after 3 steps (3.38 and 3.37). Prediction and rule were written in the round 5 design before the
bigram weights of either arm had been computed: D3 = bigram weight of the slow flat arm minus the raw arm at step 3,
predicted +0.15 (range 0.08 to 0.25); "shape" if D3 is at or above 0.08 in the mean, above 0 in at least 9 of 10
seeds, and of the same sign at each arm's save nearest loss 3.30.

Result (`local/analysis/staircase/first_steps.out`, 10 seeds): D3 = +0.151 (seeds +0.134 to +0.182), above 0 in 10 of
10. Bigram weight 0.205 against 0.053. At the save nearest loss 3.30 the difference is +0.204 (+0.149 to +0.233), 10
of 10. Reading: shape. A flat update carries bigram weight at the step count and loss of a raw one.

Limits: the loss match at step 3 holds in the mean only (paired difference -0.064 to +0.050) and is a crossing of
two curves, not a control. At the same loss the slow flat arm has less unigram weight (0.72 against 0.84), so the
loss is split differently. At loss 3.30 the steps differ (3.7 against 8.8). Momentum history differs.

Pilot (seed 100, job 31696127, loss logged every 100 steps). First logged step at or below loss 2.2, 1.8, 1.5:
raw arm 300, 500, 800. Rate 0.0003: 500, 900, 1200. Rate 0.0005: 400, 600, 900. Rate 0.001: 300, 400, 600.
Rate 0.002: 200, 300, not reached by its stop.

Pick by the fixed rule (nearest at loss 1.5): 0.0005. The 25% check cannot be resolved at 100 step logging: 0.0005
is 33% over at loss 2.2 and 20% over at 1.8, 0.001 is equal at 2.2 and 20% under at 1.8. Added before any main run:
both 0.0005 and 0.001 are run on seeds 0 to 9, so the raw arm's step count is bracketed over loss 2.30 to 1.80. The
rule's pick 0.0005 is the main reading. The step match is then checked on the 10 seeds with the fine saves, per
rate. A rate outside 25% there is read as "partial" only. If the two rates give different readings, the result is
"partial".

# Result of the flattening dose run (2026-12-04, job 31688690, 60 runs, `local/analysis/staircase/ns_dose_read.out`)

Reading by the fixed rules: inconclusive. Not Switch (mean U at 1 step, rate 0.03, is 0.0385, below 0.08). Not Graded:
U and B are not strictly ordered 1 < 2 < 3 < 4 at any rate, because 4 steps does not exceed 3. The sign test alone
passes (U at 4 steps above U at 1 step in 15 of 15 seed and rate pairs). No run is unstable.

Mean U over 5 seeds, for 1, 2, 3, 4 steps: rate 0.01: 0.040, 0.064, 0.081, 0.068. Rate 0.03: 0.039, 0.073, 0.097,
0.092. Rate 0.1: 0.017, 0.067, 0.087, 0.092. Mean B at rate 0.03: 0.067, 0.142, 0.271, 0.224. Reference on the same
seeds: 0 steps at 0.03 U 0.0087, B -0.003; 5 steps at 0.03 U 0.097, B 0.269.

What the numbers show without a rule behind it: U and B rise from 1 to 3 steps at every rate and then level off,
with 3 steps already at plain Muon's values. The break in order is 3 against 4 steps and lies inside the seed range.
The guess was right at 1, 3 and 4 steps and low at 2. Neither named outcome occurred.

Not shown: step count, speed and update length move together here. The update norm and stable rank at step 1 were
not computed.

# Result of the slowed flat Muon arm (2026-12-04, jobs 31697002 and 31697003, `local/analysis/r4/arms/slowflat.out`)

Reading by the fixed rules: partial for Q and partial for U. Rate 0.0005 (the rule's pick) fails the speed check on
the 10 seeds (1.20 to 1.27 times the raw arm's steps over loss 2.30 to 1.80, limit 1.25), so only "partial" can be
read from it. Rate 0.001 passes (0.81 to 0.90).

Numbers, 10 seeds, loss 2.30 to 1.80, for rates 0.0005 and 0.001:
- Q (excess to Adam over the SGD and Adam excess): 2.624 +- 0.152 and 2.172 +- 0.137. Plain Muon 3.74, tenth rate
  1.95, raw arm 0.23.
- Excess to the raw arm over Adam's excess to Muon: 0.755 +- 0.014 and 0.625 +- 0.011, positive in 10 of 10 seeds.
- U: 0.0259 (seeds 0.0189 to 0.0298) and 0.0336 (0.0250 to 0.0396). Plain Muon 0.095, tenth rate 0.054, raw 0.0085.
- Bigram weight after step 1: 0.015 and 0.029 (unigram weight 0.13 and 0.17). Overlap 0.093 and 0.109.
- Trigram JS at loss 2.0: 0.099 and 0.093, at Adam's level (0.096), not plain Muon's (0.064).
- Token embedding moved, relative to Adam at loss 2.2: 1.35 and 1.08.

Predictions: the most likely buckets held (Q at or above 0.75; U below 0.03 at 0.0005). The point guess for Q (1.1)
was far off: Q does not keep falling with the rate, it rises again below the tenth rate (1.95, 2.17, 2.62).

What the numbers show without a rule behind it: at about the raw arm's step count, a flat arm still differs from
Adam by more than twice the SGD and Adam excess, where the raw arm differs by 0.23 of it. Its closest approach to
the unigram model is 3 to 4 times nearer than plain Muon's, and 3 to 4 times further than the raw arm's.

Against: these slow arms are as far from plain Muon as Adam is (1.28 and 1.08 of Adam's excess to Muon), and their
trigram distance is Adam's. So their gap to Adam is not plain Muon's gap made smaller. At these rates the hidden
matrices move little and the Adam trained parameters move more than in Adam, the risk named before the run. Not
licensed: a high Q challenges an explanation by step count alone, not every effect of rate.
