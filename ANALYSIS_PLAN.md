# Analysis plan

Written before the scale run. The git history shows the date. Anything decided after seeing the data is marked as such in the paper.

## Setting

nanoGPT Shakespeare character model (see `train.py`). SGD with momentum, Adam, Muon. 10 seeds per optimizer. Seed k shares starting weights and batch order across optimizers.

## Core claim (tested)

1. Do two optimizers reach the same predictor at the same training loss?
2. If not, at what loss do they split?

**Distance.** JS divergence in nats between next character distributions on 4,096 fixed validation characters. Top guess disagreement is reported next to it and is not tested.

**Matching.** Each run checks its training loss every step to step 600, then every 5. When the loss crosses a grid loss, the predictions of whichever check is nearer to it, the one just before or just after, are saved for it. A grid loss is used for an optimizer pair only if every run of both optimizers has a save within 0.01 nats of it. If fewer than 32 of the 63 grid losses from 2.50 to 1.26 survive for any pair, the tolerance becomes 0.02 for all pairs and both results are reported. This switch depends only on how many grid losses survive, never on the result.

**Statistic.** Excess = mean distance between the two optimizers, minus the average of their two seed to seed distances. Pairs with the same seed number are left out. Excess is zero if the optimizers differ only by chance.

**Test 1, same or different.** For each optimizer pair, the mean excess over the surviving grid losses from 2.50 to 1.26, or down to the lowest loss every run of the pair reached. Permutation test that swaps optimizer labels within each seed, all 1,024 ways. One sided. Level 0.05 / 3 for the three pairs. The range runs from the end of the letter pair stage (loss 2.50) to just above the lowest validation loss. It is the whole range where a difference can exist, not the range where the pilot showed the largest one.

**Test 2, when.** Read only if test 1 rejects for that pair. Along the grid below 2.7, each point's excess is divided by its spread over the label swaps, then compared with the largest such value anywhere on the curve under the same swaps. The split point is the highest loss whose corrected p value is below 0.05 / 3. This is an upper bound and is worded as "different by loss L at the latest".

**Learning rate control.** Each optimizer also runs at half its picked rate, 6 seeds. The same excess is computed between the two rates of one optimizer. The optimizer effect is called larger than the rate effect for a pair if optimizer excess minus rate excess is more than 2 jackknife standard errors above zero for both optimizers of the pair. Otherwise the paper says the difference cannot be told apart from halving the rate. For Muon the half rate changes only the hidden layers.

**Momentum control.** Muon uses momentum 0.95 as its authors do, while SGD and Adam use 0.9. A Muon arm at 0.9, 6 seeds, is compared with plain Muon the same way as the rate control.

**Range.** Tests end at loss 1.26. Saves continue to 1.20 as margin. Below that Adam and Muon are past their best validation loss and are memorizing the training text. If SGD does not reach 1.26 within its 10,000 steps, the SGD pairs are tested down to the lowest loss every SGD run reached. No run is extended after results are seen.

**Exclusions.** A seed is dropped for all pairs only if one of its runs has a loss that is not a finite number. No other run is removed.

**Learning rates.** Picked by a sweep on a seed that is not an analysis seed, scored by steps to reach training loss 1.5. Sweep runs continue to 1.4, and the fastest rate at 1.8, 1.7, 1.6 and 1.4 is reported to show whether the pick depends on the target. Only 1.5 picks. A rate within 10% of the fastest loses to it only if it is the larger of the two. The best rate must be inside its grid. If it is at an edge, the grid is extended and the sweep rerun.

## Cause of the split (explored, not tested)

Four candidates, named here before the data. All four are reported, including any that do not line up with the split.

Many signals are recorded, so some will line up with the split by chance. To guard against that, causes are explored on seeds 0 to 4 only. A pattern is written to `EXPLORE.md` as one number per run and a direction, and committed to git, before any script loads seeds 5 to 9 for that signal. The pattern is called replicated if all 5 held out seeds agree in direction. It is never called significant. The core claim above uses all 10 seeds. Full weights exist for seeds 0, 1, 5 and 6.

1. **Stability.** Curvature of the batch loss along the optimizer's own step (`step_curvature` in `train.py`). The ratio is 2 where a step stops lowering the batch loss. For SGD without momentum that is the edge of stochastic stability. For the others it is a reference line, not a proven limit. Per run, the ratio is taken as a ratio of sums over 5 consecutive readings. The edge loss of a run is the highest loss at or below 2.68 where the ratio reaches 2, or "never". A seed counts as "before or at" if the later of the two optimizers' edge losses is no more than 0.05 below the split point of test 2, and as "after" otherwise. Stability is called involved if at least 4 of the 5 explore seeds and all 5 held out seeds are "before or at". It is called not involved if at least 4 of 5 and all 5 are "after". Anything else is reported as unclear.
2. **Learning order.** Distance from each saved model to the one, two, three and four letter models of the training text (raw counts, falling back to the shorter context when one is unseen). The model used is the shortest one whose held out loss is below the split point. Per run, the number is the mean JS distance to that model over grid losses from the split point to 0.2 below it. Replicated if the sign of the difference between the two optimizers matches in all 5 held out seeds.
3. **Slow embeddings.** Our Muon moves embeddings and output layer at Adam's rate while its hidden layers move faster. A separate Muon arm runs those parameters at 3 times Adam's rate, 6 seeds. Fixed now and needing no split point: on seeds 0 to 5, the excess of this arm against Adam is compared with the excess of plain Muon against Adam, as means over the tested range. The explanation is supported if the excess falls by at least half and the drop is more than 2 jackknife standard errors. The recorded embedding movement is checked first. If the arm's embeddings did not move more at the same loss, the arm says nothing.
4. **Update spectrum.** Spectral entropy of each hidden matrix's change since the start, from the saved singular values. This is the quantity of the Muon paper (arXiv 2606.08388).

Also recorded, with no claim attached: curvature split by layer, the step with momentum removed, an independent batch gradient at each curvature reading, the largest Hessian eigenvalue at 15 points per run, gradient size and the dot product of consecutive gradients at every step, residual stream size and attention entropy at every save, predictions at fixed early steps 0 to 100 and on 4 training windows, and optimizer state with the weights at losses 2.6 and 2.0 and at the last step.

## Not claimed

Speed and data efficiency are described in one sentence each. The training text is reused many times, so steps and data seen cannot be separated here. No causal claim is made. No stability limit is claimed for Adam or Muon. Nothing is claimed below the loss SGD reached, on other data, or for Muon with tuned embedding rates.
