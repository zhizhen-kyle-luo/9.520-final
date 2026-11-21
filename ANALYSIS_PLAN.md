# Analysis plan

Written before the scale run. The git history shows the date. Anything decided after seeing the data is marked as such in the paper.

## Setting

nanoGPT Shakespeare character model (see `train.py`). SGD with momentum, Adam, Muon. 10 seeds per optimizer. Seed k shares starting weights and batch order across optimizers.

## Core claim (tested)

1. Do two optimizers reach the same predictor at the same training loss?
2. If not, at what loss do they split?

**Distance.** JS divergence in nats between next character distributions on 4,096 fixed validation characters. Top guess disagreement is reported next to it but not tested.

**Matching.** Each run saves its predictions when its training loss crosses a fixed grid. Two runs are compared at a grid loss only if both have a save within 0.01 nats of it.

**Statistic.** Excess = mean distance between the two optimizers, minus the average of their two seed to seed distances. Pairs with the same seed number are left out. Excess is zero if the optimizers differ only by chance.

**Test 1, same or different.** For each optimizer pair, the mean excess over losses 2.5 to 1.25. Permutation test that swaps optimizer labels within each seed. Level 0.05 / 3 for the three pairs.

**Test 2, when.** Along the loss grid below 2.7, each point is compared with the largest excess anywhere on the curve under the same swaps. The split point is the highest loss whose corrected p value is below 0.05 / 3. This is an upper bound: "different by loss L at the latest".

**Learning rate control.** Each optimizer also runs at its second best rate, 6 seeds. The same excess is computed between the two rates of one optimizer. The optimizer excess is reported next to the rate excess. With 6 seeds this is an effect size with an error bar, not a test.

**Range.** The analysis stops at loss 1.20. Below that Adam and Muon are past their best validation loss and are memorizing the training text.

## Cause of the split (explored, not tested)

Three candidates, named here before the data. All three are reported, including any that do not line up with the split.

Many signals are recorded, so some will line up with the split by chance. To guard against that, causes are explored on seeds 0 to 4 only. Any pattern found there counts only if it shows again on seeds 5 to 9, which are not looked at for this purpose until the pattern is written down. The core claim above uses all 10 seeds.

1. **Stability.** Curvature of the batch loss along the optimizer's own step, recorded during training on every run at the picked rate (`step_curvature` in `train.py`). Question: does the ratio reach its limit of 2 before, at, or after the split?
2. **Learning order.** Distance from each saved model to the one, two, three and four letter models of the training text. Question: at the split, is one optimizer ahead in letter patterns at the same loss?
3. **Slow embeddings.** How far embeddings and output layer have moved from their starting values, recorded at every save. Our Muon moves them at Adam's rate while its hidden layers move faster. Question: at the same loss, does Muon's gap track how little its embeddings have moved?

Also recorded: singular values of every hidden weight matrix at every save, predictions at fixed early steps 0 to 100, batch loss and gradient size at every step, and full weights at losses 2.6, 2.4, 2.0, 1.6 and 1.3 for seeds 0 to 3, so that further measurements need no new training.

## Not claimed

Speed and data efficiency are described in one sentence each. The training text is reused many times, so steps and data seen cannot be separated here.
