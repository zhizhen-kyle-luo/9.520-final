# Same Training Loss, Different Predictions: SGD, Adam and Muon in a Small Language Model

We train nanoGPT on Shakespeare characters with SGD, Adam and Muon and compare their next character predictions at the
same training loss. Muon's predictions differ from SGD's and Adam's by more than SGD and Adam differ from each other,
and the difference starts at the first update; SGD and Adam learn a unigram model before a bigram model, while Muon
learns both together.

**Paper: [46_final_KyleLuo.pdf](46_final_KyleLuo.pdf)**

**Colab: [experiments.ipynb](https://colab.research.google.com/github/zhizhen-kyle-luo/9.520-final/blob/main/experiments.ipynb)**
runs a small experiment (the 100 step runs) and the full experiment. It needs a GPU runtime.

## Structure

```
46_final_KyleLuo.pdf   the paper
experiments.ipynb      Colab notebook that runs the experiments and the analysis
train.py               model, optimizers and the main runs (SGD, Adam, Muon and the Muon variants)
slow_flat.py           slowed Muon
ns0_long.py            Muon without Newton Schulz iterations at longer steps (100 steps)
ns_dose.py             Muon with 1 to 4 Newton Schulz iterations (100 steps)
plot_results.py        training curves of the main runs
preflight.py           timing and memory check before a cluster run
pilot.py               early pilot on synthetic data
job.sh                 cluster job script
ANALYSIS_PLAN.md       analysis plan written before the main runs
EXPLORE.md             patterns found on seeds 0 to 4, checked on seeds 5 to 9
analysis/              scripts behind the numbers and figures in the paper
```
