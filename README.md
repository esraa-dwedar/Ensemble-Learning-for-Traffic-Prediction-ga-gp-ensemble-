# Smart Traffic Management with Genetic Algorithms, Genetic Programming and Ensemble Learning

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/YOUR_USERNAME/traffic-ga-gp-ensemble/blob/main/notebooks/colab_runner.ipynb)

Individual project for the Machine Learning course (Project C: Intelligent Traffic Management and Traffic Light Optimization).
A single signalised 4-way intersection is simulated in [SUMO](https://eclipse.dev/sumo/) and controlled by:

| Method | What it is |
|---|---|
| **Fixed-time** (baseline) | 30 s green per phase |
| **Actuated** (baseline 2) | hand-written rule: extend green while the green side has a queue |
| **GA plan** | Genetic Algorithm optimises a time-of-day plan (green times for 3 periods) |
| **GP rule** | Genetic Programming evolves a switching rule from queue / waiting-time inputs |
| **Predictive split** | Ensemble traffic-volume predictions set the NS/EW green split each cycle |

## Repository layout

```
src/
  config.py      all parameters: horizon, safety limits, demand patterns, train/val/test seeds
  network.py     builds the intersection; generates Poisson demand files
  sim.py         simulation core, safety layer, all controllers
  fitness.py     the single cost function shared by GA and GP
  ga.py          Genetic Algorithm (DEAP), checkpoint/resume
  gp.py          Genetic Programming (DEAP), checkpoint/resume
  ensemble.py    detector-count dataset, Ridge / RF / HGB, averaging + stacking, predictive controller
  evaluate.py    final TEST evaluation -> tables + figures
  plot_queue.py  queue length over time
  run_all.py     stage runner
notebooks/colab_runner.ipynb   run everything on Google Colab
results/                       tables, figures and JSON results (generated)
```

## Quick start

**Google Colab (recommended).** Click the badge above, or open `notebooks/colab_runner.ipynb`
and run the cells in order. Results are stored on Google Drive, and GA/GP resume after a disconnect.

**Local machine** (Python 3.9+, Linux/macOS/Windows):

```bash
git clone https://github.com/YOUR_USERNAME/traffic-ga-gp-ensemble.git
cd traffic-ga-gp-ensemble
pip install -r requirements.txt
cd src
python run_all.py check          # sanity check + baselines on validation scenarios (~10 s)
python run_all.py ga 2           # second argument = number of worker processes
python run_all.py gp 2
python run_all.py ensemble
python run_all.py evaluate 2     # FINAL test evaluation, run once at the end
python run_all.py queue          # queue-over-time figure
```

Everything is written to `results/` (override with the `TRAFFIC_ROOT` environment variable).
Interrupted GA/GP runs resume automatically from `results/*_ckpt.pkl`.

## Experimental design

| Item | Setting |
|---|---|
| Network | 4-way intersection, 2 lanes per approach, 200 m arms, 13.9 m/s limit, 2-phase signal (NS / EW), permissive left turns |
| Horizon | 1800 s per scenario; step length 1 s |
| Turning split | 60 % straight, 20 % left, 20 % right |
| Demand patterns | `low`, `medium`, `high`, `rush` (demand shifts NS -> EW in three periods), `asym` (EW-heavy) |
| Train scenarios | medium (seeds 1, 2), rush (3, 4), high (5) |
| Validation scenarios | medium 6, rush 7, high 8 |
| **Test scenarios** | 5 patterns x seeds 100-104 = 25 runs; `low` and `asym` are never seen during evolution |
| Safety layer (all controllers) | min green 8 s, max green 60 s, yellow 3 s, all-red 1 s |
| Cost (minimise) | `avg_wait + 0.5 * avg_queue + 0.1 * unfinished_vehicles` |
| Budget | GA and GP both: population 40 x 25 generations = ~1040 fitness evaluations = ~5200 simulations |
| Seeds | Python/NumPy 42; SUMO `--seed` = scenario seed; demand files generated from scenario seed |

**GA.** Chromosome: 6 integer genes `[gNS, gEW]` for each third of the run, bounded to [8, 60] s.
Tournament selection (k = 3), blend crossover (alpha 0.3, p = 0.8) with rounding, Gaussian mutation (sigma 8 s, p = 0.2 per gene) with clipping, elitism 3.

**GP.** Tree maps `(qG, qR, wG, wR, el)` to a score; the phase switches when score > 0
(`qG/qR` queue on the green/red side, `wG/wR` summed waiting time, `el` seconds of current green).
Functions: `add, sub, mul, pdiv (protected), max, min, neg, if_gt`. Terminals: the 5 inputs and a random constant in [-10, 10].
Fitness = cost + 0.02 x tree size; depth limit 6. Tournament (k = 3), one-point crossover, uniform subtree mutation, elitism 3.
Min/max green and yellow/all-red are enforced outside the tree, so evolved rules cannot flicker the lights.

**Ensemble.** Task: predict vehicles arriving per 2-minute bin on each approach from the previous 4 bins.
Data: detector counts from 40 simulated 3-hour runs. **Temporal split** (runs 0-27 train, 28-33 validation, 34-39 test; no shuffling).
Models: Ridge, Random Forest, Histogram Gradient Boosting; combined by simple averaging and by stacking
(non-negative Ridge meta-learner on out-of-fold predictions from `TimeSeriesSplit`).
The ensemble is also plugged into a controller (`Predictive split`) and compared with the other controllers.

## Results

Test set, mean over 25 runs (lower is better except throughput). *These are the numbers from my run;
re-running with the same seeds should reproduce the baselines exactly, and GA/GP up to the platform's floating-point behaviour.*

| Method | Avg wait (s) | Avg queue | Avg travel (s) | Throughput | Unfinished | Cost |
|---|---:|---:|---:|---:|---:|---:|
| Fixed-time (baseline) | 23.59 | 16.23 | 69.84 | 1029.8 | 58.4 | 37.55 |
| Actuated (baseline 2) | 8.83 | 6.62 | 55.31 | 1049.1 | 40.8 | 16.21 |
| GA plan | 15.71 | 10.77 | 73.31 | 1031.2 | 53.6 | 26.46 |
| GP rule | 8.99 | 6.70 | 54.89 | 1049.1 | 40.6 | 16.40 |
| Predictive split (persistence) | 18.02 | 12.61 | 62.76 | 1042.3 | 46.3 | 28.95 |
| Predictive split (ensemble) | 18.52 | 12.96 | 63.55 | 1041.7 | 46.7 | 29.67 |

Traffic-volume prediction (test, vehicles per 2-min bin):

| Model | MAE | RMSE |
|---|---:|---:|
| Persistence (last bin) | 4.025 | 5.284 |
| Mean of lags | 3.912 | 5.088 |
| Ridge | 3.604 | 4.672 |
| Random Forest | 3.641 | 4.731 |
| Hist. Gradient Boosting | 3.625 | 4.706 |
| Ensemble: average | 3.614 | 4.688 |
| Ensemble: stacking | 3.603 | 4.676 |

Figures (after running the pipeline): `results/fig_avg_wait.png`, `fig_avg_queue.png`, `fig_queue_over_time.png`, `fig_convergence.png`, `fig_prediction.png`.

### Findings and limitations

- **GP** reduces cost by about 57 % vs fixed-time and essentially matches the hand-designed actuated controller, including on the two patterns never seen in evolution. It wins on `rush`/`asym` and is slightly behind on low/medium/high load.
- **GA** improves on fixed-time (about 29 %) but yields an open-loop plan that cannot react to queues; it generalises poorly to the unseen `asym` pattern (overfitting to the training patterns).
- **Ensemble** reduces prediction MAE by about 10 % vs the naive baseline, but stacking, averaging and the best single model (Ridge) are practically tied, and arrival randomness limits what any model can achieve in 2-minute bins. Feeding the predictions into the controller did **not** beat the persistence-based variant.
- The cost function is the one GA and GP optimised, so it favours them; individual metrics are reported separately.
- Only 5 seeds per pattern, one intersection, and the demand is simulator-generated. High load saturates the intersection for every method.
- Validation scenarios were used for sanity checks only; the best GA/GP individuals were chosen by training fitness.

## Reproducibility

All seeds, patterns and split definitions are in `src/config.py`. Package versions used in the run are recorded in `versions.txt`
(written by the Colab notebook). SUMO is installed from the `eclipse-sumo` pip wheel and runs headless through `libsumo`.

## References

- P. A. Lopez et al., "Microscopic Traffic Simulation using SUMO," *IEEE ITSC*, 2018.
- F.-A. Fortin et al., "DEAP: Evolutionary Algorithms Made Easy," *JMLR* 13, 2012.
- F. Pedregosa et al., "Scikit-learn: Machine Learning in Python," *JMLR* 12, 2011.
- D. H. Wolpert, "Stacked Generalization," *Neural Networks* 5(2), 1992.
- J. R. Koza, *Genetic Programming: On the Programming of Computers by Means of Natural Selection*, MIT Press, 1992.

## License

MIT, see `LICENSE`.
