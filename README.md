# Intelligent Traffic Management with Genetic Algorithms, Genetic Programming and Ensemble Learning

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/esraa-dwedar/Ensemble-Learning-for-Traffic-Prediction-ga-gp-ensemble-/blob/main/notebooks/colab_runner.ipynb)

Machine Learning course project (**Project C: Smart Traffic Management**).
A signalised 4-way intersection is simulated in [SUMO](https://eclipse.dev/sumo/) and controlled by:

| Method | What it is |
|---|---|
| **Fixed-time** (baseline) | 30 s green per phase |
| **Actuated** (baseline 2) | hand-written rule: switch on queue conditions |
| **GA plan** | Genetic Algorithm tunes green times for 3 periods of the run (open loop) |
| **GP rule** | Genetic Programming evolves a switching rule from queue and waiting-time inputs (closed loop) |
| **Predictive split** | an ensemble (Ridge, Random Forest, Gradient Boosting; averaging and stacking) predicts traffic volume and sets the NS/EW green split |

**Full documentation: [`docs/PROJECT_DOCUMENTATION.md`](docs/PROJECT_DOCUMENTATION.md)** (design, settings, results, discussion, limitations, requirements checklist).

## Headline results

Held-out test set: 5 demand patterns x 5 seeds = 25 runs (`low` and `asym` never seen during evolution). Cost = `avg_wait + 0.5*avg_queue + 0.1*unfinished` (lower is better).

| Method | Avg wait (s) | Avg queue | Avg travel (s) | Throughput | Unfinished | Cost |
|---|---:|---:|---:|---:|---:|---:|
| Fixed-time (baseline) | 23.59 | 16.23 | 69.84 | 1029.8 | 58.4 | 37.55 |
| Actuated (baseline 2) | 8.83 | 6.62 | 55.31 | 1049.1 | 40.8 | 16.21 |
| GA plan | 15.71 | 10.77 | 73.31 | 1031.2 | 53.6 | 26.46 |
| **GP rule** | 8.99 | 6.70 | 54.89 | 1049.1 | 40.6 | 16.40 |
| Predictive split (persistence) | 18.02 | 12.61 | 62.76 | 1042.3 | 46.3 | 28.95 |
| Predictive split (ensemble) | 18.52 | 12.96 | 63.55 | 1041.7 | 46.7 | 29.67 |

Traffic-volume prediction (test, vehicles per 2-minute bin): persistence MAE 4.025, Ridge 3.604, Random Forest 3.641,
Gradient Boosting 3.625, ensemble average 3.614, **ensemble stacking 3.603** (RMSE 4.676).

**Evolved GP rule** (switch the phase when this is > 0): `((min(el, min(((wR - el) - wG), qR)) - qG) * qR)`

![Queue length over time](results/fig_queue_over_time.png)

### What the results say (and do not say)

- **GP** is about 57 % better than fixed-time (25/25 paired wins) and ties the hand-written actuated controller (cost 16.40 vs 16.21, far below the run-to-run spread of about 18), including on the unseen patterns.
- **GA** helps (about 29 %) but its open-loop plan cannot react to queues, and it is weakest on the unseen EW-heavy `asym` pattern (about 10 % better than fixed-time). It had not converged after 25 generations.
- **Ensemble** predicts about 10 % better than "repeat the last bin" but is **practically tied with Ridge alone**. As a controller input it did not beat the persistence-based variant, partly because it cannot predict during the first 600 s of a run.
- **Measurement caveat.** The default `avg_wait` / `avg_queue` skip the 4 s of yellow/all-red at each switch, which favours frequently switching controllers. Counting every second (`python run_all.py sensitivity`) reduces the improvements of actuated/GP from about 57 % to about 50 % and the GA's from about 30 % to about 20 %; GP and actuated remain tied and best. Details: documentation section 7.3.
- Only 5 seeds per pattern, one run per method, simulated traffic on a single intersection. See section 8 of the documentation.

## Repository layout

```
src/            code (config, network, sim, fitness, ga, gp, ensemble, evaluate, plot_queue, sensitivity, run_all)
results/        tables (table_*.csv), figures (fig_*.png), JSON results, raw test runs (test_runs*.csv)
sumo_files/     road network (nodes, edges, compiled network); demand files are generated at run time
notebooks/      colab_runner.ipynb - runs the whole pipeline on Google Colab
docs/           PROJECT_DOCUMENTATION.md
```

## How to run

**Google Colab (recommended):** click the badge above and run the cells in order. Results are saved to Google Drive (`MyDrive/traffic_results`);
GA and GP resume automatically after a disconnect.

**Local machine** (tested with Python 3.12 on Linux and on Colab; on Windows the code runs serially because `fork` is unavailable):

```bash
git clone https://github.com/esraa-dwedar/Ensemble-Learning-for-Traffic-Prediction-ga-gp-ensemble-.git
cd Ensemble-Learning-for-Traffic-Prediction-ga-gp-ensemble-
pip install -r requirements.txt
cd src
python run_all.py check          # sanity check + baselines on validation scenarios (about 10 s)
python run_all.py ga 2           # second argument = number of worker processes (about 30 min on 2 cores)
python run_all.py gp 2           # about 30 min
python run_all.py ensemble       # detector data + models (about 1-3 min)
python run_all.py evaluate 2     # FINAL test evaluation - run once, at the end
python run_all.py queue          # queue-over-time figure
python run_all.py sensitivity 2  # metric sensitivity check
```

Outputs go to `results/` (set `TRAFFIC_ROOT` to redirect, for example to Google Drive).

- To **re-evaluate the committed GA/GP results** without evolving again, run only `ensemble`, then `evaluate`, `queue`, `sensitivity` (the trained model is not committed because pickles break across scikit-learn versions).
- Running `ga` or `gp` again **overwrites** `results/ga_result.json` / `gp_result.json`. Back them up first if you want to keep the reported run.
- To watch the intersection, `sumo-gui -n sumo_files/intersection.net.xml` shows the road layout (the controllers in this project run headless, so the GUI shows SUMO's default signals).

## Reproducibility

- Seeds: Python/NumPy 42; SUMO `--seed` equals the scenario seed; demand is generated from that seed.
- Verified on a second machine (Linux, Python 3.12, SUMO 1.29.0): the saved controllers reproduce the committed test costs with zero difference, the detector dataset regenerates identically, and the retrained ensemble reproduces the reported errors to 1e-14. GA and GP re-runs with the same seed returned identical results at reduced size (population 8, 3 generations, 1 vs 2 workers); a full 25-generation re-run was not repeated.
- Package versions of the reported run: `results/versions.txt`.

## References

- P. A. Lopez et al., "Microscopic Traffic Simulation using SUMO," *IEEE ITSC*, 2018.
- F.-A. Fortin et al., "DEAP: Evolutionary Algorithms Made Easy," *JMLR* 13, 2012.
- F. Pedregosa et al., "Scikit-learn: Machine Learning in Python," *JMLR* 12, 2011.
- D. H. Wolpert, "Stacked Generalization," *Neural Networks* 5(2), 1992.
- L. Breiman, "Random Forests," *Machine Learning* 45, 2001.
- J. H. Friedman, "Greedy Function Approximation: A Gradient Boosting Machine," *Annals of Statistics* 29(5), 2001.
- J. R. Koza, *Genetic Programming*, MIT Press, 1992.

## License

MIT, see `LICENSE`.
