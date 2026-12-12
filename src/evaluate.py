"""Final evaluation on the held-out TEST scenarios (5 patterns x 5 seeds, incl. 2 never seen in evolution).
Run ONLY after ga.py, gp.py and ensemble.py have finished. Produces tables + figures in results/."""
import json, os, sys, time
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from deap import gp as dgp
from config import *
from fitness import prepare, get_pool, scalar_cost
from sim import run_scenario, FixedTime, Actuated, TimeOfDayPlan, GPController
import gp as gpmod
from ensemble import Predictor, PredictiveSplit

METHODS = ["Fixed-time (baseline)", "Actuated (baseline 2)", "GA plan", "GP rule",
           "Predictive split (persistence)", "Predictive split (ensemble)"]

def make(method):
    if method.startswith("Fixed"): return FixedTime()
    if method.startswith("Actuated"): return Actuated()
    if method == "GA plan":
        return TimeOfDayPlan(json.load(open(os.path.join(OUT_DIR, "ga_result.json")))["best"])
    if method == "GP rule":
        return GPController(dgp.compile(gpmod.load_best(), gpmod.pset))
    if "persistence" in method: return PredictiveSplit(Predictor("persistence"))
    return PredictiveSplit(Predictor("stack"))

def job(args):
    method, pattern, seed = args
    t0 = time.time(); r = run_scenario(make(method), pattern, seed)
    r.update(method=method, pattern=pattern, seed=seed, cost=scalar_cost(r), sim_seconds=time.time() - t0)
    return r

def main(n_proc=2):
    prepare(TEST)
    jobs = [(m, p, s) for m in METHODS for p, s in TEST]
    pool = get_pool(n_proc)
    rows = pool.map(job, jobs) if pool else [job(j) for j in jobs]
    df = pd.DataFrame(rows); df.to_csv(os.path.join(OUT_DIR, "test_runs.csv"), index=False)
    cols = ["avg_wait", "avg_queue", "avg_travel", "throughput", "unfinished", "cost"]
    order = ["low", "medium", "high", "rush", "asym"]
    # ---- tables ----
    overall = df.groupby("method")[cols].mean().loc[METHODS].round(2)
    per = df.groupby(["pattern", "method"])[cols].mean().round(2)
    overall.to_csv(os.path.join(OUT_DIR, "table_overall.csv")); per.to_csv(os.path.join(OUT_DIR, "table_per_pattern.csv"))
    print("\n=== TEST: mean over all 25 runs ===\n", overall.to_string())
    print("\n=== avg_wait per pattern (stopped-s / vehicle) ===")
    print(df.pivot_table(index="method", columns="pattern", values="avg_wait")[order].loc[METHODS].round(2).to_string())
    base = df[df.method == METHODS[0]].set_index(["pattern", "seed"])["cost"]
    print("\n=== paired improvement in cost vs fixed-time baseline (% , mean over 25 runs; >0 = better) ===")
    for m in METHODS[1:]:
        c = df[df.method == m].set_index(["pattern", "seed"])["cost"]
        imp = (100 * (base - c) / base); print(f"{m:34s} {imp.mean():6.1f}%   (wins {int((imp > 0).sum())}/25)")
    # ---- budgets ----
    for n in ("ga", "gp"):
        f = os.path.join(OUT_DIR, f"{n}_result.json")
        if os.path.exists(f):
            r = json.load(open(f)); print(f"{n.upper()}: {r['fitness_evals']} fitness evals = {r['simulations']} simulations, {r['seconds']/60:.1f} min")
    # ---- figures ----
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for n, a in (("ga", ax[0]), ("gp", ax[1])):
        f = os.path.join(OUT_DIR, f"{n}_result.json")
        if os.path.exists(f):
            L = json.load(open(f))["log"]; a.plot([l["best"] for l in L], label="best"); a.plot([l["mean"] for l in L], label="population mean")
            a.set_title(f"{n.upper()} convergence (train cost)"); a.set_xlabel("generation"); a.legend()
    plt.tight_layout(); plt.savefig(os.path.join(OUT_DIR, "fig_convergence.png"), dpi=130); plt.close()
    for metric, title in (("avg_wait", "Average stopped time per vehicle (s)"), ("avg_queue", "Average queue length (vehicles)")):
        pv = df.pivot_table(index="pattern", columns="method", values=metric)[METHODS].loc[order]
        err = df.pivot_table(index="pattern", columns="method", values=metric, aggfunc="std")[METHODS].loc[order]
        pv.plot(kind="bar", yerr=err, figsize=(12, 4.5), capsize=2); plt.title(title + " - test set, by traffic load")
        plt.ylabel(title); plt.xticks(rotation=0); plt.legend(fontsize=7); plt.tight_layout()
        plt.savefig(os.path.join(OUT_DIR, f"fig_{metric}.png"), dpi=130); plt.close()
    pf = os.path.join(OUT_DIR, "pred_test.npy")
    if os.path.exists(pf):
        P = np.load(pf)[:300]
        plt.figure(figsize=(10, 3.5)); plt.plot(P[:, 0], label="actual", lw=1); plt.plot(P[:, 2], label="stacked ensemble", lw=1)
        plt.title("Predicted vs actual vehicles per 2-min bin (first 300 test rows)"); plt.legend(); plt.tight_layout()
        plt.savefig(os.path.join(OUT_DIR, "fig_prediction.png"), dpi=130); plt.close()
    er = json.load(open(os.path.join(OUT_DIR, "ensemble_result.json")))["test"]
    pd.DataFrame(er).T.round(3).to_csv(os.path.join(OUT_DIR, "table_prediction.csv"))
    print("\n=== Prediction (test) ===\n", pd.DataFrame(er).T.round(3).to_string())

if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 2)
