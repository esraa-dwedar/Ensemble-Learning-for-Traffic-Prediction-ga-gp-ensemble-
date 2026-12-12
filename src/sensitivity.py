"""Sensitivity check: re-evaluate the SAVED controllers on the TEST scenarios with fine_metrics=True
(every second counted, including yellow / all-red) and compare with the default metrics.
No evolution or training is repeated. Output: results/table_sensitivity.csv"""
import os, sys, pandas as pd
from config import *
from fitness import prepare, get_pool, scalar_cost
from sim import run_scenario
from evaluate import make, METHODS

def job(a):
    m, p, s = a
    r = run_scenario(make(m), p, s, fine_metrics=True)
    return dict(method=m, pattern=p, seed=s, avg_wait=r["avg_wait"], avg_queue=r["avg_queue"], cost=scalar_cost(r),
                avg_travel=r["avg_travel"], unfinished=r["unfinished"], switches=r["switches"])

def main(n_proc=2):
    prepare(TEST); jobs = [(m, p, s) for m in METHODS for p, s in TEST]
    pool = get_pool(n_proc); rows = pool.map(job, jobs) if pool else [job(j) for j in jobs]
    fine = pd.DataFrame(rows)
    old = pd.read_csv(os.path.join(OUT_DIR, "test_runs.csv"))
    cols = ["avg_wait", "avg_queue", "cost"]
    a = old.groupby("method")[cols].mean().loc[METHODS].add_suffix("_default")
    b = fine.groupby("method")[cols].mean().loc[METHODS].add_suffix("_fine")
    t = pd.concat([a, b], axis=1)
    base = t.loc[METHODS[0]]
    t["cost_improvement_vs_fixed_default_%"] = 100 * (base["cost_default"] - t["cost_default"]) / base["cost_default"]
    t["cost_improvement_vs_fixed_fine_%"] = 100 * (base["cost_fine"] - t["cost_fine"]) / base["cost_fine"]
    t["switches_per_run"] = fine.groupby("method")["switches"].mean().loc[METHODS]
    t = t.round(2); t.to_csv(os.path.join(OUT_DIR, "table_sensitivity.csv"))
    fine.to_csv(os.path.join(OUT_DIR, "test_runs_fine_metrics.csv"), index=False)
    print(t.T.to_string())

if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 2)
