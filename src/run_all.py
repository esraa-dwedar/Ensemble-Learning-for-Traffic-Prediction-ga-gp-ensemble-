"""Stage runner.  Usage:  python run_all.py <stage> [n_proc]
stages: check | ga | gp | ensemble | evaluate | queue | sensitivity | all
Order matters: check -> ga -> gp -> ensemble -> evaluate -> queue. Run `evaluate` only once, at the end."""
import os, sys, random, numpy as np
stage = sys.argv[1] if len(sys.argv) > 1 else "check"
n_proc = int(sys.argv[2]) if len(sys.argv) > 2 else (os.cpu_count() or 1)
random.seed(42); np.random.seed(42)

if stage == "check":                      # sanity check + baselines on the VALIDATION scenarios
    from config import *
    from fitness import prepare, scalar_cost
    from sim import run_scenario, FixedTime, Actuated
    prepare(VAL); print("SUMO OK. Baselines on validation scenarios:")
    for name, mk in (("fixed 30/30", FixedTime), ("actuated", Actuated)):
        for p, s in VAL:
            r = run_scenario(mk(), p, s)
            print(f"{name:12s} {p:7s} seed {s}: wait {r['avg_wait']:5.1f}  queue {r['avg_queue']:5.1f}  "
                  f"through {r['throughput']:4d}  cost {scalar_cost(r):5.1f}")
if stage in ("ga", "all"):
    import ga; ga.run(n_proc=n_proc)
if stage in ("gp", "all"):
    import gp; gp.run(n_proc=n_proc)
if stage in ("ensemble", "all"):
    import ensemble, json; r = ensemble.train_and_evaluate(); print(json.dumps(r["test"], indent=1))
if stage in ("evaluate", "all"):
    import evaluate; evaluate.main(n_proc)
if stage in ("queue", "all"):
    import plot_queue; plot_queue.main()
if stage in ("sensitivity", "all"):
    import sensitivity; sensitivity.main(n_proc)
if stage not in ("check", "ga", "gp", "ensemble", "evaluate", "queue", "sensitivity", "all"):
    sys.exit(f"unknown stage '{stage}'")
