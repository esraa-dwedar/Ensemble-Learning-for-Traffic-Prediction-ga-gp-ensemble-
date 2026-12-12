"""Ensemble learning for short-term traffic-volume prediction + predictive controller.

Data    : detector counts per BIN_S seconds per approach, produced by SUMO under fixed-time control,
          on long runs (3 h) with smoothly varying random demand.
Task    : predict the count on approach a in bin k from the previous N_LAGS bins.
Split   : TEMPORAL (runs 0-27 train, 28-33 validation, 34-39 test). No shuffling.
Models  : Ridge, RandomForest, HistGradientBoosting  (+ naive 'persistence' reference)
Ensemble: (1) simple average   (2) stacking with a non-negative Ridge meta-learner trained on
          out-of-fold predictions (TimeSeriesSplit).
"""
import os, math, random, json, sys, joblib
import numpy as np, pandas as pd
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_absolute_error, mean_squared_error
from config import *
from network import build_network
from sim import run_scenario, FixedTime, NS_PHASE

N_RUNS, RUN_H = 40, 3 * 3600
SPLIT = {"train": range(0, 28), "val": range(28, 34), "test": range(34, 40)}
DATA_CSV = os.path.join(OUT_DIR, "traffic_counts.csv")
MODEL_PATH = os.path.join(OUT_DIR, "ensemble.joblib")

# ------------------------------------------------------------------ data generation
def _profile_route(run, path):
    rng = random.Random(1000 + run)
    base = {a: rng.uniform(250, 600) for a in APPROACHES}
    amp = {a: rng.uniform(0.3, 0.7) for a in APPROACHES}
    per = {a: rng.uniform(1800, 5400) for a in APPROACHES}
    ph = {a: rng.uniform(0, 6.28) for a in APPROACHES}
    veh = []
    left = {"N": "E", "S": "W", "E": "S", "W": "N"}; right = {"N": "W", "S": "E", "E": "N", "W": "S"}
    stra = {"N": "S", "S": "N", "E": "W", "W": "E"}
    for a in APPROACHES:
        t, k, noise = 0.0, 0, 1.0
        while t < RUN_H:
            if k % 40 == 0: noise = max(0.5, min(1.5, noise + rng.gauss(0, 0.12)))
            rate = base[a] * (1 + amp[a] * math.sin(2 * math.pi * t / per[a] + ph[a])) * noise / 3600
            t += rng.expovariate(max(rate, 1e-4)); k += 1
            if t >= RUN_H: break
            m = rng.choices(["s", "l", "r"], weights=[.6, .2, .2])[0]
            d = {"s": stra, "l": left, "r": right}[m][a]
            veh.append((t, f'<vehicle type="car" id="{a}_{k}" depart="{t:.2f}" departLane="best"><route edges="{a}_in {d}_out"/></vehicle>'))
    veh.sort()
    open(path, "w").write('<routes>\n<vType id="car" accel="2.6" decel="4.5" sigma="0.5" length="5"/>\n'
                          + "\n".join(v for _, v in veh) + "\n</routes>")

def generate_data(force=False):
    if os.path.exists(DATA_CSV) and not force: return pd.read_csv(DATA_CSV)
    build_network(); rows = []
    for run in range(N_RUNS):
        p = os.path.join(NET_DIR, f"prof_{run}.rou.xml"); _profile_route(run, p)
        r = run_scenario(FixedTime(), "profile", 5000 + run, collect_counts=True, horizon=RUN_H, route=p)
        for a in APPROACHES:
            for k, c in enumerate(r["counts"][a][:-1]):
                rows.append({"run": run, "bin": k, "approach": a, "count": c})
        print(f"data run {run + 1}/{N_RUNS}", end="\r")
    df = pd.DataFrame(rows); df.to_csv(DATA_CSV, index=False); return df

# ------------------------------------------------------------------ features
def make_features(recent, a):
    """recent: dict approach -> list of last N_LAGS counts (oldest..newest). Returns feature vector for approach a."""
    lag = recent[a][-N_LAGS:][::-1]                       # newest first
    tot = [sum(recent[b][-i] for b in APPROACHES) for i in (1, 2)]
    return lag + tot + [float(np.mean(lag)), lag[0] - lag[-1]] + [1.0 * (a == b) for b in APPROACHES]

def build_table(df):
    X, y, meta = [], [], []
    for run, g in df.groupby("run"):
        piv = g.pivot(index="bin", columns="approach", values="count").sort_index()
        for k in range(N_LAGS, len(piv)):
            for a in APPROACHES:
                recent = {b: list(piv[b].values[k - N_LAGS:k]) for b in APPROACHES}
                X.append(make_features(recent, a)); y.append(piv[a].values[k]); meta.append((run, k))
    return np.array(X), np.array(y, float), meta

def split(meta, which):
    idx = [i for i, (r, _) in enumerate(meta) if r in SPLIT[which]]
    return np.array(idx)

# ------------------------------------------------------------------ models
def base_models():
    return {"ridge": Ridge(alpha=1.0),
            "rf": RandomForestRegressor(n_estimators=150, max_depth=8, min_samples_leaf=5, random_state=42, n_jobs=-1),
            "hgb": HistGradientBoostingRegressor(max_depth=4, learning_rate=0.05, max_iter=200, random_state=42)}

class StackedEnsemble:
    def __init__(self): self.names = list(base_models()); self.w = None
    def fit(self, X, y):
        oof, mask = np.zeros((len(y), len(self.names))), np.zeros(len(y), bool)
        for tr, te in TimeSeriesSplit(4).split(X):
            for j, n in enumerate(self.names):
                oof[te, j] = base_models()[n].fit(X[tr], y[tr]).predict(X[te])
            mask[te] = True
        self.meta = Ridge(alpha=1.0, positive=True).fit(oof[mask], y[mask])
        self.models = {n: m.fit(X, y) for n, m in base_models().items()}
        return self
    def base_preds(self, X): return np.column_stack([self.models[n].predict(X) for n in self.names])
    def predict_avg(self, X): return self.base_preds(X).mean(axis=1)
    def predict_stack(self, X): return self.meta.predict(self.base_preds(X))

def _metrics(y, p): return {"MAE": mean_absolute_error(y, p), "RMSE": math.sqrt(mean_squared_error(y, p))}

def train_and_evaluate():
    df = generate_data(); X, y, meta = build_table(df)
    tr, va, te = split(meta, "train"), split(meta, "val"), split(meta, "test")
    ens = StackedEnsemble().fit(X[tr], y[tr])
    res = {}
    for name, idx in (("val", va), ("test", te)):
        P = ens.base_preds(X[idx]); r = {"persistence(last bin)": _metrics(y[idx], X[idx][:, 0]),
                                          "mean of lags": _metrics(y[idx], X[idx][:, 6])}
        for j, n in enumerate(ens.names): r[n] = _metrics(y[idx], P[:, j])
        r["ensemble: average"] = _metrics(y[idx], P.mean(axis=1))
        r["ensemble: stacking"] = _metrics(y[idx], ens.meta.predict(P))
        res[name] = r
    res["meta_weights"] = dict(zip(ens.names, map(float, ens.meta.coef_)))
    res["n_rows"] = {"train": len(tr), "val": len(va), "test": len(te)}
    joblib.dump(ens, MODEL_PATH)
    json.dump(res, open(os.path.join(OUT_DIR, "ensemble_result.json"), "w"), indent=1)
    np.save(os.path.join(OUT_DIR, "pred_test.npy"),
            np.column_stack([y[te], X[te][:, 0], ens.predict_stack(X[te]), ens.base_preds(X[te])]))
    return res

# ------------------------------------------------------------------ predictor -> controller
class Predictor:
    def __init__(self, kind="stack"):
        self.kind = kind
        self.ens = joblib.load(MODEL_PATH) if kind != "persistence" else None
    def next_counts(self, recent):
        out = {}
        for a in APPROACHES:
            x = np.array([make_features(recent, a)])
            out[a] = float(x[0, 0] if self.kind == "persistence"
                           else (self.ens.predict_stack(x)[0] if self.kind == "stack" else self.ens.predict_avg(x)[0]))
        return out

class PredictiveSplit:
    """Fixed cycle, but the NS/EW green split follows the PREDICTED demand of the next bin.
       green_NS = MIN + (CYCLE - 2*MIN - lost) * share_NS   (share from predicted counts)"""
    def __init__(self, predictor, cycle=70):
        self.pred, self.cycle = predictor, cycle
        self.g = {0: cycle // 2, 1: cycle // 2}; self.last_bin = -1
    def reset(self, info): self.g = {0: self.cycle // 2, 1: self.cycle // 2}; self.last_bin = -1
    def want_switch(self, obs, t, elapsed):
        if obs.bin != self.last_bin and obs.bin >= N_LAGS + 1:       # a new bin finished -> re-plan
            self.last_bin = obs.bin
            recent = {a: obs.counts[a][obs.bin - N_LAGS:obs.bin] for a in APPROACHES}
            p = self.pred.next_counts(recent)
            ns, ew = p["N"] + p["S"], p["E"] + p["W"]
            share = ns / max(ns + ew, 1e-6)
            usable = self.cycle - 2 * (YELLOW + ALL_RED)
            gns = int(round(min(max(MIN_GREEN + (usable - 2 * MIN_GREEN) * share, MIN_GREEN), usable - MIN_GREEN)))
            self.g = {0: gns, 1: usable - gns}
        return elapsed >= self.g[obs.phase]

if __name__ == "__main__":
    r = train_and_evaluate()
    print(json.dumps(r["test"], indent=1)); print(r["meta_weights"])
