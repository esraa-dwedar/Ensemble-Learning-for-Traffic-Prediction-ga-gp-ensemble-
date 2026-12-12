"""Queue length over time for every method on chosen TEST scenarios -> results/fig_queue_over_time.png
Run after ga.py, gp.py and ensemble.py.  Usage: python plot_queue.py"""
import os, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from config import HORIZON, OUT_DIR
from sim import run_scenario
from evaluate import make, METHODS

SCENARIOS = [("rush", 100), ("asym", 100)]       # test seeds only (100-104)
COLORS = dict(zip(METHODS, ["tab:gray", "tab:blue", "tab:orange", "tab:green", "tab:purple", "tab:red"]))
grid = np.arange(0, HORIZON)

def series(trace, k=60):
    a = np.array(trace, dtype=float)
    y = np.interp(grid, a[:, 0], a[:, 1])
    return np.convolve(np.pad(y, (k // 2, k - 1 - k // 2), mode="edge"), np.ones(k) / k, mode="valid")

def main():
    fig, axes = plt.subplots(len(SCENARIOS), 1, figsize=(11, 4.2 * len(SCENARIOS)), sharex=True)
    axes = np.atleast_1d(axes)
    for ax, (pat, seed) in zip(axes, SCENARIOS):
        for m in METHODS:
            r = run_scenario(make(m), pat, seed, trace=True)
            ax.plot(grid, series(r["trace"]), label=m, color=COLORS[m], lw=1.6)
        for x in (HORIZON / 3, 2 * HORIZON / 3): ax.axvline(x, color="k", ls=":", lw=0.8)
        ax.set_title(f"Queue length over time - '{pat}' demand, test seed {seed}")
        ax.set_ylabel("queued vehicles (60 s avg)"); ax.grid(alpha=0.3)
    axes[-1].set_xlabel("simulation time (s)   (dotted lines = demand changes)")
    axes[0].legend(fontsize=7, ncol=2); plt.tight_layout()
    out = os.path.join(OUT_DIR, "fig_queue_over_time.png"); plt.savefig(out, dpi=130); print("saved:", out)

if __name__ == "__main__": main()
