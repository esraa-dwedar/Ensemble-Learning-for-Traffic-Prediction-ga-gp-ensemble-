"""Central configuration. Everything that affects results lives here."""
import os, sumo

SUMO_HOME = sumo.SUMO_HOME
os.environ.setdefault("SUMO_HOME", SUMO_HOME)
BIN = os.path.join(SUMO_HOME, "bin")

# data/results go to the repo root by default; set TRAFFIC_ROOT to redirect (e.g. Google Drive)
ROOT = os.environ.get("TRAFFIC_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
NET_DIR = os.path.join(ROOT, "sumo_files")
OUT_DIR = os.path.join(ROOT, "results")
os.makedirs(NET_DIR, exist_ok=True); os.makedirs(OUT_DIR, exist_ok=True)
NET_FILE = os.path.join(NET_DIR, "intersection.net.xml")

# ---- simulation ----
HORIZON = 1800          # simulated seconds per scenario
TLS_ID = "C"
APPROACHES = ["N", "S", "E", "W"]
NS, EW = ["N", "S"], ["E", "W"]

# ---- safety layer (applies to EVERY controller, incl. GP) ----
YELLOW = 3
ALL_RED = 1
MIN_GREEN = 8
MAX_GREEN = 60

# ---- demand patterns: veh/hour per approach, per third of the horizon ----
# order of each list = [first third, second third, last third]
PATTERNS = {
    "low":    {"N": [300]*3, "S": [300]*3, "E": [300]*3, "W": [300]*3},
    "medium": {"N": [550]*3, "S": [550]*3, "E": [500]*3, "W": [500]*3},
    "high":   {"N": [800]*3, "S": [800]*3, "E": [750]*3, "W": [750]*3},
    # rush: NS heavy first, balanced, then EW heavy
    "rush":   {"N": [900, 550, 300], "S": [900, 550, 300],
               "E": [300, 550, 900], "W": [300, 550, 900]},
    # UNSEEN pattern, only used in the final test (never evolved on)
    "asym":   {"N": [350]*3, "S": [250]*3, "E": [900]*3, "W": [700]*3},
}
TURN_PROBS = {"straight": 0.6, "left": 0.2, "right": 0.2}

# ---- fixed data split (never touch TEST while tuning) ----
TRAIN = [("medium", 1), ("medium", 2), ("rush", 3), ("rush", 4), ("high", 5)]
VAL   = [("medium", 6), ("rush", 7), ("high", 8)]
TEST  = [(p, s) for p in ["low", "medium", "high", "rush", "asym"]
         for s in range(100, 105)]          # 5 patterns x 5 seeds = 25 runs
# NOTE: 'low' and 'asym' are never seen during evolution.

# ---- prediction ----
BIN_S = 120             # detector bin length (s)
N_LAGS = 4
