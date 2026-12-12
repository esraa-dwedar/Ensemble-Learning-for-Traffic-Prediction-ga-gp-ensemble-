"""Simulation core: runs one scenario under a controller, with a shared safety layer.

NOTE on metrics: by default avg_wait / avg_queue are sampled once per decision step, so the seconds spent in
yellow / all-red (4 s per switch) are NOT counted. Controllers that switch more often are therefore measured on
fewer seconds. run_scenario(..., fine_metrics=True) counts every second; sensitivity.py reports both versions.

A controller is any object with:
    reset(info)                      -> called at start
    want_switch(obs, t, elapsed)     -> bool, asked every second once MIN_GREEN has passed
Controllers never touch the signal directly; the SafetyLayer enforces
min green / max green / yellow / all-red, so no controller (esp. GP) can flicker lights.
"""
import os
try:
    import libsumo as traci
except ImportError:
    import traci
from config import *
from network import build_network, route_file

NS_PHASE, EW_PHASE = 0, 1
_cache = {}

def _link_states():
    """Build signal state strings for NS-green / EW-green from the network's own links."""
    links = traci.trafficlight.getControlledLinks(TLS_ID)
    n = len(links)
    left = {"N": "E", "S": "W", "E": "S", "W": "N"}
    green, yellow, red = {}, {}, "r" * n
    for ph, group in ((NS_PHASE, NS), (EW_PHASE, EW)):
        g, y = [], []
        for i in range(n):
            inl, outl, _ = links[i][0]
            o, d = inl[0], outl[0]
            if o in group:
                is_left = left[o] == d
                g.append("g" if is_left else "G"); y.append("y")
            else:
                g.append("r"); y.append("r")
        green[ph], yellow[ph] = "".join(g), "".join(y)
    return green, yellow, red

class Obs:
    """What controllers can see (per approach): queue, waiting time, plus phase info."""
    def __init__(self): self.q, self.w, self.phase, self.counts, self.bin = {}, {}, 0, {}, 0

def run_scenario(controller, pattern, seed, collect_counts=False, horizon=HORIZON, route=None, trace=False, fine_metrics=False):
    build_network()
    rou = route or route_file(pattern, seed)
    cmd = ["sumo", "-n", NET_FILE, "-r", rou, "--seed", str(seed), "--no-step-log",
           "--no-warnings", "--time-to-teleport", "-1", "--end", str(horizon + 600),
           "--step-length", "1"]
    traci.start(cmd)
    try:
        green, yellow, red = _link_states()
        lanes = {a: [f"{a}_in_0", f"{a}_in_1"] for a in APPROACHES}
        controller.reset({"horizon": horizon})
        phase, elapsed, t = NS_PHASE, 0, 0
        traci.trafficlight.setRedYellowGreenState(TLS_ID, green[phase])
        # bookkeeping
        depart, tt = {}, []
        halted_sec, queue_sum, switches, inserted = 0, 0, 0, 0
        q_trace = []
        counts = {a: [0] * (horizon // BIN_S + 1) for a in APPROACHES}
        seen_on = set()
        obs = Obs(); obs.counts = counts
        while t < horizon:
            # ---- observe ----
            for a in APPROACHES:
                q, w = 0, 0.0
                for ln in lanes[a]:
                    q += traci.lane.getLastStepHaltingNumber(ln)
                    for v in traci.lane.getLastStepVehicleIDs(ln):
                        w += traci.vehicle.getWaitingTime(v)
                        if v not in seen_on:      # detector: first time seen on an incoming lane
                            seen_on.add(v); counts[a][min(t // BIN_S, len(counts[a]) - 1)] += 1
                obs.q[a], obs.w[a] = q, w
            obs.phase = phase; obs.bin = t // BIN_S
            queue_sum += sum(obs.q.values())
            q_trace.append((t, sum(obs.q.values())))
            halted_sec += sum(obs.q.values())
            # ---- decide (safety layer) ----
            switch = False
            if elapsed >= MAX_GREEN:
                switch = True
            elif elapsed >= MIN_GREEN:
                switch = bool(controller.want_switch(obs, t, elapsed))
            if switch:
                switches += 1
                traci.trafficlight.setRedYellowGreenState(TLS_ID, yellow[phase])
                for _ in range(YELLOW):
                    traci.simulationStep(); t += 1
                    tt, inserted = _book(tt, depart, t, inserted)
                    if fine_metrics: queue_sum, halted_sec = _extra(lanes, queue_sum, halted_sec)
                traci.trafficlight.setRedYellowGreenState(TLS_ID, red)
                for _ in range(ALL_RED):
                    traci.simulationStep(); t += 1
                    tt, inserted = _book(tt, depart, t, inserted)
                    if fine_metrics: queue_sum, halted_sec = _extra(lanes, queue_sum, halted_sec)
                phase = 1 - phase; elapsed = 0
                traci.trafficlight.setRedYellowGreenState(TLS_ID, green[phase])
            traci.simulationStep(); t += 1; elapsed += 1
            tt, inserted = _book(tt, depart, t, inserted)
        in_net = traci.vehicle.getIDCount()
        # waiting of cars still in network at the end
        final_wait = sum(traci.vehicle.getWaitingTime(v) for v in traci.vehicle.getIDList())
    finally:
        traci.close()
    arrived = len(tt)
    res = {
        "avg_wait": halted_sec / max(inserted, 1),         # stopped-seconds per vehicle
        "avg_queue": queue_sum / horizon,                  # halted vehicles, mean over time
        "throughput": arrived,
        "avg_travel": (sum(tt) / arrived) if arrived else float(horizon),
        "unfinished": in_net,
        "final_queue": sum(obs.q.values()),
        "switches": switches,
    }
    if collect_counts: res["counts"] = counts
    if trace: res["trace"] = q_trace
    return res

def _extra(lanes, queue_sum, halted_sec):
    """Optional: count halted vehicles during yellow / all-red seconds too (see fine_metrics)."""
    q = sum(traci.lane.getLastStepHaltingNumber(ln) for a in APPROACHES for ln in lanes[a])
    return queue_sum + q, halted_sec + q

def _book(tt, depart, t, inserted):
    for v in traci.simulation.getDepartedIDList():
        depart[v] = t; inserted += 1
    for v in traci.simulation.getArrivedIDList():
        tt.append(t - depart.get(v, t))
    return tt, inserted

# ----------------------------------------------------------------- controllers
class FixedTime:
    """Baseline: same green for NS and EW all the time. (30/30 by default)"""
    def __init__(self, g_ns=30, g_ew=30): self.g = {NS_PHASE: g_ns, EW_PHASE: g_ew}
    def reset(self, info): pass
    def want_switch(self, obs, t, elapsed): return elapsed >= self.g[obs.phase]

class TimeOfDayPlan:
    """GA phenotype: green times [gNS, gEW] for each third of the horizon."""
    def __init__(self, genes, horizon=HORIZON):
        self.genes, self.h = [int(round(g)) for g in genes], horizon
    def reset(self, info): self.h = info["horizon"]
    def want_switch(self, obs, t, elapsed):
        seg = min(int(t // (self.h / 3)), 2)
        return elapsed >= self.genes[2 * seg + obs.phase]

class Actuated:
    """Stronger baseline: extend green while the green side has a queue and the red side waits less."""
    def reset(self, info): pass
    def want_switch(self, obs, t, elapsed):
        g, r = (NS, EW) if obs.phase == NS_PHASE else (EW, NS)
        qg = sum(obs.q[a] for a in g); qr = sum(obs.q[a] for a in r)
        return qg == 0 or (qr > 0 and qr >= 2 * qg + 2)

class GPController:
    """GP phenotype: compiled tree returns a score; switch when score > 0."""
    def __init__(self, func): self.f = func
    def reset(self, info): pass
    def want_switch(self, obs, t, elapsed):
        g, r = (NS, EW) if obs.phase == NS_PHASE else (EW, NS)
        args = (sum(obs.q[a] for a in g), sum(obs.q[a] for a in r),
                sum(obs.w[a] for a in g), sum(obs.w[a] for a in r), elapsed)
        return self.f(*args) > 0
