"""One fitness function shared by GA and GP so the comparison is fair. LOWER IS BETTER."""
import multiprocessing as mp
from config import *
from network import build_network, route_file
from sim import run_scenario

W_WAIT, W_QUEUE, W_UNFIN = 1.0, 0.5, 0.1

def scalar_cost(r):
    """avg stopped-seconds/vehicle + 0.5*avg queue + 0.1*vehicles that never got through."""
    return W_WAIT * r["avg_wait"] + W_QUEUE * r["avg_queue"] + W_UNFIN * r["unfinished"]

def prepare(scenarios):
    build_network()
    for p, s in scenarios: route_file(p, s)       # create files once, in the parent

def eval_controller(make_controller, scenarios):
    """Mean cost over scenarios + number of simulations used."""
    costs = [scalar_cost(run_scenario(make_controller(), p, s)) for p, s in scenarios]
    return sum(costs) / len(costs), len(costs)

def get_pool(n_proc):
    """Process pool via 'fork' (Linux/macOS/Colab). Windows has no fork: fall back to serial execution."""
    if n_proc > 1 and "fork" in mp.get_all_start_methods():
        return mp.get_context("fork").Pool(n_proc)
    if n_proc > 1:
        print("[info] 'fork' not available on this OS - running serially (results are identical, just slower)")
    return None
