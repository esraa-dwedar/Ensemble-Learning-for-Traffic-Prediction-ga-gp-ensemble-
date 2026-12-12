"""Genetic Programming: evolve a switching rule.

The tree maps  (qG, qR, wG, wR, el)  ->  score ;  'switch phase' when score > 0.
  qG/qR = queued vehicles on the GREEN / RED side, wG/wR = summed waiting time (s) on each side,
  el    = seconds the current green has lasted.
Functions (8): add, sub, mul, pdiv (protected), max, min, neg, if_gt(a,b,x,y)
Terminals    : the 5 inputs + ephemeral constant in [-10, 10]
Fitness      : mean scalar_cost over TRAIN  +  PARSIMONY * tree size   (minimise)
Constraints  : tree depth <= 6 (enforced on crossover & mutation).
               Min/max green, yellow and all-red are enforced OUTSIDE the tree by the safety layer.
Selection    : tournament (k=3), crossover: one-point (p=0.8), mutation: uniform subtree (p=0.2), elitism: 3
"""
import operator, random, pickle, os, time, json, sys
import numpy as np
from deap import base, creator, tools, gp
from config import *
from fitness import *
from sim import GPController

POP, GENS, CXPB, MUTPB = 40, 25, 0.8, 0.2     # same budget as GA: 40 x 25 individuals
PARSIMONY, MAX_DEPTH, SEED = 0.02, 6, 42
CKPT = os.path.join(OUT_DIR, "gp_ckpt.pkl")

def pdiv(a, b): return a / b if abs(b) > 1e-3 else 1.0
def if_gt(a, b, x, y): return x if a > b else y

pset = gp.PrimitiveSet("MAIN", 5)
READABLE = {"ARG0": "qG", "ARG1": "qR", "ARG2": "wG", "ARG3": "wR", "ARG4": "el"}
for f, n in [(operator.add, 2), (operator.sub, 2), (operator.mul, 2), (pdiv, 2),
             (max, 2), (min, 2), (operator.neg, 1), (if_gt, 4)]:
    pset.addPrimitive(f, n, name=getattr(f, "__name__", str(f)))
def rand_const(): return round(random.uniform(-10, 10), 1)
pset.addEphemeralConstant("c", rand_const)

creator.create("GPFit", base.Fitness, weights=(-1.0,))
creator.create("GPInd", gp.PrimitiveTree, fitness=creator.GPFit)

def make_ctrl(ind):
    return GPController(gp.compile(ind, pset))

def raw_cost(ind, scenarios=TRAIN):
    try:
        return eval_controller(lambda: make_ctrl(ind), scenarios)[0]
    except (OverflowError, ZeroDivisionError, ValueError):
        return 1e6

def evaluate(ind):
    return raw_cost(ind) + PARSIMONY * len(ind),

def to_infix(node_list, pset=pset):
    """Readable form of a tree."""
    def rec(i):
        n = node_list[i]
        if n.arity == 0: return READABLE.get(str(n.value), str(n.value)), i + 1
        args, j = [], i + 1
        for _ in range(n.arity):
            s, j = rec(j); args.append(s)
        sym = {"add": "+", "sub": "-", "mul": "*", "pdiv": "/"}.get(n.name)
        if sym: return f"({args[0]} {sym} {args[1]})", j
        return f"{n.name}({', '.join(args)})", j
    return rec(0)[0]

def run(n_proc=2, pop=POP, gens=GENS):
    prepare(TRAIN)
    random.seed(SEED); np.random.seed(SEED)
    tb = base.Toolbox()
    tb.register("expr", gp.genHalfAndHalf, pset=pset, min_=1, max_=3)
    tb.register("ind", tools.initIterate, creator.GPInd, tb.expr)
    tb.register("select", tools.selTournament, tournsize=3)
    tb.register("mate", gp.cxOnePoint)
    tb.register("expr_mut", gp.genFull, min_=0, max_=2)
    tb.register("mutate", gp.mutUniform, expr=tb.expr_mut, pset=pset)
    for op in ("mate", "mutate"):
        tb.decorate(op, gp.staticLimit(operator.attrgetter("height"), MAX_DEPTH))
    pool = get_pool(n_proc)
    mp_map = pool.map if pool else map
    hof = tools.HallOfFame(3)
    if os.path.exists(CKPT):
        st = pickle.load(open(CKPT, "rb"))
        popu, log, g0, n_evals = st["pop"], st["log"], st["gen"] + 1, st["n_evals"]
        random.setstate(st["rng"]); hof.update(popu); print(f"Resuming from generation {g0}")
    else:
        popu = [tb.ind() for _ in range(pop)]; log, g0, n_evals = [], 0, 0
        for ind, fit in zip(popu, mp_map(evaluate, popu)): ind.fitness.values = fit
        n_evals += len(popu); hof.update(popu)
    t0 = time.time()
    for g in range(g0, gens):
        off = [creator.GPInd(o) for o in tb.select(popu, len(popu))]
        for i in range(0, len(off) - 1, 2):
            if random.random() < CXPB:
                off[i], off[i + 1] = tb.mate(off[i], off[i + 1])
        for i in range(len(off)):
            if random.random() < MUTPB: off[i], = tb.mutate(off[i])
        for o in off: 
            if hasattr(o.fitness, "values"): del o.fitness.values
        inv = [o for o in off if not o.fitness.valid]
        for o, fit in zip(inv, mp_map(evaluate, inv)): o.fitness.values = fit
        n_evals += len(inv)
        elite = [creator.GPInd(h) for h in hof.items]
        for e, h in zip(elite, hof.items): e.fitness.values = h.fitness.values
        off[:len(elite)] = elite
        popu = off; hof.update(popu)
        fits = [i.fitness.values[0] for i in popu]
        log.append({"gen": g, "best": min(fits), "mean": float(np.mean(fits)),
                    "avg_size": float(np.mean([len(i) for i in popu])), "n_evals": n_evals})
        print(f"gen {g:2d} best {min(fits):7.3f} mean {np.mean(fits):7.3f} size {log[-1]['avg_size']:.1f} evals {n_evals}")
        pickle.dump({"pop": popu, "log": log, "gen": g, "n_evals": n_evals,
                     "rng": random.getstate()}, open(CKPT, "wb"))
    best = hof.items[0]
    out = {"best_tree": str(best), "best_infix": to_infix(best), "size": len(best),
           "depth": best.height, "train_cost": raw_cost(best), "log": log,
           "fitness_evals": n_evals, "simulations": n_evals * len(TRAIN),
           "seconds": time.time() - t0, "pop": pop, "gens": gens}
    json.dump(out, open(os.path.join(OUT_DIR, "gp_result.json"), "w"), indent=1)
    print("BEST rule: switch when", out["best_infix"], "> 0")
    return out

def load_best():
    r = json.load(open(os.path.join(OUT_DIR, "gp_result.json")))
    return creator.GPInd.from_string(r["best_tree"], pset)

if __name__ == "__main__":
    run(n_proc=int(sys.argv[1]) if len(sys.argv) > 1 else 2)
