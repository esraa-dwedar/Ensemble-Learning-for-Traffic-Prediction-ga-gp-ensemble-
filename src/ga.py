"""Genetic Algorithm: optimise a time-of-day signal plan.

Chromosome : 6 integer genes [gNS_1, gEW_1, gNS_2, gEW_2, gNS_3, gEW_3] (seconds), each in [MIN_GREEN, MAX_GREEN]
Fitness    : mean scalar_cost over the TRAIN scenarios (minimise)
Selection  : tournament (k=3)       Crossover: blend (alpha=0.3) then round, p=0.8
Mutation   : Gaussian (sigma=8s) per gene p=0.2, clipped        Elitism: hall of fame (3)
"""
import random, pickle, os, time, json, sys
import numpy as np
from deap import base, creator, tools
from config import *
from fitness import *
from sim import TimeOfDayPlan

POP, GENS, CXPB, MUTPB = 40, 25, 0.8, 0.2
SEED = 42
CKPT = os.path.join(OUT_DIR, "ga_ckpt.pkl")

creator.create("GAFit", base.Fitness, weights=(-1.0,))
creator.create("GAInd", list, fitness=creator.GAFit)

def evaluate(ind):
    cost, n = eval_controller(lambda: TimeOfDayPlan(ind), TRAIN)
    return cost,

def mutate(ind):
    for i in range(len(ind)):
        if random.random() < MUTPB:
            ind[i] = int(np.clip(round(ind[i] + random.gauss(0, 8)), MIN_GREEN, MAX_GREEN))
    return ind,

def cx(a, b):
    tools.cxBlend(a, b, 0.3)
    for ind in (a, b):
        for i in range(len(ind)):
            ind[i] = int(np.clip(round(ind[i]), MIN_GREEN, MAX_GREEN))
    return a, b

def run(n_proc=2, pop=POP, gens=GENS):
    prepare(TRAIN)
    random.seed(SEED); np.random.seed(SEED)
    tb = base.Toolbox()
    tb.register("gene", random.randint, MIN_GREEN, MAX_GREEN)
    tb.register("ind", tools.initRepeat, creator.GAInd, tb.gene, 6)
    tb.register("select", tools.selTournament, tournsize=3)
    tb.register("mate", cx); tb.register("mutate", mutate)
    pool = get_pool(n_proc)
    tb.register("map", pool.map if pool else map)
    hof = tools.HallOfFame(3)
    if os.path.exists(CKPT):                                   # ---- resume ----
        st = pickle.load(open(CKPT, "rb"))
        popu, log, g0, n_evals = st["pop"], st["log"], st["gen"] + 1, st["n_evals"]
        random.setstate(st["rng"]); hof.update(popu)
        print(f"Resuming from generation {g0}")
    else:
        popu = [tb.ind() for _ in range(pop)]
        log, g0, n_evals = [], 0, 0
        for ind, fit in zip(popu, tb.map(evaluate, popu)):
            ind.fitness.values = fit
        n_evals += len(popu); hof.update(popu)
    t0 = time.time()
    for g in range(g0, gens):
        off = [creator.GAInd(o) for o in tb.select(popu, len(popu))]
        for i in range(0, len(off) - 1, 2):
            if random.random() < CXPB: tb.mate(off[i], off[i + 1])
        for o in off: tb.mutate(o)
        for o in off: del o.fitness.values
        inv = [o for o in off if not o.fitness.valid]
        for o, fit in zip(inv, tb.map(evaluate, inv)): o.fitness.values = fit
        n_evals += len(inv)
        off[0:len(hof.items)] = [creator.GAInd(h) for h in hof.items]   # elitism
        for h, o in zip(hof.items, off): o.fitness.values = h.fitness.values
        popu = off; hof.update(popu)
        fits = [i.fitness.values[0] for i in popu]
        log.append({"gen": g, "best": min(fits), "mean": float(np.mean(fits)), "n_evals": n_evals})
        print(f"gen {g:2d} best {min(fits):7.3f} mean {np.mean(fits):7.3f} evals {n_evals}")
        pickle.dump({"pop": popu, "log": log, "gen": g, "n_evals": n_evals,
                     "rng": random.getstate()}, open(CKPT, "wb"))
    best = list(hof.items[0])
    out = {"best": best, "best_cost": hof.items[0].fitness.values[0], "log": log,
           "fitness_evals": n_evals, "simulations": n_evals * len(TRAIN),
           "seconds": time.time() - t0, "pop": pop, "gens": gens}
    json.dump(out, open(os.path.join(OUT_DIR, "ga_result.json"), "w"), indent=1)
    print("BEST plan [gNS,gEW]x3:", best)
    return out

if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    run(n_proc=n)
