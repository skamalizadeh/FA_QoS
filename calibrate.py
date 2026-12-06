"""Parameter calibration on instances that are NOT used in the main experiments.

Every algorithm receives the same tuning effort: a full-factorial grid over
its main parameters, 5 runs on each of 3 calibration instances. The selected
configuration maximises the mean normalised utility F/F* (F* = exact optimum).
"""
import itertools
import json
from multiprocessing import Pool

import numpy as np

from algorithms import ALGORITHMS
from qos_model import exact_optimum, load_qws, make_instance

CAL_SCENARIOS = [(10, 50, 9001), (20, 50, 9002), (30, 100, 9003)]
RUNS = 5
MAX_FE = 20000

GRIDS = {
    "FA": {"pop": [8, 15, 25], "alpha0": [0.25, 0.5, 1.0], "gamma_scale": [5.0, 20.0, 50.0, 100.0]},
    "DFA": {"pop": [8, 15, 25], "alpha_scale": [0.25, 0.5, 1.0], "gamma": [0.5, 1.0, 3.0]},
    "PSO": {"pop": [25, 50, 100], "vmax": [0.05, 0.1, 0.2], "w": [0.5, 0.7298]},
    "GA": {"pop": [20, 50, 100], "pm_scale": [0.5, 1.0, 2.0], "tour": [2, 4]},
}


def to_kwargs(alg, cfg, n):
    cfg = dict(cfg)
    if alg == "FA":
        cfg["gamma"] = cfg.pop("gamma_scale") / n
    if alg == "DFA":
        cfg["alpha0"] = cfg.pop("alpha_scale") / n
    if alg == "GA":
        cfg["pm"] = cfg.pop("pm_scale") / n
    return cfg


def job(args):
    alg, cfg = args
    qws = load_qws()
    scores = []
    for n, m, seed in CAL_SCENARIOS:
        inst = make_instance(qws, n, m, seed)
        fopt, _ = exact_optimum(inst)
        for r in range(RUNS):
            rng = np.random.default_rng(10_000 * seed + r)
            tr = ALGORITHMS[alg](inst, rng, max_fe=MAX_FE, **to_kwargs(alg, cfg, n))
            scores.append(tr.best_f / fopt)
    return alg, cfg, float(np.mean(scores))


def main():
    jobs = []
    for alg, grid in GRIDS.items():
        keys = list(grid)
        for vals in itertools.product(*grid.values()):
            jobs.append((alg, dict(zip(keys, vals))))
    with Pool() as pool:
        results = pool.map(job, jobs)
    best = {}
    for alg, cfg, s in results:
        if alg not in best or s > best[alg][1]:
            best[alg] = (cfg, s)
    out = {alg: {"config": cfg, "mean_ratio": s} for alg, (cfg, s) in best.items()}
    out["_all"] = [{"alg": a, "config": c, "mean_ratio": s} for a, c, s in results]
    with open("results/calibration.json", "w") as fh:
        json.dump(out, fh, indent=2)
    for alg in GRIDS:
        print(f"{alg}: best config {out[alg]['config']} mean F/F* = {out[alg]['mean_ratio']:.4f}")


if __name__ == "__main__":
    main()
