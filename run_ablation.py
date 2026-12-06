"""Ablation of the DFA randomisation schedule (alpha decay 0.97 vs constant alpha)."""
import json
from multiprocessing import Pool

import numpy as np
import pandas as pd

import run_experiments as rx
from algorithms import discrete_firefly
from calibrate import to_kwargs
from qos_model import exact_optimum, load_qws, make_instance

SCEN = [(10, 25), (20, 25), (20, 50), (20, 100), (30, 25), (30, 50), (30, 100)]


def job(args):
    n, m, decay, budget, run = args
    inst = make_instance(load_qws(), n, m, rx.scenario_seed(n, m))
    fopt, _ = exact_optimum(inst)
    kw = to_kwargs("DFA", rx.CAL["DFA"]["config"], n)
    rng = np.random.default_rng([rx.scenario_seed(n, m), run, 7])
    tr = discrete_firefly(inst, rng, max_fe=budget, log_every=1000, alpha_decay=decay, **kw)
    return {"n": n, "m": m, "decay": decay, "budget": budget, "run": run,
            "gap_pct": 100 * (fopt - tr.best_f) / fopt, "optimal": bool(abs(fopt - tr.best_f) < 1e-12)}


if __name__ == "__main__":
    jobs = [(n, m, d, 20000, r) for n, m in SCEN for d in (0.97, 1.0) for r in range(30)]
    jobs += [(n, m, 1.0, 100000, r) for n, m in [(20, 50), (30, 100)] for r in range(30)]
    with Pool() as p:
        out = p.map(job, jobs, chunksize=2)
    json.dump(out, open("results/ablation_runs.json", "w"))
    d = pd.DataFrame(out)
    print(d.groupby(["budget", "n", "m", "decay"]).agg(mean=("gap_pct", "mean"), std=("gap_pct", "std"),
                                                         hits=("optimal", "sum")).round(3))
