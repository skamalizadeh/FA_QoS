"""Budget-extension study: large instances with 100,000 FEs."""
import json
from multiprocessing import Pool

import numpy as np

import run_experiments as rx
from algorithms import ALGORITHMS
from calibrate import to_kwargs
from qos_model import exact_optimum, load_qws, make_instance

SCEN = [(20, 50), (30, 100)]
MAX_FE = 100_000


def job(args):
    n, m, alg, run = args
    inst = make_instance(load_qws(), n, m, rx.scenario_seed(n, m))
    fopt, _ = exact_optimum(inst)
    kw = to_kwargs(alg, rx.CAL[alg]["config"], n) if alg in rx.CAL else {}
    rng = np.random.default_rng([rx.scenario_seed(n, m), run, 99, list(ALGORITHMS).index(alg)])
    tr = ALGORITHMS[alg](inst, rng, max_fe=MAX_FE, log_every=1000, **kw)
    return {"n": n, "m": m, "alg": alg, "run": run, "gap_pct": 100 * (fopt - tr.best_f) / fopt,
            "optimal": bool(abs(fopt - tr.best_f) < 1e-12)}


if __name__ == "__main__":
    jobs = [(n, m, a, r) for n, m in SCEN for a in ALGORITHMS for r in range(30)]
    with Pool() as p:
        out = p.map(job, jobs, chunksize=2)
    json.dump(out, open("results/budget_runs.json", "w"))
    import pandas as pd
    d = pd.DataFrame(out)
    print(d.groupby(["n", "m", "alg"]).agg(mean=("gap_pct", "mean"), std=("gap_pct", "std"),
                                           hits=("optimal", "sum")).round(3))
