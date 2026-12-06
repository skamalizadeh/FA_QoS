"""Main experiments: 12 scenarios x 5 algorithms x 30 independent runs,
plus a weight-sensitivity study. Results are written to results/."""
import json
import time
from multiprocessing import Pool

import numpy as np

from algorithms import ALGORITHMS
from calibrate import to_kwargs
from qos_model import exact_optimum, load_qws, make_instance

N_TASKS = [5, 10, 20, 30]
N_CANDS = [25, 50, 100]
RUNS = 30
MAX_FE = 20000
LOG_EVERY = 200
WEIGHT_PROFILES = {
    "balanced": (0.25, 0.25, 0.25, 0.25),
    "time-critical": (0.55, 0.15, 0.15, 0.15),
    "dependability": (0.10, 0.10, 0.40, 0.40),
}

with open("results/calibration.json") as fh:
    CAL = json.load(fh)


def scenario_seed(n, m):
    return 1000 * n + m


def job(args):
    study, n, m, profile, alg, run = args
    qws = load_qws()
    inst = make_instance(qws, n, m, scenario_seed(n, m), WEIGHT_PROFILES[profile])
    fopt, _ = exact_optimum(inst)
    kwargs = to_kwargs(alg, CAL[alg]["config"], n) if alg in CAL else {}
    rng = np.random.default_rng([scenario_seed(n, m), run, list(ALGORITHMS).index(alg)])
    t0 = time.perf_counter()
    tr = ALGORITHMS[alg](inst, rng, max_fe=MAX_FE, log_every=LOG_EVERY, **kwargs)
    elapsed = time.perf_counter() - t0
    trace = np.asarray(tr.trace)
    gaps = 100 * (fopt - trace) / fopt
    hit = np.where(gaps <= 1.0)[0]
    return {
        "study": study, "n": n, "m": m, "profile": profile, "alg": alg, "run": run,
        "fopt": fopt, "best": tr.best_f, "gap_pct": 100 * (fopt - tr.best_f) / fopt,
        "optimal": bool(abs(fopt - tr.best_f) < 1e-12),
        "fe_to_1pct": int((hit[0] + 1) * LOG_EVERY) if len(hit) else None,
        "time_s": elapsed, "trace": trace.tolist(),
    }


def main():
    jobs = []
    for n in N_TASKS:
        for m in N_CANDS:
            for alg in ALGORITHMS:
                for r in range(RUNS):
                    jobs.append(("main", n, m, "balanced", alg, r))
    for profile in ("time-critical", "dependability"):
        for alg in ALGORITHMS:
            for r in range(RUNS):
                jobs.append(("weights", 20, 50, profile, alg, r))
    t0 = time.time()
    with Pool() as pool:
        out = pool.map(job, jobs, chunksize=4)
    with open("results/runs.json", "w") as fh:
        json.dump(out, fh)
    print(f"Finished {len(out)} runs in {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
