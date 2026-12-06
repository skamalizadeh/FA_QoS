"""Weight-sensitivity study: 8 weight profiles x 4 scenarios x 10 instances x 5 algorithms x 5 runs.
Calibrated parameters are kept fixed; F_opt is recomputed for every profile by the exact solver."""
import json, os, time
from multiprocessing import Pool
import numpy as np
from algorithms import ALGORITHMS
from calibrate import to_kwargs
from qos_model import exact_optimum, load_qws, make_instance
import run_experiments as rx
from run_multi import inst_seed, RUNS, MAX_FE, LOG_EVERY

PROFILES = {  # RT, TP, A, R
    "balanced": (0.25, 0.25, 0.25, 0.25), "time-critical": (0.55, 0.15, 0.15, 0.15),
    "throughput-critical": (0.15, 0.55, 0.15, 0.15), "availability-critical": (0.15, 0.15, 0.55, 0.15),
    "reliability-critical": (0.15, 0.15, 0.15, 0.55), "time-throughput": (0.40, 0.40, 0.10, 0.10),
    "dependability": (0.10, 0.10, 0.40, 0.40), "mixed": (0.35, 0.15, 0.25, 0.25)}
SCEN = [(5, 25), (10, 50), (20, 50), (30, 100)]
N_INST = 10
OUT = "results/weights_multi.jsonl"
_Q = None

def group(args):
    global _Q
    n, m, k, prof = args
    if _Q is None: _Q = load_qws()
    inst = make_instance(_Q, n, m, inst_seed(n, m, k), PROFILES[prof]); fopt, _ = exact_optimum(inst)
    rows = []
    for ai, alg in enumerate(ALGORITHMS):
        kw = to_kwargs(alg, rx.CAL[alg]["config"], n) if alg in rx.CAL else {}
        for r in range(RUNS):
            rng = np.random.default_rng([rx.scenario_seed(n, m), k, r, ai, 77])
            tr = ALGORITHMS[alg](inst, rng, max_fe=MAX_FE, log_every=LOG_EVERY, **kw)
            rows.append({"n": n, "m": m, "inst": k, "profile": prof, "alg": alg, "run": r, "fopt": fopt,
                         "gap_pct": 100 * (fopt - tr.best_f) / fopt, "fe_used": int(tr.fe)})
    return rows

if __name__ == "__main__":
    done = set()
    if os.path.exists(OUT):
        for l in open(OUT):
            r = json.loads(l); done.add((r["n"], r["m"], r["inst"], r["profile"]))
    todo = sorted([(n, m, k, p) for n, m in SCEN for k in range(N_INST) for p in PROFILES if (n, m, k, p) not in done],
                  key=lambda g: -g[0] * g[1])
    print(len(todo), "groups", flush=True); t0 = time.time()
    with Pool() as p, open(OUT, "a") as fh:
        for i, rows in enumerate(p.imap_unordered(group, todo), 1):
            for r in rows: fh.write(json.dumps(r) + "\n")
            fh.flush()
            if i % 40 == 0: print(i, f"{time.time()-t0:.0f}s", flush=True)
    print("DONE", time.time() - t0, flush=True)
