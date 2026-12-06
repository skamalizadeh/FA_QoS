"""Multi-instance experiment: 12 scenarios x 20 independent instances x 5 algorithms x 5 runs.

Instance k=0 of every scenario is the instance used in the original single-instance study;
k=1..19 are new independent draws. Results are appended per (n, m, k) group to
results/multi_runs.jsonl so that an interrupted run can be resumed."""
import json, os, sys, time
from multiprocessing import Pool
import numpy as np
from algorithms import ALGORITHMS
from calibrate import to_kwargs
from qos_model import exact_optimum, load_qws, make_instance
import run_experiments as rx

N_TASKS, N_CANDS = rx.N_TASKS, rx.N_CANDS
N_INST, RUNS, MAX_FE, LOG_EVERY = 20, 5, 20000, 200
OUT = "results/multi_runs.jsonl"
_QWS = None

def inst_seed(n, m, k):
    s = rx.scenario_seed(n, m)
    return s if k == 0 else [s, k]

def group(args):
    global _QWS
    n, m, k = args
    if _QWS is None: _QWS = load_qws()
    inst = make_instance(_QWS, n, m, inst_seed(n, m, k))
    fopt, _ = exact_optimum(inst)
    rows = []
    for ai, alg in enumerate(ALGORITHMS):
        kw = to_kwargs(alg, rx.CAL[alg]["config"], n) if alg in rx.CAL else {}
        for r in range(RUNS):
            rng = np.random.default_rng([rx.scenario_seed(n, m), k, r, ai])
            t0 = time.perf_counter()
            tr = ALGORITHMS[alg](inst, rng, max_fe=MAX_FE, log_every=LOG_EVERY, **kw)
            el = time.perf_counter() - t0
            trace = np.asarray(tr.trace); gaps = 100 * (fopt - trace) / fopt
            hit = np.where(gaps <= 1.0)[0]
            rows.append({"n": n, "m": m, "inst": k, "alg": alg, "run": r, "fopt": fopt,
                         "best": tr.best_f, "gap_pct": 100 * (fopt - tr.best_f) / fopt,
                         "optimal": bool(abs(fopt - tr.best_f) < 1e-12),
                         "fe_used": int(tr.fe), "fe_to_1pct": int((hit[0] + 1) * LOG_EVERY) if len(hit) else None,
                         "time_s": el, "trace": trace.tolist()})
    return rows

if __name__ == "__main__":
    done = set()
    if os.path.exists(OUT):
        for line in open(OUT):
            r = json.loads(line); done.add((r["n"], r["m"], r["inst"]))
    todo = [(n, m, k) for n in N_TASKS for m in N_CANDS for k in range(N_INST) if (n, m, k) not in done]
    todo.sort(key=lambda g: -g[0] * g[1])
    print(f"{len(todo)} groups to run", flush=True)
    t0 = time.time()
    with Pool() as p, open(OUT, "a") as fh:
        for i, rows in enumerate(p.imap_unordered(group, todo), 1):
            for r in rows: fh.write(json.dumps(r) + "\n")
            fh.flush()
            if i % 10 == 0: print(f"{i}/{len(todo)} groups, {time.time()-t0:.0f}s", flush=True)
    print("DONE", time.time() - t0, flush=True)
