"""Budget extension on the multi-instance design: 100,000 FEs for GA, DFA and DFA with constant step,
scenarios (20,50) and (30,100), the same 20 instances x 5 runs as the 20,000-FE study."""
import json, time
from multiprocessing import Pool
import numpy as np
from algorithms import genetic, discrete_firefly
from calibrate import to_kwargs
from qos_model import exact_optimum, load_qws, make_instance
import run_experiments as rx
from run_multi import inst_seed, N_INST, RUNS

BUDGET = 100000
SCEN = [(20, 50), (30, 100)]
VAR = {"GA": (genetic, "GA", {}), "DFA": (discrete_firefly, "DFA", {}),
       "DFA_const": (discrete_firefly, "DFA", {"alpha_decay": 1.0})}
_Q = None

def job(args):
    global _Q
    n, m, k = args
    if _Q is None: _Q = load_qws()
    inst = make_instance(_Q, n, m, inst_seed(n, m, k)); fopt, _ = exact_optimum(inst); rows = []
    for vi, (name, (fn, base, extra)) in enumerate(VAR.items()):
        kw = to_kwargs(base, rx.CAL[base]["config"], n); kw.update(extra)
        for r in range(RUNS):
            rng = np.random.default_rng([rx.scenario_seed(n, m), k, r, 200 + vi])
            tr = fn(inst, rng, max_fe=BUDGET, log_every=1000, **kw)
            rows.append({"n": n, "m": m, "inst": k, "alg": name, "run": r, "gap_pct": 100 * (fopt - tr.best_f) / fopt,
                         "optimal": bool(abs(fopt - tr.best_f) < 1e-12), "fe_used": int(tr.fe)})
    return rows

if __name__ == "__main__":
    t0 = time.time()
    with Pool() as p, open("results/budget_multi.jsonl", "w") as fh:
        for rows in p.imap_unordered(job, [(n, m, k) for n, m in SCEN for k in range(N_INST)]):
            for r in rows: fh.write(json.dumps(r) + "\n")
    print("DONE", time.time() - t0)
