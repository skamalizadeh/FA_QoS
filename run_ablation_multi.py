"""Component ablation of DFA on the multi-instance design (same 240 instances as run_multi.py).

2x2 factorial: representation+move {random-key/continuous attraction, discrete/copy} x acceptance {always, greedy}
  FA (canonical)      random-key, always   -> taken from multi_runs.jsonl
  FA_greedy           random-key, greedy
  DFA_always          discrete,   always
  DFA (full)          discrete,   greedy   -> taken from multi_runs.jsonl
plus: DFA_noabsorb (no copy from brighter firefly, mutation + greedy only) and DFA_const (constant alpha)."""
import json, os, time
from multiprocessing import Pool
import numpy as np
from algorithms import firefly, discrete_firefly
from calibrate import to_kwargs
from qos_model import exact_optimum, load_qws, make_instance
import run_experiments as rx
from run_multi import inst_seed, N_INST, RUNS, MAX_FE, LOG_EVERY

OUT = "results/ablation_multi.jsonl"
VARIANTS = {
    "FA_greedy": (firefly, "FA", {"accept": "greedy"}),
    "DFA_always": (discrete_firefly, "DFA", {"accept": "always"}),
    "DFA_noabsorb": (discrete_firefly, "DFA", {"absorb": False}),
    "DFA_const": (discrete_firefly, "DFA", {"alpha_decay": 1.0}),
}
_Q = None

def group(args):
    global _Q
    n, m, k = args
    if _Q is None: _Q = load_qws()
    inst = make_instance(_Q, n, m, inst_seed(n, m, k)); fopt, _ = exact_optimum(inst)
    rows = []
    for vi, (name, (fn, base, extra)) in enumerate(VARIANTS.items()):
        kw = to_kwargs(base, rx.CAL[base]["config"], n); kw.update(extra)
        for r in range(RUNS):
            rng = np.random.default_rng([rx.scenario_seed(n, m), k, r, 100 + vi])
            tr = fn(inst, rng, max_fe=MAX_FE, log_every=LOG_EVERY, **kw)
            rows.append({"n": n, "m": m, "inst": k, "alg": name, "run": r, "fopt": fopt, "best": tr.best_f,
                         "gap_pct": 100 * (fopt - tr.best_f) / fopt, "optimal": bool(abs(fopt - tr.best_f) < 1e-12),
                         "fe_used": int(tr.fe)})
    return rows

if __name__ == "__main__":
    done = set()
    if os.path.exists(OUT):
        for l in open(OUT):
            r = json.loads(l); done.add((r["n"], r["m"], r["inst"]))
    todo = sorted([(n, m, k) for n in rx.N_TASKS for m in rx.N_CANDS for k in range(N_INST) if (n, m, k) not in done],
                  key=lambda g: -g[0] * g[1])
    print(len(todo), "groups", flush=True); t0 = time.time()
    with Pool() as p, open(OUT, "a") as fh:
        for i, rows in enumerate(p.imap_unordered(group, todo), 1):
            for r in rows: fh.write(json.dumps(r) + "\n")
            fh.flush()
            if i % 20 == 0: print(i, f"{time.time()-t0:.0f}s", flush=True)
    print("DONE", time.time() - t0, flush=True)
