"""Supplementary experiment with functional groups.
Each abstract task is a real functional group (e.g. SMS gateways); its m candidates are drawn from that group.
Control: random candidates from the whole QWS with the same (n, m). 20 instances x 5 runs x 5 algorithms."""
import csv, json, os, time
from collections import defaultdict
from multiprocessing import Pool
import numpy as np
from algorithms import ALGORITHMS
from calibrate import to_kwargs
from qos_model import exact_optimum, load_qws, make_instance, make_instance_from_idx
import run_experiments as rx

M = 9                      # size of the smallest group
SCEN = [5, 10]             # number of tasks (each task = a different functional group)
N_INST, RUNS, MAX_FE, LOG_EVERY = 20, 5, 20000, 200
OUT = "results/functional_runs.jsonl"
_Q = _G = None

def groups():
    g = defaultdict(list)
    for r in csv.DictReader(open("results/functional_groups.csv")): g[r["group"]].append(int(r["qws_row_index"]))
    return dict(g)

def group_job(args):
    global _Q, _G
    cond, n, k = args
    if _Q is None: _Q, _G = load_qws(), groups()
    seed = [4242, n, k]
    rng0 = np.random.default_rng(seed)
    if cond == "functional":
        names = list(_G); chosen = [names[i] for i in rng0.permutation(len(names))[:n]]
        idx = np.stack([rng0.choice(_G[g], size=M, replace=False) for g in chosen])
        inst = make_instance_from_idx(_Q, idx)
    else:
        inst = make_instance(_Q, n, M, seed)
    fopt, _ = exact_optimum(inst); rows = []
    for ai, alg in enumerate(ALGORITHMS):
        kw = to_kwargs(alg, rx.CAL[alg]["config"], n) if alg in rx.CAL else {}
        for r in range(RUNS):
            rng = np.random.default_rng([4242, n, k, r, ai, 1 if cond == "functional" else 0])
            tr = ALGORITHMS[alg](inst, rng, max_fe=MAX_FE, log_every=LOG_EVERY, **kw)
            rows.append({"cond": cond, "n": n, "m": M, "inst": k, "alg": alg, "run": r, "fopt": fopt,
                         "gap_pct": 100 * (fopt - tr.best_f) / fopt, "fe_used": int(tr.fe)})
    return rows

if __name__ == "__main__":
    todo = [(c, n, k) for c in ("functional", "random") for n in SCEN for k in range(N_INST)]
    t0 = time.time()
    with Pool() as p, open(OUT, "w") as fh:
        for rows in p.imap_unordered(group_job, todo):
            for r in rows: fh.write(json.dumps(r) + "\n")
    print("DONE", time.time() - t0)
