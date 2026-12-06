"""Exports the definition of every generated instance (seeds and QWS row indices of the candidates).
The QWS data themselves are not redistributed; row index = 0-based position of the data row in QWS2.txt."""
import gzip, csv, json
import numpy as np
from qos_model import load_qws, make_instance, exact_optimum
import run_experiments as rx
from run_multi import inst_seed, N_INST
import run_functional as rf

q = load_qws()
with gzip.open("results/instance_candidates_main.csv.gz", "wt", newline="") as fh:
    w = csv.writer(fh); w.writerow(["n", "m", "inst", "seed", "task", "qws_row_indices"])
    for n in rx.N_TASKS:
        for m in rx.N_CANDS:
            for k in range(N_INST):
                s = inst_seed(n, m, k); inst = make_instance(q, n, m, s)
                for t in range(n): w.writerow([n, m, k, json.dumps(s), t, " ".join(map(str, inst.idx[t]))])
G = rf.groups(); names = list(G); fopt_ref = {}
for l in open("results/functional_runs.jsonl"):
    r = json.loads(l); fopt_ref[(r["cond"], r["n"], r["inst"])] = r["fopt"]
with gzip.open("results/instance_candidates_functional.csv.gz", "wt", newline="") as fh:
    w = csv.writer(fh); w.writerow(["condition", "n", "inst", "seed", "task", "group", "qws_row_indices"])
    from qos_model import make_instance_from_idx
    for n in rf.SCEN:
        for k in range(rf.N_INST):
            seed = [4242, n, k]; rng0 = np.random.default_rng(seed)
            chosen = [names[i] for i in rng0.permutation(len(names))[:n]]
            idx = np.stack([rng0.choice(G[g], size=rf.M, replace=False) for g in chosen])
            assert abs(exact_optimum(make_instance_from_idx(q, idx))[0] - fopt_ref[("functional", n, k)]) < 1e-12
            for t in range(n): w.writerow(["functional", n, k, json.dumps(seed), t, chosen[t], " ".join(map(str, idx[t]))])
            inst = make_instance(q, n, rf.M, seed); assert abs(exact_optimum(inst)[0] - fopt_ref[("random", n, k)]) < 1e-12
            for t in range(n): w.writerow(["random", n, k, json.dumps(seed), t, "", " ".join(map(str, inst.idx[t]))])
print("instance definitions exported and cross-checked against stored F_opt values")
