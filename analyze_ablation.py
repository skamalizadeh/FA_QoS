import gzip, json, numpy as np, pandas as pd
from scipy import stats
ab = pd.DataFrame([json.loads(l) for l in open("results/ablation_multi.jsonl")])
mu = pd.DataFrame([{k: v for k, v in json.loads(l).items() if k != "trace"} for l in gzip.open("results/multi_runs.jsonl.gz", "rt")])
mu = mu[mu.alg.isin(["FA", "DFA"])]
d = pd.concat([ab, mu[ab.columns.intersection(mu.columns)]], ignore_index=True)
print("FE used:", sorted(d.fe_used.unique()))
inst = d.groupby(["n", "m", "inst", "alg"]).gap_pct.mean().unstack("alg").reset_index()
inst.to_csv("results/ablation_instance_gaps.csv", index=False)
CON = {"representation | greedy  (FA_greedy - DFA)": ("FA_greedy", "DFA"),
       "representation | always  (FA - DFA_always)": ("FA", "DFA_always"),
       "acceptance | discrete  (DFA_always - DFA)": ("DFA_always", "DFA"),
       "acceptance | random-key (FA - FA_greedy)": ("FA", "FA_greedy"),
       "absorption (DFA_noabsorb - DFA)": ("DFA_noabsorb", "DFA"),
       "constant step (DFA_const - DFA)": ("DFA_const", "DFA")}
rows = []
for (n, m), g in inst.groupby(["n", "m"]):
    for name, (a, b) in CON.items():
        diff = g[a] - g[b]
        p = 1.0 if np.allclose(diff, 0) else stats.wilcoxon(g[a], g[b]).pvalue
        rows.append({"n": n, "m": m, "contrast": name, "mean_diff_pp": diff.mean(), "p": p})
R = pd.DataFrame(rows)
o = R.p.argsort().values; K = len(R); run = 0; holm = np.zeros(K)
for r, i in enumerate(o): run = max(run, min(1, (K - r) * R.p.iloc[i])); holm[i] = run
R["holm"] = holm; R.to_csv("results/ablation_contrasts.csv", index=False)
pd.set_option("display.width", 220)
print(R.groupby("contrast").agg(min_diff=("mean_diff_pp", "min"), max_diff=("mean_diff_pp", "max"),
      n_sig=("holm", lambda s: int((s < .05).sum())), n_pos=("mean_diff_pp", lambda s: int((s > 0).sum()))).round(2))
V = ["FA", "FA_greedy", "DFA_always", "DFA", "DFA_noabsorb", "DFA_const"]
print(inst.groupby(["n", "m"])[V].mean().round(2))
print("overall mean gap:", inst[V].mean().round(2).to_dict())
for c in R.contrast.unique():
    s = R[R.contrast == c]; print(c, "| sig scenarios with +diff:", int(((s.holm < .05) & (s.mean_diff_pp > 0)).sum()),
                                   "| sig with -diff:", int(((s.holm < .05) & (s.mean_diff_pp < 0)).sum()))
