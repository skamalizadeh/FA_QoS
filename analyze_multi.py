"""Instance-level statistics for the multi-instance experiment."""
import gzip, json, sys
import numpy as np, pandas as pd
from scipy import stats

ALGS = ["DFA", "FA", "GA", "PSO", "RS"]
df = pd.DataFrame([{k: v for k, v in json.loads(l).items() if k != "trace"} for l in gzip.open("results/multi_runs.jsonl.gz", "rt")])
print("rows", len(df), "FE used:", sorted(df.fe_used.unique()))
# instance-level aggregation: mean over the 5 runs of one instance
inst = df.groupby(["n", "m", "inst", "alg"]).agg(gap=("gap_pct", "mean"), opt=("optimal", "mean"),
                                                 time=("time_s", "mean")).reset_index()
wide = inst.pivot_table(index=["n", "m", "inst"], columns="alg", values="gap").reset_index()
wide.to_csv("results/multi_instance_gaps.csv", index=False)

rows, pvals = [], []
for (n, m), g in wide.groupby(["n", "m"]):
    row = {"n": n, "m": m, "n_inst": len(g)}
    for a in ALGS:
        row[f"{a}_mean"], row[f"{a}_sd"] = g[a].mean(), g[a].std(ddof=1)
        row[f"{a}_opt_rate"] = inst[(inst.n == n) & (inst.m == m) & (inst.alg == a)].opt.mean()
    ranks = g[ALGS].rank(axis=1).mean()
    for a in ALGS: row[f"{a}_rank"] = ranks[a]
    for a in ALGS[1:]:
        d = g["DFA"] - g[a]
        if np.allclose(d, 0): p = 1.0
        else: p = stats.wilcoxon(g["DFA"], g[a], zero_method="wilcox", method="auto").pvalue
        row[f"p_DFA_vs_{a}"] = p; pvals.append((len(rows), a, p))
        row[f"DFAwins_{a}"] = int((d < 0).sum()); row[f"DFAlosses_{a}"] = int((d > 0).sum())
    rows.append(row)
# Holm over all DFA-vs-X comparisons (12 scenarios x 4)
order = sorted(range(len(pvals)), key=lambda i: pvals[i][2]); K = len(pvals); run = 0
for rank, i in enumerate(order):
    run = max(run, min(1.0, (K - rank) * pvals[i][2])); ri, a, _ = pvals[i]
    rows[ri][f"holm_DFA_vs_{a}"] = run
S = pd.DataFrame(rows); S.to_csv("results/multi_summary.csv", index=False)
# global Friedman over all instance blocks
fr = stats.friedmanchisquare(*[wide[a] for a in ALGS])
print("Friedman over", len(wide), "instance-blocks: chi2=%.1f p=%.3g" % (fr.statistic, fr.pvalue))
print("mean ranks (global):", wide[ALGS].rank(axis=1).mean().round(2).to_dict())
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 50)
print(S[["n", "m"] + [f"{a}_mean" for a in ALGS]].round(3).to_string(index=False))
print(S[["n", "m"] + [f"{a}_rank" for a in ALGS]].round(2).to_string(index=False))
print(S[["n", "m"] + [f"holm_DFA_vs_{a}" for a in ALGS[1:]] + [f"DFAwins_GA", "DFAlosses_GA"]].round(4).to_string(index=False))
json.dump({"friedman_chi2": fr.statistic, "friedman_p": fr.pvalue, "n_blocks": len(wide)}, open("results/multi_stats.json", "w"))
