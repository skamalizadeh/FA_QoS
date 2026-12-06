import json, numpy as np, pandas as pd
from scipy import stats
d = pd.DataFrame([json.loads(l) for l in open("results/weights_multi.jsonl")])
print(len(d), "rows; FE used:", sorted(d.fe_used.unique()), "| instances/cell:", d.groupby(["n","m","profile"]).inst.nunique().unique())
ALGS = ["DFA", "FA", "GA", "PSO", "RS"]
inst = d.groupby(["n", "m", "profile", "inst", "alg"]).gap_pct.mean().unstack("alg").reset_index()
cell = inst.groupby(["n", "m", "profile"])[ALGS].mean().round(2)
cell.to_csv("results/weights_cells.csv")
rank = cell.rank(axis=1, method="average")
top2 = [(set(r.sort_values().index[:2]) == {"GA", "DFA"}) for _, r in cell.iterrows()]
print("cells:", len(cell), "| {GA,DFA} are the two best by mean gap in", sum(top2))
print("GA best in", int((cell.idxmin(axis=1) == "GA").sum()), "| DFA best in", int((cell.idxmin(axis=1) == "DFA").sum()))
print("full order identical to GA<DFA<PSO<FA<RS in", int(sum((r.sort_values().index.tolist() == ["GA","DFA","PSO","FA","RS"]) for _, r in cell.iterrows())))
# per scenario: Kendall W of algorithm ranking across the 8 profiles
for (n, m), g in cell.groupby(level=[0, 1]):
    R = g.rank(axis=1).values; k, a = R.shape
    S = ((R.sum(0) - R.sum(0).mean()) ** 2).sum(); W = 12 * S / (k ** 2 * (a ** 3 - a))
    print((n, m), "Kendall W across profiles = %.3f" % W)
# DFA vs GA per cell (Wilcoxon on instance-level, uncorrected, descriptive)
rows = []
for (n, m, p), g in inst.groupby(["n", "m", "profile"]):
    diff = g["DFA"] - g["GA"]
    pv = 1.0 if np.allclose(diff, 0) else stats.wilcoxon(g["DFA"], g["GA"]).pvalue
    rows.append((n, m, p, diff.mean(), pv))
X = pd.DataFrame(rows, columns=["n", "m", "profile", "DFA_minus_GA", "p"]); X.to_csv("results/weights_dfa_vs_ga.csv", index=False)
print("DFA-GA mean diff range: %.2f to %.2f ; cells with GA lower mean: %d / %d" % (X.DFA_minus_GA.min(), X.DFA_minus_GA.max(), (X.DFA_minus_GA > 0).sum(), len(X)))
pd.set_option("display.width", 200)
print(cell.loc[(20, 50)]); print(cell.loc[(5, 25)]); print(cell.loc[(30,100)])
print("FA-RS gap (pp) range over cells:", (cell.RS - cell.FA).min().round(2), (cell.RS - cell.FA).max().round(2))
