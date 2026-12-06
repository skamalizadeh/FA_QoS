import gzip, json, numpy as np, pandas as pd
from scipy import stats
pd.set_option("display.width", 200)
# ---------- budget extension ----------
b = pd.DataFrame([json.loads(l) for l in open("results/budget_multi.jsonl")])
mu = pd.DataFrame([{k: v for k, v in json.loads(l).items() if k != "trace"} for l in gzip.open("results/multi_runs.jsonl.gz", "rt")])
print("budget FE used:", sorted(b.fe_used.unique()))
ab = pd.DataFrame([json.loads(l) for l in open("results/ablation_multi.jsonl")])
base = pd.concat([mu[["n","m","inst","alg","run","gap_pct","optimal"]], ab[ab.alg=="DFA_const"][["n","m","inst","alg","run","gap_pct","optimal"]]])
rows = []
for (n, m) in [(20, 50), (30, 100)]:
    for alg in ["GA", "DFA", "DFA_const"]:
        a20 = base[(base.n==n)&(base.m==m)&(base.alg==alg)].groupby("inst").gap_pct.mean()
        a100 = b[(b.n==n)&(b.m==m)&(b.alg==alg)].groupby("inst").gap_pct.mean()
        d = a100.reindex(a20.index) - a20
        p = stats.wilcoxon(a100.reindex(a20.index), a20).pvalue
        opt20 = base[(base.n==n)&(base.m==m)&(base.alg==alg)].optimal.sum(); opt100 = b[(b.n==n)&(b.m==m)&(b.alg==alg)].optimal.sum()
        rows.append((n, m, alg, a20.mean(), a20.std(), a100.mean(), a100.std(), d.mean(), p, int(opt20), int(opt100)))
B = pd.DataFrame(rows, columns=["n","m","alg","gap20k","sd20k","gap100k","sd100k","delta","p","opt20k_of100","opt100k_of100"])
B["holm"] = (B.p.rank(method="first").pipe(lambda r: 0) )  # placeholder, replaced below
o = B.p.argsort().values; K = len(B); run = 0; h = np.zeros(K)
for r, i in enumerate(o): run = max(run, min(1, (K - r) * B.p.iloc[i])); h[i] = run
B["holm"] = h; B.to_csv("results/budget_multi_summary.csv", index=False); print(B.round(4).to_string(index=False))
# ---------- functional groups ----------
f = pd.DataFrame([json.loads(l) for l in open("results/functional_runs.jsonl")])
print("functional FE used:", sorted(f.fe_used.unique()), len(f))
ALGS = ["DFA", "FA", "GA", "PSO", "RS"]
inst = f.groupby(["cond", "n", "inst", "alg"]).gap_pct.mean().unstack("alg").reset_index()
S = inst.groupby(["cond", "n"])[ALGS].agg(["mean", "std"]).round(2); print(S)
print("mean ranks:"); print(inst.assign(**{a: inst[a] for a in ALGS}).groupby(["cond","n"]).apply(lambda g: g[ALGS].rank(axis=1).mean()).round(2))
rows = []
for n in [5, 10]:
    for a in ALGS:
        x = inst[(inst.cond=="functional")&(inst.n==n)][a]; y = inst[(inst.cond=="random")&(inst.n==n)][a]
        p = 1.0 if np.allclose(list(x)+list(y), 0) else stats.mannwhitneyu(x, y).pvalue
        rows.append((n, a, x.mean(), y.mean(), x.mean()-y.mean(), p))
M = pd.DataFrame(rows, columns=["n","alg","functional","random","diff","p"]); M.to_csv("results/functional_vs_random.csv", index=False)
print(M.round(3).to_string(index=False))
fo = inst[inst.cond=="functional"]; print("Friedman functional (40 blocks): ", stats.friedmanchisquare(*[fo[a] for a in ALGS]))
print("functional order same as random per n:", {n: (inst[(inst.cond=='functional')&(inst.n==n)][ALGS].mean().sort_values().index.tolist(), inst[(inst.cond=='random')&(inst.n==n)][ALGS].mean().sort_values().index.tolist()) for n in [5,10]})

# ---------- functional vs random: paired sensitivity analysis (pairing by instance index k, which shares the seed index) ----------
rows = []
for n in [5, 10]:
    for a in ALGS:
        x = inst[(inst.cond=="functional")&(inst.n==n)].sort_values("inst")[a].values
        y = inst[(inst.cond=="random")&(inst.n==n)].sort_values("inst")[a].values
        p = 1.0 if np.allclose(x - y, 0) else stats.wilcoxon(x, y).pvalue
        pm = M[(M.n==n)&(M.alg==a)].p.iloc[0]
        rows.append((n, a, x.mean() - y.mean(), p, pm))
P = pd.DataFrame(rows, columns=["n","alg","mean_diff_pp","p_wilcoxon_paired","p_mannwhitney"])
for col in ["p_wilcoxon_paired", "p_mannwhitney"]:
    o = P[col].argsort().values; K = len(P); run = 0; h = np.zeros(K)
    for r, i in enumerate(o): run = max(run, min(1, (K - r) * P[col].iloc[i])); h[i] = run
    P[col.replace("p_", "holm_")] = h
P.to_csv("results/functional_paired_sensitivity.csv", index=False)
print("paired sensitivity (Holm over 10 comparisons):"); print(P.round(4).to_string(index=False))
