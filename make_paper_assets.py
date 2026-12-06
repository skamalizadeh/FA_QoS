"""Computes every number, table and figure used in the revised manuscript from the raw result files."""
import json, time
import numpy as np, pandas as pd
from scipy import stats
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from analyze import ALGS, COLORS, MARKERS, STYLES   # plotting style of the original study
from algorithms import ALGORITHMS
from calibrate import to_kwargs
from qos_model import exact_optimum, load_qws, make_instance
import run_experiments as rx
from run_multi import inst_seed

R = pd.read_json("results/multi_runs.jsonl.gz", lines=True)
out = {}
inst = R.groupby(["n", "m", "inst", "alg"]).gap_pct.mean().unstack("alg").reset_index()
# ---- Table 3 ----
T3 = []
for (n, m), g in inst.groupby(["n", "m"]):
    row = {"n": n, "m": m}
    for a in ALGS:
        h = int(R[(R.n == n) & (R.m == m) & (R.alg == a)].optimal.sum())
        row[a] = f"{g[a].mean():.2f} ± {g[a].std(ddof=1):.2f} ({h})"
        row[a + "_mean"], row[a + "_sd"], row[a + "_hits"] = g[a].mean(), g[a].std(ddof=1), h
    T3.append(row)
T3 = pd.DataFrame(T3); T3.to_csv("results/paper_table3.csv", index=False)
ranks = inst[ALGS].rank(axis=1).mean(); N = len(inst); k = 5
cd = 2.728 * np.sqrt(k * (k + 1) / (6 * N))
fr = stats.friedmanchisquare(*[inst[a] for a in ALGS])
out["ranks"] = ranks.round(2).to_dict(); out["friedman"] = [float(fr.statistic), float(fr.pvalue)]; out["N_blocks"] = N; out["nemenyi_cd"] = float(cd)
# ---- hits ----
for lab, sel in [("small", R.n <= 10), ("large", R.n >= 20)]:
    out[f"hits_{lab}"] = {a: int(R[sel & (R.alg == a)].optimal.sum()) for a in ALGS}; out[f"runs_{lab}"] = int((sel & (R.alg == "DFA")).sum())
# ---- ranges ----
out["FA_gap_range"] = [T3.FA_mean.min(), T3.FA_mean.max()]; out["RS_gap_range"] = [T3.RS_mean.min(), T3.RS_mean.max()]
out["PSO_gap_range"] = [T3.PSO_mean.min(), T3.PSO_mean.max()]
out["RS_minus_FA"] = [(T3.RS_mean - T3.FA_mean).min(), (T3.RS_mean - T3.FA_mean).max()]
out["DFA_large_range"] = [T3[T3.n >= 20].DFA_mean.min(), T3[T3.n >= 20].DFA_mean.max()]
out["GA_large_range"] = [T3[T3.n >= 20].GA_mean.min(), T3[T3.n >= 20].GA_mean.max()]
# FA vs RS tests (Holm over 12)
ps = []
for (n, m), g in inst.groupby(["n", "m"]):
    ps.append(stats.wilcoxon(g["FA"], g["RS"]).pvalue)
o = np.argsort(ps); run = 0; hh = np.zeros(12)
for r, i in enumerate(o): run = max(run, min(1, (12 - r) * ps[i])); hh[i] = run
out["FA_vs_RS_sig_scen"] = int((hh < .05).sum()); out["FA_vs_RS_FA_better_sig"] = int(sum((hh[i] < .05) and (T3.FA_mean.iloc[i] < T3.RS_mean.iloc[i]) for i in range(12)))
# ---- between vs within instance sd ----
for a in ["DFA", "GA"]:
    g = R[R.alg == a].groupby(["n", "m", "inst"]).gap_pct
    out[f"between_sd_{a}"] = float(g.mean().groupby(["n", "m"]).std().mean()); out[f"within_sd_{a}"] = float(g.std().groupby(["n", "m"]).mean().mean())
# ---- FE to 1% ----
fe = {}
for (n, m) in [(5, 100), (10, 50), (10, 100)]:
    for a in ["DFA", "GA"]:
        s = R[(R.n == n) & (R.m == m) & (R.alg == a)].fe_to_1pct
        fe[f"{a}_{n}_{m}"] = [float(s.median()), float(s.notna().mean())]
out["fe_to_1pct"] = fe
# ---- time ----
tm = R.groupby(["n", "m", "alg"]).time_s.mean().unstack()
out["time_m50"] = tm.xs(50, level="m").round(3).to_dict()
out["time_ranges"] = {a: [float(tm[a].min()), float(tm[a].max())] for a in ALGS}
# ---- figures ----
tab = T3
fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.4), sharey=True)
for ax, m in zip(axes, [25, 50, 100]):
    t = tab[tab.m == m]
    for a in ALGS: ax.errorbar(t.n, t[f"{a}_mean"], yerr=t[f"{a}_sd"], color=COLORS[a], ls=STYLES[a], marker=MARKERS[a], ms=5, lw=1.6, capsize=2, label=a)
    ax.set_title(f"m = {m} candidates per task", fontsize=9); ax.set_xlabel("Number of abstract tasks (n)"); ax.set_xticks([5, 10, 20, 30])
axes[0].set_ylabel("Mean optimality gap (%)")
h, l = axes[0].get_legend_handles_labels(); fig.legend(h, l, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.08)); fig.tight_layout()
fig.savefig("results/fig_scalability_multi.png", dpi=300, bbox_inches="tight"); plt.close(fig)
fig, axes = plt.subplots(1, 4, figsize=(7.2, 2.3))
for ax, (n, m) in zip(axes, [(5, 25), (10, 50), (20, 50), (30, 100)]):
    for a in ALGS:
        g = R[(R.n == n) & (R.m == m) & (R.alg == a)]
        T = np.array(g.trace.tolist()); gap = np.median(100 * (g.fopt.values[:, None] - T) / g.fopt.values[:, None], axis=0)
        ax.plot(np.arange(1, T.shape[1] + 1) * 200, gap, color=COLORS[a], ls=STYLES[a], lw=1.6, label=a, marker=MARKERS[a], markevery=20, ms=4)
    ax.set_yscale("symlog", linthresh=0.1); ax.set_ylim(0, 40); ax.set_yticks([0, 0.1, 1, 10], ["0", "0.1", "1", "10"])
    ax.set_title(f"n = {n}, m = {m}", fontsize=9); ax.set_xlabel("Function evaluations"); ax.set_xticks([0, 10000, 20000], ["0", "10k", "20k"])
axes[0].set_ylabel("Median optimality gap (%)")
h, l = axes[0].get_legend_handles_labels(); fig.legend(h, l, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.08)); fig.tight_layout()
fig.savefig("results/fig_convergence_multi.png", dpi=300, bbox_inches="tight"); plt.close(fig)
fig, ax = plt.subplots(figsize=(3.5, 2.4)); t50 = tm.xs(50, level="m")
for a in ALGS: ax.plot(t50.index, t50[a], color=COLORS[a], ls=STYLES[a], marker=MARKERS[a], ms=5, lw=1.6, label=a)
ax.set_yscale("log"); ax.set_xlabel("Number of abstract tasks (n)"); ax.set_ylabel("Mean wall-clock time per run (s)"); ax.set_xticks([5, 10, 20, 30]); ax.legend(ncol=2, fontsize=8); fig.tight_layout()
fig.savefig("results/fig_runtime_multi.png", dpi=300, bbox_inches="tight"); plt.close(fig)
# ---- exact solver timing (20 repetitions, median) ----
q = load_qws(); et = {}
for n in (5, 10, 20, 30):
    for m in (25, 50, 100):
        inst0 = make_instance(q, n, m, inst_seed(n, m, 0)); ts = []
        for _ in range(20):
            t0 = time.perf_counter(); exact_optimum(inst0); ts.append(time.perf_counter() - t0)
        et[f"{n}_{m}"] = 1000 * float(np.median(ts))
out["exact_ms"] = et; out["exact_ms_range"] = [min(et.values()), max(et.values())]
# ---- FE accounting test ----
rows = []
for budget in (20000, 12345, 777):
    for (n, m) in [(5, 25), (30, 100)]:
        inst0 = make_instance(q, n, m, inst_seed(n, m, 0))
        for ai, alg in enumerate(ALGORITHMS):
            kw = to_kwargs(alg, rx.CAL[alg]["config"], n) if alg in rx.CAL else {}
            tr = ALGORITHMS[alg](inst0, np.random.default_rng([1, ai]), max_fe=budget, log_every=100, **kw)
            rows.append({"budget": budget, "n": n, "m": m, "alg": alg, "fe_counted": tr.fe})
FE = pd.DataFrame(rows); FE.to_csv("results/fe_accounting_test.csv", index=False)
out["fe_test_all_equal"] = bool((FE.budget == FE.fe_counted).all()); out["fe_test_n"] = len(FE)
out["fe_used_main_all_20000"] = bool((R.fe_used == 20000).all()); out["n_runs_main"] = len(R)
json.dump(out, open("results/paper_numbers.json", "w"), indent=1, default=float)
print(json.dumps(out, indent=1, default=float)); print(T3[["n", "m"] + ALGS].to_string(index=False))
