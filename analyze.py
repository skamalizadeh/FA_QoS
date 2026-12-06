"""Statistical analysis, tables and figures from results/runs.json."""
import json

import matplotlib
import numpy as np
import pandas as pd
from scipy import stats

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ALGS = ["DFA", "FA", "GA", "PSO", "RS"]
COLORS = {"DFA": "#2a78d6", "FA": "#eb6834", "GA": "#1baf7a", "PSO": "#eda100", "RS": "#e87ba4"}
MARKERS = {"DFA": "o", "FA": "s", "GA": "^", "PSO": "D", "RS": "v"}
STYLES = {"DFA": "-", "FA": "--", "GA": "-.", "PSO": ":", "RS": (0, (3, 1, 1, 1, 1, 1))}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": "#e4e4e0",
                     "grid.linewidth": 0.6, "axes.edgecolor": "#8a8a85", "legend.frameon": False})


def a12(x, y):
    """Vargha-Delaney A12: probability that a value from x exceeds one from y."""
    x, y = np.asarray(x), np.asarray(y)
    gt = (x[:, None] > y[None, :]).sum()
    eq = (x[:, None] == y[None, :]).sum()
    return (gt + 0.5 * eq) / (len(x) * len(y))


def holm(p):
    p = np.asarray(p)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for k, i in enumerate(order):
        running = max(running, (len(p) - k) * p[i])
        adj[i] = min(1.0, running)
    return adj


def main():
    df = pd.DataFrame(json.load(open("results/runs.json")))
    # gaps of optimal runs are exactly zero (removes floating-point noise of order 1e-14)
    df["gap_pct"] = np.where(df.optimal, 0.0, df.gap_pct.round(9))
    main_df = df[df.study == "main"]
    out = {}

    # Table: mean and std of the optimality gap, optimal hits, time, per scenario
    rows = []
    for (n, m), g in main_df.groupby(["n", "m"]):
        row = {"n": n, "m": m, "space": f"{m}^{n}", "F*": g.fopt.iloc[0]}
        for a in ALGS:
            s = g[g.alg == a]
            row[f"{a}_mean"] = s.gap_pct.mean()
            row[f"{a}_std"] = s.gap_pct.std(ddof=1)
            row[f"{a}_hits"] = int(s.optimal.sum())
            row[f"{a}_time"] = s.time_s.mean()
            fe = s.fe_to_1pct.dropna()
            row[f"{a}_fe1"] = fe.median() if len(fe) else np.nan
            row[f"{a}_reach1"] = len(fe)
        rows.append(row)
    tab = pd.DataFrame(rows)
    tab.to_csv("results/summary_table.csv", index=False)

    # Friedman test on mean gaps over the 12 scenarios + average ranks
    M = tab[[f"{a}_mean" for a in ALGS]].to_numpy()
    fr = stats.friedmanchisquare(*M.T)
    ranks = stats.rankdata(M, axis=1).mean(0)
    k, N = len(ALGS), len(tab)
    cd = 2.728 * np.sqrt(k * (k + 1) / (6 * N))  # Nemenyi, alpha = 0.05, k = 5
    out["friedman"] = {"chi2": fr.statistic, "p": fr.pvalue, "avg_ranks": dict(zip(ALGS, ranks)),
                       "nemenyi_cd": cd}

    # Pairwise Mann-Whitney U (DFA vs others) per scenario, Holm-corrected
    pw = []
    for (n, m), g in main_df.groupby(["n", "m"]):
        d = g[g.alg == "DFA"].gap_pct.to_numpy()
        for a in ALGS[1:]:
            o = g[g.alg == a].gap_pct.to_numpy()
            if np.allclose(d, o):
                p = 1.0
            else:
                p = stats.mannwhitneyu(d, o, alternative="two-sided").pvalue
            pw.append({"n": n, "m": m, "vs": a, "p": p, "A12_DFA_lower_gap": a12(o, d)})
    pw = pd.DataFrame(pw)
    pw["p_holm"] = holm(pw.p.to_numpy())
    pw.to_csv("results/pairwise_tests.csv", index=False)
    out["pairwise"] = {
        a: {"significant_scenarios": int((pw[pw.vs == a].p_holm < 0.05).sum()),
            "median_A12": float(pw[pw.vs == a].A12_DFA_lower_gap.median())}
        for a in ALGS[1:]}

    # GA vs FA, PSO vs FA (to characterise the canonical FA)
    extra = []
    for (n, m), g in main_df.groupby(["n", "m"]):
        f = g[g.alg == "FA"].gap_pct.to_numpy()
        for a in ["GA", "PSO", "RS"]:
            o = g[g.alg == a].gap_pct.to_numpy()
            extra.append({"n": n, "m": m, "vs": a, "p": stats.mannwhitneyu(f, o).pvalue,
                          "FA_better_A12": a12(o, f)})
    extra = pd.DataFrame(extra)
    extra["p_holm"] = holm(extra.p.to_numpy())
    extra.to_csv("results/fa_tests.csv", index=False)

    # Weight-sensitivity table (n=20, m=50)
    wrows = []
    base = main_df[(main_df.n == 20) & (main_df.m == 50)]
    for prof, g in pd.concat([base, df[df.study == "weights"]]).groupby("profile"):
        r = {"profile": prof}
        for a in ALGS:
            s = g[g.alg == a]
            r[f"{a}_mean"], r[f"{a}_std"] = s.gap_pct.mean(), s.gap_pct.std(ddof=1)
            r[f"{a}_hits"] = int(s.optimal.sum())
        wrows.append(r)
    pd.DataFrame(wrows).to_csv("results/weights_table.csv", index=False)

    json.dump(out, open("results/stats.json", "w"), indent=2, default=float)
    print("Friedman chi2 = %.2f, p = %.2e" % (fr.statistic, fr.pvalue))
    print("Average ranks:", dict(zip(ALGS, np.round(ranks, 2))), "CD =", round(cd, 2))
    print(json.dumps(out["pairwise"], indent=1))

    # Figure: convergence curves (median gap vs FEs) for four scenarios
    fig, axes = plt.subplots(1, 4, figsize=(7.2, 2.3), sharey=False)
    for ax, (n, m) in zip(axes, [(5, 25), (10, 50), (20, 50), (30, 100)]):
        g = main_df[(main_df.n == n) & (main_df.m == m)]
        for a in ALGS:
            T = np.array(g[g.alg == a].trace.tolist())
            fopt = g.fopt.iloc[0]
            gap = np.median(100 * (fopt - T) / fopt, axis=0)
            fe = np.arange(1, T.shape[1] + 1) * 200
            ax.plot(fe, gap, color=COLORS[a], ls=STYLES[a], lw=1.6, label=a,
                    marker=MARKERS[a], markevery=20, ms=4)
        ax.set_yscale("symlog", linthresh=0.1)
        ax.set_ylim(0, 40)
        ax.set_yticks([0, 0.1, 1, 10], ["0", "0.1", "1", "10"])
        ax.set_title(f"n = {n}, m = {m}", fontsize=9)
        ax.set_xlabel("Function evaluations")
        ax.set_xticks([0, 10000, 20000], ["0", "10k", "20k"])
    axes[0].set_ylabel("Median optimality gap (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.08))
    fig.tight_layout()
    fig.savefig("results/fig_convergence.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Figure: scalability (mean gap vs number of tasks), one panel per m
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.4), sharey=True)
    for ax, m in zip(axes, [25, 50, 100]):
        t = tab[tab.m == m]
        for a in ALGS:
            ax.errorbar(t.n, t[f"{a}_mean"], yerr=t[f"{a}_std"], color=COLORS[a], ls=STYLES[a],
                        marker=MARKERS[a], ms=5, lw=1.6, capsize=2, label=a)
        ax.set_title(f"m = {m} candidates per task", fontsize=9)
        ax.set_xlabel("Number of abstract tasks (n)")
        ax.set_xticks([5, 10, 20, 30])
    axes[0].set_ylabel("Mean optimality gap (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.08))
    fig.tight_layout()
    fig.savefig("results/fig_scalability.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Figure: runtime per run (mean) vs n for m = 50
    fig, ax = plt.subplots(figsize=(3.5, 2.4))
    t = tab[tab.m == 50]
    for a in ALGS:
        ax.plot(t.n, t[f"{a}_time"], color=COLORS[a], ls=STYLES[a], marker=MARKERS[a],
                ms=5, lw=1.6, label=a)
    ax.set_yscale("log")
    ax.set_xlabel("Number of abstract tasks (n)")
    ax.set_ylabel("Mean wall-clock time per run (s)")
    ax.set_xticks([5, 10, 20, 30])
    ax.legend(ncol=2, fontsize=8)
    fig.tight_layout()
    fig.savefig("results/fig_runtime.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
