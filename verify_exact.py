"""Check of the throughput-threshold exact solver against exhaustive enumeration."""
import itertools

import numpy as np


from qos_model import exact_optimum, load_qws, make_instance, Instance  # noqa: E402


def utility_from_definition(inst, x):
    """Utility recomputed directly from the paper's definitions (1)-(4)."""
    rows = np.arange(inst.n)
    RT = inst.rt[rows, x].sum()
    TP = inst.tp[rows, x].min()
    LA = inst.la[rows, x].sum()
    LR = inst.lr[rows, x].sum()
    L_rt, U_rt = inst.rt.min(1).sum(), inst.rt.max(1).sum()
    L_tp, U_tp = inst.tp.min(), inst.tp.max(1).min()
    L_la, U_la = inst.la.min(1).sum(), inst.la.max(1).sum()
    L_lr, U_lr = inst.lr.min(1).sum(), inst.lr.max(1).sum()
    q = lambda v, lo, hi, pos: 1.0 if hi <= lo else ((v - lo) / (hi - lo) if pos else (hi - v) / (hi - lo))
    w = inst.w
    return (w[0] * q(RT, L_rt, U_rt, False) + w[1] * q(TP, L_tp, U_tp, True)
            + w[2] * q(LA, L_la, U_la, True) + w[3] * q(LR, L_lr, U_lr, True))


def brute(inst):
    best = -np.inf
    for x in itertools.product(range(inst.m), repeat=inst.n):
        f = utility_from_definition(inst, np.array(x))
        best = max(best, f)
    return best


def synthetic(rng, n, m, w, ties):
    rt = rng.uniform(40, 5000, (n, m))
    tp = rng.integers(1, 6, (n, m)).astype(float) if ties else rng.uniform(0.1, 43, (n, m))
    a = rng.uniform(0.07, 1.0, (n, m))
    r = rng.uniform(0.33, 0.89, (n, m))
    la, lr = np.log(a), np.log(r)
    b = {"rt": (rt.min(1).sum(), rt.max(1).sum()), "tp": (tp.min(), tp.max(1).min()),
         "la": (la.min(1).sum(), la.max(1).sum()), "lr": (lr.min(1).sum(), lr.max(1).sum())}
    return Instance(n, m, rt, tp, la, lr, None, np.asarray(w, float), b)


def main():
    qws = load_qws()
    profiles = [(0.25, 0.25, 0.25, 0.25), (0.55, 0.15, 0.15, 0.15), (0.10, 0.10, 0.40, 0.40),
                (0.0, 1.0, 0.0, 0.0), (0.05, 0.85, 0.05, 0.05), (1.0, 0.0, 0.0, 0.0)]
    worst, count = 0.0, 0
    # QWS-based instances, including the 4 x 12 size reported in the paper
    for (n, m) in [(4, 12), (3, 10), (5, 6), (2, 25), (6, 4)]:
        for seed in range(6):
            for w in profiles:
                inst = make_instance(qws, n, m, 777 + seed, w)
                fe, xe = exact_optimum(inst)
                fb = brute(inst)
                worst = max(worst, abs(fe - fb))
                assert abs(utility_from_definition(inst, xe) - fe) < 1e-12
                count += 1
    # synthetic instances with heavy throughput ties and random weights
    rng = np.random.default_rng(1)
    for k in range(200):
        n, m = int(rng.integers(2, 6)), int(rng.integers(2, 7))
        w = rng.dirichlet(np.ones(4)) if k % 3 else profiles[k % len(profiles)]
        inst = synthetic(rng, n, m, w, ties=bool(k % 2))
        fe, _ = exact_optimum(inst)
        fb = brute(inst)
        worst = max(worst, abs(fe - fb))
        count += 1
    print(f"instances checked: {count}; max |exact - brute force| = {worst:.3e}")


if __name__ == "__main__":
    main()
