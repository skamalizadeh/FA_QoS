"""QoS model, problem instances and exact solver for QoS-aware service selection.

A sequential composition of n abstract tasks is considered. Each task i has m
functionally equivalent candidate services drawn from the QWS 2.0 dataset.
Four QoS attributes are used: response time (ms, negative), throughput
(invocations/s, positive), availability (%, positive) and reliability
(%, positive).

Aggregation for a sequential workflow:
    RT(x) = sum_i rt_i            (additive)
    TP(x) = min_i tp_i            (bottleneck)
    A(x)  = prod_i a_i            (multiplicative, handled in log space)
    R(x)  = prod_i r_i            (multiplicative, handled in log space)

Each aggregated value is min-max normalised with composition-level bounds and
the utility is the simple additive weighting (SAW) score
    F(x) = w_RT*q_RT + w_TP*q_TP + w_A*q_A + w_R*q_R  in [0, 1]  (maximise).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

DATA_FILE = Path(__file__).resolve().parent / "data" / "qws2.txt"
ATTRS = ("rt", "tp", "av", "re")


def load_qws(path: Path = DATA_FILE) -> np.ndarray:
    """Return an array of shape (2507, 4) with columns rt, tp, av, re."""
    rows = []
    with open(path, encoding="latin-1") as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split(",")
            rt, av, tp, re_ = float(parts[0]), float(parts[1]), float(parts[2]), float(parts[4])
            rows.append((rt, tp, av, re_))
    return np.asarray(rows, dtype=float)


@dataclass
class Instance:
    n: int                 # number of abstract tasks
    m: int                 # candidates per task
    rt: np.ndarray         # (n, m)
    tp: np.ndarray         # (n, m)
    la: np.ndarray         # (n, m) log availability
    lr: np.ndarray         # (n, m) log reliability
    idx: np.ndarray        # (n, m) row indices into QWS
    w: np.ndarray          # (4,) weights for rt, tp, av, re
    bounds: dict


def make_instance(qws: np.ndarray, n: int, m: int, seed: int,
                  weights=(0.25, 0.25, 0.25, 0.25)) -> Instance:
    """Draw m distinct services per task (independently across tasks)."""
    rng = np.random.default_rng(seed)
    idx = np.stack([rng.choice(len(qws), size=m, replace=False) for _ in range(n)])
    rt = qws[idx, 0]
    tp = qws[idx, 1]
    la = np.log(qws[idx, 2] / 100.0)
    lr = np.log(qws[idx, 3] / 100.0)
    bounds = {
        "rt": (rt.min(1).sum(), rt.max(1).sum()),
        "tp": (tp.min(), tp.max(1).min()),
        "la": (la.min(1).sum(), la.max(1).sum()),
        "lr": (lr.min(1).sum(), lr.max(1).sum()),
    }
    return Instance(n, m, rt, tp, la, lr, idx, np.asarray(weights, float), bounds)


def _q_pos(v, lo, hi):
    return np.where(hi > lo, (v - lo) / (hi - lo), 1.0)


def _q_neg(v, lo, hi):
    return np.where(hi > lo, (hi - v) / (hi - lo), 1.0)


def evaluate(inst: Instance, X: np.ndarray) -> np.ndarray:
    """Utility of compositions. X: int array (P, n) or (n,). Returns (P,)."""
    X = np.atleast_2d(X)
    rows = np.arange(inst.n)
    RT = inst.rt[rows, X].sum(1)
    TP = inst.tp[rows, X].min(1)
    LA = inst.la[rows, X].sum(1)
    LR = inst.lr[rows, X].sum(1)
    b = inst.bounds
    q = np.stack([
        _q_neg(RT, *b["rt"]),
        _q_pos(TP, *b["tp"]),
        _q_pos(LA, *b["la"]),
        _q_pos(LR, *b["lr"]),
    ], axis=1)
    return q @ inst.w


def aggregated_qos(inst: Instance, x: np.ndarray) -> dict:
    """Raw aggregated QoS of a single composition (for reporting)."""
    rows = np.arange(inst.n)
    return {
        "response_time_ms": float(inst.rt[rows, x].sum()),
        "throughput": float(inst.tp[rows, x].min()),
        "availability_pct": float(np.exp(inst.la[rows, x].sum()) * 100),
        "reliability_pct": float(np.exp(inst.lr[rows, x].sum()) * 100),
    }


def exact_optimum(inst: Instance):
    """Exact global optimum by throughput-threshold decomposition.

    Apart from the bottleneck throughput term, F is additively separable over
    tasks. For every candidate threshold t (a distinct throughput value), each
    task independently takes its best separable score among services with
    tp >= t; the best of these solutions is the global optimum.
    Complexity O(K * n * m), K = number of distinct throughput values.
    """
    b, w = inst.bounds, inst.w
    d_rt = b["rt"][1] - b["rt"][0]
    d_la = b["la"][1] - b["la"][0]
    d_lr = b["lr"][1] - b["lr"][0]
    g = np.zeros_like(inst.rt)
    if d_rt > 0:
        g += -w[0] * inst.rt / d_rt
    if d_la > 0:
        g += w[2] * inst.la / d_la
    if d_lr > 0:
        g += w[3] * inst.lr / d_lr
    thresholds = np.unique(inst.tp)
    upper = inst.tp.max(1).min()
    thresholds = thresholds[thresholds <= upper]
    best_f, best_x = -np.inf, None
    for t in thresholds:
        masked = np.where(inst.tp >= t, g, -np.inf)
        x = masked.argmax(1)
        f = evaluate(inst, x)[0]
        if f > best_f:
            best_f, best_x = f, x
    return best_f, best_x


def make_instance_from_idx(qws: np.ndarray, idx: np.ndarray, weights=(0.25, 0.25, 0.25, 0.25)) -> Instance:
    """Build an instance from explicit QWS row indices, idx of shape (n, m) (used for functional groups)."""
    idx = np.asarray(idx)
    n, m = idx.shape
    rt, tp = qws[idx, 0], qws[idx, 1]
    la, lr = np.log(qws[idx, 2] / 100.0), np.log(qws[idx, 3] / 100.0)
    bounds = {"rt": (rt.min(1).sum(), rt.max(1).sum()), "tp": (tp.min(), tp.max(1).min()),
              "la": (la.min(1).sum(), la.max(1).sum()), "lr": (lr.min(1).sum(), lr.max(1).sum())}
    return Instance(n, m, rt, tp, la, lr, idx, np.asarray(weights, float), bounds)
