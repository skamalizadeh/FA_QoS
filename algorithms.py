"""Metaheuristics for QoS-aware service selection under an equal evaluation budget.

All algorithms maximise the utility F(x) and stop after `max_fe` objective
function evaluations (FEs). Continuous algorithms (FA, PSO) use a random-key
style encoding: a position z in [0, 1)^n is decoded to service indices
floor(z_i * m). The best-so-far utility is logged every `log_every` FEs.
"""
from __future__ import annotations

import numpy as np

from qos_model import Instance, evaluate

EPS = 1e-9


class Tracker:
    """Counts FEs, keeps the best-so-far solution and the convergence trace."""

    def __init__(self, inst: Instance, max_fe: int, log_every: int):
        self.inst, self.max_fe, self.log_every = inst, max_fe, log_every
        self.fe, self.best_f, self.best_x = 0, -np.inf, None
        self.trace = []

    def __call__(self, X: np.ndarray) -> np.ndarray:
        X = np.atleast_2d(X)
        room = self.max_fe - self.fe
        X = X[:room]
        f = evaluate(self.inst, X)
        for k in range(len(f)):
            self.fe += 1
            if f[k] > self.best_f:
                self.best_f, self.best_x = float(f[k]), X[k].copy()
            if self.fe % self.log_every == 0:
                self.trace.append(self.best_f)
        return f

    @property
    def done(self) -> bool:
        return self.fe >= self.max_fe


def _decode(Z: np.ndarray, m: int) -> np.ndarray:
    return np.minimum((Z * m).astype(int), m - 1)


def random_search(inst, rng, max_fe=20000, log_every=200, batch=100):
    tr = Tracker(inst, max_fe, log_every)
    while not tr.done:
        tr(rng.integers(0, inst.m, size=(batch, inst.n)))
    return tr


def firefly(inst, rng, max_fe=20000, log_every=200, pop=25,
            beta0=1.0, gamma=None, alpha0=0.25, alpha_decay=0.97, accept="always"):
    """Canonical firefly algorithm (Yang) with sequential pairwise moves.

    gamma defaults to 1/n so that attractiveness depends on the distance
    normalised by the dimension of the search space.
    """
    n, m = inst.n, inst.m
    gamma = 1.0 / n if gamma is None else gamma
    tr = Tracker(inst, max_fe, log_every)
    Z = rng.random((pop, n))
    I = tr(_decode(Z, m))
    alpha = alpha0
    while not tr.done:
        moved_any = np.zeros(pop, bool)
        for i in range(pop):
            for j in range(pop):
                if tr.done:
                    break
                if I[j] > I[i]:
                    r2 = np.sum((Z[i] - Z[j]) ** 2)
                    beta = beta0 * np.exp(-gamma * r2)
                    znew = Z[i] + beta * (Z[j] - Z[i]) + alpha * (rng.random(n) - 0.5)
                    znew = np.clip(znew, 0.0, 1.0 - EPS)
                    fnew = tr(_decode(znew, m))[0]
                    if accept == "always" or fnew >= I[i]:
                        Z[i], I[i] = znew, fnew
                    moved_any[i] = True
        # the brightest firefly(ies) that did not move perform a random walk
        for i in np.where(~moved_any)[0]:
            if tr.done:
                break
            cand = np.clip(Z[i] + alpha * (rng.random(n) - 0.5), 0.0, 1.0 - EPS)
            fc = tr(_decode(cand, m))[0]
            if fc >= I[i]:
                Z[i], I[i] = cand, fc
        alpha *= alpha_decay
    return tr


def discrete_firefly(inst, rng, max_fe=20000, log_every=200, pop=25,
                     beta0=1.0, gamma=None, alpha0=None, alpha_decay=0.97,
                     accept="greedy", absorb=True):
    """Discrete firefly algorithm operating directly on service indices.

    Distance is the normalised Hamming distance h in [0, 1]. A dimmer
    firefly i moving towards a brighter j copies each differing gene of j
    with probability beta = beta0 * exp(-gamma * h^2); the randomisation term
    resets each gene to a random candidate with probability alpha.
    A move is kept only if it does not decrease brightness (greedy
    acceptance), which keeps the population at least as good as before.
    """
    n, m = inst.n, inst.m
    gamma = 1.0 if gamma is None else gamma
    alpha = (1.0 / n) if alpha0 is None else alpha0
    tr = Tracker(inst, max_fe, log_every)
    X = rng.integers(0, m, size=(pop, n))
    I = tr(X)
    while not tr.done:
        moved_any = np.zeros(pop, bool)
        for i in range(pop):
            for j in range(pop):
                if tr.done:
                    break
                if I[j] > I[i]:
                    diff = X[i] != X[j]
                    h = diff.mean()
                    beta = beta0 * np.exp(-gamma * h * h)
                    cand = X[i].copy()
                    copy = diff & (rng.random(n) < beta)
                    if absorb:
                        cand[copy] = X[j][copy]
                    reset = rng.random(n) < alpha
                    if not absorb and not reset.any():
                        reset[rng.integers(0, n)] = True  # mutation-only control: at least one gene changes
                    cand[reset] = rng.integers(0, m, size=reset.sum())
                    fc = tr(cand)[0]
                    moved_any[i] = True
                    if accept == "always" or fc >= I[i]:
                        X[i], I[i] = cand, fc
        for i in np.where(~moved_any)[0]:
            if tr.done:
                break
            cand = X[i].copy()
            k = rng.integers(0, n)
            cand[k] = rng.integers(0, m)
            fc = tr(cand)[0]
            if fc >= I[i]:
                X[i], I[i] = cand, fc
        alpha *= alpha_decay
    return tr


def pso(inst, rng, max_fe=20000, log_every=200, pop=25,
        w=0.7298, c1=1.49618, c2=1.49618, vmax=0.2):
    """Global-best PSO with constriction-equivalent coefficients."""
    n, m = inst.n, inst.m
    tr = Tracker(inst, max_fe, log_every)
    Z = rng.random((pop, n))
    V = rng.uniform(-vmax, vmax, (pop, n))
    f = tr(_decode(Z, m))
    P, Pf = Z.copy(), f.copy()
    g = P[Pf.argmax()].copy()
    while not tr.done:
        r1, r2 = rng.random((pop, n)), rng.random((pop, n))
        V = np.clip(w * V + c1 * r1 * (P - Z) + c2 * r2 * (g - Z), -vmax, vmax)
        Z = np.clip(Z + V, 0.0, 1.0 - EPS)
        f = tr(_decode(Z, m))
        k = len(f)
        better = f > Pf[:k]
        P[:k][better], Pf[:k][better] = Z[:k][better], f[better]
        g = P[Pf.argmax()].copy()
    return tr


def genetic(inst, rng, max_fe=20000, log_every=200, pop=50,
            pc=0.9, pm=None, elite=2, tour=2):
    """Integer-coded GA: tournament selection, uniform crossover,
    random-reset mutation and elitism."""
    n, m = inst.n, inst.m
    pm = 1.0 / n if pm is None else pm
    tr = Tracker(inst, max_fe, log_every)
    X = rng.integers(0, m, size=(pop, n))
    f = tr(X)
    while not tr.done:
        order = np.argsort(-f)
        children = [X[order[:elite]].copy()]
        need = pop - elite

        def pick(k):
            c = rng.integers(0, pop, size=(k, tour))
            return X[c[np.arange(k), f[c].argmax(1)]]

        A, B = pick(need), pick(need)
        mask = (rng.random((need, n)) < 0.5) & (rng.random((need, 1)) < pc)
        C = np.where(mask, B, A)
        mut = rng.random((need, n)) < pm
        C[mut] = rng.integers(0, m, size=mut.sum())
        children.append(C)
        newX = np.vstack(children)
        fc = tr(C)
        k = len(fc)
        if k < need:
            break
        X, f = newX, np.concatenate([f[order[:elite]], fc])
    return tr


ALGORITHMS = {
    "FA": firefly,
    "DFA": discrete_firefly,
    "PSO": pso,
    "GA": genetic,
    "RS": random_search,
}
