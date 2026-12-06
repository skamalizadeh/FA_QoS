"""Wall-clock time of the exact solver (Algorithm 1) on the 12 main scenarios."""
import time

import numpy as np

from qos_model import exact_optimum, load_qws, make_instance

qws = load_qws()
for n in (5, 10, 20, 30):
    for m in (25, 50, 100):
        inst = make_instance(qws, n, m, 1000 * n + m)
        ts = []
        for _ in range(20):
            t0 = time.perf_counter()
            exact_optimum(inst)
            ts.append(time.perf_counter() - t0)
        print(f"n={n:2d} m={m:3d}: median {1000 * np.median(ts):.2f} ms over 20 repetitions")
