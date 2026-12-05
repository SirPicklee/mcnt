"""Parallel scaling: runtime of the C5G7 pin cell vs number of threads.

    python benchmarks/scaling.py            # 1, 2, 4, ... up to all cores
    python benchmarks/scaling.py --quick

Every thread count must give bit-identical k (same seed); the script checks it.
Writes results/scaling.md and results/scaling.png.
"""
import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from mcnt import PinCell, run_eigenvalue  # noqa: E402
from mcnt.library import C5G7_PIN_RADIUS, C5G7_PITCH, c5g7_uo2, c5g7_water  # noqa: E402

OUT = os.path.join(os.path.dirname(__file__), "..", "results")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    N, B, I = (5_000, 20, 5) if a.quick else (50_000, 40, 10)
    ncpu = os.cpu_count() or 1
    counts = sorted({1, *[2 ** i for i in range(1, 8) if 2 ** i <= ncpu], ncpu})

    mats = [c5g7_uo2(), c5g7_water()]
    geom = PinCell(C5G7_PITCH, [C5G7_PIN_RADIUS])
    run_eigenvalue(mats, geom, 500, 2, 1, threads=2)  # compile first

    rows, k_ref = [], None
    for t in counts:
        r = run_eigenvalue(mats, geom, N, B, I, seed=7, threads=t)
        k = r.k()[0]
        k_ref = k if k_ref is None else k_ref
        rows.append((t, r.runtime, k))
        print(f"threads = {t:3d}  time = {r.runtime:7.2f} s  k = {k:.6f}")
    if any(k != k_ref for *_, k in rows):
        raise SystemExit("ERROR: k depends on the thread count")

    t1 = rows[0][1]
    L = [f"C5G7 pin cell, {N} particles x {B} batches, {ncpu} logical cores. "
         "k is bit-identical for every thread count.\n",
         "| Threads | Time [s] | Speed-up | Efficiency |", "|---|---|---|---|"]
    for t, rt, _ in rows:
        L.append(f"| {t} | {rt:.2f} | ×{t1 / rt:.2f} | {t1 / rt / t * 100:.0f} % |")
    text = "\n".join(L)
    print(text)
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "scaling.md"), "w", encoding="utf-8") as f:
        f.write(text + "\n")

    ts = np.array([r[0] for r in rows])
    sp = t1 / np.array([r[1] for r in rows])
    fig, ax = plt.subplots(figsize=(5.5, 4))
    ax.plot(ts, ts, "--", color="0.5", lw=0.8, label="ideal")
    ax.plot(ts, sp, "o-", color="#1f3864", label="mcnt")
    ax.set_xlabel("Threads")
    ax.set_ylabel("Speed-up vs 1 thread")
    ax.set_title("Parallel scaling, C5G7 pin cell", fontsize=10)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "scaling.png"), dpi=150)
    print("written to", os.path.abspath(OUT))


if __name__ == "__main__":
    main()
