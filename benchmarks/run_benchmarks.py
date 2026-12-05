"""Run all verification benchmarks, write results/benchmarks.md and figures.

    python benchmarks/run_benchmarks.py            # full run (~1 min)
    python benchmarks/run_benchmarks.py --quick    # smaller run
"""
import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from mcnt import InfiniteMedium, PinCell, Sphere, k_infinite, run_eigenvalue  # noqa: E402
from mcnt.library import (C5G7_PIN_RADIUS, C5G7_PITCH, CRITICAL_SPHERES,  # noqa: E402
                          CRITICAL_SPHERES_P1, c5g7_uo2, sood_pua, two_group_lwr_like)

OUT = os.path.join(os.path.dirname(__file__), "..", "results")


def cases():
    yield "2-group infinite medium", two_group_lwr_like(), InfiniteMedium(), k_infinite(two_group_lwr_like())
    yield "PUa-1-0-IN (k_inf)", sood_pua(), InfiniteMedium(), k_infinite(sood_pua())
    for name, (mat, R) in CRITICAL_SPHERES.items():
        yield f"{name} (R = {R} cm)", mat(), Sphere(R), 1.0
    for name, (mat, R) in CRITICAL_SPHERES_P1.items():
        yield f"{name}, P1 (R = {R} cm)", mat(), Sphere(R), 1.0
    yield ("C5G7 UO2 homogeneous pin cell", c5g7_uo2(),
           PinCell(C5G7_PITCH, [C5G7_PIN_RADIUS]), k_infinite(c5g7_uo2()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    N, B, I = (5_000, 80, 20) if a.quick else (50_000, 220, 40)
    os.makedirs(OUT, exist_ok=True)

    rows, sphere_runs = [], {}
    for name, mat, geom, ref in cases():
        r = run_eigenvalue(mat, geom, N, B, I, seed=2026)
        k, s = r.k("combined")
        dev = (k - ref) / ref * 1e5
        rows.append((name, ref, k, s, dev, dev / (s / ref * 1e5)))
        if isinstance(geom, Sphere):
            sphere_runs[name] = r
        print(f"{name:32s} ref={ref:.6f}  k={k:.5f} ± {s:.5f}  Δ={dev:+.0f} pcm")

    # ---- markdown table
    with open(os.path.join(OUT, "benchmarks.md"), "w", encoding="utf-8") as f:
        f.write(f"Particles/batch: {N}, batches: {B} ({I} inactive)\n\n")
        f.write("| Case | Reference k | MC k (combined) | 1σ | Δ [pcm] | Δ/σ |\n|---|---|---|---|---|---|\n")
        for n, ref, k, s, d, z in rows:
            f.write(f"| {n} | {ref:.6f} | {k:.5f} | {s:.5f} | {d:+.0f} | {z:+.2f} |\n")

    # ---- figure 1: deviation from reference
    fig, ax = plt.subplots(figsize=(7, 3.2))
    y = np.arange(len(rows))
    dev = np.array([r[4] for r in rows])
    err = np.array([r[3] / r[1] * 1e5 for r in rows])
    ax.errorbar(dev, y, xerr=2 * err, fmt="o", color="#1f3864", capsize=4)
    ax.axvline(0, color="0.4", lw=0.8)
    ax.set_yticks(y, [r[0] for r in rows])
    ax.invert_yaxis()
    ax.set_xlabel("Deviation from reference k [pcm]  (error bars: 2σ)")
    ax.set_title("mcnt verification against analytic benchmarks")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "verification.png"), dpi=150)

    # ---- figure 2: convergence of one critical sphere
    name, r = next(iter(sphere_runs.items()))
    b = np.arange(1, B + 1)
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(7, 5), sharex=True)
    a1.plot(b, r.k_batches[:, 0], lw=0.8, color="#1f3864", label="collision estimator")
    km, ks = r.k("combined")
    a1.axhline(1.0, color="0.3", ls="--", lw=0.8, label="reference k = 1")
    a1.axvspan(0, I, color="0.9", label="inactive batches")
    a1.set_ylabel("k per batch")
    a1.legend(frameon=False, fontsize=8, loc="lower right")
    a1.set_title(f"{name}: k = {km:.5f} ± {ks:.5f}")
    a2.plot(b, r.entropy, lw=0.8, color="#7f2704")
    a2.axvspan(0, I, color="0.9")
    a2.set_ylabel("Shannon entropy [bits]")
    a2.set_xlabel("Batch")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "convergence.png"), dpi=150)
    print("written to", os.path.abspath(OUT))


if __name__ == "__main__":
    main()
