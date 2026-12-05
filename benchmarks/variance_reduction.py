"""Analog vs survival biasing + Russian roulette: bias check and figure of merit.

    python benchmarks/variance_reduction.py            # 5 seeds per mode
    python benchmarks/variance_reduction.py --quick

Each case is run with several independent seeds in both modes, so that
  * the mean k of each mode is compared using the spread between seeds
    (the honest uncertainty, which also captures inter-generation correlation),
  * FOM(k) = 1 / (relative variance x runtime), with the variance taken from
    the seed spread,
  * the batch-based sigma that mcnt reports is compared with the seed spread.
Writes results/variance_reduction.md and results/variance_reduction.png.
"""
import argparse
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from mcnt import PinCell, Sphere, run_eigenvalue  # noqa: E402
from mcnt.library import (C5G7_PIN_RADIUS, C5G7_PITCH, CRITICAL_SPHERES,  # noqa: E402
                          CRITICAL_SPHERES_P1, c5g7_uo2, c5g7_water)

OUT = os.path.join(os.path.dirname(__file__), "..", "results")
MODES = (("analog", False), ("survival", True))


def cases():
    m, R = CRITICAL_SPHERES["PUb-1-0-SP"]
    yield "PUb sphere (1 group)", m(), Sphere(R), 1.0, 0
    m, R = CRITICAL_SPHERES_P1["UD2Ob-1-1-SP"]
    yield "UD2Ob sphere (P1)", m(), Sphere(R), 1.0, 0
    yield ("C5G7 pin cell (7 groups)", [c5g7_uo2(), c5g7_water()],
           PinCell(C5G7_PITCH, [C5G7_PIN_RADIUS]), None, 20)
    gj = os.path.join(OUT, "godiva_openmc.json")
    if os.path.exists(gj):  # Godiva with OpenMC's 30-group TC-P0 data, if available
        from godiva_common import RADIUS, arrays_from_json, build_variants
        with open(gj, encoding="utf-8") as f:
            v, _ = build_variants(arrays_from_json(json.load(f)))
        yield "Godiva (30 groups, TC-P0)", v["TC"][0], Sphere(RADIUS), None, 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    N, B, I, S = (3_000, 40, 10, 3) if a.quick else (10_000, 60, 15, 5)

    # compile both code paths before timing anything
    for _, sb in MODES:
        run_eigenvalue(CRITICAL_SPHERES["PUb-1-0-SP"][0](), Sphere(6.0), 200, 3, 1,
                       survival_biasing=sb)

    rows, fom_k, fom_mesh = [], {}, {}
    for name, mat, geom, ref, mesh in cases():
        res = {}
        for mode, sb in MODES:
            runs = [run_eigenvalue(mat, geom, N, B, I, seed=100 + s, mesh=mesh,
                                   survival_biasing=sb) for s in range(S)]
            ks = np.array([r.k()[0] for r in runs])
            res[mode] = {
                "k": ks.mean(),
                "k_se": ks.std(ddof=1) / np.sqrt(S),                 # from the seed spread
                "sigma_seed": ks.std(ddof=1),                        # true 1-run sigma
                "sigma_rep": np.mean([r.k()[1] for r in runs]),      # batch-based sigma
                "time": np.mean([r.runtime for r in runs]),
                "coll": np.mean([r.collisions for r in runs]),
            }
            # FOM from the honest per-run sigma (seed spread), not the batch sigma
            res[mode]["fom"] = 1.0 / ((res[mode]["sigma_seed"] / res[mode]["k"]) ** 2
                                      * res[mode]["time"])
            if mesh:
                rel = [np.mean(r.mesh_flux_std[:, :, -1] / r.mesh_flux[:, :, -1]) for r in runs]
                res[mode]["fom_mesh"] = np.mean([1 / (e ** 2 * r.runtime)
                                                 for e, r in zip(rel, runs)])
            print(f"{name:28s} {mode:9s} k = {res[mode]['k']:.5f} ± {res[mode]['k_se']:.5f}  "
                  f"t = {res[mode]['time']:.1f} s  FOM = {res[mode]['fom']:.3g}")
        an, sv = res["analog"], res["survival"]
        z_modes = (sv["k"] - an["k"]) / np.hypot(an["k_se"], sv["k_se"])
        z_ref = {m: (res[m]["k"] - ref) / res[m]["k_se"] for m in res} if ref else None
        fom_k[name] = sv["fom"] / an["fom"]
        if mesh:
            fom_mesh[name] = sv["fom_mesh"] / an["fom_mesh"]
        rows.append((name, an, sv, z_modes, z_ref, ref))

    L = [f"{S} independent seeds per mode, {N} particles x {B} batches ({I} inactive). "
         "Uncertainties of k are the standard error over seeds.\n",
         "| Case | k analog | k survival | Δ / σ | vs reference | FOM(k) gain | "
         "collisions / history (an → sv) |", "|---|---|---|---|---|---|---|"]
    for name, an, sv, z, zr, ref in rows:
        refs = (f"{zr['analog']:+.1f}σ / {zr['survival']:+.1f}σ" if zr else "—")
        L.append(f"| {name} | {an['k']:.5f} ± {an['k_se']:.5f} | {sv['k']:.5f} ± {sv['k_se']:.5f} "
                 f"| {z:+.2f} | {refs} | ×{fom_k[name]:.2f} | {an['coll']:.1f} → {sv['coll']:.1f} |")
    if fom_mesh:
        L += ["", "Mesh tally (thermal flux, 20 x 20): FOM gain " +
              ", ".join(f"{n}: ×{g:.2f}" for n, g in fom_mesh.items())]
    L += ["", "Reported (batch) σ vs true σ from the seed spread, one run:", "",
          "| Case | mode | reported σ | true σ | true / reported |", "|---|---|---|---|---|"]
    for name, an, sv, *_ in rows:
        for mode, d in (("analog", an), ("survival", sv)):
            L.append(f"| {name} | {mode} | {d['sigma_rep']:.5f} | {d['sigma_seed']:.5f} | "
                     f"{d['sigma_seed'] / d['sigma_rep']:.2f} |")
    L += ["", f"With {S} seeds the true σ itself is uncertain by about "
          f"±{100 / np.sqrt(2 * (S - 1)):.0f} %."]
    text = "\n".join(L)
    print(text)
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "variance_reduction.md"), "w", encoding="utf-8") as f:
        f.write(text + "\n")

    labels = list(fom_k) + [f"{n}\nmesh tally" for n in fom_mesh]
    vals = list(fom_k.values()) + list(fom_mesh.values())
    fig, ax = plt.subplots(figsize=(8, 0.6 * len(vals) + 1.2))
    y = np.arange(len(vals))
    ax.barh(y, vals, color=["#1f3864"] * len(fom_k) + ["#7f2704"] * len(fom_mesh))
    ax.axvline(1.0, color="0.3", ls="--", lw=0.8)
    for yi, v in zip(y, vals):
        ax.text(v, yi, f" ×{v:.2f}", va="center", fontsize=9)
    ax.set_yticks(y, labels, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("FOM(survival biasing) / FOM(analog)   (> 1: faster convergence)")
    ax.set_title(f"Variance reduction gain, mean of {S} seeds", fontsize=10)
    ax.set_xlim(0, max(vals) * 1.25)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "variance_reduction.png"), dpi=150)
    print("written to", os.path.abspath(OUT))


if __name__ == "__main__":
    main()
