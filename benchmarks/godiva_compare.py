"""Run Godiva in mcnt with OpenMC's 30-group data and compare.

    python benchmarks/godiva_openmc.py      # first, needs OpenMC + nuclear data
    python benchmarks/godiva_compare.py     # mcnt only

Writes results/godiva.md and results/godiva.png.
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from mcnt import Sphere, run_eigenvalue  # noqa: E402
from godiva_common import (JSON_NAME, K_BENCHMARK, K_BENCHMARK_SD, RADIUS,  # noqa: E402
                           arrays_from_json, build_variants)

OUT = os.path.join(os.path.dirname(__file__), "..", "results")
LABEL = {"P0": "P0 (isotropic)", "TC": "transport-corrected P0", "P1": "P1"}


def pcm(a, b):
    return (a - b) / b * 1e5


def main():
    with open(os.path.join(OUT, JSON_NAME), encoding="utf-8") as f:
        d = json.load(f)
    N, B, I = d["particles"], d["batches"], d["inactive"]
    variants, n_clip = build_variants(arrays_from_json(d))

    k_mc = {}
    for name, (mat, _) in variants.items():
        r = run_eigenvalue(mat, Sphere(RADIUS), N, B, I, seed=2026)
        k_mc[name] = r.k()
        print(f"mcnt {name}: k = {k_mc[name][0]:.5f} +/- {k_mc[name][1]:.5f}")

    k_ce, s_ce = d["k_ce"]
    lines = [f"Godiva (HEU-MET-FAST-001), r = {RADIUS} cm. OpenMC {d['openmc_version']}, "
             f"{os.path.basename(os.path.dirname(d['cross_sections']))}. "
             f"{N} particles x {B} batches ({I} inactive). 30 energy groups.\n",
             f"Benchmark k = {K_BENCHMARK:.4f} ± {K_BENCHMARK_SD:.4f}; "
             f"OpenMC continuous energy k = {k_ce:.5f} ± {s_ce:.5f} "
             f"({pcm(k_ce, K_BENCHMARK):+.0f} pcm vs benchmark)\n",
             "| Scattering | mcnt k | OpenMC MG k | mcnt − OpenMC MG | MG − CE |",
             "|---|---|---|---|---|"]
    for name in variants:
        km, sm = k_mc[name]
        ko, so = d["k_mg"][name]
        note = " ¹" if name == "P1" and n_clip else ""
        lines.append(f"| {LABEL[name]}{note} | {km:.5f} ± {sm:.5f} | {ko:.5f} ± {so:.5f} | "
                     f"{pcm(km, ko):+.0f} ± {np.hypot(sm, so) / ko * 1e5:.0f} pcm | "
                     f"{pcm(ko, k_ce):+.0f} pcm |")
    if n_clip:
        lines += ["", f"¹ {n_clip} of the {len(d['flux']) ** 2} P1 transfers have |mubar| > 1/3 "
                  f"(max {d['max_abs_mubar']:.2f}); mcnt clips them to ±1/3, OpenMC uses the "
                  "exact moments, so this row is not a like-for-like code check."]
    text = "\n".join(lines)
    print(text)
    with open(os.path.join(OUT, "godiva.md"), "w", encoding="utf-8") as f:
        f.write(text + "\n")

    # ---- figure: spectrum and k comparison
    e = np.array(d["edges_ascending"])[::-1]            # descending, mcnt order
    phi = np.array(d["flux"])
    leth = np.log(e[:-1] / e[1:])
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.2))
    a1.stairs((phi / leth)[::-1] / (phi / leth).max(), e[::-1], color="#1f3864", lw=1.5)
    a1.set_xscale("log")
    a1.set_xlim(1e3, 2e7)
    a1.set_xlabel("Neutron energy [eV]")
    a1.set_ylabel("Flux per unit lethargy (max = 1)")
    a1.set_title("Godiva neutron spectrum (OpenMC CE, 30 groups)", fontsize=10)

    rows = [("OpenMC CE", k_ce, s_ce, "#d95f02")]
    for name in variants:
        rows.append((f"OpenMC MG {name}", *d["k_mg"][name], "#d95f02"))
        rows.append((f"mcnt {name}", *k_mc[name], "#1f3864"))
    y = np.arange(len(rows))
    a2.axvspan(K_BENCHMARK - K_BENCHMARK_SD, K_BENCHMARK + K_BENCHMARK_SD, color="0.88",
               label="benchmark ± 1σ")
    a2.axvline(K_BENCHMARK, color="0.4", lw=0.8)
    for yi, (lab, k, s, c) in zip(y, rows):
        a2.errorbar(k, yi, xerr=2 * s, fmt="o", color=c, capsize=3)
    a2.set_yticks(y, [r[0] for r in rows])
    a2.invert_yaxis()
    a2.set_xlabel("k_eff  (error bars 2σ)")
    a2.set_title("Code check (mcnt vs OpenMC MG) and physics (vs benchmark)", fontsize=10)
    a2.legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "godiva.png"), dpi=150)
    print("written to", os.path.abspath(OUT))


if __name__ == "__main__":
    main()
