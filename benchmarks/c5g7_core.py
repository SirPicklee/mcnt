"""2-D C5G7 MOX benchmark (NEA/NSC/DOC(2003)16): quarter core, 1056 fuel pins.

    python benchmarks/c5g7_core.py           # 200,000 x 300 batches (100 inactive)
    python benchmarks/c5g7_core.py --quick

Compares k, the maximum and minimum pin power and the three assembly powers with
the official MCNP reference. Pin powers are normalised to a mean of 1 over fuel pins.
Writes results/c5g7_core.md, c5g7_core.png and c5g7_pin_powers.npy.
"""
import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from mcnt import run_eigenvalue  # noqa: E402
from mcnt.library import C5G7_CORE_REFERENCE as REF, c5g7_core  # noqa: E402

OUT = os.path.join(os.path.dirname(__file__), "..", "results")
ASSEMBLIES = {"inner_uo2": [(0, 0)], "mox": [(17, 0), (0, 17)], "outer_uo2": [(17, 17)]}
NAMES = {"inner_uo2": "Inner UO2 assembly", "mox": "MOX assembly",
         "outer_uo2": "Outer UO2 assembly"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    N, B, I = (10_000, 60, 30) if a.quick else (200_000, 300, 100)

    mats, lat = c5g7_core()
    r = run_eigenvalue(mats, lat, N, B, I, seed=2026)
    k, sk = r.k()

    fuel = np.isin(lat.pin_map, [0, 1, 2, 3])
    raw = lat.pin_values(r.fission.sum(axis=1))
    rel_err = lat.pin_values(r.fission_total_std) / np.where(raw > 0, raw, 1.0)
    p = raw / raw[fuel].mean()
    p_map = np.where(fuel, p, np.nan)

    # assembly powers per active batch (each batch normalised on its own), so that
    # their uncertainty includes the coupling through the normalisation
    pb = np.array([lat.pin_values(fb) for fb in r.fission_total_batches])
    pb = pb / pb[:, fuel].mean(axis=1)[:, None, None]
    n_act = pb.shape[0]

    def block(arr, ix, iy):
        s = (slice(ix, ix + 17), slice(iy, iy + 17))
        return (arr[..., s[0], s[1]] * fuel[s]).sum(axis=(-2, -1))

    ass = {}
    for key, corners in ASSEMBLIES.items():
        series = np.mean([block(pb, *c) for c in corners], axis=0)
        ass[key] = (np.mean([block(p, *c) for c in corners]),
                    series.std(ddof=1) / np.sqrt(n_act))
    imax = np.unravel_index(np.nanargmax(p_map), p_map.shape)
    imin = np.unravel_index(np.nanargmin(p_map), p_map.shape)
    ours = {"max_pin": (p[imax], p[imax] * rel_err[imax]),
            "min_pin": (p[imin], p[imin] * rel_err[imin]), **ass}

    rk = REF["k"]
    L = [f"2-D C5G7, {N} particles x {B} batches ({I} inactive), "
         f"{(B - I) * N / 1e6:.1f} M active histories, {r.runtime / 60:.1f} min.\n",
         "| Quantity | mcnt | Reference (MCNP) | Δ | Δ / σ_mcnt |", "|---|---|---|---|---|",
         f"| k_eff | {k:.5f} ± {sk:.5f} | {rk:.5f} | {(k - rk) / rk * 1e5:+.0f} pcm | "
         f"{(k - rk) / sk:+.2f} |"]
    for key in ("max_pin", "min_pin", "inner_uo2", "mox", "outer_uo2"):
        v, e = ours[key]
        rv, rr = REF[key]
        label = {"max_pin": "Maximum pin power", "min_pin": "Minimum pin power"}.get(key, NAMES.get(key))
        L.append(f"| {label} | {v:.3f} ± {e:.3f} | {rv:.3f} ± {rv * rr:.3f} | "
                 f"{(v - rv) / rv * 100:+.2f} % | {(v - rv) / e:+.2f} |")
    imax, imin = tuple(int(i) for i in imax), tuple(int(i) for i in imin)
    L += ["", f"Maximum pin at cell (x, y) = {imax}, minimum at {imin} "
          "(0, 0 is the reflective corner of the inner UO2 assembly).",
          f"RMS relative statistical error of the fuel pin powers: "
          f"{np.sqrt(np.mean(rel_err[fuel] ** 2)) * 100:.2f} %.",
          "The maximum and minimum of 1056 noisy values are biased outward by roughly "
          "the pin error; this vanishes as the statistics improve.",
          "Reference uncertainties are as tabulated in the benchmark report."]
    text = "\n".join(L)
    print(text)
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "c5g7_core.md"), "w", encoding="utf-8") as f:
        f.write(text + "\n")
    np.save(os.path.join(OUT, "c5g7_pin_powers.npy"), p_map)

    # ---- figure: pin power map + source convergence
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 5.6),
                                 gridspec_kw={"width_ratios": [1.25, 1]})
    size = lat.size
    im = a1.imshow(p_map.T, origin="lower", extent=[0, size, 0, size], cmap="inferno")
    for x in (21.42, 42.84):
        a1.axvline(x, color="w", lw=0.6)
        a1.axhline(x, color="w", lw=0.6)
    for (cx, cy), lab in [((10.7, 10.7), "UO2"), ((32.1, 10.7), "MOX"),
                          ((10.7, 32.1), "MOX"), ((32.1, 32.1), "UO2")]:
        a1.text(cx, cy + 4.4, lab, color="w", ha="center", va="center", fontsize=10,
                bbox=dict(facecolor="black", alpha=0.45, lw=0, pad=1.5))
    a1.text(53.5, 53.5, "water\nreflector", color="0.3", ha="center", va="center", fontsize=9)
    a1.set_xlabel("x [cm]  (x = 0, y = 0: reflective)")
    a1.set_ylabel("y [cm]")
    a1.set_title(f"C5G7 pin powers (mean 1), k = {k:.5f} ± {sk:.5f}\n"
                 "white cells: guide tubes and fission chambers", fontsize=10)
    fig.colorbar(im, ax=a1, fraction=0.046, label="Relative pin power")

    b = np.arange(1, B + 1)
    a2.plot(b, r.entropy, color="#7f2704", lw=0.9)
    a2.axvspan(0, I, color="0.9", label="inactive batches")
    a2.set_xlabel("Batch")
    a2.set_ylabel("Shannon entropy of the fission source [bits]")
    a2.set_title("Fission source convergence", fontsize=10)
    a2.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "c5g7_core.png"), dpi=150)
    print("written to", os.path.abspath(OUT))


if __name__ == "__main__":
    main()
