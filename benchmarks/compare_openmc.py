"""Run the C5G7 pin cell in mcnt and compare with results/openmc_pincell.json.

    python benchmarks/openmc_pincell.py     # first, needs OpenMC
    python benchmarks/compare_openmc.py     # mcnt only

Writes results/pincell_comparison.md and .png; with a mesh tally in the
OpenMC results also pincell_maps.png and pincell_mesh_comparison.png.
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from mcnt import PinCell, run_eigenvalue  # noqa: E402
from mcnt.library import C5G7_PIN_RADIUS, C5G7_PITCH, c5g7_uo2, c5g7_water  # noqa: E402
from pincell_maps import normalised_thermal, plot_maps  # noqa: E402

OUT = os.path.join(os.path.dirname(__file__), "..", "results")
REGIONS = ["fuel", "moderator"]


def main():
    with open(os.path.join(OUT, "openmc_pincell.json"), encoding="utf-8") as f:
        ref = json.load(f)
    N, B, I = ref["particles"], ref["batches"], ref["inactive"]

    geom = PinCell(C5G7_PITCH, [C5G7_PIN_RADIUS])
    n_mesh = ref.get("mesh_n", 0)
    r = run_eigenvalue([c5g7_uo2(), c5g7_water()], geom, N, B, I, seed=2026, mesh=n_mesh)
    k, ks = r.k("combined")
    dk = (k - ref["k"]) / ref["k"] * 1e5
    sk = np.hypot(ks, ref["k_std"]) / ref["k"] * 1e5

    f_mc, s_mc = r.flux, r.flux_std
    f_om, s_om = np.array(ref["flux"]), np.array(ref["flux_std"])
    rel = (f_mc - f_om) / f_om * 100
    rel_sd = np.hypot(s_mc, s_om) / f_om * 100
    G = f_mc.shape[1]

    # disadvantage factor: volume-averaged moderator/fuel flux, thermal group
    fd_mc = r.flux_density
    fd_om = f_om / geom.volumes()[:, None]
    dis_mc, dis_om = fd_mc[1, -1] / fd_mc[0, -1], fd_om[1, -1] / fd_om[0, -1]

    lines = [f"C5G7 UO2 pin cell, {N} particles x {B} batches ({I} inactive). "
             f"OpenMC {ref['openmc_version']}\n",
             "| Quantity | mcnt | OpenMC | Δ |", "|---|---|---|---|",
             f"| k | {k:.5f} ± {ks:.5f} | {ref['k']:.5f} ± {ref['k_std']:.5f} | "
             f"{dk:+.0f} ± {sk:.0f} pcm |",
             f"| thermal flux ratio (moderator/fuel) | {dis_mc:.4f} | {dis_om:.4f} | "
             f"{(dis_mc / dis_om - 1) * 100:+.2f} % |",
             "", "Region flux, relative difference mcnt vs OpenMC [%] (± 1σ):", "",
             "| Group | " + " | ".join(REGIONS) + " |", "|---|---|---|"]
    for g in range(G):
        lines.append(f"| {g + 1} | " + " | ".join(
            f"{rel[i, g]:+.2f} ± {rel_sd[i, g]:.2f}" for i in range(2)) + " |")
    if n_mesh:
        lines += ["", *compare_mesh(r, ref)]
    text = "\n".join(lines)
    print(text)
    with open(os.path.join(OUT, "pincell_comparison.md"), "w", encoding="utf-8") as f:
        f.write(text + "\n")

    # ---- figure: group flux in both regions, and relative difference
    gs = np.arange(1, G + 1)
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(7, 5.5), sharex=True,
                                 gridspec_kw={"height_ratios": [2, 1]})
    for i, (c, lab) in enumerate(zip(["#7f2704", "#1f3864"], REGIONS)):
        a1.plot(gs, fd_om[i], "o", mfc="none", color=c, ms=8, label=f"OpenMC {lab}")
        a1.plot(gs, fd_mc[i], "x", color=c, ms=7, label=f"mcnt {lab}")
        a2.errorbar(gs + (i - 0.5) * 0.15, rel[i], yerr=2 * rel_sd[i], fmt="o",
                    color=c, capsize=3, label=lab)
    a1.set_yscale("log")
    a1.set_ylabel("Volume-averaged flux\n[per source neutron · cm⁻²]")
    a1.legend(frameon=False, fontsize=8, ncol=2)
    a1.set_title(f"C5G7 pin cell: k(mcnt) − k(OpenMC) = {dk:+.0f} ± {sk:.0f} pcm")
    a2.axhline(0, color="0.4", lw=0.8)
    a2.set_ylabel("mcnt vs OpenMC [%]\n(error bars 2σ)")
    a2.set_xlabel("Energy group (1 = fastest)")
    a2.set_xticks(gs)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "pincell_comparison.png"), dpi=150)
    print("written to", os.path.abspath(OUT))


def compare_mesh(r, ref):
    """Cell-by-cell comparison of the mesh tallies; also draws the map figures."""
    n = ref["mesh_n"]
    f_om = np.array(ref["mesh_flux"])
    s_om = np.array(ref["mesh_flux_std"])
    f_mc, s_mc = r.mesh_flux, r.mesh_flux_std
    z = (f_mc - f_om) / np.hypot(s_mc, s_om)          # (n, n, G)
    rel = (f_mc - f_om) / f_om * 100

    p_om = np.array(ref["mesh_fission"]).sum(axis=2)
    p_om = p_om / p_om[p_om > 0].mean()
    fuel = p_om > 0
    p_rel = (r.mesh_power[fuel] - p_om[fuel]) / p_om[fuel] * 100

    out = [f"Mesh tally, {n} x {n} cells x 7 groups = {z.size} values:", "",
           "| Metric | Value | Expected if the codes agree |", "|---|---|---|",
           f"| mean z = Δ/σ | {z.mean():+.3f} | ≈ 0 |",
           f"| std of z | {z.std():.3f} | ≈ 1 |",
           f"| share of cells with abs(z) < 2 | {(np.abs(z) < 2).mean() * 100:.1f} % | ≈ 95 % |",
           f"| largest abs(Δ), thermal flux | {np.abs(rel[:, :, -1]).max():.2f} % | statistical noise |",
           f"| RMS Δ, fission rate per fuel cell | {np.sqrt((p_rel ** 2).mean()):.2f} % | statistical noise |"]

    # figures: mcnt maps with OpenMC radial profile overlaid, and the thermal z map
    k, ks = r.k()
    plot_maps(r.mesh_edges, normalised_thermal(f_mc), r.mesh_power,
              os.path.join(OUT, "pincell_maps.png"),
              f"C5G7 UO2 pin cell, mcnt: k = {k:.5f} ± {ks:.5f}",
              ref_thermal=normalised_thermal(f_om))
    e = r.mesh_edges
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4))
    im = a1.imshow(z[:, :, -1].T, origin="lower", extent=[e[0], e[-1], e[0], e[-1]],
                   cmap="RdBu_r", vmin=-4, vmax=4)
    fig.colorbar(im, ax=a1, fraction=0.046, label="(mcnt − OpenMC) / σ")
    a1.set_title("Thermal flux, cell-by-cell difference", fontsize=10)
    a1.set_xlabel("x [cm]")
    a1.set_ylabel("y [cm]")
    zz = z.ravel()
    a2.hist(zz, bins=np.linspace(-5, 5, 51), density=True, color="#1f3864", alpha=0.7,
            label=f"all {zz.size} mesh values")
    xs = np.linspace(-5, 5, 200)
    a2.plot(xs, np.exp(-xs ** 2 / 2) / np.sqrt(2 * np.pi), color="#d95f02",
            label="standard normal")
    a2.set_xlabel("z = (mcnt − OpenMC) / σ")
    a2.set_ylabel("Density")
    a2.set_title("Differences are pure statistical noise if z ~ N(0, 1)", fontsize=10)
    a2.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "pincell_mesh_comparison.png"), dpi=150)
    plt.close(fig)
    return out


if __name__ == "__main__":
    main()
