"""2D maps of the C5G7 pin cell from the mcnt mesh tally.

    python benchmarks/pincell_maps.py            # 50,000 x 220 batches, 50 x 50 mesh
    python benchmarks/pincell_maps.py --quick

Writes results/pincell_maps.png. compare_openmc.py reuses plot_maps().
"""
import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from mcnt import PinCell, run_eigenvalue  # noqa: E402
from mcnt.library import C5G7_PIN_RADIUS, C5G7_PITCH, c5g7_uo2, c5g7_water  # noqa: E402

OUT = os.path.join(os.path.dirname(__file__), "..", "results")


def radial_profile(edges, field):
    """Cell-centre radius and value for every mesh cell, sorted by radius."""
    c = 0.5 * (edges[1:] + edges[:-1])
    X, Y = np.meshgrid(c, c, indexing="ij")
    r = np.hypot(X, Y).ravel()
    o = np.argsort(r)
    return r[o], field.ravel()[o]


def plot_maps(edges, thermal, power, path, title, ref_thermal=None):
    """thermal, power: (n, n) arrays indexed [ix, iy]."""
    ext = [edges[0], edges[-1], edges[0], edges[-1]]
    fig, axs = plt.subplots(1, 3, figsize=(13, 4))

    # colour range of the power map from cells lying entirely inside the fuel;
    # cells cut by the pin surface are partly water and would flatten the scale
    c = 0.5 * (edges[1:] + edges[:-1])
    X, Y = np.meshgrid(c, c, indexing="ij")
    half_diag = np.diff(edges)[0] / np.sqrt(2)
    inner = np.hypot(X, Y) + half_diag < C5G7_PIN_RADIUS
    power = power / power[inner].mean()
    p_rng = (power[inner].min(), power[inner].max())

    for ax, data, lab, cmap, rng in [
            (axs[0], thermal, "Thermal flux (group 7), normalised", "viridis", (None, None)),
            (axs[1], np.ma.masked_equal(power, 0.0),
             "Fission rate, normalised to inner-fuel mean\n(edge cells are part water)", "inferno", p_rng)]:
        im = ax.imshow(data.T, origin="lower", extent=ext, cmap=cmap, vmin=rng[0], vmax=rng[1])
        ax.add_patch(Circle((0, 0), C5G7_PIN_RADIUS, fill=False, ec="w", lw=0.8, ls="--"))
        ax.set_title(lab, fontsize=10)
        ax.set_xlabel("x [cm]")
        ax.set_ylabel("y [cm]")
        fig.colorbar(im, ax=ax, fraction=0.046)

    r, v = radial_profile(edges, thermal)
    axs[2].plot(r, v, ".", ms=2, color="#1f3864", alpha=0.5, label="mcnt (mesh cells)")
    if ref_thermal is not None:
        r2, v2 = radial_profile(edges, ref_thermal)
        axs[2].plot(r2, v2, ".", ms=2, color="#d95f02", alpha=0.5, label="OpenMC (mesh cells)")
    axs[2].axvline(C5G7_PIN_RADIUS, color="0.4", ls="--", lw=0.8)
    axs[2].text(C5G7_PIN_RADIUS * 0.5, axs[2].get_ylim()[0], "fuel", ha="center", va="bottom")
    axs[2].text(C5G7_PIN_RADIUS * 1.35, axs[2].get_ylim()[0], "water", ha="center", va="bottom")
    axs[2].set_xlabel("Distance from pin centre [cm]")
    axs[2].set_ylabel("Thermal flux, normalised")
    axs[2].set_title("Thermal flux depression in the fuel", fontsize=10)
    axs[2].legend(frameon=False, fontsize=8, markerscale=4)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def normalised_thermal(mesh_flux):
    th = mesh_flux[:, :, -1]
    return th / th.mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--mesh", type=int, default=50)
    a = ap.parse_args()
    N, B, I = (5_000, 80, 20) if a.quick else (50_000, 220, 40)

    geom = PinCell(C5G7_PITCH, [C5G7_PIN_RADIUS])
    r = run_eigenvalue([c5g7_uo2(), c5g7_water()], geom, N, B, I, seed=2026, mesh=a.mesh)
    k, s = r.k()
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, "pincell_maps.png")
    plot_maps(r.mesh_edges, normalised_thermal(r.mesh_flux), r.mesh_power, path,
              f"C5G7 UO2 pin cell, mcnt: k = {k:.5f} ± {s:.5f}")
    print(r.summary())
    print("written to", os.path.abspath(path))


if __name__ == "__main__":
    main()
