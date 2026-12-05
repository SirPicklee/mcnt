"""Godiva (HEU-MET-FAST-001) in OpenMC: continuous-energy reference + 30-group data.

Needs OpenMC and a continuous-energy library (OPENMC_CROSS_SECTIONS):
    conda activate openmc-env
    python benchmarks/godiva_openmc.py           # 100,000 x 150 batches (50 inactive)
    python benchmarks/godiva_openmc.py --quick

Steps
  1. continuous-energy (CE) run of the bare sphere; the same run tallies
     30-group cross sections, fission spectrum and P0/P1 scattering matrices
  2. multigroup (MG) OpenMC runs with that data: P0, transport-corrected P0, P1
Writes results/godiva_openmc.json, which godiva_compare.py reads.
"""
import argparse
import json
import os
import tempfile

import numpy as np
import openmc
import openmc.mgxs

from godiva_common import (ATOM_DENSITIES, EDGES, G, JSON_NAME, RADIUS,
                           build_variants)

OUT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "results"))


def _settings(N, B, I, multigroup=False):
    s = openmc.Settings()
    s.particles, s.batches, s.inactive = N, B, I
    s.source = openmc.IndependentSource(space=openmc.stats.Point())
    s.output = {"tallies": False}
    s.seed = 2026
    if multigroup:
        s.energy_mode = "multi-group"
    return s


def _sphere(material):
    sph = openmc.Sphere(r=RADIUS, boundary_type="vacuum")
    return openmc.Geometry([openmc.Cell(fill=material, region=-sph)])


def run_ce(N, B, I, work):
    heu = openmc.Material(name="Godiva HEU")
    heu.set_density("sum")
    for nuc, n in ATOM_DENSITIES.items():
        heu.add_nuclide(nuc, n)

    ef = openmc.EnergyFilter(EDGES)
    eo = openmc.EnergyoutFilter(EDGES)
    t_rates = openmc.Tally(name="rates")
    t_rates.filters = [ef]
    t_rates.scores = ["flux", "total", "absorption", "fission", "nu-fission"]
    t_chi = openmc.Tally(name="chi")
    t_chi.filters = [eo]
    t_chi.scores = ["nu-fission"]
    t_scat = openmc.Tally(name="scatter")
    t_scat.filters = [ef, eo, openmc.LegendreFilter(1)]
    t_scat.scores = ["scatter"]

    model = openmc.Model(_sphere(heu), openmc.Materials([heu]), _settings(N, B, I),
                         openmc.Tallies([t_rates, t_chi, t_scat]))
    sp_path = model.run(cwd=os.path.join(work, "ce"))

    with openmc.StatePoint(sp_path) as sp:
        k = sp.keff
        tr = sp.get_tally(name="rates")
        r = {sc: tr.get_values(scores=[sc]).ravel()[::-1] for sc in tr.scores}
        chi = sp.get_tally(name="chi").get_values(scores=["nu-fission"]).ravel()[::-1]
        # bins: E_in (outer) x E_out x Legendre (inner); flip both energy axes
        sc = sp.get_tally(name="scatter").get_values(scores=["scatter"]).reshape(G, G, 2)
        sc = sc[::-1, ::-1, :]

    phi = r["flux"]
    safe = np.where(phi > 0, phi, 1.0)
    xs = {"flux": phi,
          "sigma_t": r["total"] / safe,
          "sigma_a": r["absorption"] / safe,
          "nu_sigma_f": r["nu-fission"] / safe,
          "sigma_f": r["fission"] / safe,
          "chi": chi / chi.sum(),
          "s0": sc[:, :, 0] / safe[:, None],
          "s1": sc[:, :, 1] / safe[:, None]}
    return k, xs


def run_mg(name, mat, scatter, N, B, I, work):
    groups = openmc.mgxs.EnergyGroups(EDGES)
    xs = openmc.XSdata(name, groups)
    xs.order = scatter.shape[2] - 1
    xs.set_total(mat.sigma_t)
    xs.set_absorption(mat.sigma_a)
    xs.set_scatter_matrix(scatter)          # [g_in, g_out, legendre], group 0 fastest
    xs.set_fission(mat.sigma_f)
    xs.set_nu_fission(mat.nu_sigma_f)
    xs.set_chi(mat.chi)
    lib = openmc.MGXSLibrary(groups)
    lib.add_xsdata(xs)
    run_dir = os.path.join(work, f"mg_{name}")
    os.makedirs(run_dir, exist_ok=True)
    lib_path = os.path.join(run_dir, "mgxs.h5")
    lib.export_to_hdf5(lib_path)

    m = openmc.Material(name=name)
    m.set_density("macro", 1.0)
    m.add_macroscopic(name)
    mats = openmc.Materials([m])
    mats.cross_sections = lib_path
    model = openmc.Model(_sphere(m), mats, _settings(N, B, I, multigroup=True))
    sp_path = model.run(cwd=run_dir)
    with openmc.StatePoint(sp_path) as sp:
        return sp.keff


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    N, B, I = (10_000, 60, 20) if a.quick else (100_000, 150, 50)
    if "OPENMC_CROSS_SECTIONS" not in os.environ:
        raise SystemExit("OPENMC_CROSS_SECTIONS is not set (see README)")

    work = tempfile.mkdtemp(prefix="godiva_")
    print(f"working directory: {work}\n--- continuous energy ---")
    k_ce, xs = run_ce(N, B, I, work)
    print(f"CE k = {k_ce.nominal_value:.5f} +/- {k_ce.std_dev:.5f}")

    variants, n_clip = build_variants(xs)
    mubar = np.divide(xs["s1"], xs["s0"], out=np.zeros_like(xs["s0"]), where=xs["s0"] > 0)
    k_mg = {}
    for name, (mat, scatter) in variants.items():
        print(f"--- multigroup {name} ---")
        k = run_mg(name, mat, scatter, N, B, I, work)
        k_mg[name] = [k.nominal_value, k.std_dev]
        print(f"MG {name} k = {k.nominal_value:.5f} +/- {k.std_dev:.5f}")

    os.makedirs(OUT, exist_ok=True)
    res = {"openmc_version": openmc.__version__,
           "cross_sections": os.environ["OPENMC_CROSS_SECTIONS"],
           "particles": N, "batches": B, "inactive": I,
           "edges_ascending": EDGES.tolist(),
           "k_ce": [k_ce.nominal_value, k_ce.std_dev], "k_mg": k_mg,
           "p1_transfers_clipped_for_mcnt": n_clip,
           "max_abs_mubar": float(np.abs(mubar).max()),
           **{k: v.tolist() for k, v in xs.items()}}
    path = os.path.join(OUT, JSON_NAME)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    print("\nwritten to", path)


if __name__ == "__main__":
    main()
