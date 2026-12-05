"""Run the C5G7 UO2 pin cell in OpenMC (multigroup mode) with mcnt's own data.

Needs OpenMC (Ubuntu/WSL):  conda activate openmc-env
    python benchmarks/openmc_pincell.py            # 50,000 x 220 batches
    python benchmarks/openmc_pincell.py --quick

Writes results/openmc_pincell.json (k, region flux and a 50 x 50 mesh tally),
which compare_openmc.py reads.
"""
import argparse
import json
import os
import sys
import tempfile

import numpy as np
import openmc
import openmc.mgxs

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from mcnt.library import C5G7_PIN_RADIUS, C5G7_PITCH, c5g7_uo2, c5g7_water  # noqa: E402

OUT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "results"))
# C5G7 group boundaries [eV], ascending as OpenMC expects (mcnt group 0 = fastest)
EDGES = [1e-5, 0.0635, 10.0, 1.0e2, 1.0e3, 0.5e6, 1.0e6, 20.0e6]


def to_xsdata(mat, name, groups):
    xs = openmc.XSdata(name, groups)
    xs.order = 0
    xs.set_total(mat.sigma_t)
    xs.set_absorption(mat.sigma_a)
    xs.set_scatter_matrix(mat.sigma_s[:, :, np.newaxis])  # [g_in, g_out, legendre]
    if mat.nu_sigma_f.any():
        xs.set_fission(mat.sigma_f)
        xs.set_nu_fission(mat.nu_sigma_f)
        xs.set_chi(mat.chi)
    return xs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--mesh", type=int, default=50, help="n x n mesh tally (0 = off)")
    a = ap.parse_args()
    N, B, I = (5_000, 80, 20) if a.quick else (50_000, 220, 40)

    work = tempfile.mkdtemp(prefix="openmc_pincell_")
    groups = openmc.mgxs.EnergyGroups(EDGES)
    lib = openmc.MGXSLibrary(groups)
    lib.add_xsdatas([to_xsdata(c5g7_uo2(), "UO2", groups),
                     to_xsdata(c5g7_water(), "H2O", groups)])
    lib_path = os.path.join(work, "mgxs.h5")
    lib.export_to_hdf5(lib_path)

    fuel_m = openmc.Material(name="UO2")
    fuel_m.set_density("macro", 1.0)
    fuel_m.add_macroscopic("UO2")
    water_m = openmc.Material(name="H2O")
    water_m.set_density("macro", 1.0)
    water_m.add_macroscopic("H2O")
    materials = openmc.Materials([fuel_m, water_m])
    materials.cross_sections = lib_path

    pin = openmc.ZCylinder(r=C5G7_PIN_RADIUS)
    box = openmc.model.RectangularPrism(C5G7_PITCH, C5G7_PITCH, boundary_type="reflective")
    fuel = openmc.Cell(name="fuel", fill=fuel_m, region=-pin)
    mod = openmc.Cell(name="moderator", fill=water_m, region=+pin & -box)
    geometry = openmc.Geometry([fuel, mod])

    settings = openmc.Settings()
    settings.energy_mode = "multi-group"
    settings.particles, settings.batches, settings.inactive = N, B, I
    h = C5G7_PITCH / 2
    settings.source = openmc.IndependentSource(
        space=openmc.stats.Box((-h, -h, -1), (h, h, 1)),
        constraints={"fissionable": True})
    settings.output = {"tallies": False}

    tally = openmc.Tally(name="region flux")
    tally.filters = [openmc.CellFilter([fuel, mod]), openmc.EnergyFilter(EDGES)]
    tally.scores = ["flux", "fission"]

    tallies = openmc.Tallies([tally])
    if a.mesh:
        mesh = openmc.RegularMesh()          # 2D mesh: infinite in z, like the cell
        mesh.dimension = [a.mesh, a.mesh]
        mesh.lower_left = [-h, -h]
        mesh.upper_right = [h, h]
        mt = openmc.Tally(name="mesh")
        mt.filters = [openmc.MeshFilter(mesh), openmc.EnergyFilter(EDGES)]
        mt.scores = ["flux", "fission"]
        tallies.append(mt)

    model = openmc.Model(geometry, materials, settings, tallies)
    sp_path = model.run(cwd=work, output=True)

    with openmc.StatePoint(sp_path) as sp:
        k = sp.keff
        t = sp.get_tally(name="region flux")
        G = len(EDGES) - 1
        # bins: cell (outer) x energy (inner, ascending) -> reverse to mcnt group order
        flux = t.get_values(scores=["flux"]).reshape(2, G)[:, ::-1]
        flux_sd = t.get_values(scores=["flux"], value="std_dev").reshape(2, G)[:, ::-1]
        fiss = t.get_values(scores=["fission"]).reshape(2, G)[:, ::-1]
        mesh_res = {}
        if a.mesh:
            mt = sp.get_tally(name="mesh")
            n = a.mesh

            def grid(score, value="mean"):
                # mesh bins are x-fastest -> [iy, ix, E ascending]; return [ix, iy, g]
                v = mt.get_values(scores=[score], value=value).reshape(n, n, G)
                return v.transpose(1, 0, 2)[:, :, ::-1]
            mesh_res = {"mesh_n": n, "mesh_flux": grid("flux").tolist(),
                        "mesh_flux_std": grid("flux", "std_dev").tolist(),
                        "mesh_fission": grid("fission").tolist()}

    os.makedirs(OUT, exist_ok=True)
    res = {"openmc_version": openmc.__version__, "particles": N, "batches": B, "inactive": I,
           "k": k.nominal_value, "k_std": k.std_dev,
           "flux": flux.tolist(), "flux_std": flux_sd.tolist(), "fission": fiss.tolist(),
           **mesh_res}
    with open(os.path.join(OUT, "openmc_pincell.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print(f"\nOpenMC k = {k.nominal_value:.5f} +/- {k.std_dev:.5f}")
    print("written to", os.path.join(OUT, "openmc_pincell.json"))


if __name__ == "__main__":
    main()
