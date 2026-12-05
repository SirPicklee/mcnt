"""Shared definitions for the Godiva (HEU-MET-FAST-001) study.

Both godiva_openmc.py and godiva_compare.py build their multigroup data here,
so OpenMC (multigroup mode) and mcnt solve exactly the same problem.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from mcnt import Material  # noqa: E402

# ICSBEP HEU-MET-FAST-001 simple sphere model
RADIUS = 8.7407                       # cm
ATOM_DENSITIES = {"U234": 4.9184e-4,  # atoms / (barn cm)
                  "U235": 4.4994e-2,
                  "U238": 2.4984e-3}
K_BENCHMARK, K_BENCHMARK_SD = 1.0000, 0.0010

# 30 groups: one catch-all below 100 eV, 29 log-uniform up to 20 MeV.
# Ascending, as OpenMC filters expect. mcnt group 0 is the fastest.
EDGES = np.concatenate([[1e-5], np.logspace(2.0, np.log10(2.0e7), 30)])
G = EDGES.size - 1

JSON_NAME = "godiva_openmc.json"


def arrays_from_json(d):
    """Multigroup arrays (mcnt order: fastest group first) from the JSON file."""
    keys = ["flux", "sigma_t", "sigma_a", "nu_sigma_f", "sigma_f", "chi", "s0", "s1"]
    return {k: np.array(d[k]) for k in keys}


def build_variants(a):
    """Return {name: (Material for mcnt, (G, G, L) scatter array for OpenMC)}.

    P0 : isotropic scattering, anisotropy ignored
    TC : transport-corrected P0
    P1 : linearly anisotropic; mcnt gets mubar clipped to +-1/3 where the exact
         P1 kernel would be negative (OpenMC gets the unclipped moments)
    """
    s0, s1 = a["s0"], a["s1"]
    # total consistent with absorption + out-scatter
    sigma_t = a["sigma_a"] + s0.sum(axis=1)
    base = dict(sigma_t=sigma_t, sigma_s=s0, nu_sigma_f=a["nu_sigma_f"],
                chi=a["chi"], sigma_f=a["sigma_f"])

    p0 = Material(name="Godiva 30g P0", **base)
    p1_exact = np.stack([s0, s1], axis=2)
    s1_clip = np.clip(s1, -s0 / 3.0, s0 / 3.0)
    p1 = Material(name="Godiva 30g P1", sigma_s1=s1_clip, **base)
    # transport correction from the exact (unclipped) P1 moment; done by hand
    # because Material() refuses the unclipped moments
    s1_out = s1.sum(axis=1)
    s0_tc = s0.copy()
    s0_tc[np.diag_indices(G)] -= s1_out
    if np.any(np.diag(s0_tc) < 0):
        raise ValueError("transport correction makes an in-group scatter negative")
    tc = Material(name="Godiva 30g TC-P0", sigma_t=sigma_t - s1_out, sigma_s=s0_tc,
                  nu_sigma_f=a["nu_sigma_f"], chi=a["chi"], sigma_f=a["sigma_f"])
    n_clipped = int(np.sum(s1 != s1_clip))
    return {"P0": (p0, s0[:, :, None]),
            "TC": (tc, s0_tc[:, :, None]),
            "P1": (p1, p1_exact)}, n_clipped
