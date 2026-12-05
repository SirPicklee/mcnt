"""Cross-section sets used by the benchmarks.

One-group sets are from Sood, Forster & Parsons, "Analytical Benchmark Test Set for
Criticality Code Verification", LA-13511 (1999); Prog. Nucl. Energy 42 (2003) 55-106.
All are isotropic-scattering (P0) problems; bare critical systems have k = 1 exactly.
"""
import numpy as np

from .materials import Material


def _one_group(name, nu, sf, sc, ss, st):
    return Material(name=name, sigma_t=[st], sigma_s=[[ss]],
                    nu_sigma_f=[nu * sf], chi=[1.0], sigma_f=[sf])


def sood_pua() -> Material:
    """Pu-239 (PUa): nu = 3.24, c = 1.50."""
    return _one_group("Pu-239 (PUa)", 3.24, 0.081600, 0.019584, 0.225216, 0.32640)


def sood_pub() -> Material:
    """Pu-239 (PUb): nu = 2.84, c = 1.40."""
    return _one_group("Pu-239 (PUb)", 2.84, 0.081600, 0.019584, 0.225216, 0.32640)


def sood_ua() -> Material:
    """U-235 (Ua): nu = 2.70, c = 1.30."""
    return _one_group("U-235 (Ua)", 2.70, 0.065280, 0.013056, 0.248064, 0.32640)


# Bare-sphere critical radii [cm] (LA-13511, Table 3 / ref. 26)
CRITICAL_SPHERES = {
    "PUb-1-0-SP": (sood_pub, 6.082547),
    "Ua-1-0-SP": (sood_ua, 7.428998),
}


def two_group_lwr_like() -> Material:
    """Illustrative two-group thermal-reactor set (not a real fuel; for verification)."""
    return Material(
        name="2-group LWR-like",
        sigma_t=[0.20, 1.00],
        sigma_s=[[0.17, 0.02],
                 [0.00, 0.90]],
        nu_sigma_f=[0.005, 0.15],
        chi=[1.0, 0.0],
        sigma_f=[0.002, 0.06],
    )


# ---------------------------------------------------------------------------
# C5G7 7-group data (NEA/NSC/DOC(2003)16), group 0 fastest.
# Values as used in OpenMC's examples/pincell_multigroup/build_xml.py.
# Total = absorption + sum of the scattering row for both materials.

C5G7_PIN_RADIUS = 0.54   # cm, fuel-clad mixture
C5G7_PITCH = 1.26        # cm


def c5g7_uo2() -> Material:
    return Material(
        name="C5G7 UO2",
        sigma_t=[0.1779492, 0.3298048, 0.4803882, 0.5543674, 0.3118013, 0.3951678, 0.5644058],
        sigma_s=[[0.1275370, 0.0423780, 0.0000094, 0.0000000, 0.0000000, 0.0000000, 0.0000000],
                 [0.0000000, 0.3244560, 0.0016314, 0.0000000, 0.0000000, 0.0000000, 0.0000000],
                 [0.0000000, 0.0000000, 0.4509400, 0.0026792, 0.0000000, 0.0000000, 0.0000000],
                 [0.0000000, 0.0000000, 0.0000000, 0.4525650, 0.0055664, 0.0000000, 0.0000000],
                 [0.0000000, 0.0000000, 0.0000000, 0.0001253, 0.2714010, 0.0102550, 0.0000000],
                 [0.0000000, 0.0000000, 0.0000000, 0.0000000, 0.0012968, 0.2658020, 0.0168090],
                 [0.0000000, 0.0000000, 0.0000000, 0.0000000, 0.0000000, 0.0085458, 0.2730800]],
        nu_sigma_f=[2.005998e-02, 2.027303e-03, 1.570599e-02, 4.518301e-02,
                    4.334208e-02, 2.020901e-01, 5.257105e-01],
        chi=[5.8791e-01, 4.1176e-01, 3.3906e-04, 1.1761e-07, 0.0, 0.0, 0.0],
        sigma_f=[7.21206e-03, 8.19301e-04, 6.45320e-03, 1.85648e-02,
                 1.78084e-02, 8.30348e-02, 2.16004e-01],
    )


def c5g7_water() -> Material:
    return Material(
        name="C5G7 moderator",
        sigma_t=[0.15920605, 0.412969593, 0.59030986, 0.58435, 0.718, 1.2544497, 2.650379],
        sigma_s=[[0.0444777, 0.1134000, 0.0007235, 0.0000037, 0.0000001, 0.0000000, 0.0000000],
                 [0.0000000, 0.2823340, 0.1299400, 0.0006234, 0.0000480, 0.0000074, 0.0000010],
                 [0.0000000, 0.0000000, 0.3452560, 0.2245700, 0.0169990, 0.0026443, 0.0005034],
                 [0.0000000, 0.0000000, 0.0000000, 0.0910284, 0.4155100, 0.0637320, 0.0121390],
                 [0.0000000, 0.0000000, 0.0000000, 0.0000714, 0.1391380, 0.5118200, 0.0612290],
                 [0.0000000, 0.0000000, 0.0000000, 0.0000000, 0.0022157, 0.6999130, 0.5373200],
                 [0.0000000, 0.0000000, 0.0000000, 0.0000000, 0.0000000, 0.1324400, 2.4807000]],
        nu_sigma_f=[0.0] * 7,
        chi=[0.0] * 7,
    )


# ---------------------------------------------------------------------------
# Linearly anisotropic (P1) one-group problems, LA-13511 Section VI.B, Table 28.
# Kernel: Sigma_s(mu) = (Sigma_s0 + 3 Sigma_s1 mu) / 2.
# U-D2O: Sigma_f = 0.054628, Sigma_c = 0.027314, Sigma_t = 0.54628.
# nu is fixed by the tabulated k_inf (k_inf = nu Sigma_f / Sigma_a); each set is
# critical as a bare sphere of 10 mfp = 18.30563081 cm.
# UD2Oc (Sigma_s1 < 0, kernel negative near mu = 1) cannot be sampled analogically.

def _ud2o(name, k_inf, sigma_s1):
    sf, sc, st = 0.054628, 0.027314, 0.54628
    nu = k_inf * (sf + sc) / sf
    return Material(name=name, sigma_t=[st], sigma_s=[[st - sf - sc]],
                    nu_sigma_f=[nu * sf], chi=[1.0], sigma_f=[sf], sigma_s1=[[sigma_s1]])


def sood_ud2oa() -> Material:
    """UD2Oa: k_inf = 1.205587, Sigma_s1 = 0.056312624 (mubar = 0.121)."""
    return _ud2o("U-D2O (UD2Oa, P1)", 1.205587, 0.056312624)


def sood_ud2ob() -> Material:
    """UD2Ob: k_inf = 1.227391, Sigma_s1 = 0.112982569 (mubar = 0.243)."""
    return _ud2o("U-D2O (UD2Ob, P1)", 1.227391, 0.112982569)


CRITICAL_SPHERES_P1 = {
    "UD2Oa-1-1-SP": (sood_ud2oa, 18.30563081),
    "UD2Ob-1-1-SP": (sood_ud2ob, 18.30563081),
}


# ---------------------------------------------------------------------------
# C5G7 2-D quarter core (NEA/NSC/DOC(2003)16): 2 UO2 + 2 MOX assemblies of 17x17
# pins and a water reflector, 51 x 51 cells of pitch 1.26 cm. Reflective at x = 0
# and y = 0 (inner UO2 assembly in that corner), vacuum at x = y = 64.26 cm.
C5G7_CORE_REFERENCE = {   # MCNP reference solution, Tables 17-19
    "k": 1.186550, "k_ci98": 0.00008,          # 98 % confidence interval (relative 0.008 %)
    "max_pin": (2.498, 0.0016), "min_pin": (0.232, 0.0058),
    "inner_uo2": (492.8, 0.0010), "mox": (211.7, 0.0018), "outer_uo2": (139.8, 0.0020),
}
C5G7_CORE_MATERIALS = ("UO2", "MOX43", "MOX70", "MOX87", "FISSION_CHAMBER",
                       "GUIDE_TUBE", "WATER")


def c5g7_material(name: str) -> Material:
    from .c5g7_data import C5G7_DATA
    d = C5G7_DATA[name]
    chi = np.array(d["chi"])
    if chi.sum() > 0:
        chi = chi / chi.sum()
    return Material(name=f"C5G7 {name}", sigma_t=d["total"], sigma_s=d["scatter"],
                    nu_sigma_f=d["nu_fission"], chi=chi, sigma_f=d["fission"])


# Pin layouts copied from OpenMOC (sample-input/benchmarks/c5g7/lattices.py):
# u UO2, m MOX 4.3 %, o MOX 7.0 %, x MOX 8.7 %, g guide tube, f fission chamber
_UO2_LAYOUT = (
    "uuuuuuuuuuuuuuuuu",
    "uuuuuuuuuuuuuuuuu",
    "uuuuuguuguuguuuuu",
    "uuuguuuuuuuuuguuu",
    "uuuuuuuuuuuuuuuuu",
    "uuguuguuguuguuguu",
    "uuuuuuuuuuuuuuuuu",
    "uuuuuuuuuuuuuuuuu",
    "uuguuguufuuguuguu",
    "uuuuuuuuuuuuuuuuu",
    "uuuuuuuuuuuuuuuuu",
    "uuguuguuguuguuguu",
    "uuuuuuuuuuuuuuuuu",
    "uuuguuuuuuuuuguuu",
    "uuuuuguuguuguuuuu",
    "uuuuuuuuuuuuuuuuu",
    "uuuuuuuuuuuuuuuuu",
)
_MOX_LAYOUT = (
    "mmmmmmmmmmmmmmmmm",
    "mooooooooooooooom",
    "moooogoogoogoooom",
    "moogoxxxxxxxogoom",
    "moooxxxxxxxxxooom",
    "mogxxgxxgxxgxxgom",
    "mooxxxxxxxxxxxoom",
    "mooxxxxxxxxxxxoom",
    "mogxxgxxfxxgxxgom",
    "mooxxxxxxxxxxxoom",
    "mooxxxxxxxxxxxoom",
    "mogxxgxxgxxgxxgom",
    "moooxxxxxxxxxooom",
    "moogoxxxxxxxogoom",
    "moooogoogoogoooom",
    "mooooooooooooooom",
    "mmmmmmmmmmmmmmmmm",
)
_PIN_CODE = {"u": 0, "m": 1, "o": 2, "x": 3, "f": 4, "g": 5}


def _assembly(kind: str) -> np.ndarray:
    """17 x 17 pin map of one assembly (the layouts are symmetric in x and y)."""
    rows = _UO2_LAYOUT if kind == "UO2" else _MOX_LAYOUT
    return np.array([[_PIN_CODE[c] for c in r] for r in rows], dtype=np.int64)


def c5g7_core():
    """Return (materials, Lattice) of the 2-D C5G7 benchmark."""
    from .geometry import Lattice
    pin_map = np.full((51, 51), -1, dtype=np.int64)
    uo2, mox = _assembly("UO2"), _assembly("MOX")
    pin_map[0:17, 0:17] = uo2       # inner UO2 (reflective corner)
    pin_map[17:34, 0:17] = mox
    pin_map[0:17, 17:34] = mox
    pin_map[17:34, 17:34] = uo2     # outer UO2
    mats = [c5g7_material(n) for n in C5G7_CORE_MATERIALS]
    return mats, Lattice(C5G7_PITCH, C5G7_PIN_RADIUS, pin_map,
                         moderator=C5G7_CORE_MATERIALS.index("WATER"))
