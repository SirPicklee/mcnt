"""Fast verification tests: MC k must agree with the reference within 4 sigma."""
import numpy as np
import pytest

from mcnt import InfiniteMedium, Material, Sphere, k_infinite, run_eigenvalue
from mcnt.library import CRITICAL_SPHERES, sood_pua, two_group_lwr_like

N, B, I = 4000, 60, 15


def _check(res, ref):
    k, s = res.k("combined")
    assert abs(k - ref) < 4 * s + 1e-4, f"k = {k:.5f} ± {s:.5f}, reference {ref:.5f}"


def test_analytic_two_group():
    assert k_infinite(two_group_lwr_like()) == pytest.approx(7 / 6)


def test_infinite_two_group():
    m = two_group_lwr_like()
    _check(run_eigenvalue(m, InfiniteMedium(), N, B, I, seed=11), k_infinite(m))


def test_infinite_pua():
    m = sood_pua()
    _check(run_eigenvalue(m, InfiniteMedium(), N, B, I, seed=12), k_infinite(m))


@pytest.mark.parametrize("name", list(CRITICAL_SPHERES))
def test_critical_sphere(name):
    mat, R = CRITICAL_SPHERES[name]
    _check(run_eigenvalue(mat(), Sphere(R), N, B, I, seed=13), 1.0)


def test_no_fission_leaks_everything():
    """A non-multiplying sphere must give k = 0 and raise on an empty bank."""
    m = Material("scatterer", [1.0], [[0.9]], [0.0], [1.0])
    with pytest.raises(RuntimeError):
        run_eigenvalue(m, Sphere(1.0), 100, 3, 1)


def test_bad_xs_rejected():
    with pytest.raises(ValueError):
        Material("bad", [1.0], [[1.5]], [0.0], [1.0])


# ---------------------------------------------------------------- pin cell (v0.2)
from mcnt import PinCell  # noqa: E402
from mcnt.library import C5G7_PIN_RADIUS, C5G7_PITCH, c5g7_uo2, c5g7_water  # noqa: E402


def _pin():
    return PinCell(C5G7_PITCH, [C5G7_PIN_RADIUS])


def test_homogeneous_pincell_equals_kinf():
    """Reflective cell filled with one material is an infinite medium."""
    m = c5g7_uo2()
    _check(run_eigenvalue(m, _pin(), N, B, I, seed=21), k_infinite(m))


def test_region_switching_same_material():
    """Two copies of the same material: region tracking must not change k."""
    m = c5g7_uo2()
    _check(run_eigenvalue([m, c5g7_uo2()], _pin(), N, B, I, seed=22), k_infinite(m))


def test_homogeneous_pincell_flat_flux():
    """With one material the volume-averaged flux is the same in every region."""
    r = run_eigenvalue(c5g7_uo2(), _pin(), N, B, I, seed=23)
    fd = r.flux_density.sum(axis=1)
    err = (r.flux_std.sum(axis=1) / r.volumes)
    assert abs(fd[0] - fd[1]) < 4 * np.hypot(err[0], err[1])


def test_pincell_geometry():
    p = _pin()
    assert p.volumes().sum() == pytest.approx(C5G7_PITCH ** 2)
    with pytest.raises(ValueError):
        PinCell(1.0, [0.6])


# ---------------------------------------------------------------- mesh tally (v0.3)
@pytest.mark.parametrize("geom", ["pin", "sphere"])
def test_mesh_conserves_region_tally(geom):
    """Every track is split over the mesh, so mesh totals equal region totals."""
    if geom == "pin":
        r = run_eigenvalue([c5g7_uo2(), c5g7_water()], _pin(), 2000, 6, 2, mesh=17)
    else:
        mat, R = CRITICAL_SPHERES["PUb-1-0-SP"]
        r = run_eigenvalue(mat(), Sphere(R), 2000, 6, 2, mesh=9)
    np.testing.assert_allclose(r.mesh_flux.sum(axis=(0, 1)), r.flux.sum(axis=0), rtol=1e-10)
    np.testing.assert_allclose(r.mesh_fission.sum(axis=(0, 1)), r.fission.sum(axis=0), rtol=1e-10)


def test_mesh_power_zero_in_moderator():
    r = run_eigenvalue([c5g7_uo2(), c5g7_water()], _pin(), 2000, 6, 2, mesh=20)
    assert r.mesh_power[0, 0] == 0.0          # corner cell is pure water
    assert r.mesh_power[10, 10] > 0.0         # centre cell is fuel


def test_mesh_needs_bounded_geometry():
    with pytest.raises(ValueError):
        run_eigenvalue(c5g7_uo2(), InfiniteMedium(), 100, 2, 1, mesh=10)


# ---------------------------------------------------------------- P1 scattering (v0.4)
from numba import njit  # noqa: E402

from mcnt.library import CRITICAL_SPHERES_P1  # noqa: E402
from mcnt.transport import rotate, sample_p1_mu  # noqa: E402


@njit(cache=True)
def _p1_moments(mubar, n):
    np.random.seed(7)
    s_mu = 0.0
    s_cos = 0.0
    u, v, w = 0.3, -0.5, np.sqrt(1.0 - 0.34)
    for _ in range(n):
        mu = sample_p1_mu(mubar)
        a, b, c = rotate(u, v, w, mu)
        s_mu += mu
        s_cos += a * u + b * v + c * w
    return s_mu / n, s_cos / n


@pytest.mark.parametrize("mubar", [-0.3, 0.1, 0.33])
def test_p1_sampler_mean_cosine(mubar):
    """<mu> of f(mu) = (1 + 3 mubar mu)/2 is mubar; rotate() must preserve it."""
    m_mu, m_cos = _p1_moments(mubar, 400_000)
    assert m_mu == pytest.approx(mubar, abs=0.005)
    assert m_cos == pytest.approx(mubar, abs=0.005)


@pytest.mark.parametrize("name", list(CRITICAL_SPHERES_P1))
def test_p1_critical_sphere(name):
    mat, R = CRITICAL_SPHERES_P1[name]
    _check(run_eigenvalue(mat(), Sphere(R), N, B, I, seed=31), 1.0)


def test_p1_matters():
    """Dropping the P1 moment must move k well away from 1 (UD2Ob: about +3 %)."""
    mat, R = CRITICAL_SPHERES_P1["UD2Ob-1-1-SP"]
    m = mat()
    m.sigma_s1[:] = 0.0
    k, s = run_eigenvalue(m, Sphere(R), N, B, I, seed=32).k()
    assert k - 1.0 > 0.02 and k - 1.0 > 5 * s


def test_negative_p1_kernel_rejected():
    with pytest.raises(ValueError):
        Material("bad P1", [1.0], [[0.6]], [0.0], [1.0], sigma_s1=[[0.3]])  # mubar = 0.5


def test_transport_correction_keeps_absorption():
    m = CRITICAL_SPHERES_P1["UD2Ob-1-1-SP"][0]()
    tc = m.transport_corrected()
    np.testing.assert_allclose(tc.sigma_a, m.sigma_a)
    np.testing.assert_allclose(tc.sigma_t, m.sigma_t - m.sigma_s1.sum(axis=1))
    assert not tc.is_anisotropic


# ---------------------------------------------------------------- survival biasing (v0.6)
def test_survival_infinite_two_group():
    m = two_group_lwr_like()
    _check(run_eigenvalue(m, InfiniteMedium(), N, B, I, seed=41, survival_biasing=True),
           k_infinite(m))


@pytest.mark.parametrize("name", ["PUb-1-0-SP"])
def test_survival_critical_sphere(name):
    mat, R = CRITICAL_SPHERES[name]
    _check(run_eigenvalue(mat(), Sphere(R), N, B, I, seed=42, survival_biasing=True), 1.0)


def test_survival_p1_sphere():
    mat, R = CRITICAL_SPHERES_P1["UD2Oa-1-1-SP"]
    _check(run_eigenvalue(mat(), Sphere(R), N, B, I, seed=43, survival_biasing=True), 1.0)


def test_survival_mesh_still_conserved():
    r = run_eigenvalue([c5g7_uo2(), c5g7_water()], _pin(), 2000, 6, 2, mesh=13,
                       survival_biasing=True)
    np.testing.assert_allclose(r.mesh_flux.sum(axis=(0, 1)), r.flux.sum(axis=0), rtol=1e-10)


def test_bad_roulette_parameters():
    with pytest.raises(ValueError):
        run_eigenvalue(sood_pua(), InfiniteMedium(), 100, 2, 1, survival_biasing=True,
                       weight_cutoff=1.5, weight_survive=1.0)


# ---------------------------------------------------------------- threads (v0.7)
@pytest.mark.parametrize("survival", [False, True])
def test_results_independent_of_thread_count(survival):
    mats = [c5g7_uo2(), c5g7_water()]
    r1 = run_eigenvalue(mats, _pin(), 1500, 5, 2, seed=51, mesh=8, threads=1,
                        survival_biasing=survival)
    r3 = run_eigenvalue(mats, _pin(), 1500, 5, 2, seed=51, mesh=8, threads=3,
                        survival_biasing=survival)
    np.testing.assert_array_equal(r1.k_batches, r3.k_batches)
    np.testing.assert_array_equal(r1.mesh_flux, r3.mesh_flux)


# ---------------------------------------------------------------- lattice / C5G7 core (v0.8)
from mcnt.geometry import Lattice  # noqa: E402
from mcnt.library import c5g7_core  # noqa: E402


def test_reflective_lattice_equals_pincell():
    """An infinite lattice of identical cells is the pin cell: same k."""
    mats = [c5g7_uo2(), c5g7_water()]
    lat = Lattice(C5G7_PITCH, C5G7_PIN_RADIUS, np.zeros((4, 4), int), 1, outer="reflective")
    a = run_eigenvalue(mats, lat, N, B, I, seed=61)
    b = run_eigenvalue(mats, _pin(), N, B, I, seed=62)
    (ka, sa), (kb, sb) = a.k(), b.k()
    assert abs(ka - kb) < 4 * np.hypot(sa, sb)


def test_homogeneous_lattice_equals_kinf():
    m = c5g7_uo2()
    lat = Lattice(C5G7_PITCH, C5G7_PIN_RADIUS, np.zeros((3, 3), int), 0, outer="reflective")
    _check(run_eigenvalue([m], lat, N, B, I, seed=63), k_infinite(m))


def test_c5g7_core_layout():
    mats, lat = c5g7_core()
    assert np.isin(lat.pin_map, [0, 1, 2, 3]).sum() == 1056      # fuel pins
    assert (lat.pin_map == 5).sum() == 4 * 24                    # guide tubes
    assert (lat.pin_map == 4).sum() == 4                         # fission chambers
    assert lat.size == pytest.approx(64.26)
    np.testing.assert_allclose(lat.volumes().sum(), 64.26 ** 2)


def test_lattice_region_lookup_matches_kernel():
    from mcnt.transport import find_region
    _, lat = c5g7_core()
    rng = np.random.default_rng(0)
    pts = rng.uniform(0, lat.size, (2000, 3))
    py = lat.region_of(pts)
    nb = np.array([find_region(lat.kind, lat.params(), *p) for p in pts])
    np.testing.assert_array_equal(py, nb)
