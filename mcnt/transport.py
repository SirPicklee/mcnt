"""History-based Monte Carlo transport kernel for one fission generation (Numba).

Physics per history:
  * free flight     d = -ln(xi) / sigma_t[m, g]   (m = material of the current region)
  * surface tracking: if a surface is closer than the collision, the particle
      - leaks          at a vacuum boundary (sphere),
      - is mirrored    at a reflective plane (pin cell sides),
      - enters the next region at an internal cylinder.
  * collision        fission sites banked with expected value nu*sigma_f/(sigma_t*k_prev)
                     scatter with probability sigma_s_out/sigma_t: isotropic, or linearly
                     anisotropic (P1) in the lab frame, f(mu) = (1 + 3 mubar mu)/2
                     otherwise absorbed (analog)

Three k estimators are scored: collision, absorption and track length.
Track-length flux and fission rate are tallied per region and group, and
optionally on a 2D x-y mesh.
"""
import numpy as np
from numba import njit

from .geometry import LATTICE, PINCELL, SPHERE

NUDGE = 1e-9      # push past an internal surface so the new region is found unambiguously
EPS = 1e-11       # roots closer than this are the surface just crossed

SURF_NONE = -9
SURF_VACUUM = -3
SURF_XPLANE = -1
SURF_YPLANE = -2
SURF_REFL_X0 = -4   # lattice: reflective x = 0
SURF_REFL_Y0 = -5   # lattice: reflective y = 0
SURF_INTERNAL = -6  # lattice: cell boundary between two cells
SURF_REFL_XL = -7   # lattice: reflective x = n p
SURF_REFL_YL = -8   # lattice: reflective y = n p


@njit(cache=True)
def _isotropic():
    mu = 2.0 * np.random.random() - 1.0
    phi = 2.0 * np.pi * np.random.random()
    s = np.sqrt(1.0 - mu * mu)
    return s * np.cos(phi), s * np.sin(phi), mu


@njit(cache=True)
def sample_p1_mu(mubar):
    """Sample mu from f(mu) = (1 + 3 mubar mu)/2, |mubar| <= 1/3 (rejection)."""
    a = 3.0 * mubar
    while True:
        mu = 2.0 * np.random.random() - 1.0
        if np.random.random() * (1.0 + abs(a)) <= 1.0 + a * mu:
            return mu


@njit(cache=True)
def rotate(u, v, w, mu):
    """New direction at polar cosine mu to (u, v, w), azimuth uniform."""
    phi = 2.0 * np.pi * np.random.random()
    cp, sp = np.cos(phi), np.sin(phi)
    st = np.sqrt(max(0.0, 1.0 - mu * mu))
    q = np.sqrt(max(0.0, 1.0 - w * w))
    if q > 1e-10:
        un = mu * u + st * (u * w * cp - v * sp) / q
        vn = mu * v + st * (v * w * cp + u * sp) / q
        wn = mu * w - st * q * cp
    else:  # travelling along z
        un = st * cp
        vn = st * sp
        wn = mu * (1.0 if w > 0.0 else -1.0)
    norm = np.sqrt(un * un + vn * vn + wn * wn)
    return un / norm, vn / norm, wn / norm


@njit(cache=True)
def _sample_cdf(cdf):
    xi = np.random.random()
    for i in range(cdf.size):
        if xi < cdf[i]:
            return i
    return cdf.size - 1


@njit(cache=True)
def find_region(kind, gp, x, y, z):
    if kind == PINCELL:
        r2 = x * x + y * y
        for i in range(1, gp.size):
            if r2 < gp[i] * gp[i]:
                return i - 1
        return gp.size - 1
    if kind == LATTICE:
        p = gp[0]
        n = int(gp[1])
        ix = min(max(int(x / p), 0), n - 1)
        iy = min(max(int(y / p), 0), n - 1)
        lx = x - (ix + 0.5) * p
        ly = y - (iy + 0.5) * p
        out = 0 if lx * lx + ly * ly < gp[2] * gp[2] else 1
        return 2 * (ix * n + iy) + out
    return 0


@njit(cache=True)
def _distance_to_surface(kind, gp, x, y, z, u, v, w):
    """Return (distance, surface id) of the nearest surface along (u, v, w)."""
    if kind == SPHERE:
        R = gp[0]
        b = x * u + y * v + z * w
        c = x * x + y * y + z * z - R * R
        disc = b * b - c
        if disc < 0.0:
            disc = 0.0
        return -b + np.sqrt(disc), SURF_VACUUM

    if kind == PINCELL:
        h = gp[0]
        d_min = np.inf
        surf = SURF_NONE
        # reflective planes x = +-h, y = +-h
        if u > 0.0:
            d = (h - x) / u
        elif u < 0.0:
            d = (-h - x) / u
        else:
            d = np.inf
        if d < d_min:
            d_min, surf = d, SURF_XPLANE
        if v > 0.0:
            d = (h - y) / v
        elif v < 0.0:
            d = (-h - y) / v
        else:
            d = np.inf
        if d < d_min:
            d_min, surf = d, SURF_YPLANE
        # z-cylinders
        a = u * u + v * v
        if a > 1e-14:
            b = x * u + y * v
            r2 = x * x + y * y
            for i in range(1, gp.size):
                c = r2 - gp[i] * gp[i]
                disc = b * b - a * c
                if disc <= 0.0:
                    continue
                sq = np.sqrt(disc)
                t1 = (-b - sq) / a
                t2 = (-b + sq) / a
                if t1 > EPS and t1 < d_min:
                    d_min, surf = t1, i - 1
                elif t2 > EPS and t2 < d_min:
                    d_min, surf = t2, i - 1
        return d_min, surf

    if kind == LATTICE:
        p = gp[0]
        n = int(gp[1])
        ix = min(max(int(x / p), 0), n - 1)
        iy = min(max(int(y / p), 0), n - 1)
        d_min = np.inf
        surf = SURF_NONE
        outer = SURF_VACUUM if gp[3] == 0.0 else SURF_REFL_XL
        if u > 0.0:
            d_min = ((ix + 1) * p - x) / u
            surf = outer if ix == n - 1 else SURF_INTERNAL
        elif u < 0.0:
            d_min = (ix * p - x) / u
            surf = SURF_REFL_X0 if ix == 0 else SURF_INTERNAL
        if v > 0.0:
            d = ((iy + 1) * p - y) / v
            if d < d_min:
                d_min, surf = d, ((SURF_VACUUM if gp[3] == 0.0 else SURF_REFL_YL)
                                  if iy == n - 1 else SURF_INTERNAL)
        elif v < 0.0:
            d = (iy * p - y) / v
            if d < d_min:
                d_min, surf = d, (SURF_REFL_Y0 if iy == 0 else SURF_INTERNAL)
        a = u * u + v * v
        if a > 1e-14:
            lx = x - (ix + 0.5) * p
            ly = y - (iy + 0.5) * p
            b = lx * u + ly * v
            c = lx * lx + ly * ly - gp[2] * gp[2]
            disc = b * b - a * c
            if disc > 0.0:
                sq = np.sqrt(disc)
                t1 = (-b - sq) / a
                t2 = (-b + sq) / a
                if t1 > EPS and t1 < d_min:
                    d_min, surf = t1, SURF_INTERNAL
                elif t2 > EPS and t2 < d_min:
                    d_min, surf = t2, SURF_INTERNAL
        return d_min, surf

    return np.inf, SURF_NONE  # INFINITE


@njit(cache=True)
def _score_mesh(mflux, mfiss, g, sf, wt, x, y, u, v, d, lo, dx, n):
    """Split a flight of 3D length d starting at (x, y) over a 2D n x n mesh.

    The xy-projection of the track is walked cell by cell (DDA); because the
    parameter t is the 3D path length, each segment's score is its 3D length.
    """
    ix = int((x - lo) / dx)
    iy = int((y - lo) / dx)
    if ix < 0 or ix >= n:
        if ix == n and x - lo <= n * dx + 1e-9:
            ix = n - 1
        elif ix == -1 and x - lo >= -1e-9:
            ix = 0
        else:
            return
    if iy < 0 or iy >= n:
        if iy == n and y - lo <= n * dx + 1e-9:
            iy = n - 1
        elif iy == -1 and y - lo >= -1e-9:
            iy = 0
        else:
            return
    t = 0.0
    while True:
        if u > 0.0:
            tx = (lo + (ix + 1) * dx - x) / u
        elif u < 0.0:
            tx = (lo + ix * dx - x) / u
        else:
            tx = np.inf
        if v > 0.0:
            ty = (lo + (iy + 1) * dx - y) / v
        elif v < 0.0:
            ty = (lo + iy * dx - y) / v
        else:
            ty = np.inf
        t_next = min(tx, ty, d)
        seg = t_next - t
        if seg > 0.0:
            mflux[ix, iy, g] += wt * seg
            mfiss[ix, iy, g] += wt * seg * sf
            t = t_next
        if t_next >= d:
            return
        if tx <= ty:
            ix += 1 if u > 0.0 else -1
        else:
            iy += 1 if v > 0.0 else -1
        if ix < 0 or ix >= n or iy < 0 or iy >= n:
            return


@njit(cache=True, nogil=True)
def transport_generation(src_xyz, src_g, kind, gp, region_mat,
                         sigma_t, nu_sigma_f, sigma_f, sigma_a, scat_out, scat_cdf, chi_cdf,
                         k_prev, seed, mesh_n, mesh_lo, mesh_hi, mubar,
                         survival, w_cut, w_survive):
    """Transport one generation. Cross-section arrays are indexed [material, group].

    mesh_n > 0 enables an mesh_n x mesh_n track-length mesh tally over
    [mesh_lo, mesh_hi]^2 in x-y (infinite in z).
    mubar[m, g, g'] is the P1 mean scattering cosine (all zero = isotropic).
    survival = True replaces analog absorption by survival biasing (implicit
    capture): the weight is multiplied by sigma_s/sigma_t at each collision and
    Russian roulette is played below w_cut (survivors get weight w_survive).
    """
    np.random.seed(seed)
    n = src_g.size
    G = sigma_t.shape[1]
    R = region_mat.size

    cap = 4 * n + 16
    bank_xyz = np.empty((cap, 3))
    bank_g = np.empty(cap, dtype=np.int64)
    nb = 0

    k_col = 0.0
    k_abs = 0.0
    k_tl = 0.0
    leak = 0.0
    n_coll = 0
    flux = np.zeros((R, G))     # track-length flux (cm per source particle)
    fiss = np.zeros((R, G))     # track-length fission rate
    use_mesh = mesh_n > 0
    nm = mesh_n if use_mesh else 1
    mdx = (mesh_hi - mesh_lo) / nm
    mflux = np.zeros((nm, nm, G))
    mfiss = np.zeros((nm, nm, G))

    for i in range(n):
        x, y, z = src_xyz[i, 0], src_xyz[i, 1], src_xyz[i, 2]
        g = src_g[i]
        reg = find_region(kind, gp, x, y, z)
        u, v, w = _isotropic()
        wt = 1.0

        while True:
            m = region_mat[reg]
            st = sigma_t[m, g]
            d_coll = -np.log(np.random.random()) / st if st > 0.0 else np.inf
            d_srf, surf = _distance_to_surface(kind, gp, x, y, z, u, v, w)

            if d_srf < d_coll:
                # ---- move to the surface
                k_tl += wt * d_srf * nu_sigma_f[m, g]
                flux[reg, g] += wt * d_srf
                fiss[reg, g] += wt * d_srf * sigma_f[m, g]
                if use_mesh:
                    _score_mesh(mflux, mfiss, g, sigma_f[m, g], wt, x, y, u, v, d_srf,
                                mesh_lo, mdx, nm)
                if surf == SURF_VACUUM:
                    leak += wt
                    break
                x += d_srf * u
                y += d_srf * v
                z += d_srf * w
                if surf == SURF_XPLANE:
                    x = gp[0] if u > 0.0 else -gp[0]
                    u = -u
                elif surf == SURF_YPLANE:
                    y = gp[0] if v > 0.0 else -gp[0]
                    v = -v
                elif surf == SURF_REFL_X0:
                    x = 0.0
                    u = -u
                elif surf == SURF_REFL_Y0:
                    y = 0.0
                    v = -v
                elif surf == SURF_REFL_XL:
                    x = gp[0] * gp[1]
                    u = -u
                elif surf == SURF_REFL_YL:
                    y = gp[0] * gp[1]
                    v = -v
                else:  # internal cylinder or lattice cell boundary
                    x += NUDGE * u
                    y += NUDGE * v
                    z += NUDGE * w
                    reg = find_region(kind, gp, x, y, z)
                continue

            # ---- collision
            if use_mesh:
                _score_mesh(mflux, mfiss, g, sigma_f[m, g], wt, x, y, u, v, d_coll,
                            mesh_lo, mdx, nm)
            x += d_coll * u
            y += d_coll * v
            z += d_coll * w
            k_tl += wt * d_coll * nu_sigma_f[m, g]
            flux[reg, g] += wt * d_coll
            fiss[reg, g] += wt * d_coll * sigma_f[m, g]
            n_coll += 1

            ratio = nu_sigma_f[m, g] / st
            k_col += wt * ratio
            nsites = int(wt * ratio / k_prev + np.random.random())
            for _ in range(nsites):
                if nb == cap:  # grow the bank
                    cap *= 2
                    new_xyz = np.empty((cap, 3))
                    new_g = np.empty(cap, dtype=np.int64)
                    new_xyz[:nb] = bank_xyz[:nb]
                    new_g[:nb] = bank_g[:nb]
                    bank_xyz = new_xyz
                    bank_g = new_g
                bank_xyz[nb, 0] = x
                bank_xyz[nb, 1] = y
                bank_xyz[nb, 2] = z
                bank_g[nb] = _sample_cdf(chi_cdf[m])
                nb += 1

            if survival:
                # implicit capture: expected absorption scored, weight reduced
                k_abs += wt * ratio
                wt *= scat_out[m, g] / st
                if wt <= 0.0:
                    break
                if wt < w_cut:  # Russian roulette
                    if np.random.random() < wt / w_survive:
                        wt = w_survive
                    else:
                        break
                scatter = True
            else:
                scatter = np.random.random() * st < scat_out[m, g]

            if scatter:
                g_old = g
                g = _sample_cdf(scat_cdf[m, g])
                mb = mubar[m, g_old, g]
                if mb == 0.0:
                    u, v, w = _isotropic()
                else:
                    u, v, w = rotate(u, v, w, sample_p1_mu(mb))
            else:
                if sigma_a[m, g] > 0.0:
                    k_abs += wt * nu_sigma_f[m, g] / sigma_a[m, g]
                break

    tallies = np.array([k_col / n, k_abs / n, k_tl / n, leak / n, n_coll / n])
    return (bank_xyz[:nb].copy(), bank_g[:nb].copy(), tallies, flux / n, fiss / n,
            mflux / n, mfiss / n)
