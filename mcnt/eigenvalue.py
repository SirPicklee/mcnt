"""k-eigenvalue power iteration driver."""
from dataclasses import dataclass
from typing import Sequence, Union

import os
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .geometry import INFINITE, LATTICE, PINCELL
from .materials import Material
from .transport import transport_generation

ESTIMATORS = ("collision", "absorption", "track-length")
N_CHUNKS = 64   # source split per generation; fixed, so results do not depend on threads


@dataclass
class EigenvalueResult:
    k_batches: np.ndarray      # (n_batches, 3) per-batch k for each estimator
    entropy: np.ndarray        # (n_batches,) Shannon entropy of the fission source [bits]
    leakage: np.ndarray        # (n_batches,) leaked fraction per source particle
    flux: np.ndarray           # (R, G) mean track-length flux per region/group (active)
    flux_std: np.ndarray       # (R, G) standard error of `flux`
    fission: np.ndarray        # (R, G) mean fission-rate tally (active)
    volumes: np.ndarray        # (R,) region volumes (areas for a pin cell)
    n_inactive: int
    n_particles: int
    mesh_flux: np.ndarray = None      # (n, n, G) track-length flux per mesh cell [ix, iy, g]
    mesh_flux_std: np.ndarray = None  # (n, n, G) standard error
    mesh_fission: np.ndarray = None   # (n, n, G) fission rate per mesh cell
    mesh_edges: np.ndarray = None     # (n+1,) cell edges, same in x and y [cm]
    runtime: float = 0.0              # wall time of the batch loop [s]
    collisions: float = 0.0           # mean collisions per source particle (active)
    fission_total_std: np.ndarray = None  # (R,) standard error of the group-summed fission rate
    fission_total_batches: np.ndarray = None  # (active batches, R) group-summed fission rate

    def fom(self, estimator: str = "combined") -> float:
        """Figure of merit of k: 1 / (relative variance * runtime)."""
        k, s = self.k(estimator)
        return 1.0 / ((s / k) ** 2 * self.runtime)

    @property
    def mesh_flux_density(self) -> np.ndarray:
        """Area-averaged flux per mesh cell, (n, n, G)."""
        dx = np.diff(self.mesh_edges)[0]
        return self.mesh_flux / dx ** 2

    @property
    def mesh_power(self) -> np.ndarray:
        """Fission rate per cell summed over groups, normalised to mean 1 over fuel cells."""
        p = self.mesh_fission.sum(axis=2)
        return p / p[p > 0].mean()

    def _active(self):
        return self.k_batches[self.n_inactive:]

    def k(self, estimator: str = "combined"):
        """Mean and standard error over active batches."""
        act = self._active()
        if estimator == "combined":
            series = act.mean(axis=1)  # simple average of the three estimators
        else:
            series = act[:, ESTIMATORS.index(estimator)]
        n = series.size
        return series.mean(), series.std(ddof=1) / np.sqrt(n)

    @property
    def flux_density(self) -> np.ndarray:
        """Volume-averaged flux per region and group, (R, G)."""
        return self.flux / self.volumes[:, None]

    def summary(self) -> str:
        lines = [f"Active batches: {len(self._active())}, particles/batch: {self.n_particles}"]
        for e in ESTIMATORS + ("combined",):
            m, s = self.k(e)
            lines.append(f"  k_{e:<13s} = {m:.5f} +/- {s:.5f}")
        lines.append(f"  leakage fraction  = {self.leakage[self.n_inactive:].mean():.4f}")
        return "\n".join(lines)


def shannon_entropy(pts: np.ndarray, lo: float, hi: float, n_mesh: int) -> float:
    if pts.shape[0] == 0:
        return np.nan
    H, _ = np.histogramdd(pts, bins=n_mesh, range=[(lo, hi)] * pts.shape[1])
    p = H.ravel() / pts.shape[0]
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())


def _stack(materials: Sequence[Material]):
    G = materials[0].n_groups
    if any(m.n_groups != G for m in materials):
        raise ValueError("all materials must have the same number of groups")
    chi_cdf = np.array([np.cumsum(m.chi) for m in materials])
    chi_cdf[:, -1] = 1.0
    return (np.array([m.sigma_t for m in materials]),
            np.array([m.nu_sigma_f for m in materials]),
            np.array([m.sigma_f for m in materials]),
            np.array([m.sigma_a for m in materials]),
            np.array([m.sigma_s_out for m in materials]),
            np.array([m.scatter_cdf() for m in materials]),
            chi_cdf,
            np.array([m.mubar for m in materials]))


def _initial_source(geometry, materials, region_mat, n, rng):
    fissile = np.array([materials[m].nu_sigma_f.any() for m in region_mat])
    if geometry.kind == INFINITE:
        return np.zeros((n, 3))
    if geometry.kind == LATTICE:
        lo, hi = geometry.bounding_box()
        pts = np.empty((0, 3))
        while pts.shape[0] < n:
            cand = np.column_stack([rng.uniform(lo, hi, 4 * n), rng.uniform(lo, hi, 4 * n),
                                    np.zeros(4 * n)])
            pts = np.vstack([pts, cand[fissile[geometry.region_of(cand)]]])
        return pts[:n]
    if geometry.kind == PINCELL:
        h = geometry.pitch / 2
        pts = np.empty((0, 3))
        while pts.shape[0] < n:  # rejection sampling inside fissile regions
            cand = np.column_stack([rng.uniform(-h, h, 2 * n), rng.uniform(-h, h, 2 * n),
                                    np.zeros(2 * n)])
            pts = np.vstack([pts, cand[fissile[geometry.region_of(cand)]]])
        return pts[:n]
    return geometry.sample_uniform(n, rng)


def _generation(pool, xyz, g, bounds, pre, post, k_prev, seeds):
    """Transport one generation in chunks (in parallel when a pool is given)."""
    xyz = np.ascontiguousarray(xyz)

    def work(c):
        a, b = bounds[c], bounds[c + 1]
        return transport_generation(xyz[a:b], g[a:b], *pre, k_prev, int(seeds[c]), *post)

    chunks = range(len(bounds) - 1)
    out = list(pool.map(work, chunks)) if pool is not None else [work(c) for c in chunks]
    w = np.diff(bounds) / bounds[-1]   # each chunk's results are per its own source size
    bank_xyz = np.concatenate([o[0] for o in out])
    bank_g = np.concatenate([o[1] for o in out])
    summed = [sum(wc * o[i] for wc, o in zip(w, out)) for i in range(2, 7)]
    return (bank_xyz, bank_g, *summed)


def run_eigenvalue(material: Union[Material, Sequence[Material]], geometry,
                   n_particles: int = 10_000, n_batches: int = 100, n_inactive: int = 20,
                   seed: int = 1, entropy_mesh: int = 8, mesh: int = 0,
                   survival_biasing: bool = False, weight_cutoff: float = 0.25,
                   weight_survive: float = 1.0, threads: int = None,
                   verbose: bool = False) -> EigenvalueResult:
    """Power iteration.

    material : one Material (fills every region) or a list with one Material per
               region of `geometry` (pin cell: inner to outer).
    mesh     : n > 0 adds an n x n track-length mesh tally over the x-y bounding
               box of the geometry (not available for the infinite medium).
    survival_biasing : implicit capture with Russian roulette below
               weight_cutoff (survivors continue with weight_survive).
    threads  : worker threads (default: all CPU cores). Each generation is split
               into a fixed number of chunks with their own random streams, so a
               given seed gives identical results for any number of threads.
    """
    if not 0.0 < weight_cutoff < weight_survive:
        raise ValueError("need 0 < weight_cutoff < weight_survive")
    if mesh and geometry.kind == INFINITE:
        raise ValueError("a mesh tally needs a bounded geometry")
    rng = np.random.default_rng(seed)
    materials = [material] if isinstance(material, Material) else list(material)
    if hasattr(geometry, "region_material_index"):   # geometry maps regions itself
        region_mat = geometry.region_material_index()
        if region_mat.max() >= len(materials):
            raise ValueError("geometry refers to a material index beyond the list")
    elif len(materials) == 1:
        region_mat = np.zeros(geometry.n_regions, dtype=np.int64)
    elif len(materials) == geometry.n_regions:
        region_mat = np.arange(geometry.n_regions, dtype=np.int64)
    else:
        raise ValueError(f"need 1 or {geometry.n_regions} materials, got {len(materials)}")
    xs = _stack(materials)
    G = materials[0].n_groups

    if not any(m.nu_sigma_f.any() for m in materials):
        raise RuntimeError("no fissile material: k-eigenvalue problem is undefined")
    xyz = _initial_source(geometry, materials, region_mat, n_particles, rng)
    fis_chi = next(m.chi for m in materials if m.nu_sigma_f.any())
    cdf = np.cumsum(fis_chi)
    cdf[-1] = 1.0
    g = np.searchsorted(cdf, rng.random(n_particles), side="right").clip(0, G - 1)

    lo, hi = geometry.bounding_box()
    ent_dims = 2 if geometry.kind in (PINCELL, LATTICE) else 3  # infinite in z

    k_prev = 1.0
    k_b = np.zeros((n_batches, 3))
    ent = np.full(n_batches, np.nan)
    leak = np.zeros(n_batches)
    flux_b, fiss_b, mflux_b, mfiss_b = [], [], [], []
    coll = []
    threads = max(1, int(threads or os.cpu_count() or 1))
    n_chunks = min(N_CHUNKS, n_particles)
    bounds = np.linspace(0, n_particles, n_chunks + 1).astype(np.int64)
    pre = (geometry.kind, geometry.params(), region_mat, *xs[:-1])
    post = (int(mesh), float(lo), float(hi), xs[-1], bool(survival_biasing),
            float(weight_cutoff), float(weight_survive))
    pool = ThreadPoolExecutor(threads) if threads > 1 else None
    t0 = time.perf_counter()

    for b in range(n_batches):
        bank_xyz, bank_g, tal, flux, fiss, mflux, mfiss = _generation(
            pool, xyz, g.astype(np.int64), bounds, pre, post, k_prev,
            rng.integers(2**31 - 1, size=n_chunks))
        k_b[b] = tal[:3]
        leak[b] = tal[3]
        if b >= n_inactive:
            flux_b.append(flux)
            fiss_b.append(fiss)
            coll.append(tal[4])
            if mesh:
                mflux_b.append(mflux)
                mfiss_b.append(mfiss)
        if geometry.kind != INFINITE:
            ent[b] = shannon_entropy(bank_xyz[:, :ent_dims], lo, hi, entropy_mesh)
        if bank_g.size == 0:
            raise RuntimeError("Fission bank is empty: system is far subcritical")

        # resample the bank back to n_particles
        m = bank_g.size
        if m >= n_particles:
            idx = rng.choice(m, n_particles, replace=False)
        else:
            idx = np.concatenate([np.arange(m), rng.integers(0, m, n_particles - m)])
        xyz, g = bank_xyz[idx], bank_g[idx]
        k_prev = tal[0]  # collision estimate drives the next generation

        if verbose:
            tag = "inactive" if b < n_inactive else "active  "
            print(f"batch {b+1:4d} {tag} k_col={tal[0]:.5f} H={ent[b]:.3f}")

    runtime = time.perf_counter() - t0
    if pool is not None:
        pool.shutdown()
    flux_b = np.array(flux_b) if flux_b else np.zeros((1, geometry.n_regions, G))
    fiss_b = np.array(fiss_b) if fiss_b else np.zeros((1, geometry.n_regions, G))
    n_act = flux_b.shape[0]
    flux_std = flux_b.std(axis=0, ddof=1) / np.sqrt(n_act) if n_act > 1 else np.zeros_like(flux_b[0])
    res = EigenvalueResult(k_b, ent, leak, flux_b.mean(axis=0), flux_std, fiss_b.mean(axis=0),
                           geometry.volumes(), n_inactive, n_particles,
                           runtime=runtime, collisions=float(np.mean(coll)) if coll else 0.0)
    if n_act > 1:
        ft = fiss_b.sum(axis=2)
        res.fission_total_std = ft.std(axis=0, ddof=1) / np.sqrt(n_act)
        res.fission_total_batches = ft
    if mesh and mflux_b:
        mf = np.array(mflux_b)
        res.mesh_flux = mf.mean(axis=0)
        res.mesh_flux_std = (mf.std(axis=0, ddof=1) / np.sqrt(len(mf))
                             if len(mf) > 1 else np.zeros_like(mf[0]))
        res.mesh_fission = np.array(mfiss_b).mean(axis=0)
        res.mesh_edges = np.linspace(lo, hi, mesh + 1)
    return res
