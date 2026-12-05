"""Multigroup cross-section data.

Group 0 is the fastest group. All macroscopic cross sections are in 1/cm.
"""
from dataclasses import dataclass, field

import numpy as np


@dataclass
class Material:
    name: str
    sigma_t: np.ndarray          # (G,)   total
    sigma_s: np.ndarray          # (G, G) scattering, sigma_s[g, g'] : g -> g'
    nu_sigma_f: np.ndarray       # (G,)   nu * fission
    chi: np.ndarray              # (G,)   fission spectrum
    sigma_f: np.ndarray = field(default=None)  # (G,) optional, for fission-rate tallies
    sigma_s1: np.ndarray = field(default=None) # (G, G) optional P1 scattering moment

    def __post_init__(self):
        self.sigma_t = np.atleast_1d(np.asarray(self.sigma_t, dtype=np.float64))
        G = self.sigma_t.size
        self.sigma_s = np.asarray(self.sigma_s, dtype=np.float64).reshape(G, G)
        self.nu_sigma_f = np.atleast_1d(np.asarray(self.nu_sigma_f, dtype=np.float64))
        self.chi = np.atleast_1d(np.asarray(self.chi, dtype=np.float64))
        if self.sigma_f is None:
            self.sigma_f = np.zeros(G)
        self.sigma_f = np.atleast_1d(np.asarray(self.sigma_f, dtype=np.float64))
        if self.sigma_s1 is None:
            self.sigma_s1 = np.zeros((G, G))
        self.sigma_s1 = np.asarray(self.sigma_s1, dtype=np.float64).reshape(G, G)
        self._check()

    @property
    def n_groups(self) -> int:
        return self.sigma_t.size

    @property
    def sigma_s_out(self) -> np.ndarray:
        """Total out-scatter cross section per group (sum over g')."""
        return self.sigma_s.sum(axis=1)

    @property
    def sigma_a(self) -> np.ndarray:
        """Absorption = total - scattering (includes fission)."""
        return self.sigma_t - self.sigma_s_out

    @property
    def mubar(self) -> np.ndarray:
        """Mean scattering cosine per transfer g -> g' (sigma_s1 / sigma_s0).

        The P1 kernel is f(mu) = (1 + 3 mubar mu) / 2 on [-1, 1].
        """
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(self.sigma_s > 0, self.sigma_s1 / self.sigma_s, 0.0)

    @property
    def is_anisotropic(self) -> bool:
        return bool(np.any(self.sigma_s1 != 0.0))

    def transport_corrected(self) -> "Material":
        """Isotropic (P0) material with the 'outflow' transport correction.

        sigma_tr,g = sigma_t,g - sum_g' sigma_s1,g->g'; the same amount is removed
        from the within-group scattering, so absorption and the out-scatter
        balance are unchanged. Anisotropy is folded into a shorter effective
        mean free path instead of being sampled.
        """
        s1_out = self.sigma_s1.sum(axis=1)
        s0 = self.sigma_s.copy()
        s0[np.diag_indices_from(s0)] -= s1_out
        if np.any(np.diag(s0) < 0):
            raise ValueError(f"{self.name}: transport correction makes in-group scatter negative")
        return Material(name=self.name + " (TC-P0)", sigma_t=self.sigma_t - s1_out, sigma_s=s0,
                        nu_sigma_f=self.nu_sigma_f.copy(), chi=self.chi.copy(),
                        sigma_f=self.sigma_f.copy())

    def _check(self):
        G = self.n_groups
        for arr, shape in [(self.nu_sigma_f, (G,)), (self.chi, (G,)), (self.sigma_f, (G,))]:
            if arr.shape != shape:
                raise ValueError(f"{self.name}: expected shape {shape}, got {arr.shape}")
        if np.any(self.sigma_a < -1e-12):
            raise ValueError(f"{self.name}: scattering exceeds total cross section")
        if np.any((self.sigma_s1 != 0) & (self.sigma_s == 0)):
            raise ValueError(f"{self.name}: P1 moment given for a transfer with no scattering")
        if np.any(np.abs(self.mubar) > 1.0 / 3.0 + 1e-12):
            raise ValueError(f"{self.name}: |mubar| > 1/3 makes the P1 kernel negative; "
                             "analog sampling is not possible")
        if self.nu_sigma_f.any() and not np.isclose(self.chi.sum(), 1.0):
            raise ValueError(f"{self.name}: chi must sum to 1")

    def scatter_cdf(self) -> np.ndarray:
        """Row-wise cumulative distribution for sampling the outgoing group."""
        out = self.sigma_s_out
        cdf = np.zeros_like(self.sigma_s)
        for g in range(self.n_groups):
            if out[g] > 0:
                cdf[g] = np.cumsum(self.sigma_s[g]) / out[g]
            else:
                cdf[g] = 1.0
        cdf[:, -1] = 1.0
        return cdf
