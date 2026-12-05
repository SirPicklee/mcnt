"""Geometries for the transport kernel.

Each geometry is reduced to (kind, params) so the Numba kernel can use it:
  INFINITE  params = [0]
  SPHERE    params = [R]                     single region, vacuum boundary
  PINCELL   params = [h, r_1, ..., r_n]      h = pitch/2; n coaxial z-cylinders
            inside a square cell with reflective sides, infinite in z.
            Region i (0..n-1) is inside r_{i+1}; region n is outside r_n.
  LATTICE   params = [p, n, r, refl]         n x n square cells of pitch p on
            [0, n p]^2, one z-cylinder of radius r per cell. Reflective at
            x = 0 and y = 0; at x = n p and y = n p vacuum (refl = 0) or
            reflective (refl = 1); infinite in z.
            Region 2 (ix n + iy) is inside the pin, 2 (ix n + iy) + 1 outside.
"""
from dataclasses import dataclass, field

import numpy as np

INFINITE = 0
SPHERE = 1
PINCELL = 2
LATTICE = 3


@dataclass
class InfiniteMedium:
    kind: int = INFINITE

    @property
    def n_regions(self) -> int:
        return 1

    def params(self) -> np.ndarray:
        return np.zeros(1)

    def bounding_box(self):
        return -1.0, 1.0

    def volumes(self) -> np.ndarray:
        return np.ones(1)


@dataclass
class Sphere:
    radius: float
    kind: int = SPHERE

    @property
    def n_regions(self) -> int:
        return 1

    def params(self) -> np.ndarray:
        return np.array([self.radius], dtype=np.float64)

    def bounding_box(self):
        return -self.radius, self.radius

    def volumes(self) -> np.ndarray:
        return np.array([4.0 / 3.0 * np.pi * self.radius ** 3])

    def sample_uniform(self, n: int, rng: np.random.Generator) -> np.ndarray:
        """Uniform points inside the sphere (initial source)."""
        u = rng.random(n) ** (1.0 / 3.0)
        mu = 2.0 * rng.random(n) - 1.0
        phi = 2.0 * np.pi * rng.random(n)
        s = np.sqrt(1.0 - mu * mu)
        r = self.radius * u
        return np.column_stack([r * s * np.cos(phi), r * s * np.sin(phi), r * mu])


@dataclass
class PinCell:
    """Square lattice cell with coaxial cylinders and reflective sides.

    pitch : cell side length [cm]
    radii : cylinder radii [cm], increasing, all < pitch/2
    """
    pitch: float
    radii: list = field(default_factory=list)
    kind: int = PINCELL

    def __post_init__(self):
        self.radii = [float(r) for r in self.radii]
        if any(b <= a for a, b in zip(self.radii, self.radii[1:])):
            raise ValueError("radii must be strictly increasing")
        if self.radii and self.radii[-1] >= self.pitch / 2:
            raise ValueError("outer radius must be smaller than pitch/2")

    @property
    def n_regions(self) -> int:
        return len(self.radii) + 1

    def params(self) -> np.ndarray:
        return np.array([self.pitch / 2] + self.radii, dtype=np.float64)

    def bounding_box(self):
        return -self.pitch / 2, self.pitch / 2

    def volumes(self) -> np.ndarray:
        """Region areas [cm^2] (volume per unit height)."""
        r2 = np.array([0.0] + self.radii) ** 2
        areas = np.pi * np.diff(r2)
        return np.append(areas, self.pitch ** 2 - np.pi * r2[-1])

    def region_of(self, xy: np.ndarray) -> np.ndarray:
        r = np.hypot(xy[:, 0], xy[:, 1])
        return np.searchsorted(np.array(self.radii), r, side="right")


@dataclass
class Lattice:
    """Square n x n lattice of pin cells (quarter core with reflective x=0, y=0).

    pin_map : (n, n) int array indexed [ix, iy]; entry m >= 0 puts material m
              inside the pin of that cell, -1 makes the whole cell moderator.
    moderator : material index filling every cell outside its pin.
    outer     : "vacuum" (C5G7 quarter core) or "reflective" (infinite lattice).
    """
    pitch: float
    radius: float
    pin_map: np.ndarray
    moderator: int
    outer: str = "vacuum"
    kind: int = LATTICE

    def __post_init__(self):
        self.pin_map = np.asarray(self.pin_map, dtype=np.int64)
        if self.pin_map.ndim != 2 or self.pin_map.shape[0] != self.pin_map.shape[1]:
            raise ValueError("pin_map must be square")
        if not 0 < self.radius < self.pitch / 2:
            raise ValueError("need 0 < radius < pitch/2")
        if self.outer not in ("vacuum", "reflective"):
            raise ValueError("outer must be 'vacuum' or 'reflective'")

    @property
    def n(self) -> int:
        return self.pin_map.shape[0]

    @property
    def n_regions(self) -> int:
        return 2 * self.n * self.n

    @property
    def size(self) -> float:
        return self.n * self.pitch

    def params(self) -> np.ndarray:
        return np.array([self.pitch, float(self.n), self.radius,
                         1.0 if self.outer == "reflective" else 0.0])

    def bounding_box(self):
        return 0.0, self.size

    def region_material_index(self) -> np.ndarray:
        inside = np.where(self.pin_map >= 0, self.pin_map, self.moderator).ravel()
        out = np.empty(self.n_regions, dtype=np.int64)
        out[0::2] = inside
        out[1::2] = self.moderator
        return out

    def volumes(self) -> np.ndarray:
        a_in = np.pi * self.radius ** 2
        v = np.empty(self.n_regions)
        v[0::2] = a_in
        v[1::2] = self.pitch ** 2 - a_in
        return v

    def region_of(self, xy: np.ndarray) -> np.ndarray:
        ix = np.clip((xy[:, 0] // self.pitch).astype(np.int64), 0, self.n - 1)
        iy = np.clip((xy[:, 1] // self.pitch).astype(np.int64), 0, self.n - 1)
        lx = xy[:, 0] - (ix + 0.5) * self.pitch
        ly = xy[:, 1] - (iy + 0.5) * self.pitch
        outside = (lx * lx + ly * ly >= self.radius ** 2).astype(np.int64)
        return 2 * (ix * self.n + iy) + outside

    def pin_values(self, region_values: np.ndarray) -> np.ndarray:
        """(R,) values -> (n, n) values of the pin interiors, indexed [ix, iy]."""
        return np.asarray(region_values)[0::2].reshape(self.n, self.n)
