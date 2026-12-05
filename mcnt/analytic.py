"""Deterministic reference solutions used for verification."""
import numpy as np

from .materials import Material


def k_infinite(material: Material) -> float:
    """Multigroup infinite-medium k: largest eigenvalue of M^-1 F.

    M = diag(sigma_t) - sigma_s^T   (removal / in-scatter)
    F = chi (outer) nu_sigma_f      (fission production)
    """
    M = np.diag(material.sigma_t) - material.sigma_s.T
    F = np.outer(material.chi, material.nu_sigma_f)
    eig = np.linalg.eigvals(np.linalg.solve(M, F))
    return float(np.max(eig.real))
