"""Association-based similarity kernels (Cosine and GIP) and kernel normalization."""

from __future__ import annotations

import numpy as np


def normalize_kernel(K: np.ndarray) -> np.ndarray:
    """Normalize kernel matrix K_norm[i, j] = K[i, j] / sqrt(K[i, i] * K[j, j])."""
    K = np.asarray(K, dtype=np.float64)
    K = np.abs(K)
    diag = np.diag(K).copy()
    inv_sqrt = np.divide(1.0, np.sqrt(diag), out=np.zeros_like(diag), where=diag > 0.0)
    K_norm = (inv_sqrt[:, None] * K) * inv_sqrt[None, :]
    K_norm = 0.5 * (K_norm + K_norm.T)
    return K_norm


def kernel_cosine(
    adjmat: np.ndarray,
    dim: int = 1,
    mu: float = 0.005,
    gamma: float = 0.002,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Cosine similarity kernel from an association matrix with optional Gaussian perturbation.

      - dim=1: row-wise similarity (drugs, n x n)
      - dim=2: col-wise similarity (diseases, m x m)
      - Adds N(mu, gamma^2) perturbation when gamma > 0 or mu != 0 so zero rows/cols
        remain numerically stable.
    """
    Y = np.asarray(adjmat, dtype=np.float64)
    if mu != 0.0 or gamma > 0.0:
        if rng is None:
            rng = np.random.default_rng(0)
        Y = Y + rng.normal(loc=mu, scale=gamma, size=Y.shape)

    X = Y if dim == 1 else Y.T
    norms = np.linalg.norm(X, axis=1)
    inv_norms = np.divide(1.0, norms, out=np.zeros_like(norms), where=norms > 0.0)
    X_unit = X * inv_norms[:, None]
    W = X_unit @ X_unit.T
    W = 0.5 * (W + W.T)
    np.fill_diagonal(W, 1.0)
    return W


def kernel_gip(adjmat: np.ndarray, dim: int = 1, gamma: float = 0.5) -> np.ndarray:
    """Gaussian Interaction Profile (GIP) kernel (van Laarhoven et al., 2011)."""
    Y = np.asarray(adjmat, dtype=np.float64)
    X = Y if dim == 1 else Y.T
    ga = X @ X.T
    mean_diag = float(np.mean(np.diag(ga)))
    if mean_diag <= 0.0:
        return np.eye(X.shape[0], dtype=np.float64)
    ga = gamma * ga / mean_diag
    di = np.diag(ga)
    dist_sq = di[:, None] + di[None, :] - 2.0 * ga
    dist_sq = np.maximum(dist_sq, 0.0)
    K = np.exp(-dist_sq)
    K = 0.5 * (K + K.T)
    return K


def compute_association_kernel(
    y_train: np.ndarray,
    kernel_type: str = "cosine",
    cosine_mu: float = 0.005,
    cosine_gamma: float = 0.002,
    gip_gamma: float = 0.5,
    normalize: bool = True,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute drug (dim=1) and disease (dim=2) association kernels on masked Y_train."""
    ktype = kernel_type.lower().strip()
    if ktype == "cosine":
        k1 = kernel_cosine(y_train, dim=1, mu=cosine_mu, gamma=cosine_gamma, rng=rng)
        k2 = kernel_cosine(y_train, dim=2, mu=cosine_mu, gamma=cosine_gamma, rng=rng)
    elif ktype == "gip":
        k1 = kernel_gip(y_train, dim=1, gamma=gip_gamma)
        k2 = kernel_gip(y_train, dim=2, gamma=gip_gamma)
    else:
        raise ValueError(f"Unsupported association kernel type: {kernel_type}")

    if normalize:
        k1 = normalize_kernel(k1)
        k2 = normalize_kernel(k2)
    return k1, k2
