"""Similarity matrix sparsification and normalized graph Laplacian construction.

Follows symmetric p-nearest-neighbor sparsification:
  - Entry (i, j) gets weight 1.0 if j is in top-p of row i AND i is in top-p of col j;
  - Weight 0.5 if only one direction holds;
  - Weight 0.0 otherwise.
  - Sparsified similarity: S = N * K.
  - Normalized Laplacian: L = I - D^{-1/2} S D^{-1/2} = D^{-1/2} (D - S) D^{-1/2}.
"""

from __future__ import annotations

import numpy as np


def neighborhood_mask(sim_matrix: np.ndarray, p_nn: int) -> np.ndarray:
    """Compute the symmetric p-NN neighborhood weight matrix N in {0, 0.5, 1}."""
    K = np.asarray(sim_matrix, dtype=np.float64)
    n = K.shape[0]
    if K.ndim != 2 or K.shape[0] != K.shape[1]:
        raise ValueError(f"Expected square 2D similarity matrix, got shape {K.shape}")
    if p_nn <= 0:
        raise ValueError(f"p_nn must be positive, got {p_nn}")

    k = min(int(p_nn), n)
    # Row-wise and column-wise k-th largest thresholds
    row_topk_vals = np.partition(K, n - k, axis=1)[:, n - k]
    col_topk_vals = np.partition(K, n - k, axis=0)[n - k, :]

    in_row_topk = K >= row_topk_vals[:, None]
    in_col_topk = K >= col_topk_vals[None, :]

    N = np.full((n, n), 0.5, dtype=np.float64)
    N[in_row_topk & in_col_topk] = 1.0
    N[(~in_row_topk) & (~in_col_topk)] = 0.0

    # Enforce exact symmetry in case of tie values
    N = 0.5 * (N + N.T)
    return N


def sparsify_similarity(sim_matrix: np.ndarray, p_nn: int) -> np.ndarray:
    """Sparsify a similarity matrix K -> S = N * K using symmetric p-NN."""
    K = np.asarray(sim_matrix, dtype=np.float64)
    N = neighborhood_mask(K, p_nn)
    S = N * K
    S = 0.5 * (S + S.T)
    return S


def build_normalized_laplacian(sim_matrix: np.ndarray, p_nn: int) -> tuple[np.ndarray, np.ndarray]:
    """Sparsify K and compute its symmetric normalized Laplacian L = D^{-1/2}(D - S)D^{-1/2}.

    Returns:
        (L, S): normalized Laplacian L and sparsified similarity matrix S.
    """
    S = sparsify_similarity(sim_matrix, p_nn)
    n = S.shape[0]
    d = np.sum(S, axis=1)
    inv_sqrt_d = np.divide(1.0, np.sqrt(d), out=np.zeros_like(d), where=d > 0.0)
    # L = D^{-1/2} (D - S) D^{-1/2}
    L = np.diag(d) - S
    L = (inv_sqrt_d[:, None] * L) * inv_sqrt_d[None, :]
    L = 0.5 * (L + L.T)
    return L, S
