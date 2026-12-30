"""Weighted K Nearest Known Neighbors (WKNKN) preprocessing for sparse association matrices.

Reference:
  Ezzat A, Zhao P, Wu M, et al.
  "Drug-Target Interaction Prediction with Graph Regularized Matrix Factorization",
  IEEE/ACM TCBB, 2016.
"""

from __future__ import annotations

import numpy as np


def wknkn(
    Y: np.ndarray,
    W_drug: np.ndarray,
    W_disease: np.ndarray,
    k_nn: int = 20,
    eta: float = 0.9,
) -> np.ndarray:
    """Smooth a sparse binary association matrix Y using WKNKN.

    Args:
        Y: (n_drugs, n_diseases) training association matrix (masked).
        W_drug: (n_drugs, n_drugs) drug similarity kernel.
        W_disease: (n_diseases, n_diseases) disease similarity kernel.
        k_nn: Number of nearest known neighbors K.
        eta: Exponential decay factor in (0, 1).

    Returns:
        Y_new: (n_drugs, n_diseases) dense/smoothed association matrix max(Y, (Y_d + Y_t) / 2).
    """
    Y = np.asarray(Y, dtype=np.float64)
    Sd = np.asarray(W_drug, dtype=np.float64)
    St = np.asarray(W_disease, dtype=np.float64)
    n_drugs, n_dis = Y.shape

    Y_d = np.zeros_like(Y, dtype=np.float64)
    Y_t = np.zeros_like(Y, dtype=np.float64)

    # Known (non-empty) drug rows and disease columns
    known_drugs = np.where(np.any(Y > 0, axis=1))[0]
    known_diseases = np.where(np.any(Y > 0, axis=0))[0]

    # Drug-side reconstruction
    if len(known_drugs) > 0:
        for i in range(n_drugs):
            cand = known_drugs[known_drugs != i]
            if len(cand) == 0:
                continue
            k = min(int(k_nn), len(cand))
            sims = Sd[i, cand]
            order = np.argsort(-sims)[:k]
            nn_idx = cand[order]
            nn_sims = sims[order]
            denom = float(np.sum(nn_sims))
            if denom > 0.0:
                decay = eta ** np.arange(k, dtype=np.float64)
                weights = decay * nn_sims
                Y_d[i, :] = (weights @ Y[nn_idx, :]) / denom

    # Disease-side reconstruction
    if len(known_diseases) > 0:
        for j in range(n_dis):
            cand = known_diseases[known_diseases != j]
            if len(cand) == 0:
                continue
            k = min(int(k_nn), len(cand))
            sims = St[j, cand]
            order = np.argsort(-sims)[:k]
            nn_idx = cand[order]
            nn_sims = sims[order]
            denom = float(np.sum(nn_sims))
            if denom > 0.0:
                decay = eta ** np.arange(k, dtype=np.float64)
                weights = decay * nn_sims
                Y_t[:, j] = (Y[:, nn_idx] @ weights) / denom

    Y_dt = 0.5 * (Y_d + Y_t)
    return np.maximum(Y, Y_dt)
