"""Adaptive Weighted Tensor Nuclear Norm (AWNN) proximal operator via rotated t-SVD.

Given a 3rd-order tensor Y in R^{n_drugs x n_diseases x V} formed by stacking
all V = V_A * V_B view-pair prediction matrices:

  1. Rotate the tensor so that the view dimension V is inside each frontal slice
     (mode=3: (n_drugs, n_diseases, V) -> (n_diseases, V, n_drugs);
      mode=1: (n_drugs, n_diseases, V) -> (n_drugs, V, n_diseases)).
     Each frontal slice in the Fourier domain then has rank at most V, directly
     enforcing cross-view low-rank consensus (large singular values = shared
     cross-view structure; small singular values = view-specific noise).
  2. Apply real FFT (`rfft`) along the 3rd axis, exploiting conjugate symmetry
     for both exactness (even/odd n3) and 2x speedup.
  3. Apply weighted singular value soft-thresholding to each frequency slice:
         sigma_k <- max(sigma_k - tau_k, 0)
     where tau_k = (lambda3 / rho) * w_k and weights w_k are non-decreasing
     (0 <= w_1 <= w_2 <= ... <= w_r), preserving dominant consensus components
     while strongly shrinking noisy trailing components.
  4. Supports three weighting schemes:
     - 'simplex_qp': Exact solution to the simplex-constrained QP
           min_{w >= 0, sum(w)=1}  lambda3 * sum_k w_k * s_k + lambda4 * sum_k w_k^2
       via Duchi et al. O(r log r) Euclidean projection onto the probability simplex.
     - 'inv_sv': Per-slice inverse-singular-value WNNM weights (Gu et al., CVPR 2014):
           w_k = c / (sigma_k + eps), normalized so mean(w) = 1.
     - 'uniform': Standard unweighted tensor nuclear norm (w_k = 1 / r).
"""

from __future__ import annotations

import numpy as np


def project_onto_simplex(v: np.ndarray, z: float = 1.0) -> np.ndarray:
    """Exact Euclidean projection of 1D vector `v` onto {w >= 0, sum(w) = z} (Duchi et al., 2008)."""
    v = np.asarray(v, dtype=np.float64).ravel()
    n = v.size
    if n == 0:
        return v.copy()
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u) - float(z)
    ind = np.arange(1, n + 1, dtype=np.float64)
    cond = u - cssv / ind > 0.0
    if not np.any(cond):
        return np.full(n, float(z) / float(n), dtype=np.float64)
    rho = int(np.where(cond)[0][-1])
    theta = cssv[rho] / float(rho + 1)
    return np.maximum(v - theta, 0.0)


def solve_simplex_qp_weights(
    mean_singular_values: np.ndarray,
    lambda3: float,
    lambda4: float,
    normalize_sv: bool = True,
    eps: float = 1e-12,
) -> np.ndarray:
    """Solve min_{w >= 0, sum(w)=1} lambda3 * (w^T s) + lambda4 * ||w||_2^2 exactly.

    Equivalently: w* = Proj_simplex( -(lambda3 / (2 * lambda4)) * s ).
    Since s_1 >= s_2 >= ... >= s_r >= 0, the optimal weights are guaranteed
    non-decreasing: 0 <= w_1 <= w_2 <= ... <= w_r.

    When `normalize_sv=True`, `s` is divided by `mean(s)` so `lambda4` is
    scale-invariant across datasets of different sizes.
    """
    s = np.asarray(mean_singular_values, dtype=np.float64).ravel()
    r = s.size
    if r == 0:
        return s.copy()
    if lambda4 <= 0.0:
        # Degenerate limit: all weight goes to the smallest singular value
        w = np.zeros(r, dtype=np.float64)
        w[int(np.argmin(s))] = 1.0
        return w

    if normalize_sv:
        scale = float(np.mean(s))
        s_eff = s / max(scale, eps)
    else:
        s_eff = s

    v = -(float(lambda3) / (2.0 * float(lambda4))) * s_eff
    return project_onto_simplex(v, z=1.0)


def _rotate_tensor(X: np.ndarray, mode: int) -> np.ndarray:
    """Rotate (n, m, V) tensor according to `mode`."""
    if mode == 3:
        # (n, m, V) -> (m, V, n)
        return np.transpose(X, (1, 2, 0))
    if mode == 1:
        # (n, m, V) -> (n, V, m)
        return np.transpose(X, (0, 2, 1))
    if mode == 2:
        # No rotation: (n, m, V)
        return X
    raise ValueError(f"Unsupported AWNN rotation mode: {mode} (expected 1, 2, or 3)")


def _unrotate_tensor(Y: np.ndarray, mode: int) -> np.ndarray:
    """Inverse rotation back to (n, m, V)."""
    if mode == 3:
        # (m, V, n) -> (n, m, V)
        return np.transpose(Y, (2, 0, 1))
    if mode == 1:
        # (n, V, m) -> (n, m, V)
        return np.transpose(Y, (0, 2, 1))
    if mode == 2:
        return Y
    raise ValueError(f"Unsupported AWNN rotation mode: {mode}")


def weighted_tensor_shrinkage(
    tensor: np.ndarray,
    tau: float,
    weights: np.ndarray | None = None,
    mode: int = 3,
    weight_mode: str = "simplex_qp",
    lambda3: float = 0.05,
    lambda4: float = 0.5,
    inv_sv_eps: float = 1e-6,
    normalize_sv: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Proximal operator for the Adaptive Weighted Tensor Nuclear Norm (AWNN).

    Solves:
        arg min_H  0.5 * ||H - C||_F^2 + tau * ||R(H)||_{w, *}
    where `tau = lambda3 / rho` and `R(.)` is the mode rotation.

    Args:
        tensor: Input real 3D tensor C of shape (n_drugs, n_diseases, V).
        tau: Base shrinkage threshold (lambda3 / rho).
        weights: Optional pre-computed 1D singular-value weight vector (length r = min(n1, n2)).
                 Used when `weight_mode == 'simplex_qp'` (if None, computed from C's singular values).
        mode: Tensor rotation mode (3: (m, V, n) [recommended], 1: (n, V, m), 2: unrotated).
        weight_mode: 'simplex_qp' | 'inv_sv' | 'uniform'.
        lambda3, lambda4: Regularization weights for updating `w` under 'simplex_qp'.
        inv_sv_eps: Stabilization epsilon for 'inv_sv' weights.
        normalize_sv: Scale-invariant normalization of singular values in 'simplex_qp'.

    Returns:
        (H, w_out, mean_sv_after, wtnn_val):
          - H: Shrinked real tensor of shape (n_drugs, n_diseases, V).
          - w_out: Singular value weight vector of length r (for 'inv_sv', mean weight across slices).
          - mean_sv_after: Multiplicity-weighted mean singular values across Fourier slices after shrinkage.
          - wtnn_val: Exact weighted tensor nuclear norm value ||R(H)||_{w, *}.
    """
    C = np.asarray(tensor, dtype=np.float64)
    if C.ndim != 3:
        raise ValueError(f"Expected 3D tensor (n, m, V), got shape {C.shape}")

    Y = _rotate_tensor(C, mode=mode)
    n1, n2, n3 = Y.shape
    r = min(n1, n2)

    # Real FFT along axis 2 -> shape (n1, n2, n_freq), n_freq = n3 // 2 + 1
    Y_fft = np.fft.rfft(Y, axis=2)
    n_freq = Y_fft.shape[2]

    # Exact conjugate-symmetry multiplicity of each rfft frequency bin (sums to n3)
    mult = np.full(n_freq, 2.0, dtype=np.float64)
    mult[0] = 1.0
    if n3 % 2 == 0:
        mult[-1] = 1.0

    # Batched econ SVD over all n_freq slices: transpose to (n_freq, n1, n2)
    Y_batch = np.transpose(Y_fft, (2, 0, 1))
    U, S, Vh = np.linalg.svd(Y_batch, full_matrices=False)
    # Shapes: U (n_freq, n1, r), S (n_freq, r), Vh (n_freq, r, n2)

    wmode = weight_mode.lower().strip()
    tau_f = float(tau)

    if wmode == "uniform":
        w_vec = np.full(r, 1.0 / float(r), dtype=np.float64)
        # Scale by r so tau is comparable to standard unweighted TNN (w_k = 1)
        thresholds = tau_f * (w_vec * float(r))[None, :]
        S_new = np.maximum(S - thresholds, 0.0)
        w_out = w_vec
    elif wmode == "simplex_qp":
        if weights is None or len(weights) != r:
            mean_sv_pre = (mult[:, None] * S).sum(axis=0) / float(n3)
            w_vec = solve_simplex_qp_weights(
                mean_sv_pre,
                lambda3=lambda3,
                lambda4=lambda4,
                normalize_sv=normalize_sv,
            )
        else:
            w_vec = np.asarray(weights, dtype=np.float64).ravel()
        # Note: sum(w_vec) = 1 -> multiply by r so average weight is 1.0 (matches unweighted TNN scale)
        thresholds = tau_f * (w_vec * float(r))[None, :]
        S_new = np.maximum(S - thresholds, 0.0)
        # Update weights from post-shrinkage mean singular values for next iteration
        mean_sv_post = (mult[:, None] * S_new).sum(axis=0) / float(n3)
        w_out = solve_simplex_qp_weights(
            mean_sv_post,
            lambda3=lambda3,
            lambda4=lambda4,
            normalize_sv=normalize_sv,
        )
    elif wmode == "inv_sv":
        # Per-slice WNNM inverse singular value weighting: w_k = c / (sigma_k + eps)
        # Normalized per slice so mean(w_k) == 1.0 -> tau has consistent scale
        raw_w = 1.0 / (S + float(inv_sv_eps))
        raw_w_mean = np.mean(raw_w, axis=1, keepdims=True)
        w_slice = raw_w / np.maximum(raw_w_mean, 1e-12)
        thresholds = tau_f * w_slice
        S_new = np.maximum(S - thresholds, 0.0)
        w_out = (mult[:, None] * w_slice).sum(axis=0) / float(n3)
        w_out = w_out / max(float(np.sum(w_out)), 1e-12)
    else:
        raise ValueError(f"Unsupported AWNN weight_mode: {weight_mode}")

    # Reconstruct shrinked Fourier slices: (U * S_new[:, None, :]) @ Vh
    H_batch = np.matmul(U * S_new[:, None, :], Vh)
    H_fft = np.transpose(H_batch, (1, 2, 0))

    # Inverse real FFT along axis 2 -> exact real tensor
    H_rot = np.fft.irfft(H_fft, n=n3, axis=2)
    H = _unrotate_tensor(H_rot, mode=mode)

    mean_sv_after = (mult[:, None] * S_new).sum(axis=0) / float(n3)
    wtnn_val = float(np.sum((w_out * float(r)) * mean_sv_after))

    return H, w_out, mean_sv_after, wtnn_val
