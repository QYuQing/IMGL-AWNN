"""IMGL-AWNN Solver: Incomplete Multiview Graph Label Propagation with Adaptive Weighted Nuclear Norm.

Combines:
  1. Pairwise multiview Graph Label Propagation (GLP) solved exactly in the
     Laplacian eigenbasis for all V_A x V_B view pairs.
  2. Adaptive Weighted Tensor Nuclear Norm (AWNN) over the stacked prediction
     tensor via rotated t-SVD and simplex-constrained QP weight learning.
  3. Label-guided incomplete kernel imputation (InGLP) anchored on each view's
     observed sub-kernel K_cc, coupled in an alternating ADMM loop.
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import eigh

from models.awnn import weighted_tensor_shrinkage
from utils.kernels import kernel_cosine, kernel_gip, normalize_kernel
from utils.sparsify import build_normalized_laplacian


def _build_guide_laplacian(
    Y_guide: np.ndarray,
    dim: int,
    p_nn: int = 10,
    guide_kernel: str = "gip",
    gip_gamma: float = 4.0,
) -> np.ndarray:
    """Build a sparsified normalized Laplacian from a label matrix along drug (dim=1) or disease (dim=2)."""
    ktype = guide_kernel.lower().strip()
    if ktype == "gip":
        K_y = kernel_gip(Y_guide, dim=dim, gamma=gip_gamma)
    elif ktype == "cosine":
        K_y = kernel_cosine(Y_guide, dim=dim, mu=0.0, gamma=0.0)
    else:
        raise ValueError(f"Unsupported InGLP guide_kernel: {guide_kernel}")
    K_y = normalize_kernel(K_y)
    L_y, _ = build_normalized_laplacian(K_y, p_nn=p_nn)
    return L_y


def absent_kernel_imputation(
    L_guide: np.ndarray,
    K_obs: np.ndarray,
    missing_mask: np.ndarray,
    alpha0: float = 1e-3,
    normalize: bool = False,
) -> np.ndarray:
    """Impute missing rows/columns of a similarity kernel guided by a graph Laplacian L_guide.

    Strictly uses only the observed submatrix `K_obs[cset, cset]` so masked entries are never read.
    """
    m_mask = np.asarray(missing_mask, dtype=bool)
    K_arr = np.asarray(K_obs, dtype=np.float64)
    n = K_arr.shape[0]

    if not np.any(m_mask):
        return K_arr.copy()
    if np.all(m_mask):
        return np.eye(n, dtype=np.float64)

    cset = np.where(~m_mask)[0]
    mset = np.where(m_mask)[0]
    n_m = len(mset)

    K_cc = K_arr[np.ix_(cset, cset)]
    L_mm = L_guide[np.ix_(mset, mset)]
    L_mm = 0.5 * (L_mm + L_mm.T)
    L_cm = L_guide[np.ix_(cset, mset)]

    A = L_mm + float(alpha0) * np.eye(n_m, dtype=np.float64)
    W = -np.linalg.solve(A, L_cm.T).T  # shape: (n_c, n_m)

    K_cm = K_cc @ W
    K_mm = W.T @ K_cm

    K_imp = np.empty((n, n), dtype=np.float64)
    K_imp[np.ix_(cset, cset)] = K_cc
    K_imp[np.ix_(cset, mset)] = K_cm
    K_imp[np.ix_(mset, cset)] = K_cm.T
    K_imp[np.ix_(mset, mset)] = K_mm

    K_imp = 0.5 * (K_imp + K_imp.T)
    K_imp = np.maximum(K_imp, 0.0)
    K_imp += 1e-12 * np.eye(n, dtype=np.float64)

    if normalize:
        K_imp = normalize_kernel(K_imp)
        np.fill_diagonal(K_imp, 1.0)

    return K_imp


def _compute_laplacian_eigs(
    k_list: list[np.ndarray],
    p_nn: int,
) -> list[tuple[np.ndarray, np.ndarray]]:
    return [eigh(build_normalized_laplacian(K, p_nn=p_nn)[0]) for K in k_list]


def _solve_pairwise_glp_from_eigs(
    L1_eigs: list[tuple[np.ndarray, np.ndarray]],
    L2_eigs: list[tuple[np.ndarray, np.ndarray]],
    Y: np.ndarray,
    lambda1: float,
    lambda2: float,
    fusion: str,
    admm_rhs_tensor: np.ndarray | None = None,
    admm_rho: float = 0.0,
    eps: float = 1e-12,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Solve (optionally ADMM-coupled) pairwise GLP in the Laplacian eigenbasis."""
    Y_arr = np.asarray(Y, dtype=np.float64)
    n_drugs, n_dis = Y_arr.shape
    lam1 = float(lambda1)
    lam2 = float(lambda2)
    rho = float(admm_rho) if admm_rhs_tensor is not None else 0.0
    n_v1, n_v2 = len(L1_eigs), len(L2_eigs)

    Y_tensor = np.empty((n_drugs, n_dis, n_v1 * n_v2), dtype=np.float64)
    loss_matrix = np.zeros((n_v1, n_v2), dtype=np.float64)

    for i, (d_i, U_i) in enumerate(L1_eigs):
        UtY = U_i.T @ Y_arr
        for j, (e_j, V_j) in enumerate(L2_eigs):
            v = i * n_v2 + j
            Y_tilde = UtY @ V_j
            reg = lam1 * d_i[:, None] + lam2 * e_j[None, :]
            if admm_rhs_tensor is not None and rho > 0.0:
                rhs_tilde = Y_tilde + rho * (U_i.T @ admm_rhs_tensor[:, :, v] @ V_j)
                Z_hat = rhs_tilde / (1.0 + rho + reg)
            else:
                Z_hat = Y_tilde / (1.0 + reg)
            diff = Y_tilde - Z_hat
            loss_ij = 0.5 * float(np.sum(diff * diff) + np.sum(reg * (Z_hat * Z_hat)))
            loss_matrix[i, j] = max(loss_ij, eps)
            Y_tensor[:, :, v] = U_i @ Z_hat @ V_j.T

    mode = fusion.lower().strip()
    if mode == "alpha_weighted":
        inv_loss = 1.0 / loss_matrix
        alpha_matrix = inv_loss / float(np.sum(inv_loss))
    elif mode == "pairwise_mean":
        alpha_matrix = np.full((n_v1, n_v2), 1.0 / float(n_v1 * n_v2), dtype=np.float64)
    else:
        raise ValueError(f"Unsupported GLP fusion mode: {fusion}")

    alpha_flat = alpha_matrix.reshape(-1)
    Y_pred = np.tensordot(Y_tensor, alpha_flat, axes=([2], [0]))

    return Y_pred, alpha_matrix, loss_matrix, Y_tensor


def imgl_awnn_predict(
    k1_list: list[np.ndarray],
    k2_list: list[np.ndarray],
    k1_missing: list[np.ndarray],
    k2_missing: list[np.ndarray],
    Y: np.ndarray,
    lambda1: float = 1.0,
    lambda2: float = 1.0,
    p_nn: int = 10,
    fusion: str = "alpha_weighted",
    n_iters: int = 2,
    alpha0: float = 1e-3,
    guide_kernel: str = "gip",
    iter_gip_gamma: float = 4.0,
    guide_mode: str = "view_weighted",
    normalize_imputed: bool = False,
    lambda3: float = 5.0,
    lambda4: float = 1.0,
    awnn_rho: float = 2.0,
    awnn_rho_mu: float = 1.5,
    awnn_rho_max: float = 1e4,
    awnn_mode: int = 3,
    awnn_weight_mode: str = "simplex_qp",
    awnn_inv_sv_eps: float = 1e-6,
    awnn_guide_source: str = "H",
    eps: float = 1e-12,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[np.ndarray], list[np.ndarray], dict]:
    """Solve IMGL-AWNN via alternating ADMM (AWNN tensor shrinkage + InGLP imputation + pairwise GLP).

    Returns:
        (Y_pred, alpha_matrix, loss_matrix, k1_imputed, k2_imputed, info)
    """
    n_v1, n_v2 = len(k1_list), len(k2_list)
    if len(k1_missing) != n_v1 or len(k2_missing) != n_v2:
        raise ValueError("Missing mask lists must match kernel lists in length.")

    any_k1_miss = any(bool(np.any(m)) for m in k1_missing)
    any_k2_miss = any(bool(np.any(m)) for m in k2_missing)

    k1_curr = [K.copy() for K in k1_list]
    k2_curr = [K.copy() for K in k2_list]

    # Cache eigendecompositions (complete views never need recomputation across iterations)
    L1_eigs = _compute_laplacian_eigs(k1_curr, p_nn=p_nn)
    L2_eigs = _compute_laplacian_eigs(k2_curr, p_nn=p_nn)

    # Initial pairwise GLP solve
    Y_pred, alpha_matrix, loss_matrix, Y_tensor = _solve_pairwise_glp_from_eigs(
        L1_eigs,
        L2_eigs,
        Y,
        lambda1=lambda1,
        lambda2=lambda2,
        fusion=fusion,
        eps=eps,
    )

    info: dict = {"awnn_weights": None, "awnn_mean_sv": None}
    gmode = guide_mode.lower().strip()
    gsource = awnn_guide_source.upper().strip()

    H_tensor = Y_tensor.copy()
    W_tensor = np.zeros_like(Y_tensor, dtype=np.float64)
    rho = float(awnn_rho)
    w_sv: np.ndarray | None = None

    for _ in range(int(n_iters)):
        # 1. AWNN tensor low-rank step (update H, learned singular-value weights w, and dual W)
        C_tensor = Y_tensor + W_tensor / max(rho, eps)
        H_tensor, w_sv, mean_sv, _ = weighted_tensor_shrinkage(
            C_tensor,
            tau=float(lambda3) / max(rho, eps),
            weights=w_sv,
            mode=int(awnn_mode),
            weight_mode=str(awnn_weight_mode),
            lambda3=float(lambda3),
            lambda4=float(lambda4),
            inv_sv_eps=float(awnn_inv_sv_eps),
        )
        W_tensor = W_tensor + rho * (Y_tensor - H_tensor)
        info["awnn_weights"] = w_sv
        info["awnn_mean_sv"] = mean_sv

        # 2. InGLP incomplete kernel imputation guided by AWNN-denoised tensor
        guide_tensor = H_tensor if gsource == "H" else Y_tensor
        guide_consensus = np.tensordot(guide_tensor, alpha_matrix.reshape(-1), axes=([2], [0]))

        if any_k1_miss:
            if gmode == "consensus":
                L_drug_shared = _build_guide_laplacian(
                    guide_consensus,
                    dim=1,
                    p_nn=p_nn,
                    guide_kernel=guide_kernel,
                    gip_gamma=iter_gip_gamma,
                )
            for i in range(n_v1):
                if not np.any(k1_missing[i]):
                    continue
                if gmode == "consensus":
                    L_guide = L_drug_shared
                elif gmode == "view_weighted":
                    w_row = alpha_matrix[i, :] ** 2
                    w_norm = w_row / max(float(np.sum(w_row)), eps)
                    N_i = np.tensordot(
                        guide_tensor[:, :, i * n_v2 : (i + 1) * n_v2],
                        w_norm,
                        axes=([2], [0]),
                    )
                    L_guide = _build_guide_laplacian(
                        N_i,
                        dim=1,
                        p_nn=p_nn,
                        guide_kernel=guide_kernel,
                        gip_gamma=iter_gip_gamma,
                    )
                else:
                    raise ValueError(f"Unsupported InGLP guide_mode: {guide_mode}")

                k1_curr[i] = absent_kernel_imputation(
                    L_guide,
                    k1_list[i],
                    k1_missing[i],
                    alpha0=alpha0,
                    normalize=normalize_imputed,
                )
                L1_eigs[i] = eigh(build_normalized_laplacian(k1_curr[i], p_nn=p_nn)[0])

        if any_k2_miss:
            if gmode == "consensus":
                L_dis_shared = _build_guide_laplacian(
                    guide_consensus,
                    dim=2,
                    p_nn=p_nn,
                    guide_kernel=guide_kernel,
                    gip_gamma=iter_gip_gamma,
                )
            for j in range(n_v2):
                if not np.any(k2_missing[j]):
                    continue
                if gmode == "consensus":
                    L_guide = L_dis_shared
                elif gmode == "view_weighted":
                    w_col = alpha_matrix[:, j] ** 2
                    w_norm = w_col / max(float(np.sum(w_col)), eps)
                    N_j = np.tensordot(guide_tensor[:, :, j::n_v2], w_norm, axes=([2], [0]))
                    L_guide = _build_guide_laplacian(
                        N_j,
                        dim=2,
                        p_nn=p_nn,
                        guide_kernel=guide_kernel,
                        gip_gamma=iter_gip_gamma,
                    )
                else:
                    raise ValueError(f"Unsupported InGLP guide_mode: {guide_mode}")

                k2_curr[j] = absent_kernel_imputation(
                    L_guide,
                    k2_list[j],
                    k2_missing[j],
                    alpha0=alpha0,
                    normalize=normalize_imputed,
                )
                L2_eigs[j] = eigh(build_normalized_laplacian(k2_curr[j], p_nn=p_nn)[0])

        # 3. ADMM-coupled pairwise GLP update
        admm_rhs = H_tensor - W_tensor / max(rho, eps)
        Y_pred, alpha_matrix, loss_matrix, Y_tensor = _solve_pairwise_glp_from_eigs(
            L1_eigs,
            L2_eigs,
            Y,
            lambda1=lambda1,
            lambda2=lambda2,
            fusion=fusion,
            admm_rhs_tensor=admm_rhs,
            admm_rho=rho,
            eps=eps,
        )
        rho = min(rho * float(awnn_rho_mu), float(awnn_rho_max))

    return Y_pred, alpha_matrix, loss_matrix, k1_curr, k2_curr, info
