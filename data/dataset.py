"""Dataset loader, missing-view simulator, and 10-fold CV splitter for F, C, and LRSSL."""

from __future__ import annotations

import os
from dataclasses import dataclass
import numpy as np
import scipy.io as sio

from utils.kernels import normalize_kernel


@dataclass
class DDADataset:
    name: str
    y: np.ndarray                 # (n_drugs, n_diseases) binary float64
    k1_list: list[np.ndarray]     # list of (n_drugs, n_drugs) similarity matrices
    k2_list: list[np.ndarray]     # list of (n_diseases, n_diseases) similarity matrices
    k1_names: list[str]
    k2_names: list[str]
    drug_ids: list[str]
    disease_ids: list[str]
    k1_missing: list[np.ndarray]  # list of boolean masks (n_drugs,), True = missing entity
    k2_missing: list[np.ndarray]  # list of boolean masks (n_diseases,), True = missing entity


def _detect_missing_nodes(K_raw: np.ndarray) -> np.ndarray:
    """Detect natively missing entities (entire row is NaN) in a raw similarity matrix."""
    K_arr = np.asarray(K_raw, dtype=np.float64)
    return np.all(np.isnan(K_arr), axis=1)


def _fill_missing_kernel(K: np.ndarray, method: str = "zero") -> np.ndarray:
    """Fill NaN entries in an incomplete similarity matrix and enforce symmetry."""
    K = np.asarray(K, dtype=np.float64).copy()
    if method == "zero":
        K = np.nan_to_num(K, nan=0.0)
    elif method == "mean":
        valid_mean = float(np.nanmean(K)) if np.any(~np.isnan(K)) else 0.0
        K = np.nan_to_num(K, nan=valid_mean)
    else:
        raise ValueError(f"Unsupported nan_fill method: {method}")
    K = 0.5 * (K + K.T)
    np.fill_diagonal(K, 1.0)
    return K


def load_multiview_dataset(
    dataset_name: str,
    data_root: str = "datasets",
    nan_fill: str = "zero",
    normalize: bool = True,
) -> DDADataset:
    """Load `{data_root}/{dataset_name}/{dataset_name}_multiview.mat`.

    All three packaged datasets (F, C, LRSSL) share unified view names matching the paper:
      - Drug views (5):    ['SMILES', 'ATC', 'Targets', 'Pathways', 'SideEffects']
      - Disease views (4): ['MeSH', 'Targets', 'Pathways', 'Phenotypes']
    (Dynamic fold-wise association views 'Diseases' and 'Drugs' are appended during CV,
    forming 6 x 5 = 30 view pairs.)
    """
    ds = dataset_name.strip()
    mat_path = os.path.join(data_root, ds, f"{ds}_multiview.mat")
    if not os.path.exists(mat_path):
        raise FileNotFoundError(f"Dataset file not found: {mat_path}")

    raw = sio.loadmat(mat_path)
    y = np.asarray(raw["y"], dtype=np.float64)
    drug_ids = [str(x[0]).strip() for x in raw["drug_ids"].flatten()]
    disease_ids = [str(x[0]).strip() for x in raw["disease_ids"].flatten()]
    k1_names = [str(x[0]).strip() for x in raw["K1_view_names"].flatten()]
    k2_names = [str(x[0]).strip() for x in raw["K2_view_names"].flatten()]

    k1_tensor = np.asarray(raw["K1_list"], dtype=np.float64)
    k2_tensor = np.asarray(raw["K2_list"], dtype=np.float64)

    k1_list = []
    k1_missing = []
    for idx in range(k1_tensor.shape[2]):
        K_raw = k1_tensor[:, :, idx]
        k1_missing.append(_detect_missing_nodes(K_raw))
        K = _fill_missing_kernel(K_raw, method=nan_fill)
        if normalize:
            K = normalize_kernel(K)
        k1_list.append(K)

    k2_list = []
    k2_missing = []
    for idx in range(k2_tensor.shape[2]):
        K_raw = k2_tensor[:, :, idx]
        k2_missing.append(_detect_missing_nodes(K_raw))
        K = _fill_missing_kernel(K_raw, method=nan_fill)
        if normalize:
            K = normalize_kernel(K)
        k2_list.append(K)

    return DDADataset(
        name=ds,
        y=y,
        k1_list=k1_list,
        k2_list=k2_list,
        k1_names=k1_names,
        k2_names=k2_names,
        drug_ids=drug_ids,
        disease_ids=disease_ids,
        k1_missing=k1_missing,
        k2_missing=k2_missing,
    )


def _generate_domain_missing_masks(
    n_entities: int,
    native_missing_list: list[np.ndarray],
    missing_rate: float,
    rng: np.random.Generator,
) -> list[np.ndarray]:
    """Generate per-view boolean missing masks (True = missing) combining native + simulated missingness.

    Ensures every entity that is natively observed in at least one view remains observed
    in at least one view after random masking (preventing total disconnection).
    """
    n_views = len(native_missing_list)
    masks = [np.asarray(m, dtype=bool).copy() for m in native_missing_list]
    if missing_rate <= 0.0 or n_views == 0:
        return masks

    n_sim = int(np.floor(float(missing_rate) * n_entities))
    if n_sim <= 0:
        return masks

    for v in range(n_views):
        sim_idx = rng.choice(n_entities, size=n_sim, replace=False)
        masks[v][sim_idx] = True

    native_obs_mat = np.stack([~np.asarray(m, dtype=bool) for m in native_missing_list], axis=0)
    curr_obs_mat = np.stack([~m for m in masks], axis=0)

    has_native = np.any(native_obs_mat, axis=0)
    all_masked = ~np.any(curr_obs_mat, axis=0)
    need_restore = np.where(has_native & all_masked)[0]
    for ent in need_restore:
        valid_views = np.where(native_obs_mat[:, ent])[0]
        chosen_v = int(rng.choice(valid_views))
        masks[chosen_v][ent] = False

    return masks


def apply_missing_masks(
    k_list: list[np.ndarray],
    missing_masks: list[np.ndarray],
    fill: str = "zero",
) -> list[np.ndarray]:
    """Mask rows and columns of missing entities in each kernel matrix (diagonal kept at 1.0)."""
    masked_list = []
    for K, m_mask in zip(k_list, missing_masks):
        K_m = np.asarray(K, dtype=np.float64).copy()
        if np.any(m_mask):
            obs = ~m_mask
            if fill == "zero":
                fill_val = 0.0
            elif fill == "mean":
                fill_val = float(np.mean(K_m[np.ix_(obs, obs)])) if np.any(obs) else 0.0
            else:
                raise ValueError(f"Unsupported fill mode: {fill}")
            K_m[m_mask, :] = fill_val
            K_m[:, m_mask] = fill_val
            K_m = 0.5 * (K_m + K_m.T)
            np.fill_diagonal(K_m, 1.0)
        masked_list.append(K_m)
    return masked_list


def generate_missing_views(
    dataset: DDADataset,
    missing_rate: float,
    seed: int = 2025,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Generate drug and disease per-view missing boolean masks for a given missing rate."""
    rng = np.random.default_rng(seed)
    n_drugs, n_dis = dataset.y.shape
    k1_masks = _generate_domain_missing_masks(n_drugs, dataset.k1_missing, missing_rate, rng)
    k2_masks = _generate_domain_missing_masks(n_dis, dataset.k2_missing, missing_rate, rng)
    return k1_masks, k2_masks


def build_cv_folds(
    y: np.ndarray,
    n_folds: int = 10,
    seed: int = 2024,
    cv_type: str = "CV1",
) -> np.ndarray:
    """Build stratified entry-level k-fold assignment matrix (values in 0..n_folds-1).

    In CV1 (transductive drug-disease pair level, matching the paper):
      - All positive entries (y == 1) are stratified evenly across n_folds.
      - All negative/unobserved entries (y == 0) are stratified evenly across n_folds.
    """
    if cv_type.upper() != "CV1":
        raise ValueError(f"Currently only CV1 is supported, got {cv_type}")

    rng = np.random.default_rng(seed)
    n, m = y.shape
    fold_ids = np.zeros(n * m, dtype=np.int32)
    y_flat = y.ravel()

    pos_idx = np.where(y_flat > 0)[0]
    neg_idx = np.where(y_flat == 0)[0]

    rng.shuffle(pos_idx)
    rng.shuffle(neg_idx)

    for k, idx_chunk in enumerate(np.array_split(pos_idx, n_folds)):
        fold_ids[idx_chunk] = k
    for k, idx_chunk in enumerate(np.array_split(neg_idx, n_folds)):
        fold_ids[idx_chunk] = k

    return fold_ids.reshape(n, m)
