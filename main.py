"""Main 10-fold CV entry point for IMGL-AWNN (InGLP + AWNN)."""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import yaml

from data import (
    apply_missing_masks,
    build_cv_folds,
    generate_missing_views,
    load_multiview_dataset,
)
from models import imgl_awnn_predict
from utils import compute_association_kernel, evaluate_predictions, setup_logger, wknkn


def _compute_kernel_cosine_sim(
    k_true_list: list[np.ndarray],
    k_imp_list: list[np.ndarray],
    native_missing_list: list[np.ndarray],
) -> list[float]:
    """Cosine similarity between ground-truth natively-observed sub-kernels and imputed kernels."""
    sims = []
    for K_true, K_imp, nat_miss in zip(k_true_list, k_imp_list, native_missing_list):
        obs = ~np.asarray(nat_miss, dtype=bool)
        if not np.any(obs):
            sims.append(float("nan"))
            continue
        A = K_true[np.ix_(obs, obs)]
        B = K_imp[np.ix_(obs, obs)]
        denom = float(np.linalg.norm(A, "fro") * np.linalg.norm(B, "fro"))
        sims.append(float(np.sum(A * B) / denom) if denom > 0.0 else 0.0)
    return sims


def load_config(config_path: str) -> dict:
    with open(config_path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def run_experiment(cfg: dict, project_root: Path, save_outputs: bool = True) -> dict:
    ds_cfg = cfg["dataset"]
    cv_cfg = cfg["cv"]
    ak_cfg = cfg["association_kernel"]
    wk_cfg = cfg["wknkn"]
    sp_cfg = cfg["sparsify"]
    glp_cfg = cfg["glp"]
    miss_cfg = cfg.get("missing", {})
    inglp_cfg = cfg.get("inglp", {})
    awnn_cfg = cfg.get("awnn", {})
    out_cfg = cfg["output"]

    results_dir = project_root / out_cfg["results_dir"]
    logs_dir = project_root / out_cfg["logs_dir"]
    ckpt_dir = project_root / out_cfg["checkpoints_dir"]
    results_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    ds_name = ds_cfg["name"]
    missing_rate = float(miss_cfg.get("rate", 0.0))
    missing_seed = int(miss_cfg.get("seed", 2025))

    logger, log_path = setup_logger(str(logs_dir), name=f"imgl_awnn_{ds_name}_m{int(round(missing_rate * 100))}")
    logger.info(
        "Starting 10-fold CV | IMGL-AWNN | dataset=%s | missing_rate=%.2f",
        ds_name,
        missing_rate,
    )

    # 1. Load dataset (preserving native missing entity masks)
    data_root_path = Path(ds_cfg["data_root"])
    if not data_root_path.is_absolute():
        data_root_path = project_root / data_root_path
    dataset = load_multiview_dataset(
        dataset_name=ds_name,
        data_root=str(data_root_path),
        nan_fill=ds_cfg.get("nan_fill", "zero"),
        normalize=ak_cfg.get("normalize", True),
    )
    y = dataset.y
    n_drugs, n_dis = y.shape
    logger.info(
        "Loaded %s: %d drugs x %d diseases, %d positives | drug_views=%s | disease_views=%s",
        ds_name,
        n_drugs,
        n_dis,
        int((y > 0).sum()),
        dataset.k1_names,
        dataset.k2_names,
    )

    # 2. Apply simulated random missingness on biological views (combined with native missingness)
    k1_masks, k2_masks = generate_missing_views(dataset, missing_rate=missing_rate, seed=missing_seed)
    k1_bio_masked = apply_missing_masks(dataset.k1_list, k1_masks, fill=ds_cfg.get("nan_fill", "zero"))
    k2_bio_masked = apply_missing_masks(dataset.k2_list, k2_masks, fill=ds_cfg.get("nan_fill", "zero"))
    logger.info(
        "Effective missing counts | drug_views=%s | disease_views=%s",
        {name: int(m.sum()) for name, m in zip(dataset.k1_names, k1_masks)},
        {name: int(m.sum()) for name, m in zip(dataset.k2_names, k2_masks)},
    )

    # 3. 10-fold stratified CV1 split
    n_folds = int(cv_cfg["n_folds"])
    seed = int(cv_cfg["seed"])
    fold_matrix = build_cv_folds(y, n_folds=n_folds, seed=seed, cv_type=cv_cfg.get("cv_type", "CV1"))

    oof_preds = np.zeros_like(y, dtype=np.float64)
    fold_records = []
    alpha_accum = np.zeros((len(dataset.k1_list) + 1, len(dataset.k2_list) + 1), dtype=np.float64)
    k1_cos_accum = np.zeros(len(dataset.k1_list), dtype=np.float64)
    k2_cos_accum = np.zeros(len(dataset.k2_list), dtype=np.float64)
    t_start = time.perf_counter()

    k1_all_masks = list(k1_masks) + [np.zeros(n_drugs, dtype=bool)]
    k2_all_masks = list(k2_masks) + [np.zeros(n_dis, dtype=bool)]

    for fold in range(n_folds):
        t_fold = time.perf_counter()
        test_mask = fold_matrix == fold
        y_train = y.copy()
        y_train[test_mask] = 0.0

        # Fold-wise association kernels strictly on masked y_train
        rng = np.random.default_rng(seed + fold + 1)
        k1_assoc, k2_assoc = compute_association_kernel(
            y_train,
            kernel_type=ak_cfg.get("type", "cosine"),
            cosine_mu=float(ak_cfg.get("cosine_mu", 0.0)),
            cosine_gamma=float(ak_cfg.get("cosine_gamma", 0.0)),
            gip_gamma=float(ak_cfg.get("gip_gamma", 0.5)),
            normalize=bool(ak_cfg.get("normalize", True)),
            rng=rng,
        )

        k1_all_masked = list(k1_bio_masked) + [k1_assoc]
        k2_all_masked = list(k2_bio_masked) + [k2_assoc]

        # WKNKN sparse label smoothing
        if wk_cfg.get("enabled", True):
            wk_mode = str(wk_cfg.get("use_kernel", "mean_all")).lower().strip()
            if wk_mode == "association":
                w_drug, w_dis = k1_assoc, k2_assoc
            elif wk_mode == "mean_all":
                w_drug = np.mean(k1_all_masked, axis=0)
                w_dis = np.mean(k2_all_masked, axis=0)
            else:
                raise ValueError(f"Unsupported wknkn.use_kernel: {wk_mode}")
            y_input = wknkn(
                y_train,
                w_drug,
                w_dis,
                k_nn=int(wk_cfg.get("k_nn", 10)),
                eta=float(wk_cfg.get("eta", 0.7)),
            )
        else:
            y_input = y_train

        # Solve IMGL-AWNN (InGLP + AWNN)
        y_pred_fold, alpha_fold, _, k1_final, k2_final, _ = imgl_awnn_predict(
            k1_all_masked,
            k2_all_masked,
            k1_all_masks,
            k2_all_masks,
            y_input,
            lambda1=float(glp_cfg["lambda1"]),
            lambda2=float(glp_cfg["lambda2"]),
            p_nn=int(sp_cfg["p_nearest_neighbor"]),
            fusion=str(glp_cfg.get("fusion", "alpha_weighted")),
            n_iters=int(inglp_cfg.get("n_iters", 2)),
            alpha0=float(inglp_cfg.get("alpha0", 1e-3)),
            guide_kernel=str(inglp_cfg.get("guide_kernel", "gip")),
            iter_gip_gamma=float(inglp_cfg.get("iter_gip_gamma", 4.0)),
            guide_mode=str(inglp_cfg.get("guide_mode", "view_weighted")),
            normalize_imputed=bool(inglp_cfg.get("normalize_imputed", False)),
            lambda3=float(awnn_cfg.get("lambda3", 5.0)),
            lambda4=float(awnn_cfg.get("lambda4", 1.0)),
            awnn_rho=float(awnn_cfg.get("rho", 2.0)),
            awnn_rho_mu=float(awnn_cfg.get("rho_mu", 1.5)),
            awnn_rho_max=float(awnn_cfg.get("rho_max", 1e4)),
            awnn_mode=int(awnn_cfg.get("mode", 3)),
            awnn_weight_mode=str(awnn_cfg.get("weight_mode", "simplex_qp")),
            awnn_inv_sv_eps=float(awnn_cfg.get("inv_sv_eps", 1e-6)),
            awnn_guide_source=str(awnn_cfg.get("guide_source", "H")),
        )

        alpha_accum += alpha_fold
        k1_cos_accum += np.asarray(
            _compute_kernel_cosine_sim(dataset.k1_list, k1_final[: len(dataset.k1_list)], dataset.k1_missing)
        )
        k2_cos_accum += np.asarray(
            _compute_kernel_cosine_sim(dataset.k2_list, k2_final[: len(dataset.k2_list)], dataset.k2_missing)
        )

        oof_preds[test_mask] = y_pred_fold[test_mask]
        metrics = evaluate_predictions(y[test_mask], y_pred_fold[test_mask])
        elapsed = time.perf_counter() - t_fold

        rec = {
            "fold": fold + 1,
            "auc": metrics["auc"],
            "aupr": metrics["aupr"],
            "ap": metrics["ap"],
            "elapsed_sec": elapsed,
        }
        fold_records.append(rec)
        logger.info(
            "Fold %2d/%d | AUC=%.4f | AUPR=%.4f | AP=%.4f | time=%.2fs",
            fold + 1,
            n_folds,
            metrics["auc"],
            metrics["aupr"],
            metrics["ap"],
            elapsed,
        )

    total_time = time.perf_counter() - t_start
    mean_auc = float(np.mean([r["auc"] for r in fold_records]))
    std_auc = float(np.std([r["auc"] for r in fold_records]))
    mean_aupr = float(np.mean([r["aupr"] for r in fold_records]))
    std_aupr = float(np.std([r["aupr"] for r in fold_records]))
    global_metrics = evaluate_predictions(y, oof_preds)

    mean_alpha = alpha_accum / float(n_folds)
    k1_mean_cos = k1_cos_accum / float(n_folds)
    k2_mean_cos = k2_cos_accum / float(n_folds)
    k1_all_names = list(dataset.k1_names) + ["Diseases"]
    k2_all_names = list(dataset.k2_names) + ["Drugs"]

    summary = {
        "method": "imgl_awnn",
        "dataset": ds_name,
        "missing_rate": missing_rate,
        "missing_seed": missing_seed,
        "n_drugs": n_drugs,
        "n_diseases": n_dis,
        "drug_view_names": k1_all_names,
        "disease_view_names": k2_all_names,
        "n_folds": n_folds,
        "mean_auc": mean_auc,
        "std_auc": std_auc,
        "mean_aupr": mean_aupr,
        "std_aupr": std_aupr,
        "global_oof_auc": global_metrics["auc"],
        "global_oof_aupr": global_metrics["aupr"],
        "mean_drug_kernel_cosine": float(np.nanmean(k1_mean_cos)),
        "mean_disease_kernel_cosine": float(np.nanmean(k2_mean_cos)),
        "drug_kernel_cosine_per_view": dict(zip(dataset.k1_names, [round(float(x), 4) for x in k1_mean_cos])),
        "disease_kernel_cosine_per_view": dict(zip(dataset.k2_names, [round(float(x), 4) for x in k2_mean_cos])),
        "mean_alpha_drug_marginals": dict(zip(k1_all_names, [round(float(x), 4) for x in mean_alpha.sum(axis=1)])),
        "mean_alpha_disease_marginals": dict(zip(k2_all_names, [round(float(x), 4) for x in mean_alpha.sum(axis=0)])),
        "total_time_sec": total_time,
        "log_path": log_path,
        "folds": fold_records,
    }

    logger.info(
        "SUMMARY [IMGL-AWNN|%s|miss=%.0f%%] | Mean AUC=%.4f +/- %.4f | Mean AUPR=%.4f +/- %.4f | DrugCos=%.4f | DisCos=%.4f | Total=%.2fs",
        ds_name,
        missing_rate * 100.0,
        mean_auc,
        std_auc,
        mean_aupr,
        std_aupr,
        summary["mean_drug_kernel_cosine"],
        summary["mean_disease_kernel_cosine"],
        total_time,
    )
    logger.info("Mean alpha (drug marginals): %s", summary["mean_alpha_drug_marginals"])
    logger.info("Mean alpha (disease marginals): %s", summary["mean_alpha_disease_marginals"])

    if save_outputs:
        suffix = f"_m{int(round(missing_rate * 100))}"
        alpha_csv_path = results_dir / f"{ds_name}{suffix}_mean_alpha.csv"
        with open(alpha_csv_path, "w", newline="", encoding="utf-8-sig") as fh:
            w = csv.writer(fh)
            w.writerow(["drug_view \\ disease_view"] + k2_all_names)
            for i, dname in enumerate(k1_all_names):
                w.writerow([dname] + [f"{mean_alpha[i, j]:.6f}" for j in range(len(k2_all_names))])

        csv_path = results_dir / f"{ds_name}{suffix}_10fold_metrics.csv"
        with open(csv_path, "w", newline="", encoding="utf-8-sig") as fh:
            w = csv.DictWriter(fh, fieldnames=["fold", "auc", "aupr", "ap", "elapsed_sec"])
            w.writeheader()
            w.writerows(fold_records)

        json_path = results_dir / f"{ds_name}{suffix}_summary.json"
        with open(json_path, "w", encoding="utf-8") as fh:
            json.dump(summary, fh, indent=2, ensure_ascii=False)

        if out_cfg.get("save_predictions", True):
            np.savez_compressed(
                ckpt_dir / f"{ds_name}{suffix}_oof_predictions.npz",
                y_true=y,
                y_pred=oof_preds,
                fold_matrix=fold_matrix,
            )

    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="IMGL-AWNN 10-fold CV for Drug-Disease Association Prediction")
    parser.add_argument("--config", type=str, default="configs/default.yaml", help="Path to YAML config file")
    parser.add_argument("--dataset", type=str, default=None, help="Dataset name (F, C, LRSSL)")
    parser.add_argument("--missing-rate", type=float, default=None, help="Additional random missing rate (0.0-0.5)")
    parser.add_argument("--missing-seed", type=int, default=None, help="Random seed for missing mask generation")
    parser.add_argument("--lambda1", type=float, default=None, help="Override GLP lambda1")
    parser.add_argument("--lambda2", type=float, default=None, help="Override GLP lambda2")
    parser.add_argument("--lambda3", type=float, default=None, help="Override AWNN lambda3")
    parser.add_argument("--lambda4", type=float, default=None, help="Override AWNN lambda4")
    parser.add_argument("--p-nn", type=int, default=None, help="Override sparsification p_nearest_neighbor")
    parser.add_argument("--n-iters", type=int, default=None, help="Override alternating ADMM iterations")
    return parser.parse_args()


def main() -> None:
    project_root = Path(__file__).resolve().parent
    args = parse_args()
    cfg_path = Path(args.config)
    if not cfg_path.is_absolute():
        cfg_path = project_root / cfg_path
    cfg = load_config(str(cfg_path))

    if args.dataset is not None:
        cfg["dataset"]["name"] = args.dataset
    if args.missing_rate is not None:
        cfg.setdefault("missing", {})["rate"] = args.missing_rate
    if args.missing_seed is not None:
        cfg.setdefault("missing", {})["seed"] = args.missing_seed
    if args.lambda1 is not None:
        cfg["glp"]["lambda1"] = args.lambda1
    if args.lambda2 is not None:
        cfg["glp"]["lambda2"] = args.lambda2
    if args.lambda3 is not None:
        cfg.setdefault("awnn", {})["lambda3"] = args.lambda3
    if args.lambda4 is not None:
        cfg.setdefault("awnn", {})["lambda4"] = args.lambda4
    if args.p_nn is not None:
        cfg["sparsify"]["p_nearest_neighbor"] = args.p_nn
    if args.n_iters is not None:
        cfg.setdefault("inglp", {})["n_iters"] = args.n_iters

    run_experiment(cfg, project_root)


if __name__ == "__main__":
    main()
