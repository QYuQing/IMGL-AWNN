"""Run IMGL-AWNN across 0%-50% (step 10%) random missing rates on F, C, or LRSSL."""

from __future__ import annotations

import argparse
import copy
import csv
import json
from pathlib import Path

from main import load_config, run_experiment


def main() -> None:
    parser = argparse.ArgumentParser(description="IMGL-AWNN 0%-50% missing-rate benchmark")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--dataset", type=str, default="F", help="Dataset name (F, C, LRSSL)")
    parser.add_argument("--rates", type=float, nargs="+", default=[0.0, 0.1, 0.2, 0.3, 0.4, 0.5])
    parser.add_argument("--missing-seed", type=int, default=2025)
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent
    cfg_path = Path(args.config)
    if not cfg_path.is_absolute():
        cfg_path = project_root / cfg_path
    base_cfg = load_config(str(cfg_path))
    base_cfg["dataset"]["name"] = args.dataset
    base_cfg.setdefault("missing", {})["seed"] = args.missing_seed

    rows = []
    full_records = []

    for rate in args.rates:
        cfg = copy.deepcopy(base_cfg)
        cfg["missing"]["rate"] = float(rate)
        res = run_experiment(cfg, project_root, save_outputs=False)

        rows.append(
            {
                "missing_rate_pct": int(round(rate * 100)),
                "auc": res["mean_auc"],
                "auc_std": res["std_auc"],
                "aupr": res["mean_aupr"],
                "aupr_std": res["std_aupr"],
                "drug_cos": res["mean_drug_kernel_cosine"],
                "dis_cos": res["mean_disease_kernel_cosine"],
                "time_sec": res["total_time_sec"],
            }
        )
        full_records.append({"rate": rate, "result": res})

    results_dir = project_root / base_cfg["output"]["results_dir"]
    results_dir.mkdir(parents=True, exist_ok=True)
    csv_path = results_dir / f"{args.dataset}_benchmark_0_50.csv"
    json_path = results_dir / f"{args.dataset}_benchmark_0_50.json"

    with open(csv_path, "w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(full_records, fh, indent=2, ensure_ascii=False)

    print(f"\n=== IMGL-AWNN Missing-Rate Benchmark (Dataset: {args.dataset}) ===")
    header = f"{'Miss%':>5} | {'AUC':>15} | {'AUPR':>15} | {'DrugCos':>8} | {'DisCos':>8} | {'Time(s)':>7}"
    print(header)
    print("-" * len(header))
    for r in rows:
        print(
            f"{r['missing_rate_pct']:>4d}% | "
            f"{r['auc']:.4f}+/-{r['auc_std']:.4f} | "
            f"{r['aupr']:.4f}+/-{r['aupr_std']:.4f} | "
            f"{r['drug_cos']:>8.4f} | {r['dis_cos']:>8.4f} | {r['time_sec']:>7.1f}"
        )
    print(f"\nSaved CSV:  {csv_path}")
    print(f"Saved JSON: {json_path}")


if __name__ == "__main__":
    main()
