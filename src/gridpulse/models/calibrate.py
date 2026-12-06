import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from gridpulse.models.lear import compute_dev_metrics


def fit_simplex_l1_weights(
    y_true: np.ndarray,
    preds_matrix: np.ndarray,
    step: float = 0.02,
) -> np.ndarray:
    """Find non-negative weights summing to 1 that minimize MAE across 3 models."""
    grid = np.round(np.arange(0.0, 1.0 + step / 2.0, step), 6)
    best_mae = float("inf")
    best_w = np.array([1.0, 0.0, 0.0], dtype=np.float64)

    for w0 in grid:
        for w1 in grid:
            w2 = round(1.0 - float(w0) - float(w1), 6)
            if w2 < -1e-9:
                continue
            w2 = max(0.0, w2)
            w = np.array([w0, w1, w2], dtype=np.float64)
            blend = preds_matrix @ w
            mae = float(np.mean(np.abs(blend - y_true)))
            if mae < best_mae:
                best_mae = mae
                best_w = w

    return np.round(best_w, 4)


def fit_cqr_margin(
    y_true: np.ndarray,
    q_low: np.ndarray,
    q_high: np.ndarray,
    target_coverage: float = 0.80,
) -> float:
    """Compute Split-Conformalized Quantile Regression (CQR) symmetric margin."""
    scores = np.maximum(q_low - y_true, y_true - q_high)
    n = len(scores)
    quant_level = min(1.0, float(np.ceil((n + 1) * target_coverage) / n))
    return float(np.quantile(scores, quant_level, method="higher"))


def apply_cqr_intervals(
    q_low: np.ndarray,
    q_high: np.ndarray,
    margin: float,
    min_p: float = 0.0,
    max_p: float = 10000.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Expand raw quantile intervals by CQR margin and clip to CERC price bounds."""
    cal_low = np.clip(q_low - margin, min_p, max_p)
    cal_high = np.clip(q_high + margin, min_p, max_p)
    cal_high = np.maximum(cal_low, cal_high)
    return cal_low, cal_high


def winkler_score(
    y_true: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    alpha: float = 0.20,
) -> float:
    """Compute mean Winkler interval score (lower is better)."""
    width = upper - lower
    below = np.maximum(0.0, lower - y_true)
    above = np.maximum(0.0, y_true - upper)
    penalty = (2.0 / alpha) * (below + above)
    return float(np.mean(width + penalty))


def run_dev_calibration(
    lear_path: Path,
    lgbm_path: Path,
    tsfm_path: Path,
    features_path: Path,
    models_cfg_path: Path,
    params_out_path: Path,
    preds_out_path: Path,
) -> dict:
    """Learn ensemble weights & CQR margin on Dev-Cal and validate on Dev-Val."""
    cfg = yaml.safe_load(models_cfg_path.read_text(encoding="utf-8"))
    ec_cfg = cfg["ensemble_conformal"]
    cal_end = pd.Timestamp(str(ec_cfg["cal_end_date"]))
    target_cov = float(ec_cfg["target_coverage"])
    weight_step = float(ec_cfg["weight_step"])
    min_p = float(cfg["price_bounds"]["min_rs_mwh"])
    max_p = float(cfg["price_bounds"]["max_rs_mwh"])

    keys = ["timestamp_ist", "delivery_date", "block_id", "mcp_rs_mwh"]
    lear_df = pd.read_parquet(lear_path)
    lgbm_df = pd.read_parquet(lgbm_path)
    tsfm_df = pd.read_parquet(tsfm_path)

    merged = (
        lgbm_df.merge(lear_df[keys + ["lear_pred"]], on=keys, how="inner")
        .merge(tsfm_df[keys + ["tsfm_pred", "tsfm_q10", "tsfm_q90"]], on=keys, how="inner")
        .sort_values("timestamp_ist")
        .reset_index(drop=True)
    )
    if len(merged) != len(lgbm_df):
        raise ValueError(f"Alignment mismatch: merged {len(merged)} vs lgbm {len(lgbm_df)}")

    feat_df = pd.read_parquet(features_path, columns=["timestamp_ist", "split", "mcp_lag_96"])
    merged = merged.merge(feat_df[["timestamp_ist", "mcp_lag_96"]], on="timestamp_ist", how="inner")

    train_only = pd.read_parquet(features_path, columns=["split", "mcp_rs_mwh", "mcp_lag_96"])
    train_only = train_only[train_only["split"] == "train"]
    mase_denom = float(np.mean(np.abs(train_only["mcp_rs_mwh"] - train_only["mcp_lag_96"])))

    deliv_dates = pd.to_datetime(merged["delivery_date"]).dt.tz_localize(None).dt.normalize()
    cal_mask = deliv_dates <= cal_end
    val_mask = ~cal_mask

    cal_df = merged.loc[cal_mask].reset_index(drop=True)
    merged.loc[val_mask].reset_index(drop=True)

    # 1. Fit simplex ensemble weights on Dev-Cal
    cal_matrix = cal_df[["lgbm_pred", "lear_pred", "tsfm_pred"]].to_numpy()
    weights = fit_simplex_l1_weights(
        y_true=cal_df["mcp_rs_mwh"].to_numpy(),
        preds_matrix=cal_matrix,
        step=weight_step,
    )

    # 2. Fit CQR margin on Dev-Cal using LightGBM q10/q90
    cqr_margin = fit_cqr_margin(
        y_true=cal_df["mcp_rs_mwh"].to_numpy(),
        q_low=cal_df["lgbm_q10"].to_numpy(),
        q_high=cal_df["lgbm_q90"].to_numpy(),
        target_coverage=target_cov,
    )

    # Apply to full Dev set
    full_matrix = merged[["lgbm_pred", "lear_pred", "tsfm_pred"]].to_numpy()
    merged["ensemble_pred"] = np.clip(full_matrix @ weights, min_p, max_p)
    cqr_q10, cqr_q90 = apply_cqr_intervals(
        q_low=merged["lgbm_q10"].to_numpy(),
        q_high=merged["lgbm_q90"].to_numpy(),
        margin=cqr_margin,
        min_p=min_p,
        max_p=max_p,
    )
    merged["cqr_q10"] = cqr_q10
    merged["cqr_q90"] = cqr_q90
    merged["cqr_width"] = cqr_q90 - cqr_q10
    merged["dev_fold"] = np.where(cal_mask, "dev_cal", "dev_val")

    # Evaluate on unseen Dev-Val fold
    val_out = merged.loc[val_mask].reset_index(drop=True)
    y_val = val_out["mcp_rs_mwh"].to_numpy()
    y_ref_val = val_out["mcp_lag_96"].to_numpy()

    model_scores = {}
    for name, col in [
        ("LEAR", "lear_pred"),
        ("Chronos-Bolt", "tsfm_pred"),
        ("LightGBM", "lgbm_pred"),
        ("Ensemble", "ensemble_pred"),
    ]:
        model_scores[name] = compute_dev_metrics(
            y_true=y_val,
            y_pred=val_out[col].to_numpy(),
            mase_denom=mase_denom,
            prev_day_true=y_ref_val,
        )

    raw_cov = 100.0 * float(
        np.mean((y_val >= val_out["lgbm_q10"]) & (y_val <= val_out["lgbm_q90"]))
    )
    raw_width = float(np.mean(val_out["lgbm_q90"] - val_out["lgbm_q10"]))
    raw_winkler = winkler_score(
        y_val, val_out["lgbm_q10"].to_numpy(), val_out["lgbm_q90"].to_numpy(), alpha=1.0 - target_cov
    )

    cal_cov = 100.0 * float(
        np.mean((y_val >= val_out["cqr_q10"]) & (y_val <= val_out["cqr_q90"]))
    )
    cal_width = float(np.mean(val_out["cqr_width"]))
    cal_winkler = winkler_score(
        y_val, val_out["cqr_q10"].to_numpy(), val_out["cqr_q90"].to_numpy(), alpha=1.0 - target_cov
    )

    print(
        f"Learned Dev-Cal Ensemble Weights (n={len(cal_df):,}): "
        f"LightGBM={weights[0]:.2f}, LEAR={weights[1]:.2f}, Chronos={weights[2]:.2f}"
    )
    print(f"Learned Dev-Cal CQR Margin (80% target): +{cqr_margin:.2f} Rs/MWh on each side\n")

    print(f"Out-of-Sample Dev-Val Point Comparison (n={len(val_out):,} blocks, Oct 2025-Jun 2026):")
    for name, m in model_scores.items():
        print(
            f"  {name:14s} -> MAE: {m['mae']:6.2f} | RMSE: {m['rmse']:7.2f} | "
            f"MASE: {m['mase']:.4f} | DirAcc: {m['dir_acc_pct']:.2f}%"
        )

    print("\nOut-of-Sample Dev-Val 80% Uncertainty Calibration:")
    print(
        f"  Raw LightGBM Quantiles -> Coverage: {raw_cov:5.2f}% | "
        f"Width: {raw_width:7.2f} Rs/MWh | Winkler: {raw_winkler:7.2f}"
    )
    print(
        f"  CQR Calibrated [q10,q90] -> Coverage: {cal_cov:5.2f}% | "
        f"Width: {cal_width:7.2f} Rs/MWh | Winkler: {cal_winkler:7.2f}"
    )

    params_payload = {
        "cal_end_date": str(cal_end.date()),
        "target_coverage": target_cov,
        "weights": {
            "lgbm": float(weights[0]),
            "lear": float(weights[1]),
            "tsfm": float(weights[2]),
        },
        "cqr_margin_rs_mwh": round(cqr_margin, 4),
        "dev_val_metrics": model_scores,
        "dev_val_intervals": {
            "raw_coverage_pct": round(raw_cov, 2),
            "raw_width_rs": round(raw_width, 2),
            "raw_winkler": round(raw_winkler, 2),
            "cqr_coverage_pct": round(cal_cov, 2),
            "cqr_width_rs": round(cal_width, 2),
            "cqr_winkler": round(cal_winkler, 2),
        },
    }

    params_out_path.parent.mkdir(parents=True, exist_ok=True)
    params_out_path.write_text(json.dumps(params_payload, indent=2), encoding="utf-8")
    preds_out_path.parent.mkdir(parents=True, exist_ok=True)
    merged.to_parquet(preds_out_path, index=False)
    print(f"\nSaved calibration params to {params_out_path}")
    print(f"Saved calibrated Dev predictions to {preds_out_path}")

    return params_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Calibrate ensemble weights & CQR intervals.")
    parser.add_argument("--lear", type=Path, default=Path("reports/predictions/lear_dev.parquet"))
    parser.add_argument("--lgbm", type=Path, default=Path("reports/predictions/lgbm_dev.parquet"))
    parser.add_argument("--tsfm", type=Path, default=Path("reports/predictions/chronos_dev.parquet"))
    parser.add_argument("--features", type=Path, default=Path("data/processed/features.parquet"))
    parser.add_argument("--config", type=Path, default=Path("configs/models.yaml"))
    parser.add_argument(
        "--params-out", type=Path, default=Path("reports/calibration_params.json")
    )
    parser.add_argument(
        "--preds-out", type=Path, default=Path("reports/predictions/calibrated_dev.parquet")
    )
    args = parser.parse_args()
    run_dev_calibration(
        lear_path=args.lear,
        lgbm_path=args.lgbm,
        tsfm_path=args.tsfm,
        features_path=args.features,
        models_cfg_path=args.config,
        params_out_path=args.params_out,
        preds_out_path=args.preds_out,
    )


if __name__ == "__main__":
    main()