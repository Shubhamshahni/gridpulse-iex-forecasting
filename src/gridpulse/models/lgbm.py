import argparse
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import yaml

from gridpulse.models.lear import compute_dev_metrics


def pinball_loss(y_true: np.ndarray, y_pred: np.ndarray, q: float) -> float:
    """Compute average pinball (quantile) loss for quantile q in (0, 1)."""
    diff = y_true - y_pred
    return float(np.mean(np.maximum(q * diff, (q - 1.0) * diff)))


def _build_regressor(lgbm_cfg: dict, objective: str, alpha: float | None = None) -> lgb.LGBMRegressor:
    params: dict = {
        "objective": objective,
        "n_estimators": int(lgbm_cfg["n_estimators"]),
        "learning_rate": float(lgbm_cfg["learning_rate"]),
        "num_leaves": int(lgbm_cfg["num_leaves"]),
        "subsample_for_bin": int(lgbm_cfg["subsample_for_bin"]),
        "colsample_bytree": float(lgbm_cfg["colsample_bytree"]),
        "subsample": float(lgbm_cfg["subsample"]),
        "subsample_freq": int(lgbm_cfg["subsample_freq"]),
        "min_child_samples": int(lgbm_cfg["min_child_samples"]),
        "reg_alpha": float(lgbm_cfg["reg_alpha"]),
        "reg_lambda": float(lgbm_cfg["reg_lambda"]),
        "random_state": int(lgbm_cfg["random_state"]),
        "n_jobs": -1,
        "verbose": -1,
    }
    if alpha is not None:
        params["alpha"] = alpha
    return lgb.LGBMRegressor(**params)


def train_and_eval_lgbm(
    features_path: Path,
    models_cfg_path: Path,
    preds_out_path: Path,
) -> dict[str, float]:
    """Fit LightGBM point (L1) and quantile (q10, q50, q90) models on train and score on dev."""
    cfg = yaml.safe_load(models_cfg_path.read_text(encoding="utf-8"))
    feature_cols: list[str] = cfg["feature_cols"]
    target_col: str = cfg["target_col"]
    min_p = float(cfg["price_bounds"]["min_rs_mwh"])
    max_p = float(cfg["price_bounds"]["max_rs_mwh"])
    lgbm_cfg = cfg["lgbm"]

    df = pd.read_parquet(features_path)
    train_df = df[df["split"] == "train"].reset_index(drop=True)
    dev_df = df[df["split"] == "dev"].reset_index(drop=True)

    X_train = train_df[feature_cols]
    y_train = train_df[target_col].to_numpy()
    X_dev = dev_df[feature_cols]
    y_dev = dev_df[target_col].to_numpy()

    # 1. Point forecast (L1 / MAE objective)
    point_model = _build_regressor(lgbm_cfg, objective="regression_l1")
    point_model.fit(X_train, y_train)
    dev_point_pred = np.clip(point_model.predict(X_dev), min_p, max_p)

    # 2. Quantile forecasts (q10, q50, q90) with non-crossing sort
    q_preds: dict[float, np.ndarray] = {}
    for q in lgbm_cfg["quantiles"]:
        q_float = float(q)
        q_model = _build_regressor(lgbm_cfg, objective="quantile", alpha=q_float)
        q_model.fit(X_train, y_train)
        q_preds[q_float] = np.clip(q_model.predict(X_dev), min_p, max_p)

    sorted_q = np.sort(np.column_stack([q_preds[0.10], q_preds[0.50], q_preds[0.90]]), axis=1)
    q10_pred, q50_pred, q90_pred = sorted_q[:, 0], sorted_q[:, 1], sorted_q[:, 2]

    mase_denom = float(np.mean(np.abs(y_train - train_df["mcp_lag_96"].to_numpy())))
    metrics = compute_dev_metrics(
        y_true=y_dev,
        y_pred=dev_point_pred,
        mase_denom=mase_denom,
        prev_day_true=dev_df["mcp_lag_96"].to_numpy(),
    )

    coverage_80 = float(np.mean((y_dev >= q10_pred) & (y_dev <= q90_pred)))
    mean_width = float(np.mean(q90_pred - q10_pred))
    mean_pinball = float(
        np.mean(
            [
                pinball_loss(y_dev, q10_pred, 0.10),
                pinball_loss(y_dev, q50_pred, 0.50),
                pinball_loss(y_dev, q90_pred, 0.90),
            ]
        )
    )
    metrics["coverage_80_pct"] = round(100.0 * coverage_80, 2)
    metrics["mean_width_rs"] = round(mean_width, 2)
    metrics["mean_pinball"] = round(mean_pinball, 2)

    print(f"LightGBM Dev Metrics (n={len(dev_df):,}):")
    for k, v in metrics.items():
        print(f"  {k}: {v}")

    importances = pd.Series(point_model.feature_importances_, index=feature_cols).sort_values(
        ascending=False
    )
    print("\nTop 10 LightGBM split features:")
    for feat, count in importances.head(10).items():
        print(f"  {feat:24s}: {int(count):5d} splits")

    preds_out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df = dev_df[["timestamp_ist", "delivery_date", "block_id", target_col]].copy()
    out_df["lgbm_pred"] = dev_point_pred
    out_df["lgbm_q10"] = q10_pred
    out_df["lgbm_q50"] = q50_pred
    out_df["lgbm_q90"] = q90_pred
    out_df["interval_width"] = q90_pred - q10_pred
    out_df.to_parquet(preds_out_path, index=False)
    print(f"\nSaved Dev point & quantile predictions to {preds_out_path}")

    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate LightGBM point & quantile.")
    parser.add_argument("--features", type=Path, default=Path("data/processed/features.parquet"))
    parser.add_argument("--config", type=Path, default=Path("configs/models.yaml"))
    parser.add_argument("--out", type=Path, default=Path("reports/predictions/lgbm_dev.parquet"))
    args = parser.parse_args()
    train_and_eval_lgbm(
        features_path=args.features,
        models_cfg_path=args.config,
        preds_out_path=args.out,
    )


if __name__ == "__main__":
    main()