import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.linear_model import Lasso
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def compute_dev_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    mase_denom: float,
    deadband_rs: float = 100.0,
    prev_day_true: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute core point-forecast metrics on the Dev evaluation window."""
    err = y_pred - y_true
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err**2)))
    mase = mae / max(mase_denom, 1e-6)
    smape = float(
        100.0 * np.mean(2.0 * np.abs(err) / np.maximum(np.abs(y_true) + np.abs(y_pred), 1e-6))
    )

    metrics: dict[str, float] = {
        "mae": round(mae, 2),
        "rmse": round(rmse, 2),
        "mase": round(mase, 4),
        "smape_pct": round(smape, 2),
    }

    if prev_day_true is not None:
        actual_move = y_true - prev_day_true
        pred_move = y_pred - prev_day_true
        active = np.abs(actual_move) > deadband_rs
        if np.any(active):
            dir_acc = float(np.mean(np.sign(actual_move[active]) == np.sign(pred_move[active])))
            metrics["dir_acc_pct"] = round(100.0 * dir_acc, 2)

    return metrics


def train_and_eval_lear(
    features_path: Path,
    models_cfg_path: Path,
    preds_out_path: Path,
) -> tuple[Pipeline, dict[str, float]]:
    """Fit LEAR (StandardScaler + Lasso) on train split and score on dev split."""
    cfg = yaml.safe_load(models_cfg_path.read_text(encoding="utf-8"))
    feature_cols: list[str] = cfg["feature_cols"]
    target_col: str = cfg["target_col"]
    min_p = float(cfg["price_bounds"]["min_rs_mwh"])
    max_p = float(cfg["price_bounds"]["max_rs_mwh"])
    lear_cfg = cfg["lear"]

    df = pd.read_parquet(features_path)
    train_df = df[df["split"] == "train"].reset_index(drop=True)
    dev_df = df[df["split"] == "dev"].reset_index(drop=True)

    X_train = train_df[feature_cols]
    y_train = train_df[target_col].to_numpy()
    X_dev = dev_df[feature_cols]
    y_dev = dev_df[target_col].to_numpy()

    model = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "lasso",
                Lasso(
                    alpha=float(lear_cfg["alpha"]),
                    max_iter=int(lear_cfg["max_iter"]),
                    random_state=int(lear_cfg["random_state"]),
                ),
            ),
        ]
    )
    model.fit(X_train, y_train)

    raw_dev_pred = model.predict(X_dev)
    dev_pred = np.clip(raw_dev_pred, min_p, max_p)

    # In-sample 1-day seasonal naive MAE for MASE scaling
    mase_denom = float(np.mean(np.abs(y_train - train_df["mcp_lag_96"].to_numpy())))
    metrics = compute_dev_metrics(
        y_true=y_dev,
        y_pred=dev_pred,
        mase_denom=mase_denom,
        prev_day_true=dev_df["mcp_lag_96"].to_numpy(),
    )

    coefs = pd.Series(model.named_steps["lasso"].coef_, index=feature_cols)
    non_zero = int((coefs != 0).sum())
    print(f"LEAR Dev Metrics (n={len(dev_df):,}, active_features={non_zero}/{len(feature_cols)}):")
    for k, v in metrics.items():
        print(f"  {k}: {v}")

    top_feats = coefs.reindex(coefs.abs().sort_values(ascending=False).index).head(8)
    print("\nTop 8 standardized LEAR weights (Rs/MWh per 1 SD):")
    for feat, val in top_feats.items():
        print(f"  {feat:24s}: {val:+8.2f}")

    preds_out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df = dev_df[["timestamp_ist", "delivery_date", "block_id", target_col]].copy()
    out_df["lear_pred"] = dev_pred
    out_df.to_parquet(preds_out_path, index=False)
    print(f"\nSaved Dev predictions to {preds_out_path}")

    return model, metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate LEAR linear baseline.")
    parser.add_argument("--features", type=Path, default=Path("data/processed/features.parquet"))
    parser.add_argument("--config", type=Path, default=Path("configs/models.yaml"))
    parser.add_argument("--out", type=Path, default=Path("reports/predictions/lear_dev.parquet"))
    args = parser.parse_args()
    train_and_eval_lear(
        features_path=args.features,
        models_cfg_path=args.config,
        preds_out_path=args.out,
    )


if __name__ == "__main__":
    main()