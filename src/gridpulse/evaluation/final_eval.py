import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from gridpulse.models.calibrate import apply_cqr_intervals, winkler_score
from gridpulse.models.lear import compute_dev_metrics
from gridpulse.models.lgbm import _build_regressor, pinball_loss


def assign_intraday_regime(block_id: pd.Series) -> pd.Series:
    """Map 15-minute block_id (0..95) into 4 Indian grid operating regimes."""
    conditions = [
        block_id < 24,
        (block_id >= 24) & (block_id < 40),
        (block_id >= 40) & (block_id < 60),
        block_id >= 60,
    ]
    labels = [
        "Night (00-06)",
        "Morning Ramp (06-10)",
        "Solar Midday (10-15)",
        "Evening Peak (15-24)",
    ]
    return pd.Series(np.select(conditions, labels, default="Other"), index=block_id.index)


def run_regime_error_diagnostics(
    calibrated_dev_path: Path,
    fig_out_path: Path,
) -> pd.DataFrame:
    """Compute intraday regime error breakdown on Dev-Val and save diagnostic figure."""
    df = pd.read_parquet(calibrated_dev_path)
    val_df = df[df["dev_fold"] == "dev_val"].copy().reset_index(drop=True)
    val_df["regime"] = assign_intraday_regime(val_df["block_id"])
    val_df["abs_err"] = np.abs(val_df["ensemble_pred"] - val_df["mcp_rs_mwh"])
    val_df["bias"] = val_df["ensemble_pred"] - val_df["mcp_rs_mwh"]
    val_df["in_raw"] = (val_df["mcp_rs_mwh"] >= val_df["lgbm_q10"]) & (
        val_df["mcp_rs_mwh"] <= val_df["lgbm_q90"]
    )
    val_df["in_cqr"] = (val_df["mcp_rs_mwh"] >= val_df["cqr_q10"]) & (
        val_df["mcp_rs_mwh"] <= val_df["cqr_q90"]
    )

    order = [
        "Night (00-06)",
        "Morning Ramp (06-10)",
        "Solar Midday (10-15)",
        "Evening Peak (15-24)",
    ]
    summary = (
        val_df.groupby("regime", observed=False)
        .agg(
            blocks=("mcp_rs_mwh", "count"),
            mean_mcp=("mcp_rs_mwh", "mean"),
            mae=("abs_err", "mean"),
            bias=("bias", "mean"),
            raw_cov_pct=("in_raw", lambda s: 100.0 * s.mean()),
            cqr_cov_pct=("in_cqr", lambda s: 100.0 * s.mean()),
        )
        .reindex(order)
        .reset_index()
    )

    fig_out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))

    x = np.arange(len(summary))
    axes[0].bar(x - 0.18, summary["mae"], width=0.36, label="MAE (Rs/MWh)", color="#1f77b4")
    axes[0].bar(x + 0.18, summary["bias"], width=0.36, label="Mean Bias (Rs/MWh)", color="#ff7f0e")
    axes[0].axhline(0.0, color="black", linewidth=0.8)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(summary["regime"], rotation=15, ha="right")
    axes[0].set_title("Dev-Val Point Error & Bias by Grid Regime")
    axes[0].set_ylabel("Rs / MWh")
    axes[0].legend()

    axes[1].bar(
        x - 0.18, summary["raw_cov_pct"], width=0.36, label="Raw LGBM [q10, q90]", color="#9467bd"
    )
    axes[1].bar(
        x + 0.18, summary["cqr_cov_pct"], width=0.36, label="CQR Calibrated", color="#2ca02c"
    )
    axes[1].axhline(80.0, color="#d62728", linestyle="--", linewidth=1.2, label="80% Target")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(summary["regime"], rotation=15, ha="right")
    axes[1].set_ylim(0, 100)
    axes[1].set_title("Dev-Val 80% Interval Coverage by Grid Regime")
    axes[1].set_ylabel("Empirical Coverage (%)")
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(fig_out_path, dpi=150)
    plt.close(fig)

    print("Dev-Val Intraday Regime Error & Calibration Diagnostics:")
    print(summary.round(2).to_string(index=False))
    print(f"\nSaved diagnostic chart to {fig_out_path}\n")
    return summary


def evaluate_locked_test(
    features_path: Path,
    models_cfg_path: Path,
    cal_params_path: Path,
    metrics_out_path: Path,
    test_preds_out_path: Path,
) -> dict:
    """Single-shot final evaluation on the locked Test split (Jul-Nov 2026)."""
    cfg = yaml.safe_load(models_cfg_path.read_text(encoding="utf-8"))
    cal_params = json.loads(cal_params_path.read_text(encoding="utf-8"))

    feature_cols: list[str] = cfg["feature_cols"]
    target_col: str = cfg["target_col"]
    min_p = float(cfg["price_bounds"]["min_rs_mwh"])
    max_p = float(cfg["price_bounds"]["max_rs_mwh"])
    lgbm_cfg = cfg["lgbm"]
    cqr_margin = float(cal_params["cqr_margin_rs_mwh"])
    target_cov = float(cal_params["target_coverage"])

    df = pd.read_parquet(features_path)
    hist_df = df[df["split"].isin(["train", "dev"])].reset_index(drop=True)
    test_df = df[df["split"] == "test"].reset_index(drop=True)

    X_hist = hist_df[feature_cols]
    y_hist = hist_df[target_col].to_numpy()
    X_test = test_df[feature_cols]
    y_test = test_df[target_col].to_numpy()

    point_model = _build_regressor(lgbm_cfg, objective="regression_l1")
    point_model.fit(X_hist, y_hist)
    test_pred = np.clip(point_model.predict(X_test), min_p, max_p)

    q_preds: dict[float, np.ndarray] = {}
    for q in lgbm_cfg["quantiles"]:
        q_float = float(q)
        q_model = _build_regressor(lgbm_cfg, objective="quantile", alpha=q_float)
        q_model.fit(X_hist, y_hist)
        q_preds[q_float] = np.clip(q_model.predict(X_test), min_p, max_p)

    sorted_q = np.sort(np.column_stack([q_preds[0.10], q_preds[0.50], q_preds[0.90]]), axis=1)
    q10_raw, q50_raw, q90_raw = sorted_q[:, 0], sorted_q[:, 1], sorted_q[:, 2]
    cqr_q10, cqr_q90 = apply_cqr_intervals(
        q_low=q10_raw,
        q_high=q90_raw,
        margin=cqr_margin,
        min_p=min_p,
        max_p=max_p,
    )

    y_ref_test = test_df["mcp_lag_96"].to_numpy()
    mase_denom = float(np.mean(np.abs(y_hist - hist_df["mcp_lag_96"].to_numpy())))

    naive_metrics = compute_dev_metrics(
        y_true=y_test,
        y_pred=y_ref_test,
        mase_denom=mase_denom,
    )
    model_metrics = compute_dev_metrics(
        y_true=y_test,
        y_pred=test_pred,
        mase_denom=mase_denom,
        prev_day_true=y_ref_test,
    )

    cqr_cov = 100.0 * float(np.mean((y_test >= cqr_q10) & (y_test <= cqr_q90)))
    cqr_width = float(np.mean(cqr_q90 - cqr_q10))
    cqr_winkler = winkler_score(y_test, cqr_q10, cqr_q90, alpha=1.0 - target_cov)
    mean_pinball = float(
        np.mean(
            [
                pinball_loss(y_test, q10_raw, 0.10),
                pinball_loss(y_test, q50_raw, 0.50),
                pinball_loss(y_test, q90_raw, 0.90),
            ]
        )
    )

    mae_gain_pct = 100.0 * (naive_metrics["mae"] - model_metrics["mae"]) / naive_metrics["mae"]

    print(f"LOCKED TEST EVALUATION (Jul-Nov 2026, n={len(test_df):,} blocks):")
    print(f"  Naive Yesterday MAE : {naive_metrics['mae']:.2f} Rs/MWh")
    print(
        f"  GridPulse LightGBM  : {model_metrics['mae']:.2f} Rs/MWh MAE "
        f"(-{mae_gain_pct:.1f}% vs naive) | RMSE: {model_metrics['rmse']:.2f} | "
        f"MASE: {model_metrics['mase']:.4f} | DirAcc: {model_metrics['dir_acc_pct']:.2f}%"
    )
    print(
        f"  Conformal [q10,q90] : Coverage = {cqr_cov:.2f}% (target {100*target_cov:.0f}%) | "
        f"Mean Width = {cqr_width:.2f} Rs/MWh | Winkler = {cqr_winkler:.2f}"
    )

    payload = {
        "test_rows": len(test_df),
        "cqr_margin_applied_rs_mwh": cqr_margin,
        "naive_yesterday": naive_metrics,
        "gridpulse_lgbm": model_metrics,
        "mae_improvement_vs_naive_pct": round(mae_gain_pct, 2),
        "conformal_intervals": {
            "coverage_pct": round(cqr_cov, 2),
            "mean_width_rs": round(cqr_width, 2),
            "winkler_score": round(cqr_winkler, 2),
            "raw_pinball_loss": round(mean_pinball, 2),
        },
    }

    metrics_out_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    test_preds_out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df = test_df[["timestamp_ist", "delivery_date", "block_id", target_col]].copy()
    out_df["pred_mcp"] = test_pred
    out_df["raw_q10"] = q10_raw
    out_df["raw_q50"] = q50_raw
    out_df["raw_q90"] = q90_raw
    out_df["cqr_q10"] = cqr_q10
    out_df["cqr_q90"] = cqr_q90
    out_df["cqr_width"] = cqr_q90 - cqr_q10
    out_df.to_parquet(test_preds_out_path, index=False)
    print(f"\nSaved locked test metrics to {metrics_out_path}")
    print(f"Saved locked test predictions to {test_preds_out_path}")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Run M5 regime diagnostics and locked test eval.")
    parser.add_argument(
        "--cal-dev", type=Path, default=Path("reports/predictions/calibrated_dev.parquet")
    )
    parser.add_argument(
        "--fig-out", type=Path, default=Path("reports/figures/m5_error_diagnostics.png")
    )
    parser.add_argument("--features", type=Path, default=Path("data/processed/features.parquet"))
    parser.add_argument("--config", type=Path, default=Path("configs/models.yaml"))
    parser.add_argument(
        "--cal-params", type=Path, default=Path("reports/calibration_params.json")
    )
    parser.add_argument(
        "--metrics-out", type=Path, default=Path("reports/final_test_metrics.json")
    )
    parser.add_argument(
        "--test-preds-out", type=Path, default=Path("reports/predictions/test_final.parquet")
    )
    args = parser.parse_args()

    run_regime_error_diagnostics(
        calibrated_dev_path=args.cal_dev,
        fig_out_path=args.fig_out,
    )
    evaluate_locked_test(
        features_path=args.features,
        models_cfg_path=args.config,
        cal_params_path=args.cal_params,
        metrics_out_path=args.metrics_out,
        test_preds_out_path=args.test_preds_out,
    )


if __name__ == "__main__":
    main()