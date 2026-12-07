import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import yaml

from gridpulse.models.calibrate import apply_cqr_intervals
from gridpulse.models.lgbm import _build_regressor


def export_production_bundle(
    features_path: Path,
    models_cfg_path: Path,
    cal_params_path: Path,
    bundle_out_path: Path,
) -> dict[str, Any]:
    """Train final LightGBM point & quantile boosters on pre-test history and serialize."""
    cfg = yaml.safe_load(models_cfg_path.read_text(encoding="utf-8"))
    cal_params = json.loads(cal_params_path.read_text(encoding="utf-8"))

    feature_cols: list[str] = cfg["feature_cols"]
    target_col: str = cfg["target_col"]
    min_p = float(cfg["price_bounds"]["min_rs_mwh"])
    max_p = float(cfg["price_bounds"]["max_rs_mwh"])
    lgbm_cfg = cfg["lgbm"]

    df = pd.read_parquet(features_path)
    hist_df = df[df["split"].isin(["train", "dev"])].reset_index(drop=True)
    X_hist = hist_df[feature_cols]
    y_hist = hist_df[target_col].to_numpy()

    point_model = _build_regressor(lgbm_cfg, objective="regression_l1")
    point_model.fit(X_hist, y_hist)

    q_models: dict[str, Any] = {}
    for q in lgbm_cfg["quantiles"]:
        q_float = float(q)
        key = f"q{round(q_float * 100):02d}"
        model = _build_regressor(lgbm_cfg, objective="quantile", alpha=q_float)
        model.fit(X_hist, y_hist)
        q_models[key] = model

    max_date = str(pd.to_datetime(hist_df["delivery_date"]).max().date())
    bundle: dict[str, Any] = {
        "version": "1.0.0",
        "trained_through_date": max_date,
        "n_train_rows": len(hist_df),
        "feature_cols": feature_cols,
        "min_price": min_p,
        "max_price": max_p,
        "cqr_margin_rs_mwh": float(cal_params["cqr_margin_rs_mwh"]),
        "target_coverage": float(cal_params["target_coverage"]),
        "point_model": point_model,
        "q10_model": q_models["q10"],
        "q50_model": q_models["q50"],
        "q90_model": q_models["q90"],
    }

    bundle_out_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, bundle_out_path, compress=3)
    print(
        f"Exported GridPulse model bundle v{bundle['version']} "
        f"(rows={bundle['n_train_rows']:,}, trained_through={max_date}, "
        f"CQR_margin=+{bundle['cqr_margin_rs_mwh']:.2f} Rs/MWh) -> {bundle_out_path}"
    )
    return bundle


def load_bundle(bundle_path: Path) -> dict[str, Any]:
    """Load serialized LightGBM + CQR production bundle from disk."""
    if not bundle_path.exists():
        raise FileNotFoundError(f"Model bundle not found at {bundle_path}")
    return joblib.load(bundle_path)


def predict_96_blocks(bundle: dict[str, Any], day_features: pd.DataFrame) -> pd.DataFrame:
    """Run point + conformal quantile inference for a 96-block delivery day."""
    feature_cols: list[str] = bundle["feature_cols"]
    missing = [c for c in feature_cols if c not in day_features.columns]
    if missing:
        raise ValueError(f"Missing required feature columns: {missing[:5]}")
    if len(day_features) != 96:
        raise ValueError(f"Expected exactly 96 blocks per delivery day, got {len(day_features)}")

    ordered = day_features.sort_values("block_id").reset_index(drop=True)
    X = ordered[feature_cols]
    min_p = float(bundle["min_price"])
    max_p = float(bundle["max_price"])
    margin = float(bundle["cqr_margin_rs_mwh"])

    pred_mcp = np.clip(bundle["point_model"].predict(X), min_p, max_p)
    q10_raw = np.clip(bundle["q10_model"].predict(X), min_p, max_p)
    q50_raw = np.clip(bundle["q50_model"].predict(X), min_p, max_p)
    q90_raw = np.clip(bundle["q90_model"].predict(X), min_p, max_p)

    sorted_q = np.sort(np.column_stack([q10_raw, q50_raw, q90_raw]), axis=1)
    cqr_q10, cqr_q90 = apply_cqr_intervals(
        q_low=sorted_q[:, 0],
        q_high=sorted_q[:, 2],
        margin=margin,
        min_p=min_p,
        max_p=max_p,
    )

    out = pd.DataFrame(
        {
            "block_id": ordered["block_id"].astype(int),
            "timestamp_ist": ordered["timestamp_ist"].astype(str)
            if "timestamp_ist" in ordered.columns
            else [f"block_{i:02d}" for i in range(96)],
            "pred_mcp": np.round(pred_mcp, 2),
            "cqr_q10": np.round(cqr_q10, 2),
            "cqr_q90": np.round(cqr_q90, 2),
        }
    )
    if "mcp_rs_mwh" in ordered.columns:
        out["actual_mcp"] = ordered["mcp_rs_mwh"].astype(float).round(2)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Export production GridPulse model bundle.")
    parser.add_argument("--features", type=Path, default=Path("data/processed/features.parquet"))
    parser.add_argument("--config", type=Path, default=Path("configs/models.yaml"))
    parser.add_argument(
        "--cal-params", type=Path, default=Path("reports/calibration_params.json")
    )
    parser.add_argument(
        "--out", type=Path, default=Path("artifacts/gridpulse_bundle.joblib")
    )
    args = parser.parse_args()
    export_production_bundle(
        features_path=args.features,
        models_cfg_path=args.config,
        cal_params_path=args.cal_params,
        bundle_out_path=args.out,
    )


if __name__ == "__main__":
    main()