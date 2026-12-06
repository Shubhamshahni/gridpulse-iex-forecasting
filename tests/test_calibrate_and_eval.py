import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from gridpulse.evaluation.final_eval import evaluate_locked_test, run_regime_error_diagnostics
from gridpulse.features.build import assemble_feature_table
from gridpulse.models.calibrate import (
    apply_cqr_intervals,
    fit_cqr_margin,
    fit_simplex_l1_weights,
    winkler_score,
)


def test_simplex_weights_and_cqr_calibration() -> None:
    rng = np.random.default_rng(7)
    y_base = np.linspace(2000.0, 6000.0, 250)
    y_noisy = y_base + rng.normal(0.0, 200.0, len(y_base))

    preds = np.column_stack([y_noisy + 40.0, y_noisy + 300.0, y_noisy + 500.0])
    weights = fit_simplex_l1_weights(y_noisy, preds, step=0.1)
    assert np.isclose(weights.sum(), 1.0)
    assert weights[0] == 1.0

    raw_low = y_base - 20.0
    raw_high = y_base + 20.0
    margin = fit_cqr_margin(y_noisy, raw_low, raw_high, target_coverage=0.80)
    assert margin > 0.0

    cal_low, cal_high = apply_cqr_intervals(raw_low, raw_high, margin)
    cal_cov = float(np.mean((y_noisy >= cal_low) & (y_noisy <= cal_high)))
    assert cal_cov >= 0.80
    assert winkler_score(y_noisy, cal_low, cal_high) < winkler_score(y_noisy, raw_low, raw_high)


def test_diagnostics_and_locked_test_end_to_end(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    timestamps = pd.date_range("2024-12-12 00:00", periods=30 * 96, freq="15min", tz="Asia/Kolkata")
    delivery_date = timestamps.tz_localize(None).normalize()
    block_id = timestamps.hour * 4 + timestamps.minute // 15

    iex_df = pd.DataFrame(
        {
            "timestamp_ist": timestamps,
            "delivery_date": delivery_date,
            "block_id": block_id,
            "mcp_rs_mwh": np.clip(
                3200.0 + block_id * 35.0 + rng.normal(0, 250, len(timestamps)), 0.0, 10000.0
            ),
            "purchase_bid_mw": 8000.0,
            "sell_bid_mw": 7500.0,
            "mcv_mw": 6500.0,
            "available_at": timestamps.normalize() - pd.Timedelta(days=1) + pd.Timedelta(hours=15),
        }
    )
    weather_df = pd.DataFrame(
        {
            "timestamp_ist": timestamps,
            "delivery_date": delivery_date,
            "block_id": block_id,
            "temp_national_c": 25.0,
            "humidity_national_pct": 55.0,
            "cloud_national_pct": 20.0,
            "wind_south_west_ms": 9.0,
            "solar_jodhpur_wm2": 500.0,
            "temp_delhi_c": 16.0,
            "cdh_24": 1.0,
            "hdh_18": 2.0,
            "available_at": timestamps.normalize() - pd.Timedelta(days=1) + pd.Timedelta(hours=6),
        }
    )

    splits_cfg = {
        "train_end": "2024-12-31",
        "dev_start": "2025-01-01",
        "dev_end": "2025-01-05",
    }
    feat_df = assemble_feature_table(iex_df, weather_df, splits_cfg)
    feat_path = tmp_path / "features.parquet"
    feat_df.to_parquet(feat_path, index=False)

    # 1. Test intraday regime diagnostics
    cal_dev_df = pd.DataFrame(
        {
            "dev_fold": ["dev_val"] * 96,
            "block_id": np.arange(96),
            "mcp_rs_mwh": 3500.0 + np.arange(96) * 10.0,
            "ensemble_pred": 3550.0 + np.arange(96) * 10.0,
            "lgbm_q10": 3300.0 + np.arange(96) * 10.0,
            "lgbm_q90": 3700.0 + np.arange(96) * 10.0,
            "cqr_q10": 3100.0 + np.arange(96) * 10.0,
            "cqr_q90": 3900.0 + np.arange(96) * 10.0,
        }
    )
    cal_dev_path = tmp_path / "calibrated_dev.parquet"
    cal_dev_df.to_parquet(cal_dev_path, index=False)
    fig_path = tmp_path / "m5_diag.png"
    summary = run_regime_error_diagnostics(cal_dev_path, fig_path)
    assert len(summary) == 4
    assert fig_path.exists()

    # 2. Test locked test evaluation
    cal_params_path = tmp_path / "calibration_params.json"
    cal_params_path.write_text(
        json.dumps({"cqr_margin_rs_mwh": 150.0, "target_coverage": 0.80}),
        encoding="utf-8",
    )
    base_cfg = yaml.safe_load(Path("configs/models.yaml").read_text(encoding="utf-8"))
    base_cfg["lgbm"]["n_estimators"] = 12
    base_cfg["lgbm"]["min_child_samples"] = 5
    cfg_path = tmp_path / "models.yaml"
    cfg_path.write_text(yaml.safe_dump(base_cfg), encoding="utf-8")

    metrics_out = tmp_path / "final_test_metrics.json"
    test_preds_out = tmp_path / "test_final.parquet"
    payload = evaluate_locked_test(
        features_path=feat_path,
        models_cfg_path=cfg_path,
        cal_params_path=cal_params_path,
        metrics_out_path=metrics_out,
        test_preds_out_path=test_preds_out,
    )

    test_preds = pd.read_parquet(test_preds_out)
    assert len(test_preds) == 5 * 96
    assert test_preds["pred_mcp"].between(0.0, 10000.0).all()
    assert (test_preds["cqr_q10"] <= test_preds["cqr_q90"]).all()
    assert payload["test_rows"] == 5 * 96