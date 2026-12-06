from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from gridpulse.features.build import assemble_feature_table
from gridpulse.models.lear import train_and_eval_lear
from gridpulse.models.lgbm import train_and_eval_lgbm


def _build_temp_features_and_cfg(tmp_path: Path) -> tuple[Path, Path]:
    rng = np.random.default_rng(42)
    timestamps = pd.date_range("2024-12-12 00:00", periods=25 * 96, freq="15min", tz="Asia/Kolkata")
    delivery_date = timestamps.tz_localize(None).normalize()
    block_id = timestamps.hour * 4 + timestamps.minute // 15

    iex_df = pd.DataFrame(
        {
            "timestamp_ist": timestamps,
            "delivery_date": delivery_date,
            "block_id": block_id,
            "mcp_rs_mwh": np.clip(
                3200.0 + block_id * 35.0 + rng.normal(0, 300, len(timestamps)), 0.0, 10000.0
            ),
            "purchase_bid_mw": 8000.0 + rng.normal(0, 400, len(timestamps)),
            "sell_bid_mw": 7500.0 + rng.normal(0, 400, len(timestamps)),
            "mcv_mw": 6500.0 + rng.normal(0, 300, len(timestamps)),
            "available_at": timestamps.normalize() - pd.Timedelta(days=1) + pd.Timedelta(hours=15),
        }
    )

    weather_df = pd.DataFrame(
        {
            "timestamp_ist": timestamps,
            "delivery_date": delivery_date,
            "block_id": block_id,
            "temp_national_c": 25.0 + rng.normal(0, 2, len(timestamps)),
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
        "dev_end": "2026-06-30",
    }
    feat_df = assemble_feature_table(iex_df, weather_df, splits_cfg)
    feat_path = tmp_path / "features.parquet"
    feat_df.to_parquet(feat_path, index=False)

    base_cfg = yaml.safe_load(Path("configs/models.yaml").read_text(encoding="utf-8"))
    base_cfg["lgbm"]["n_estimators"] = 15
    base_cfg["lgbm"]["min_child_samples"] = 5
    cfg_path = tmp_path / "models.yaml"
    cfg_path.write_text(yaml.safe_dump(base_cfg), encoding="utf-8")

    return feat_path, cfg_path


def test_lear_and_lgbm_end_to_end(tmp_path: Path) -> None:
    feat_path, cfg_path = _build_temp_features_and_cfg(tmp_path)

    lear_out = tmp_path / "lear_dev.parquet"
    _, lear_metrics = train_and_eval_lear(feat_path, cfg_path, lear_out)
    lear_preds = pd.read_parquet(lear_out)
    assert len(lear_preds) == 5 * 96
    assert lear_preds["lear_pred"].between(0.0, 10000.0).all()
    assert lear_metrics["mae"] >= 0.0

    lgbm_out = tmp_path / "lgbm_dev.parquet"
    lgbm_metrics = train_and_eval_lgbm(feat_path, cfg_path, lgbm_out)
    lgbm_preds = pd.read_parquet(lgbm_out)
    assert len(lgbm_preds) == 5 * 96
    assert lgbm_preds["lgbm_pred"].between(0.0, 10000.0).all()
    assert (lgbm_preds["lgbm_q10"] <= lgbm_preds["lgbm_q50"]).all()
    assert (lgbm_preds["lgbm_q50"] <= lgbm_preds["lgbm_q90"]).all()
    assert 0.0 <= lgbm_metrics["coverage_80_pct"] <= 100.0