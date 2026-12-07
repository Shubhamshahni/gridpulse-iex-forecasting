import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from fastapi.testclient import TestClient

from gridpulse.api.app import create_app
from gridpulse.features.build import assemble_feature_table
from gridpulse.models.registry import export_production_bundle


def _setup_api_test_env(tmp_path: Path) -> tuple[TestClient, pd.DataFrame]:
    rng = np.random.default_rng(42)
    timestamps = pd.date_range("2024-12-12 00:00", periods=25 * 96, freq="15min", tz="Asia/Kolkata")
    delivery_date = timestamps.tz_localize(None).normalize()
    block_id = timestamps.hour * 4 + timestamps.minute // 15

    mcp = np.where((block_id >= 44) & (block_id < 56), 1800.0, 4200.0)
    mcp = np.where((block_id >= 72) & (block_id < 84), 7400.0, mcp)
    mcp = np.clip(mcp + rng.normal(0.0, 120.0, len(timestamps)), 0.0, 10000.0)

    iex_df = pd.DataFrame(
        {
            "timestamp_ist": timestamps,
            "delivery_date": delivery_date,
            "block_id": block_id,
            "mcp_rs_mwh": mcp,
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
        "dev_end": "2026-06-30",
    }
    feat_df = assemble_feature_table(iex_df, weather_df, splits_cfg)
    feat_path = tmp_path / "features.parquet"
    feat_df.to_parquet(feat_path, index=False)

    base_cfg = yaml.safe_load(Path("configs/models.yaml").read_text(encoding="utf-8"))
    base_cfg["lgbm"]["n_estimators"] = 80
    base_cfg["lgbm"]["learning_rate"] = 0.15
    base_cfg["lgbm"]["min_child_samples"] = 5
    cfg_path = tmp_path / "models.yaml"
    cfg_path.write_text(yaml.safe_dump(base_cfg), encoding="utf-8")

    bundle_path = tmp_path / "gridpulse_bundle.joblib"
    export_production_bundle(
        features_path=feat_path,
        models_cfg_path=cfg_path,
        cal_params_path=Path("reports/calibration_params.json"),
        bundle_out_path=bundle_path,
    )

    api = create_app(
        bundle_path=bundle_path,
        features_path=feat_path,
        agent_cfg_path=Path("configs/agent.yaml"),
    )
    return TestClient(api), feat_df


def test_fastapi_health_predict_and_optimize(tmp_path: Path) -> None:
    client, feat_df = _setup_api_test_env(tmp_path)

    assert client.get("/healthz").json()["status"] == "ok"
    ready = client.get("/readyz").json()
    assert ready["status"] == "ready"
    assert ready["n_features"] == 42

    # 1. Historical date lookup on /predict/day-ahead
    pred_resp = client.post("/predict/day-ahead", json={"delivery_date": "2025-01-03"})
    assert pred_resp.status_code == 200
    pred_body = pred_resp.json()
    assert len(pred_body["blocks"]) == 96
    for blk in pred_body["blocks"]:
        assert 0.0 <= blk["cqr_q10"] <= blk["pred_mcp"] <= blk["cqr_q90"] <= 10000.0

    # 2. Live 96-block payload submission on /optimize/schedule
    day_slice = feat_df[
        pd.to_datetime(feat_df["delivery_date"]).dt.strftime("%Y-%m-%d") == "2025-01-04"
    ].copy()
    records_payload = json.loads(day_slice.to_json(orient="records", date_format="iso"))

    opt_resp = client.post(
        "/optimize/schedule",
        json={
            "delivery_date": "2025-01-04",
            "records": records_payload,
            "capacity_mwh": 12.0,
            "max_power_mw": 3.0,
            "risk_aversion_lambda": 0.25,
        },
    )
    assert opt_resp.status_code == 200
    opt_body = opt_resp.json()
    assert len(opt_body["schedule"]) == 96
    assert opt_body["metrics"]["expected_net_savings_rs"] > 0.0
    for row in opt_body["schedule"]:
        assert row["charge_mw"] * row["discharge_mw"] == 0.0
        assert 1.2 - 1e-3 <= row["soc_mwh"] <= 10.8 + 1e-3

    # 3. Missing date returns 404
    missing_resp = client.post("/predict/day-ahead", json={"delivery_date": "2099-01-01"})
    assert missing_resp.status_code == 404