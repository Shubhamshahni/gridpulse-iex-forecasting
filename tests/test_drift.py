import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from gridpulse.api.app import create_app
from gridpulse.monitoring.drift import evaluate_conformal_drift


def _make_preds_parquet(path: Path, shift_rs: float = 0.0) -> None:
    timestamps = pd.date_range("2026-07-01 00:00", periods=16 * 96, freq="15min", tz="Asia/Kolkata")
    delivery_date = timestamps.tz_localize(None).normalize()
    block_id = timestamps.hour * 4 + timestamps.minute // 15

    actual = 3800.0 + block_id * 25.0 + shift_rs
    pred = 3800.0 + block_id * 25.0
    df = pd.DataFrame(
        {
            "timestamp_ist": timestamps,
            "delivery_date": delivery_date,
            "block_id": block_id,
            "mcp_rs_mwh": actual,
            "pred_mcp": pred,
            "raw_q10": pred - 300.0,
            "raw_q90": pred + 300.0,
            "cqr_q10": pred - 466.55,
            "cqr_q90": pred + 466.55,
            "cqr_width": np.full(len(timestamps), 933.10),
        }
    )
    df.to_parquet(path, index=False)


def test_drift_monitor_healthy_and_alert_states(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cal_path = tmp_path / "calibration_params.json"
    cal_path.write_text(
        json.dumps({"cqr_margin_rs_mwh": 166.55, "target_coverage": 0.80}),
        encoding="utf-8",
    )

    # 1. Healthy scenario (0 shift -> 100% coverage, 0 MAE)
    healthy_preds = tmp_path / "healthy.parquet"
    _make_preds_parquet(healthy_preds, shift_rs=0.0)
    healthy_report = tmp_path / "drift_healthy.json"
    healthy_fig = tmp_path / "drift_healthy.png"

    res_ok = evaluate_conformal_drift(
        preds_path=healthy_preds,
        cal_params_path=cal_path,
        report_out_path=healthy_report,
        fig_out_path=healthy_fig,
    )
    assert res_ok["status"] == "HEALTHY"
    assert res_ok["calibration"]["recalibration_required"] is False
    assert healthy_fig.exists()

    # Verify FastAPI /monitoring/drift endpoint returns the report
    monkeypatch.setenv("GRIDPULSE_DRIFT_REPORT_PATH", str(healthy_report))
    client = TestClient(create_app())
    resp = client.get("/monitoring/drift")
    assert resp.status_code == 200
    assert resp.json()["status"] == "HEALTHY"

    # 2. Severe regime shift (+900 Rs/MWh -> 0% coverage -> RECALIBRATE_CQR)
    shifted_preds = tmp_path / "shifted.parquet"
    _make_preds_parquet(shifted_preds, shift_rs=900.0)
    alert_report = tmp_path / "drift_alert.json"
    alert_fig = tmp_path / "drift_alert.png"

    res_alert = evaluate_conformal_drift(
        preds_path=shifted_preds,
        cal_params_path=cal_path,
        report_out_path=alert_report,
        fig_out_path=alert_fig,
    )
    assert res_alert["status"] == "RECALIBRATE_CQR"
    assert res_alert["calibration"]["recalibration_required"] is True
    assert res_alert["calibration"]["recommended_cqr_margin_rs_mwh"] > 500.0