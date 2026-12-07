from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from gridpulse.agent.optimizer import (
    evaluate_realized_pnl,
    run_test_agent_backtest,
    solve_daily_bess_schedule,
)


def test_bess_lp_constraints_and_risk_filtering() -> None:
    cfg = yaml.safe_load(Path("configs/agent.yaml").read_text(encoding="utf-8"))
    bess_cfg = cfg["bess"]

    pred = np.full(96, 4000.0, dtype=np.float64)
    pred[44:56] = 1500.0  # Midday solar trough
    pred[72:84] = 7500.0  # Evening peak

    sol = solve_daily_bess_schedule(
        pred_mcp=pred,
        q10_mcp=pred - 100.0,
        q90_mcp=pred + 100.0,
        bess_cfg=bess_cfg,
        risk_lambda=0.25,
    )

    ch = sol["charge_mw"]
    dis = sol["discharge_mw"]
    soc = sol["soc_mwh"]

    assert np.all((ch >= 0.0) & (ch <= 2.5))
    assert np.all((dis >= 0.0) & (dis <= 2.5))
    assert np.all(ch * dis == 0.0)
    assert np.all((soc >= 1.0 - 1e-6) & (soc <= 9.0 + 1e-6))
    assert np.isclose(soc[-1], 5.0, atol=1e-5)

    pnl = evaluate_realized_pnl(pred, ch, dis, bess_cfg)
    assert pnl["net_savings_rs"] > 0.0

    # Extreme uncertainty should suppress low-confidence cycling
    sol_high_risk = solve_daily_bess_schedule(
        pred_mcp=pred,
        q10_mcp=np.zeros(96),
        q90_mcp=np.full(96, 10000.0),
        bess_cfg=bess_cfg,
        risk_lambda=0.50,
    )
    assert np.sum(sol_high_risk["discharge_mw"]) < np.sum(dis)


def test_run_test_agent_backtest_end_to_end(tmp_path: Path) -> None:
    timestamps = pd.date_range("2026-07-01 00:00", periods=2 * 96, freq="15min", tz="Asia/Kolkata")
    delivery_date = timestamps.tz_localize(None).normalize()
    block_id = timestamps.hour * 4 + timestamps.minute // 15

    base_price = np.where((block_id >= 44) & (block_id < 56), 1800.0, 4200.0)
    base_price = np.where((block_id >= 72) & (block_id < 84), 7200.0, base_price)

    test_preds = pd.DataFrame(
        {
            "timestamp_ist": timestamps,
            "delivery_date": delivery_date,
            "block_id": block_id,
            "mcp_rs_mwh": base_price,
            "pred_mcp": base_price + 50.0,
            "cqr_q10": np.maximum(0.0, base_price - 300.0),
            "cqr_q90": np.minimum(10000.0, base_price + 300.0),
        }
    )
    test_preds_path = tmp_path / "test_final.parquet"
    test_preds.to_parquet(test_preds_path, index=False)

    feat_df = pd.DataFrame(
        {
            "timestamp_ist": timestamps,
            "split": ["test"] * len(timestamps),
            "mcp_lag_96": base_price - 100.0,
        }
    )
    feat_path = tmp_path / "features.parquet"
    feat_df.to_parquet(feat_path, index=False)

    summary_out = tmp_path / "agent_backtest_summary.json"
    signals_out = tmp_path / "test_dispatch_signals.parquet"
    fig_out = tmp_path / "m6_dispatch_backtest.png"

    payload = run_test_agent_backtest(
        test_preds_path=test_preds_path,
        features_path=feat_path,
        agent_cfg_path=Path("configs/agent.yaml"),
        summary_out_path=summary_out,
        signals_out_path=signals_out,
        fig_out_path=fig_out,
    )

    assert payload["test_days"] == 2
    assert summary_out.exists()
    assert signals_out.exists()
    assert fig_out.exists()
    signals_df = pd.read_parquet(signals_out)
    assert len(signals_df) == 192
    assert "dispatch_signal" in signals_df.columns