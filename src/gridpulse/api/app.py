import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from gridpulse.agent.optimizer import evaluate_realized_pnl, solve_daily_bess_schedule
from gridpulse.models.registry import load_bundle, predict_96_blocks


class DayAheadPredictRequest(BaseModel):
    delivery_date: str = Field(..., examples=["2026-10-15"])
    records: list[dict[str, Any]] | None = Field(
        default=None,
        description="Optional 96-block live feature payload submitted before 10:00 AM IST.",
    )


class ForecastBlockOut(BaseModel):
    block_id: int
    timestamp_ist: str
    pred_mcp: float
    cqr_q10: float
    cqr_q90: float
    actual_mcp: float | None = None


class DayAheadPredictResponse(BaseModel):
    delivery_date: str
    bidding_cutoff_ist: str
    cqr_margin_rs_mwh: float
    summary: dict[str, float]
    blocks: list[ForecastBlockOut]


class ScheduleOptimizeRequest(BaseModel):
    delivery_date: str = Field(..., examples=["2026-10-15"])
    records: list[dict[str, Any]] | None = None
    capacity_mwh: float = Field(default=10.0, gt=0.0)
    max_power_mw: float = Field(default=2.5, gt=0.0)
    round_trip_efficiency: float = Field(default=0.88, gt=0.1, le=1.0)
    soc_init_frac: float = Field(default=0.50, ge=0.10, le=0.90)
    degradation_rs_mwh: float = Field(default=350.0, ge=0.0)
    risk_aversion_lambda: float = Field(default=0.25, ge=0.0, le=2.0)


class ScheduleBlockOut(BaseModel):
    block_id: int
    timestamp_ist: str
    pred_mcp: float
    cqr_q10: float
    cqr_q90: float
    charge_mw: float
    discharge_mw: float
    soc_mwh: float
    dispatch_signal: str
    actual_mcp: float | None = None


class ScheduleOptimizeResponse(BaseModel):
    delivery_date: str
    bess_specs: dict[str, float]
    risk_aversion_lambda: float
    metrics: dict[str, float]
    schedule: list[ScheduleBlockOut]


@lru_cache(maxsize=4)
def _load_feature_table(features_path_str: str) -> pd.DataFrame:
    path = Path(features_path_str)
    if not path.exists():
        raise FileNotFoundError(f"Feature table not found at {path}")
    df = pd.read_parquet(path)
    df["_date_str"] = pd.to_datetime(df["delivery_date"]).dt.tz_localize(None).dt.strftime(
        "%Y-%m-%d"
    )
    return df


def _resolve_day_features(
    delivery_date: str,
    records: list[dict[str, Any]] | None,
    features_path: Path,
) -> pd.DataFrame:
    if records is not None:
        return pd.DataFrame(records)
    df = _load_feature_table(str(features_path))
    day_df = df[df["_date_str"] == delivery_date].copy()
    if day_df.empty:
        raise HTTPException(
            status_code=404,
            detail=f"No pre-10:00 AM IST features found for delivery_date={delivery_date}",
        )
    return day_df


def create_app(
    bundle_path: Path | None = None,
    features_path: Path | None = None,
    agent_cfg_path: Path | None = None,
) -> FastAPI:
    resolved_bundle = bundle_path or Path(
        os.getenv("GRIDPULSE_BUNDLE_PATH", "artifacts/gridpulse_bundle.joblib")
    )
    resolved_features = features_path or Path(
        os.getenv("GRIDPULSE_FEATURES_PATH", "data/processed/features.parquet")
    )
    resolved_agent_cfg = agent_cfg_path or Path(
        os.getenv("GRIDPULSE_AGENT_CFG_PATH", "configs/agent.yaml")
    )

    api = FastAPI(
        title="GridPulse IEX DAM Forecasting & Dispatch API",
        version="1.0.0",
        description="Leak-free 15-minute IEX DAM price forecasting & risk-aware BESS optimizer.",
    )

    def _get_bundle() -> dict[str, Any]:
        if not hasattr(api.state, "bundle") or api.state.bundle is None:
            try:
                api.state.bundle = load_bundle(resolved_bundle)
            except FileNotFoundError as exc:
                raise HTTPException(status_code=503, detail=str(exc)) from exc
        return api.state.bundle

    @api.get("/healthz")
    def healthz() -> dict[str, str]:
        return {"status": "ok", "service": "gridpulse-api"}

    @api.get("/readyz")
    def readyz() -> dict[str, Any]:
        bundle = _get_bundle()
        return {
            "status": "ready",
            "model_version": bundle["version"],
            "trained_through_date": bundle["trained_through_date"],
            "cqr_margin_rs_mwh": bundle["cqr_margin_rs_mwh"],
            "n_features": len(bundle["feature_cols"]),
        }
        
    @api.get("/monitoring/drift")
    def monitoring_drift() -> dict[str, Any]:
        drift_path = Path(os.getenv("GRIDPULSE_DRIFT_REPORT_PATH", "reports/drift_report.json"))
        if not drift_path.exists():
            raise HTTPException(
                status_code=404,
                detail="Drift telemetry report not found. Run python -m gridpulse.monitoring.drift",
            )
        return json.loads(drift_path.read_text(encoding="utf-8"))    

    @api.post("/predict/day-ahead", response_model=DayAheadPredictResponse)
    def predict_day_ahead(req: DayAheadPredictRequest) -> DayAheadPredictResponse:
        bundle = _get_bundle()
        day_df = _resolve_day_features(req.delivery_date, req.records, resolved_features)
        try:
            preds = predict_96_blocks(bundle, day_df)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        blocks = [ForecastBlockOut(**row) for row in preds.to_dict(orient="records")]
        summary = {
            "min_pred_mcp": round(float(preds["pred_mcp"].min()), 2),
            "mean_pred_mcp": round(float(preds["pred_mcp"].mean()), 2),
            "max_pred_mcp": round(float(preds["pred_mcp"].max()), 2),
            "mean_interval_width_rs": round(float((preds["cqr_q90"] - preds["cqr_q10"]).mean()), 2),
        }
        return DayAheadPredictResponse(
            delivery_date=req.delivery_date,
            bidding_cutoff_ist="Day D-1 10:00 IST",
            cqr_margin_rs_mwh=float(bundle["cqr_margin_rs_mwh"]),
            summary=summary,
            blocks=blocks,
        )

    @api.post("/optimize/schedule", response_model=ScheduleOptimizeResponse)
    def optimize_schedule(req: ScheduleOptimizeRequest) -> ScheduleOptimizeResponse:
        bundle = _get_bundle()
        day_df = _resolve_day_features(req.delivery_date, req.records, resolved_features)
        try:
            preds = predict_96_blocks(bundle, day_df)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        base_cfg = (
            yaml.safe_load(resolved_agent_cfg.read_text(encoding="utf-8"))
            if resolved_agent_cfg.exists()
            else {"bess": {"soc_min_frac": 0.10, "soc_max_frac": 0.90, "block_hours": 0.25}}
        )
        bess_cfg = {
            "capacity_mwh": req.capacity_mwh,
            "max_power_mw": req.max_power_mw,
            "round_trip_efficiency": req.round_trip_efficiency,
            "soc_min_frac": float(base_cfg["bess"].get("soc_min_frac", 0.10)),
            "soc_max_frac": float(base_cfg["bess"].get("soc_max_frac", 0.90)),
            "soc_init_frac": req.soc_init_frac,
            "degradation_rs_mwh": req.degradation_rs_mwh,
            "block_hours": float(base_cfg["bess"].get("block_hours", 0.25)),
        }

        sol = solve_daily_bess_schedule(
            pred_mcp=preds["pred_mcp"].to_numpy(dtype=np.float64),
            q10_mcp=preds["cqr_q10"].to_numpy(dtype=np.float64),
            q90_mcp=preds["cqr_q90"].to_numpy(dtype=np.float64),
            bess_cfg=bess_cfg,
            risk_lambda=req.risk_aversion_lambda,
        )

        ch = sol["charge_mw"]
        dis = sol["discharge_mw"]
        preds["charge_mw"] = np.round(ch, 4)
        preds["discharge_mw"] = np.round(dis, 4)
        preds["soc_mwh"] = np.round(sol["soc_mwh"], 4)
        preds["dispatch_signal"] = np.where(
            ch >= 0.10,
            "CHARGE / BUY_AGGRESSIVE",
            np.where(dis >= 0.10, "DISCHARGE / CURTAIL_PEAK", "HOLD / BASE_BID"),
        )

        expected_pnl = evaluate_realized_pnl(
            actual_mcp=preds["pred_mcp"].to_numpy(dtype=np.float64),
            charge_mw=ch,
            discharge_mw=dis,
            bess_cfg=bess_cfg,
        )
        metrics: dict[str, float] = {
            "expected_net_savings_rs": expected_pnl["net_savings_rs"],
            "expected_discharged_mwh": expected_pnl["discharged_mwh"],
            "expected_net_spread_rs_per_mwh": expected_pnl["net_spread_rs_per_mwh"],
        }
        if "actual_mcp" in preds.columns:
            realized_pnl = evaluate_realized_pnl(
                actual_mcp=preds["actual_mcp"].to_numpy(dtype=np.float64),
                charge_mw=ch,
                discharge_mw=dis,
                bess_cfg=bess_cfg,
            )
            metrics["realized_net_savings_rs"] = realized_pnl["net_savings_rs"]

        schedule = [ScheduleBlockOut(**row) for row in preds.to_dict(orient="records")]
        return ScheduleOptimizeResponse(
            delivery_date=req.delivery_date,
            bess_specs={
                "capacity_mwh": req.capacity_mwh,
                "max_power_mw": req.max_power_mw,
                "round_trip_efficiency": req.round_trip_efficiency,
                "degradation_rs_mwh": req.degradation_rs_mwh,
            },
            risk_aversion_lambda=req.risk_aversion_lambda,
            metrics=metrics,
            schedule=schedule,
        )

    return api


app = create_app()