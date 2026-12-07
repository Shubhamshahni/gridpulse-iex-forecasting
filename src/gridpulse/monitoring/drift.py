import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from gridpulse.evaluation.final_eval import assign_intraday_regime
from gridpulse.models.calibrate import fit_cqr_margin

matplotlib.use("Agg")


def evaluate_conformal_drift(
    preds_path: Path,
    cal_params_path: Path,
    report_out_path: Path,
    fig_out_path: Path,
    window_days: int = 14,
    min_coverage_pct: float = 72.0,
    max_mae_rs_mwh: float = 750.0,
) -> dict[str, Any]:
    """Audit rolling conformal coverage, point MAE, and solar midday regime drift."""
    df = pd.read_parquet(preds_path).sort_values("timestamp_ist").reset_index(drop=True)
    cal_params = (
        json.loads(cal_params_path.read_text(encoding="utf-8"))
        if cal_params_path.exists()
        else {"cqr_margin_rs_mwh": 166.55, "target_coverage": 0.80}
    )
    frozen_margin = float(cal_params["cqr_margin_rs_mwh"])
    target_cov = float(cal_params.get("target_coverage", 0.80))

    df["delivery_date"] = pd.to_datetime(df["delivery_date"]).dt.tz_localize(None).dt.normalize()
    df["abs_err"] = np.abs(df["pred_mcp"] - df["mcp_rs_mwh"])
    df["bias"] = df["pred_mcp"] - df["mcp_rs_mwh"]
    df["in_cqr"] = (df["mcp_rs_mwh"] >= df["cqr_q10"]) & (df["mcp_rs_mwh"] <= df["cqr_q90"])
    df["regime"] = assign_intraday_regime(df["block_id"])

    daily = (
        df.groupby("delivery_date", sort=True)
        .agg(
            mae=("abs_err", "mean"),
            coverage_pct=("in_cqr", lambda s: 100.0 * float(s.mean())),
            mean_width=("cqr_width", "mean")
            if "cqr_width" in df.columns
            else ("cqr_q90", lambda s: float(np.mean(s - df.loc[s.index, "cqr_q10"]))),
        )
        .reset_index()
    )

    solar_daily = (
        df[df["regime"] == "Solar Midday (10-15)"]
        .groupby("delivery_date", sort=True)["bias"]
        .mean()
        .rename("solar_bias")
        .reset_index()
    )
    daily = daily.merge(solar_daily, on="delivery_date", how="left")

    min_p = max(1, min(window_days, len(daily)))
    daily["roll_mae"] = daily["mae"].rolling(window=window_days, min_periods=min_p).mean()
    daily["roll_cov_pct"] = (
        daily["coverage_pct"].rolling(window=window_days, min_periods=min_p).mean()
    )
    daily["roll_solar_bias"] = (
        daily["solar_bias"].rolling(window=window_days, min_periods=min_p).mean()
    )

    latest = daily.iloc[-1]
    latest_cov = round(float(latest["roll_cov_pct"]), 2)
    latest_mae = round(float(latest["roll_mae"]), 2)
    latest_solar_bias = round(float(latest["roll_solar_bias"]), 2)

    recent_dates = set(daily["delivery_date"].tail(window_days))
    recent_blocks = df[df["delivery_date"].isin(recent_dates)]
    if {"raw_q10", "raw_q90"}.issubset(recent_blocks.columns):
        rec_margin = round(
            fit_cqr_margin(
                y_true=recent_blocks["mcp_rs_mwh"].to_numpy(),
                q_low=recent_blocks["raw_q10"].to_numpy(),
                q_high=recent_blocks["raw_q90"].to_numpy(),
                target_coverage=target_cov,
            ),
            2,
        )
    else:
        rec_margin = round(frozen_margin, 2)

    cov_breach = latest_cov < min_coverage_pct
    mae_breach = latest_mae > max_mae_rs_mwh
    status = "RECALIBRATE_CQR" if (cov_breach or mae_breach) else "HEALTHY"

    fig_out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 1, figsize=(12, 6.4), sharex=True)

    axes[0].plot(
        daily["delivery_date"],
        daily["roll_cov_pct"],
        color="#2ca02c",
        linewidth=2.0,
        label=f"Rolling {window_days}d CQR Coverage (%)",
    )
    axes[0].axhline(
        100.0 * target_cov, color="#1f77b4", linestyle="--", linewidth=1.2, label="80% Target"
    )
    axes[0].axhline(
        min_coverage_pct,
        color="#d62728",
        linestyle=":",
        linewidth=1.4,
        label=f"Alert Floor ({min_coverage_pct:.0f}%)",
    )
    axes[0].set_ylim(40, 100)
    axes[0].set_ylabel("Empirical Coverage (%)")
    axes[0].set_title(f"GridPulse Production Drift Telemetry — Status: {status}")
    axes[0].legend(loc="lower left")
    axes[0].grid(alpha=0.25)

    axes[1].plot(
        daily["delivery_date"],
        daily["roll_mae"],
        color="#1f77b4",
        linewidth=2.0,
        label=f"Rolling {window_days}d Overall MAE",
    )
    axes[1].plot(
        daily["delivery_date"],
        daily["roll_solar_bias"],
        color="#ff7f0e",
        linewidth=1.8,
        label=f"Rolling {window_days}d Solar Midday Bias",
    )
    axes[1].axhline(max_mae_rs_mwh, color="#d62728", linestyle=":", linewidth=1.3, label="MAE Alert")
    axes[1].axhline(0.0, color="black", linewidth=0.8)
    axes[1].set_ylabel("Rs / MWh")
    axes[1].set_xlabel("Delivery Date (IST)")
    axes[1].legend(loc="upper left")
    axes[1].grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(fig_out_path, dpi=150)
    plt.close(fig)

    payload: dict[str, Any] = {
        "status": status,
        "window_days": window_days,
        "evaluated_through_date": str(latest["delivery_date"].date()),
        "total_monitored_days": len(daily),
        "thresholds": {
            "min_coverage_pct": min_coverage_pct,
            "max_mae_rs_mwh": max_mae_rs_mwh,
        },
        "latest_window_metrics": {
            "rolling_coverage_pct": latest_cov,
            "rolling_mae_rs_mwh": latest_mae,
            "rolling_solar_midday_bias_rs_mwh": latest_solar_bias,
        },
        "full_window_averages": {
            "mean_coverage_pct": round(float(daily["coverage_pct"].mean()), 2),
            "mean_mae_rs_mwh": round(float(daily["mae"].mean()), 2),
            "mean_solar_midday_bias_rs_mwh": round(float(daily["solar_bias"].mean()), 2),
        },
        "calibration": {
            "frozen_cqr_margin_rs_mwh": round(frozen_margin, 2),
            "recommended_cqr_margin_rs_mwh": rec_margin,
            "recalibration_required": bool(cov_breach or mae_breach),
        },
    }

    report_out_path.parent.mkdir(parents=True, exist_ok=True)
    report_out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(f"GRIDPULSE DRIFT MONITOR ({len(daily)} days, window={window_days}d):")
    print(f"  Status                 : {status}")
    print(
        f"  Latest {window_days}d Coverage     : {latest_cov:.2f}% "
        f"(floor {min_coverage_pct:.1f}%)"
    )
    print(
        f"  Latest {window_days}d Point MAE    : {latest_mae:.2f} Rs/MWh "
        f"(ceiling {max_mae_rs_mwh:.1f})"
    )
    print(f"  Latest {window_days}d Solar Bias   : {latest_solar_bias:+.2f} Rs/MWh")
    print(
        f"  CQR Margin (Frozen/Rec): +{frozen_margin:.2f} / +{rec_margin:.2f} Rs/MWh"
    )
    print(f"Saved drift report to {report_out_path}")
    print(f"Saved drift chart to {fig_out_path}")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Run M8 conformal & regime drift monitor.")
    parser.add_argument(
        "--preds", type=Path, default=Path("reports/predictions/test_final.parquet")
    )
    parser.add_argument(
        "--cal-params", type=Path, default=Path("reports/calibration_params.json")
    )
    parser.add_argument(
        "--report-out", type=Path, default=Path("reports/drift_report.json")
    )
    parser.add_argument(
        "--fig-out", type=Path, default=Path("reports/figures/m8_drift_monitor.png")
    )
    args = parser.parse_args()
    evaluate_conformal_drift(
        preds_path=args.preds,
        cal_params_path=args.cal_params,
        report_out_path=args.report_out,
        fig_out_path=args.fig_out,
    )


if __name__ == "__main__":
    main()