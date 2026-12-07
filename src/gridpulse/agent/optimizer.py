import argparse
import json
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from scipy.optimize import linprog

matplotlib.use("Agg")


def solve_daily_bess_schedule(
    pred_mcp: np.ndarray,
    q10_mcp: np.ndarray,
    q90_mcp: np.ndarray,
    bess_cfg: dict,
    risk_lambda: float = 0.25,
) -> dict[str, np.ndarray]:
    """Solve 96-block (24h) energy-neutral BESS arbitrage & procurement LP."""
    horizon = len(pred_mcp)
    dt = float(bess_cfg["block_hours"])
    cap = float(bess_cfg["capacity_mwh"])
    p_max = float(bess_cfg["max_power_mw"])
    eta_rt = float(bess_cfg["round_trip_efficiency"])
    eta_ch = float(np.sqrt(eta_rt))
    eta_dis = float(np.sqrt(eta_rt))
    soc_min = cap * float(bess_cfg["soc_min_frac"])
    soc_max = cap * float(bess_cfg["soc_max_frac"])
    soc_init = cap * float(bess_cfg["soc_init_frac"])
    deg_cost = float(bess_cfg["degradation_rs_mwh"])

    upside_risk = np.maximum(0.0, q90_mcp - pred_mcp)
    downside_risk = np.maximum(0.0, pred_mcp - q10_mcp)

    # Risk-adjusted charge cost vs discharge value (Rs/MWh)
    eff_charge_price = pred_mcp + risk_lambda * upside_risk + deg_cost
    eff_discharge_val = pred_mcp - risk_lambda * downside_risk - deg_cost

    # Decision vector x = [p_ch (0..H-1), p_dis (H..2H-1), soc (2H..3H-1)]
    c = np.concatenate(
        [
            eff_charge_price * dt,
            -eff_discharge_val * dt,
            np.zeros(horizon, dtype=np.float64),
        ]
    )

    # Equality constraints:
    # t=0: soc[0] - eta_ch*dt*p_ch[0] + (dt/eta_dis)*p_dis[0] = soc_init
    # t>0: soc[t] - soc[t-1] - eta_ch*dt*p_ch[t] + (dt/eta_dis)*p_dis[t] = 0
    # Terminal neutrality: soc[H-1] = soc_init
    a_eq = np.zeros((horizon + 1, 3 * horizon), dtype=np.float64)
    b_eq = np.zeros(horizon + 1, dtype=np.float64)

    for t in range(horizon):
        a_eq[t, t] = -eta_ch * dt
        a_eq[t, horizon + t] = dt / eta_dis
        a_eq[t, 2 * horizon + t] = 1.0
        if t == 0:
            b_eq[t] = soc_init
        else:
            a_eq[t, 2 * horizon + (t - 1)] = -1.0

    a_eq[horizon, 2 * horizon + (horizon - 1)] = 1.0
    b_eq[horizon] = soc_init

    bounds = (
        [(0.0, p_max)] * horizon
        + [(0.0, p_max)] * horizon
        + [(soc_min, soc_max)] * horizon
    )

    res = linprog(c=c, A_eq=a_eq, b_eq=b_eq, bounds=bounds, method="highs")
    if not res.success:
        raise RuntimeError(f"BESS LP solver failed: {res.message}")

    x = res.x
    return {
        "charge_mw": np.round(x[:horizon], 6),
        "discharge_mw": np.round(x[horizon : 2 * horizon], 6),
        "soc_mwh": np.round(x[2 * horizon :], 6),
    }


def evaluate_realized_pnl(
    actual_mcp: np.ndarray,
    charge_mw: np.ndarray,
    discharge_mw: np.ndarray,
    bess_cfg: dict,
) -> dict[str, float]:
    """Compute realized Rs cashflow after battery degradation on actual IEX MCP."""
    dt = float(bess_cfg["block_hours"])
    deg_cost = float(bess_cfg["degradation_rs_mwh"])

    charge_mwh = charge_mw * dt
    discharge_mwh = discharge_mw * dt
    gross_arb_rs = float(np.sum((discharge_mwh - charge_mwh) * actual_mcp))
    degradation_rs = float(np.sum((charge_mwh + discharge_mwh) * deg_cost))
    net_savings_rs = gross_arb_rs - degradation_rs
    total_discharged_mwh = float(np.sum(discharge_mwh))

    return {
        "net_savings_rs": round(net_savings_rs, 2),
        "gross_arbitrage_rs": round(gross_arb_rs, 2),
        "degradation_cost_rs": round(degradation_rs, 2),
        "discharged_mwh": round(total_discharged_mwh, 2),
        "net_spread_rs_per_mwh": round(
            net_savings_rs / max(total_discharged_mwh, 1e-6), 2
        ),
    }


def run_test_agent_backtest(
    test_preds_path: Path,
    features_path: Path,
    agent_cfg_path: Path,
    summary_out_path: Path,
    signals_out_path: Path,
    fig_out_path: Path,
) -> dict:
    """Backtest procurement & BESS arbitrage strategies across the locked Test split."""
    cfg = yaml.safe_load(agent_cfg_path.read_text(encoding="utf-8"))
    bess_cfg = cfg["bess"]
    risk_lambda = float(cfg["agent"]["risk_aversion_lambda"])
    min_sig_mw = float(cfg["agent"]["min_signal_power_mw"])

    test_df = pd.read_parquet(test_preds_path).sort_values("timestamp_ist").reset_index(drop=True)
    feat_df = pd.read_parquet(
        features_path, columns=["timestamp_ist", "split", "mcp_lag_96"]
    )
    test_df = test_df.merge(
        feat_df[feat_df["split"] == "test"][["timestamp_ist", "mcp_lag_96"]],
        on="timestamp_ist",
        how="inner",
    )

    test_df["delivery_date"] = (
        pd.to_datetime(test_df["delivery_date"]).dt.tz_localize(None).dt.normalize()
    )

    strategies = {
        "naive_yesterday": ("mcp_lag_96", "mcp_lag_96", "mcp_lag_96", 0.0),
        "lgbm_point_only": ("pred_mcp", "pred_mcp", "pred_mcp", 0.0),
        "gridpulse_cqr_risk_aware": ("pred_mcp", "cqr_q10", "cqr_q90", risk_lambda),
        "oracle_perfect_foresight": ("mcp_rs_mwh", "mcp_rs_mwh", "mcp_rs_mwh", 0.0),
    }

    sched_cols: dict[str, list[np.ndarray]] = {
        f"{name}_{k}": []
        for name in strategies
        for k in ("charge_mw", "discharge_mw", "soc_mwh")
    }

    for _, day_df in test_df.groupby("delivery_date", sort=True):
        if len(day_df) != 96:
            raise ValueError(f"Expected 96 blocks per day, got {len(day_df)}")
        for name, (p_col, q10_col, q90_col, lam) in strategies.items():
            sol = solve_daily_bess_schedule(
                pred_mcp=day_df[p_col].to_numpy(dtype=np.float64),
                q10_mcp=day_df[q10_col].to_numpy(dtype=np.float64),
                q90_mcp=day_df[q90_col].to_numpy(dtype=np.float64),
                bess_cfg=bess_cfg,
                risk_lambda=lam,
            )
            sched_cols[f"{name}_charge_mw"].append(sol["charge_mw"])
            sched_cols[f"{name}_discharge_mw"].append(sol["discharge_mw"])
            sched_cols[f"{name}_soc_mwh"].append(sol["soc_mwh"])

    for col_name, chunks in sched_cols.items():
        test_df[col_name] = np.concatenate(chunks)

    # Human-readable procurement & dispatch action signals for GridPulse CQR agent
    ch = test_df["gridpulse_cqr_risk_aware_charge_mw"].to_numpy()
    dis = test_df["gridpulse_cqr_risk_aware_discharge_mw"].to_numpy()
    test_df["dispatch_signal"] = np.where(
        ch >= min_sig_mw,
        "CHARGE / BUY_AGGRESSIVE",
        np.where(dis >= min_sig_mw, "DISCHARGE / CURTAIL_PEAK", "HOLD / BASE_BID"),
    )

    actual_mcp = test_df["mcp_rs_mwh"].to_numpy(dtype=np.float64)
    results: dict[str, dict[str, float]] = {}
    for name in strategies:
        results[name] = evaluate_realized_pnl(
            actual_mcp=actual_mcp,
            charge_mw=test_df[f"{name}_charge_mw"].to_numpy(),
            discharge_mw=test_df[f"{name}_discharge_mw"].to_numpy(),
            bess_cfg=bess_cfg,
        )

    oracle_net = results["oracle_perfect_foresight"]["net_savings_rs"]
    for name in strategies:
        cap_pct = 100.0 * results[name]["net_savings_rs"] / max(oracle_net, 1e-6)
        results[name]["oracle_capture_pct"] = round(cap_pct, 2)

    naive_net = results["naive_yesterday"]["net_savings_rs"]
    gp_net = results["gridpulse_cqr_risk_aware"]["net_savings_rs"]
    gain_vs_naive_pct = 100.0 * (gp_net - naive_net) / max(abs(naive_net), 1e-6)

    n_days = test_df["delivery_date"].nunique()
    print(f"LOCKED TEST BESS ARBITRAGE & PROCUREMENT BACKTEST ({n_days} days, Jul-Nov 2026):")
    for name, m in results.items():
        print(
            f"  {name:26s} -> Net Savings: Rs {m['net_savings_rs']:10,.2f} | "
            f"Discharged: {m['discharged_mwh']:7.1f} MWh | "
            f"Net Spread: Rs {m['net_spread_rs_per_mwh']:6.2f}/MWh | "
            f"Oracle Capture: {m['oracle_capture_pct']:5.1f}%"
        )
    print(f"\nGridPulse Risk-Aware CQR Gain vs. Naive Dispatch: +{gain_vs_naive_pct:.1f}%")

    # Save diagnostic figure: cumulative realized net savings & sample day profile
    fig_out_path.parent.mkdir(parents=True, exist_ok=True)
    dt = float(bess_cfg["block_hours"])
    deg_cost = float(bess_cfg["degradation_rs_mwh"])

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    labels = {
        "naive_yesterday": ("Naive Yesterday Dispatch", "#7f7f7f"),
        "lgbm_point_only": ("LightGBM Point-Only", "#1f77b4"),
        "gridpulse_cqr_risk_aware": ("GridPulse Risk-Aware CQR", "#2ca02c"),
        "oracle_perfect_foresight": ("Perfect-Foresight Oracle", "#d62728"),
    }
    for name, (label, color) in labels.items():
        ch_mwh = test_df[f"{name}_charge_mw"].to_numpy() * dt
        dis_mwh = test_df[f"{name}_discharge_mw"].to_numpy() * dt
        block_pnl = (dis_mwh - ch_mwh) * actual_mcp - (ch_mwh + dis_mwh) * deg_cost
        cum_lakhs = np.cumsum(block_pnl) / 1e5
        axes[0].plot(test_df["timestamp_ist"], cum_lakhs, label=label, color=color, linewidth=1.6)

    axes[0].set_title("Cumulative Realized BESS Net Savings (Jul–Nov 2026)")
    axes[0].set_ylabel("Cumulative Net Savings (Rs Lakhs)")
    axes[0].legend(loc="upper left", fontsize=8.5)
    axes[0].grid(alpha=0.25)

    # Panel 2: Average intraday dispatch schedule vs MCP
    intraday = (
        test_df.groupby("block_id")
        .agg(
            mean_mcp=("mcp_rs_mwh", "mean"),
            mean_ch=("gridpulse_cqr_risk_aware_charge_mw", "mean"),
            mean_dis=("gridpulse_cqr_risk_aware_discharge_mw", "mean"),
        )
        .reset_index()
    )
    hours = intraday["block_id"] * 0.25
    ax2_twin = axes[1].twinx()
    axes[1].bar(
        hours, -intraday["mean_ch"], width=0.22, color="#1f77b4", alpha=0.75, label="Charge (MW)"
    )
    axes[1].bar(
        hours, intraday["mean_dis"], width=0.22, color="#2ca02c", alpha=0.75, label="Discharge (MW)"
    )
    ax2_twin.plot(hours, intraday["mean_mcp"], color="#ff7f0e", linewidth=2.0, label="Mean MCP")
    axes[1].axhline(0.0, color="black", linewidth=0.8)
    axes[1].set_title("Average Intraday GridPulse CQR Dispatch vs. MCP")
    axes[1].set_xlabel("Hour of Day (IST)")
    axes[1].set_ylabel("Battery Power (MW, -Charge / +Discharge)")
    ax2_twin.set_ylabel("Actual MCP (Rs / MWh)")
    axes[1].legend(loc="upper left", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(fig_out_path, dpi=150)
    plt.close(fig)

    payload = {
        "test_days": int(n_days),
        "bess_config": bess_cfg,
        "risk_aversion_lambda": risk_lambda,
        "gain_vs_naive_pct": round(gain_vs_naive_pct, 2),
        "strategies": results,
    }
    summary_out_path.parent.mkdir(parents=True, exist_ok=True)
    summary_out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    signals_out_path.parent.mkdir(parents=True, exist_ok=True)
    keep_cols = [
        "timestamp_ist",
        "delivery_date",
        "block_id",
        "mcp_rs_mwh",
        "pred_mcp",
        "cqr_q10",
        "cqr_q90",
        "gridpulse_cqr_risk_aware_charge_mw",
        "gridpulse_cqr_risk_aware_discharge_mw",
        "gridpulse_cqr_risk_aware_soc_mwh",
        "dispatch_signal",
    ]
    test_df[keep_cols].to_parquet(signals_out_path, index=False)
    print(f"Saved backtest summary to {summary_out_path}")
    print(f"Saved dispatch signals to {signals_out_path}")
    print(f"Saved backtest chart to {fig_out_path}")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Run M6 risk-aware BESS procurement backtest.")
    parser.add_argument(
        "--test-preds", type=Path, default=Path("reports/predictions/test_final.parquet")
    )
    parser.add_argument("--features", type=Path, default=Path("data/processed/features.parquet"))
    parser.add_argument("--config", type=Path, default=Path("configs/agent.yaml"))
    parser.add_argument(
        "--summary-out", type=Path, default=Path("reports/agent_backtest_summary.json")
    )
    parser.add_argument(
        "--signals-out",
        type=Path,
        default=Path("reports/predictions/test_dispatch_signals.parquet"),
    )
    parser.add_argument(
        "--fig-out", type=Path, default=Path("reports/figures/m6_dispatch_backtest.png")
    )
    args = parser.parse_args()
    run_test_agent_backtest(
        test_preds_path=args.test_preds,
        features_path=args.features,
        agent_cfg_path=args.config,
        summary_out_path=args.summary_out,
        signals_out_path=args.signals_out,
        fig_out_path=args.fig_out,
    )


if __name__ == "__main__":
    main()