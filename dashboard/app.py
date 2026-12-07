import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from gridpulse.agent.optimizer import evaluate_realized_pnl, solve_daily_bess_schedule
from gridpulse.models.registry import load_bundle, predict_96_blocks

st.set_page_config(
    page_title="GridPulse — IEX DAM Forecast & BESS Dispatch",
    page_icon="⚡",
    layout="wide",
)


@st.cache_resource
def get_bundle(path_str: str) -> dict:
    return load_bundle(Path(path_str))


@st.cache_data
def get_features(path_str: str) -> pd.DataFrame:
    df = pd.read_parquet(path_str)
    df["_date_str"] = pd.to_datetime(df["delivery_date"]).dt.tz_localize(None).dt.strftime(
        "%Y-%m-%d"
    )
    return df


def main() -> None:
    st.title("⚡ GridPulse: Day-Ahead IEX DAM Price Forecast & BESS Dispatch Agent")
    st.caption(
        "Strict pre-10:00 AM IST bidding cutoff | LightGBM + Split-Conformal CQR + HiGHS LP"
    )

    bundle_path = Path("artifacts/gridpulse_bundle.joblib")
    features_path = Path("data/processed/features.parquet")
    drift_path = Path("reports/drift_report.json")
    backtest_path = Path("reports/agent_backtest_summary.json")

    if not bundle_path.exists() or not features_path.exists():
        st.error(
            "Missing model bundle or feature table. Run `python -m gridpulse.models.registry` first."
        )
        return

    bundle = get_bundle(str(bundle_path))
    feat_df = get_features(str(features_path))
    test_dates = sorted(feat_df.loc[feat_df["split"] == "test", "_date_str"].unique().tolist())
    all_dates = sorted(feat_df["_date_str"].unique().tolist())
    date_options = test_dates if test_dates else all_dates

    # Sidebar controls
    st.sidebar.header("1. Delivery Date & Bidding Gate")
    mode = st.sidebar.radio(
        "Input Mode",
        options=["Backtest Archive (2022–Nov 2026)", "Live Pre-10:00 AM IST Upload"],
    )

    if mode == "Backtest Archive (2022–Nov 2026)":
        selected_date = st.sidebar.selectbox(
            "Target Delivery Date (Day D+1)",
            options=date_options,
            index=len(date_options) - 1,
        )
        day_df = feat_df[feat_df["_date_str"] == selected_date].copy()
    else:
        picked_date = st.sidebar.date_input("Target Delivery Date (Day D+1)")
        selected_date = picked_date.strftime("%Y-%m-%d")

        template_cols = ["block_id", "timestamp_ist", *bundle["feature_cols"]]
        sample_csv = (
            feat_df.tail(96)[template_cols]
            .assign(
                timestamp_ist=pd.date_range(
                    f"{selected_date} 00:00", periods=96, freq="15min", tz="Asia/Kolkata"
                ).astype(str)
            )
            .to_csv(index=False)
            .encode("utf-8")
        )
        st.sidebar.download_button(
            label="Download Sample 96-Block Template CSV",
            data=sample_csv,
            file_name=f"gridpulse_features_template_{selected_date}.csv",
            mime="text/csv",
        )
        uploaded = st.sidebar.file_uploader(
            "Upload 96-Block Feature File (CSV or JSON)", type=["csv", "json"]
        )
        if uploaded is None:
            st.info(
                f"Upload a 96-block pre-10:00 AM IST feature CSV/JSON for **{selected_date}** "
                "(or download the sample template from the sidebar to test live inference)."
            )
            return
        day_df = (
            pd.read_csv(uploaded)
            if uploaded.name.lower().endswith(".csv")
            else pd.DataFrame(json.loads(uploaded.getvalue().decode("utf-8")))
        )

    st.sidebar.header("2. Industrial BESS Parameters")
    cap_mwh = st.sidebar.slider(
        "Battery Capacity (MWh)", min_value=2.0, max_value=50.0, value=10.0, step=1.0
    )
    max_mw = st.sidebar.slider(
        "Max Charge/Discharge Power (MW)", min_value=0.5, max_value=15.0, value=2.5, step=0.5
    )
    eta_rt = (
        st.sidebar.slider("Round-Trip Efficiency (%)", min_value=75, max_value=96, value=88, step=1)
        / 100.0
    )
    deg_cost = st.sidebar.number_input(
        "Degradation Cost (Rs/MWh)", min_value=0.0, max_value=1500.0, value=350.0, step=25.0
    )
    risk_lambda = st.sidebar.slider(
        "CQR Risk Aversion (lambda)", min_value=0.0, max_value=1.0, value=0.25, step=0.05
    )

    try:
        preds = predict_96_blocks(bundle, day_df)
    except ValueError as exc:
        st.error(f"Invalid 96-block payload: {exc}")
        return

    bess_cfg = {
        "capacity_mwh": cap_mwh,
        "max_power_mw": max_mw,
        "round_trip_efficiency": eta_rt,
        "soc_min_frac": 0.10,
        "soc_max_frac": 0.90,
        "soc_init_frac": 0.50,
        "degradation_rs_mwh": deg_cost,
        "block_hours": 0.25,
    }

    sol = solve_daily_bess_schedule(
        pred_mcp=preds["pred_mcp"].to_numpy(dtype=np.float64),
        q10_mcp=preds["cqr_q10"].to_numpy(dtype=np.float64),
        q90_mcp=preds["cqr_q90"].to_numpy(dtype=np.float64),
        bess_cfg=bess_cfg,
        risk_lambda=risk_lambda,
    )

    preds["charge_mw"] = np.round(sol["charge_mw"], 3)
    preds["discharge_mw"] = np.round(sol["discharge_mw"], 3)
    preds["soc_mwh"] = np.round(sol["soc_mwh"], 3)
    preds["dispatch_signal"] = np.where(
        preds["charge_mw"] >= 0.10,
        "CHARGE / BUY_AGGRESSIVE",
        np.where(preds["discharge_mw"] >= 0.10, "DISCHARGE / CURTAIL_PEAK", "HOLD / BASE_BID"),
    )

    exp_pnl = evaluate_realized_pnl(
        actual_mcp=preds["pred_mcp"].to_numpy(dtype=np.float64),
        charge_mw=sol["charge_mw"],
        discharge_mw=sol["discharge_mw"],
        bess_cfg=bess_cfg,
    )

    has_actual = "actual_mcp" in preds.columns
    real_pnl = (
        evaluate_realized_pnl(
            actual_mcp=preds["actual_mcp"].to_numpy(dtype=np.float64),
            charge_mw=sol["charge_mw"],
            discharge_mw=sol["discharge_mw"],
            bess_cfg=bess_cfg,
        )
        if has_actual
        else None
    )

    # Top KPI row
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Forecast Mean MCP", f"₹{preds['pred_mcp'].mean():,.0f} / MWh")
    c2.metric("Expected Net Savings", f"₹{exp_pnl['net_savings_rs']:,.0f}")
    if real_pnl is not None:
        c3.metric("Realized Net Savings", f"₹{real_pnl['net_savings_rs']:,.0f}")
    else:
        c3.metric("Discharged Volume", f"{exp_pnl['discharged_mwh']:.2f} MWh")
    c4.metric(
        "CQR Margin Applied",
        f"+₹{bundle['cqr_margin_rs_mwh']:.2f} / MWh",
    )

    # Interactive 2-panel Plotly chart with clean top margin above subplot title
    hours = preds["block_id"] * 0.25
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.12,
        subplot_titles=(
            f"15-Minute IEX DAM Price Forecast & 80% Conformal Interval ({selected_date})",
            "Optimal Risk-Aware BESS Dispatch (MW) & State of Charge (MWh)",
        ),
        specs=[[{"secondary_y": False}], [{"secondary_y": True}]],
    )

    fig.add_trace(
        go.Scatter(
            x=hours,
            y=preds["cqr_q90"],
            mode="lines",
            line={"width": 0},
            name="CQR Upper (q90)",
            showlegend=False,
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=hours,
            y=preds["cqr_q10"],
            mode="lines",
            line={"width": 0},
            fill="tonexty",
            fillcolor="rgba(31, 119, 180, 0.18)",
            name="80% Conformal Band",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=hours,
            y=preds["pred_mcp"],
            mode="lines",
            line={"color": "#1f77b4", "width": 2.4},
            name="GridPulse Point Forecast",
        ),
        row=1,
        col=1,
    )
    if has_actual:
        fig.add_trace(
            go.Scatter(
                x=hours,
                y=preds["actual_mcp"],
                mode="lines",
                line={"color": "#ff7f0e", "width": 1.8, "dash": "dot"},
                name="Actual Clearing MCP",
            ),
            row=1,
            col=1,
        )

    fig.add_trace(
        go.Bar(
            x=hours,
            y=-preds["charge_mw"],
            name="Charge Power (-MW)",
            marker_color="#1f77b4",
            opacity=0.75,
        ),
        row=2,
        col=1,
        secondary_y=False,
    )
    fig.add_trace(
        go.Bar(
            x=hours,
            y=preds["discharge_mw"],
            name="Discharge Power (+MW)",
            marker_color="#2ca02c",
            opacity=0.75,
        ),
        row=2,
        col=1,
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=hours,
            y=preds["soc_mwh"],
            mode="lines",
            line={"color": "#d62728", "width": 2.2},
            name="Battery SoC (MWh)",
        ),
        row=2,
        col=1,
        secondary_y=True,
    )

    fig.update_yaxes(title_text="MCP (Rs / MWh)", row=1, col=1)
    fig.update_yaxes(title_text="Power (MW)", row=2, col=1, secondary_y=False)
    fig.update_yaxes(title_text="SoC (MWh)", row=2, col=1, secondary_y=True)
    fig.update_xaxes(title_text="Hour of Day (IST)", row=2, col=1)
    fig.update_layout(
        height=640,
        hovermode="x unified",
        margin={"t": 95, "b": 40, "l": 55, "r": 55},
        legend={"orientation": "h", "y": 1.13, "yanchor": "bottom", "x": 0.0},
    )
    st.plotly_chart(fig, use_container_width=True)

    # Exportable pre-10:00 AM IST bid sheet + Telemetry tabs
    tab_sched, tab_drift, tab_bench = st.tabs(
        [
            "📋 96-Block IEX DAM Bid Schedule",
            "📡 Conformal Drift Telemetry",
            "🏆 Locked Test Benchmarks",
        ]
    )

    with tab_sched:
        st.dataframe(preds, use_container_width=True, height=300)
        csv_bytes = preds.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Download 96-Block Bid & Dispatch CSV",
            data=csv_bytes,
            file_name=f"gridpulse_schedule_{selected_date}.csv",
            mime="text/csv",
        )

    with tab_drift:
        if drift_path.exists():
            drift = json.loads(drift_path.read_text(encoding="utf-8"))
            d1, d2, d3 = st.columns(3)
            d1.metric("Drift Status", drift["status"])
            d2.metric(
                "Rolling 14d Coverage",
                f"{drift['latest_window_metrics']['rolling_coverage_pct']:.2f}%",
            )
            d3.metric(
                "Rolling 14d MAE",
                f"₹{drift['latest_window_metrics']['rolling_mae_rs_mwh']:.2f} / MWh",
            )
            st.json(drift)
        else:
            st.info("Run `python -m gridpulse.monitoring.drift` to generate drift telemetry.")

    with tab_bench:
        if backtest_path.exists():
            bt = json.loads(backtest_path.read_text(encoding="utf-8"))
            st.json(bt["strategies"])


if __name__ == "__main__":
    main()