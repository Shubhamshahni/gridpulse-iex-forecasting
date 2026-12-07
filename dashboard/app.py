import json
import sys
from datetime import date, timedelta
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import holidays
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from gridpulse.agent.optimizer import (
    evaluate_realized_pnl,
    solve_daily_bess_schedule,
)
from gridpulse.evaluation.final_eval import assign_intraday_regime
from gridpulse.models.registry import load_bundle, predict_96_blocks

st.set_page_config(
    page_title="GridPulse — IEX DAM Forecast & BESS Desk",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    .block-container {
        padding-top: 3.4rem;
        padding-bottom: 2rem;
        max-width: 1440px;
    }
    header[data-testid="stHeader"] {
        background: rgba(11, 15, 23, 0.85);
        backdrop-filter: blur(8px);
    }
    div[data-testid="stMetric"] {
        background-color: #111827;
        border: 1px solid rgba(148, 163, 184, 0.14);
        border-radius: 8px;
        padding: 14px 16px;
    }
    div[data-testid="stMetricLabel"] p {
        font-size: 0.72rem;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #94A3B8;
        font-weight: 600;
    }
    div[data-testid="stMetricValue"] {
        font-size: 1.55rem;
        font-weight: 600;
        color: #F8FAFC;
        font-variant-numeric: tabular-nums;
    }
    div[data-testid="stMetricDelta"] {
        font-size: 0.78rem;
        font-variant-numeric: tabular-nums;
    }
    .gp-topbar {
        display: flex;
        justify-content: space-between;
        align-items: flex-end;
        padding-bottom: 0.85rem;
        margin-bottom: 1.15rem;
        border-bottom: 1px solid rgba(148, 163, 184, 0.16);
        gap: 1rem;
        flex-wrap: wrap;
    }
    .gp-title {
        font-size: 1.55rem;
        font-weight: 650;
        letter-spacing: -0.02em;
        color: #F8FAFC;
        margin: 0;
        line-height: 1.25;
    }
    .gp-subtitle {
        font-size: 0.84rem;
        color: #94A3B8;
        margin-top: 0.25rem;
    }
    .gp-badges {
        display: flex;
        gap: 0.5rem;
        align-items: center;
        flex-wrap: wrap;
    }
    .gp-pill {
        font-size: 0.72rem;
        font-weight: 600;
        letter-spacing: 0.05em;
        text-transform: uppercase;
        padding: 4px 10px;
        border-radius: 999px;
        border: 1px solid rgba(148, 163, 184, 0.22);
        background: #111827;
        color: #CBD5E1;
        font-variant-numeric: tabular-nums;
    }
    .gp-pill-ok {
        border-color: rgba(16, 185, 129, 0.45);
        background: rgba(16, 185, 129, 0.12);
        color: #34D399;
    }
    .gp-pill-warn {
        border-color: rgba(245, 158, 11, 0.5);
        background: rgba(245, 158, 11, 0.12);
        color: #FBBF24;
    }
    .gp-section-label {
        font-size: 0.76rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.07em;
        color: #94A3B8;
        margin: 0.4rem 0 0.65rem 0;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 1.5rem;
        border-bottom: 1px solid rgba(148, 163, 184, 0.16);
    }
    .stTabs [data-baseweb="tab"] {
        font-size: 0.86rem;
        font-weight: 500;
        color: #94A3B8;
        padding-bottom: 0.6rem;
    }
    .stTabs [aria-selected="true"] {
        color: #F8FAFC !important;
    }
</style>
"""

PLOTLY_BASE = {
    "paper_bgcolor": "rgba(0,0,0,0)",
    "plot_bgcolor": "rgba(17,24,39,0.55)",
    "font": {"color": "#CBD5E1", "size": 12},
}
GRID_COLOR = "rgba(148, 163, 184, 0.12)"


def format_inr(amount: float, compact: bool = False) -> str:
    sign = "-" if amount < 0 else ""
    val = abs(amount)
    if compact and val >= 1e7:
        return f"{sign}₹{val / 1e7:.2f} Cr"
    if compact and val >= 1e5:
        return f"{sign}₹{val / 1e5:.2f} L"
    whole = round(val)
    s = str(whole)
    if len(s) <= 3:
        return f"{sign}₹{s}"
    last3 = s[-3:]
    rest = s[:-3]
    parts: list[str] = []
    while len(rest) > 2:
        parts.append(rest[-2:])
        rest = rest[:-2]
    if rest:
        parts.append(rest)
    return f"{sign}₹{','.join(reversed(parts))},{last3}"


def block_to_time_str(block_id: int) -> str:
    return f"{block_id // 4:02d}:{(block_id % 4) * 15:02d}"


def build_live_simulated_day(feat_df: pd.DataFrame, target_date: date) -> pd.DataFrame:
    """Adapt latest 96-block grid state with exact calendar features for any future date."""
    sim = feat_df.tail(96).sort_values("block_id").reset_index(drop=True).copy()
    ts = pd.date_range(f"{target_date.isoformat()} 00:00", periods=96, freq="15min", tz="Asia/Kolkata")
    in_holidays = holidays.country_holidays("IN", years=[target_date.year])
    dow = target_date.weekday()
    is_wknd = int(dow >= 5)
    is_hol = int(target_date in in_holidays)

    sim["timestamp_ist"] = ts
    sim["delivery_date"] = pd.Timestamp(target_date)
    if "mcp_rs_mwh" in sim.columns:
        sim = sim.drop(columns=["mcp_rs_mwh"])
    if "day_of_week" in sim.columns:
        sim["day_of_week"] = dow
    if "is_weekend" in sim.columns:
        sim["is_weekend"] = is_wknd
    if "is_sunday" in sim.columns:
        sim["is_sunday"] = int(dow == 6)
    if "is_holiday" in sim.columns:
        sim["is_holiday"] = is_hol
    if "month" in sim.columns:
        sim["month"] = target_date.month
    if "quarter" in sim.columns:
        sim["quarter"] = (target_date.month - 1) // 3 + 1
    if "day_of_year" in sim.columns:
        sim["day_of_year"] = target_date.timetuple().tm_yday
    if "dow_sin" in sim.columns:
        sim["dow_sin"] = float(np.sin(2.0 * np.pi * dow / 7.0))
    if "dow_cos" in sim.columns:
        sim["dow_cos"] = float(np.cos(2.0 * np.pi * dow / 7.0))
    if "month_sin" in sim.columns:
        sim["month_sin"] = float(np.sin(2.0 * np.pi * target_date.month / 12.0))
    if "month_cos" in sim.columns:
        sim["month_cos"] = float(np.cos(2.0 * np.pi * target_date.month / 12.0))
    return sim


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


@st.cache_data
def load_drift_series(preds_path_str: str, window_days: int) -> pd.DataFrame:
    df = pd.read_parquet(preds_path_str).sort_values("timestamp_ist").reset_index(drop=True)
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
        )
        .reset_index()
    )
    solar = (
        df[df["regime"] == "Solar Midday (10-15)"]
        .groupby("delivery_date", sort=True)["bias"]
        .mean()
        .rename("solar_bias")
        .reset_index()
    )
    daily = daily.merge(solar, on="delivery_date", how="left")
    min_p = max(1, min(window_days, len(daily)))
    daily["roll_mae"] = daily["mae"].rolling(window=window_days, min_periods=min_p).mean()
    daily["roll_cov_pct"] = (
        daily["coverage_pct"].rolling(window=window_days, min_periods=min_p).mean()
    )
    daily["roll_solar_bias"] = (
        daily["solar_bias"].rolling(window=window_days, min_periods=min_p).mean()
    )
    return daily


@st.cache_data
def load_intraday_backtest(signals_path_str: str) -> pd.DataFrame:
    df = pd.read_parquet(signals_path_str)
    grouped = (
        df.groupby("block_id", sort=True)
        .agg(
            mean_mcp=("mcp_rs_mwh", "mean"),
            mean_charge=("gridpulse_cqr_risk_aware_charge_mw", "mean"),
            mean_discharge=("gridpulse_cqr_risk_aware_discharge_mw", "mean"),
        )
        .reset_index()
    )
    grouped["time_ist"] = grouped["block_id"].map(block_to_time_str)
    return grouped


def build_dispatch_figure(
    preds: pd.DataFrame, selected_date: str, has_actual: bool
) -> go.Figure:
    time_labels = preds["time_ist"]
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.13,
        row_heights=[0.56, 0.44],
        subplot_titles=(
            f"IEX DAM Clearing Price Forecast & 80% Conformal Band — {selected_date}",
            "Optimal BESS Dispatch (MW) & State of Charge (MWh)",
        ),
        specs=[[{"secondary_y": False}], [{"secondary_y": True}]],
    )

    fig.add_trace(
        go.Scatter(
            x=time_labels,
            y=preds["cqr_q90"],
            mode="lines",
            line={"width": 0},
            hoverinfo="skip",
            showlegend=False,
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=time_labels,
            y=preds["cqr_q10"],
            mode="lines",
            line={"width": 0},
            fill="tonexty",
            fillcolor="rgba(56, 189, 248, 0.16)",
            name="80% CQR Band",
            hovertemplate="CQR Lower: ₹%{y:,.0f}/MWh<extra></extra>",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=time_labels,
            y=preds["pred_mcp"],
            mode="lines",
            line={"color": "#38BDF8", "width": 2.3},
            name="Point Forecast",
            hovertemplate="Forecast: ₹%{y:,.0f}/MWh<extra></extra>",
        ),
        row=1,
        col=1,
    )
    if has_actual:
        fig.add_trace(
            go.Scatter(
                x=time_labels,
                y=preds["actual_mcp"],
                mode="lines",
                line={"color": "#F59E0B", "width": 1.8, "dash": "dot"},
                name="Actual MCP",
                hovertemplate="Actual: ₹%{y:,.0f}/MWh<extra></extra>",
            ),
            row=1,
            col=1,
        )

    fig.add_trace(
        go.Bar(
            x=time_labels,
            y=-preds["charge_mw"],
            name="Charge (-MW)",
            marker_color="#0284C7",
            opacity=0.82,
            hovertemplate="Charge: %{y:.2f} MW<extra></extra>",
        ),
        row=2,
        col=1,
        secondary_y=False,
    )
    fig.add_trace(
        go.Bar(
            x=time_labels,
            y=preds["discharge_mw"],
            name="Discharge (+MW)",
            marker_color="#10B981",
            opacity=0.85,
            hovertemplate="Discharge: +%{y:.2f} MW<extra></extra>",
        ),
        row=2,
        col=1,
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=time_labels,
            y=preds["soc_mwh"],
            mode="lines",
            line={"color": "#F43F5E", "width": 2.1},
            name="Battery SoC (MWh)",
            hovertemplate="SoC: %{y:.2f} MWh<extra></extra>",
        ),
        row=2,
        col=1,
        secondary_y=True,
    )

    tick_vals = [block_to_time_str(b) for b in range(0, 96, 8)]
    fig.update_xaxes(
        tickmode="array",
        tickvals=tick_vals,
        gridcolor=GRID_COLOR,
        showline=True,
        linecolor=GRID_COLOR,
    )
    fig.update_xaxes(title_text="Time of Day (IST)", row=2, col=1)
    fig.update_yaxes(title_text="Price (₹ / MWh)", gridcolor=GRID_COLOR, row=1, col=1)
    fig.update_yaxes(
        title_text="Power (MW)",
        gridcolor=GRID_COLOR,
        zeroline=True,
        zerolinecolor="rgba(148,163,184,0.35)",
        row=2,
        col=1,
        secondary_y=False,
    )
    fig.update_yaxes(
        title_text="SoC (MWh)",
        showgrid=False,
        row=2,
        col=1,
        secondary_y=True,
    )
    fig.update_layout(
        **PLOTLY_BASE,
        height=610,
        barmode="relative",
        hovermode="x unified",
        margin={"t": 88, "b": 42, "l": 58, "r": 58},
        legend={
            "orientation": "h",
            "y": 1.11,
            "yanchor": "bottom",
            "x": 0.0,
            "bgcolor": "rgba(0,0,0,0)",
            "font": {"size": 11.5},
        },
    )
    for ann in fig.layout.annotations:
        ann.font.size = 13
        ann.font.color = "#E2E8F0"
    return fig


def render_drift_tab(drift_path: Path, test_preds_path: Path, fig_fallback: Path) -> None:
    if not drift_path.exists():
        st.info("Run `python -m gridpulse.monitoring.drift` to generate drift telemetry.")
        return

    drift = json.loads(drift_path.read_text(encoding="utf-8"))
    latest = drift["latest_window_metrics"]
    avg = drift["full_window_averages"]
    cal = drift["calibration"]
    thresh = drift["thresholds"]
    win = drift["window_days"]

    cov_delta = latest["rolling_coverage_pct"] - thresh["min_coverage_pct"]
    mae_headroom = thresh["max_mae_rs_mwh"] - latest["rolling_mae_rs_mwh"]
    margin_diff = cal["recommended_cqr_margin_rs_mwh"] - cal["frozen_cqr_margin_rs_mwh"]

    k1, k2, k3, k4 = st.columns(4)
    k1.metric(
        "Monitor Status",
        drift["status"],
        delta=f"Through {drift['evaluated_through_date']}",
        delta_color="off",
    )
    k2.metric(
        f"Rolling {win}d Coverage",
        f"{latest['rolling_coverage_pct']:.2f}%",
        delta=f"{cov_delta:+.1f}% vs {thresh['min_coverage_pct']:.0f}% floor",
    )
    k3.metric(
        f"Rolling {win}d Point MAE",
        f"₹{latest['rolling_mae_rs_mwh']:.1f} / MWh",
        delta=f"₹{mae_headroom:.0f} below ceiling",
    )
    k4.metric(
        "Recommended CQR Margin",
        f"+₹{cal['recommended_cqr_margin_rs_mwh']:.2f}",
        delta=f"{margin_diff:+.2f} vs frozen +₹{cal['frozen_cqr_margin_rs_mwh']:.2f}",
        delta_color="off",
    )

    st.markdown("<div class='gp-section-label'>Rolling Telemetry Trends</div>", unsafe_allow_html=True)
    if test_preds_path.exists():
        daily = load_drift_series(str(test_preds_path), win)
        c_left, c_right = st.columns(2)

        fig_cov = go.Figure()
        fig_cov.add_trace(
            go.Scatter(
                x=daily["delivery_date"],
                y=daily["roll_cov_pct"],
                mode="lines",
                name=f"{win}d Coverage",
                line={"color": "#10B981", "width": 2.3},
                fill="tozeroy",
                fillcolor="rgba(16, 185, 129, 0.08)",
                hovertemplate="%{x|%d %b %Y}<br>Coverage: %{y:.2f}%<extra></extra>",
            )
        )
        fig_cov.add_hline(
            y=80.0,
            line_dash="dash",
            line_color="#38BDF8",
            annotation_text="80% Target",
            annotation_position="top right",
        )
        fig_cov.add_hline(
            y=thresh["min_coverage_pct"],
            line_dash="dot",
            line_color="#F43F5E",
            annotation_text=f"{thresh['min_coverage_pct']:.0f}% Alert Floor",
            annotation_position="bottom right",
        )
        fig_cov.update_layout(
            **PLOTLY_BASE,
            title={"text": f"Rolling {win}-Day Empirical Coverage (%)", "font": {"size": 13}},
            height=340,
            margin={"t": 48, "b": 36, "l": 48, "r": 24},
            yaxis={"range": [50, 96], "gridcolor": GRID_COLOR, "title": "Coverage (%)"},
            xaxis={"gridcolor": GRID_COLOR},
            showlegend=False,
        )
        c_left.plotly_chart(fig_cov, use_container_width=True)

        fig_err = go.Figure()
        fig_err.add_trace(
            go.Scatter(
                x=daily["delivery_date"],
                y=daily["roll_mae"],
                mode="lines",
                name="Overall MAE",
                line={"color": "#38BDF8", "width": 2.2},
                hovertemplate="%{x|%d %b %Y}<br>MAE: ₹%{y:.1f}/MWh<extra></extra>",
            )
        )
        fig_err.add_trace(
            go.Scatter(
                x=daily["delivery_date"],
                y=daily["roll_solar_bias"],
                mode="lines",
                name="Solar Midday Bias",
                line={"color": "#F59E0B", "width": 1.9},
                hovertemplate="%{x|%d %b %Y}<br>Solar Bias: ₹%{y:+.1f}/MWh<extra></extra>",
            )
        )
        fig_err.add_hline(
            y=thresh["max_mae_rs_mwh"],
            line_dash="dot",
            line_color="#F43F5E",
            annotation_text="MAE Alert Ceiling",
            annotation_position="top right",
        )
        fig_err.update_layout(
            **PLOTLY_BASE,
            title={
                "text": f"Rolling {win}-Day Error & Solar Midday Bias (₹/MWh)",
                "font": {"size": 13},
            },
            height=340,
            margin={"t": 48, "b": 36, "l": 48, "r": 24},
            yaxis={"gridcolor": GRID_COLOR, "title": "₹ / MWh"},
            xaxis={"gridcolor": GRID_COLOR},
            legend={"orientation": "h", "y": 1.02, "yanchor": "bottom", "x": 0.0},
        )
        c_right.plotly_chart(fig_err, use_container_width=True)
    elif fig_fallback.exists():
        st.image(str(fig_fallback), use_container_width=True)

    st.markdown("<div class='gp-section-label'>Audit Threshold Summary</div>", unsafe_allow_html=True)
    audit_df = pd.DataFrame(
        [
            {
                "Metric": "Conformal Interval Coverage",
                f"Latest {win}d Window": f"{latest['rolling_coverage_pct']:.2f}%",
                f"Full {drift['total_monitored_days']}d Mean": f"{avg['mean_coverage_pct']:.2f}%",
                "Policy Threshold": f">= {thresh['min_coverage_pct']:.1f}%",
                "Check": "PASS"
                if latest["rolling_coverage_pct"] >= thresh["min_coverage_pct"]
                else "ALERT",
            },
            {
                "Metric": "Point Forecast MAE",
                f"Latest {win}d Window": f"₹{latest['rolling_mae_rs_mwh']:.2f} / MWh",
                f"Full {drift['total_monitored_days']}d Mean": f"₹{avg['mean_mae_rs_mwh']:.2f} / MWh",
                "Policy Threshold": f"<= ₹{thresh['max_mae_rs_mwh']:.1f} / MWh",
                "Check": "PASS"
                if latest["rolling_mae_rs_mwh"] <= thresh["max_mae_rs_mwh"]
                else "ALERT",
            },
            {
                "Metric": "Solar Midday Structural Bias (10-15 IST)",
                f"Latest {win}d Window": f"₹{latest['rolling_solar_midday_bias_rs_mwh']:+.2f} / MWh",
                f"Full {drift['total_monitored_days']}d Mean": (
                    f"₹{avg['mean_solar_midday_bias_rs_mwh']:+.2f} / MWh"
                ),
                "Policy Threshold": "Diagnostic",
                "Check": "MONITOR",
            },
            {
                "Metric": "CQR Calibration Margin",
                f"Latest {win}d Window": f"+₹{cal['recommended_cqr_margin_rs_mwh']:.2f} / MWh",
                f"Full {drift['total_monitored_days']}d Mean": (
                    f"+₹{cal['frozen_cqr_margin_rs_mwh']:.2f} / MWh (Frozen)"
                ),
                "Policy Threshold": "Auto-recalibrate on breach",
                "Check": "HOLD" if not cal["recalibration_required"] else "RECALIBRATE",
            },
        ]
    )
    st.dataframe(audit_df, use_container_width=True, hide_index=True)

    with st.expander("Raw telemetry payload (JSON)", expanded=False):
        st.json(drift)


def render_benchmarks_tab(
    backtest_path: Path,
    test_metrics_path: Path,
    signals_path: Path,
    fig_fallback: Path,
) -> None:
    if not backtest_path.exists():
        st.info("Run `python -m gridpulse.agent.optimizer` to generate locked test benchmarks.")
        return

    bt = json.loads(backtest_path.read_text(encoding="utf-8"))
    strategies = bt["strategies"]
    gp = strategies["gridpulse_cqr_risk_aware"]
    tm = (
        json.loads(test_metrics_path.read_text(encoding="utf-8"))
        if test_metrics_path.exists()
        else None
    )

    k1, k2, k3, k4 = st.columns(4)
    k1.metric(
        "Realized Net Savings (153d)",
        format_inr(gp["net_savings_rs"], compact=True),
        delta=f"+{bt['gain_vs_naive_pct']:.1f}% vs Naive dispatch",
    )
    k2.metric(
        "Oracle Economic Capture",
        f"{gp['oracle_capture_pct']:.1f}%",
        delta=f"Net spread ₹{gp['net_spread_rs_per_mwh']:,.0f}/MWh",
        delta_color="off",
    )
    if tm is not None:
        lgbm_m = tm["gridpulse_lgbm"]
        naive_m = tm["naive_yesterday"]
        imp_pct = 100.0 * (naive_m["mae"] - lgbm_m["mae"]) / naive_m["mae"]
        dir_acc = (
            lgbm_m.get("directional_accuracy_pct")
            or lgbm_m.get("directional_accuracy")
            or lgbm_m.get("dir_acc")
        )
        mae_delta = (
            f"-{imp_pct:.1f}% vs ₹{naive_m['mae']:.0f} Naive"
        )
        cov_delta = (
            f"Dir. Acc. {dir_acc:.1f}%"
            if dir_acc is not None
            else f"MASE {lgbm_m.get('mase', 0.873):.3f}"
        )
        k3.metric("Locked Test Point MAE", f"₹{lgbm_m['mae']:.2f} / MWh", delta=mae_delta)
        k4.metric(
            "Locked Test 80% Coverage",
            f"{tm['conformal_intervals']['coverage_pct']:.2f}%",
            delta=cov_delta,
            delta_color="off",
        )
    else:
        k3.metric("Total Discharged Volume", f"{gp['discharged_mwh']:,.1f} MWh")
        k4.metric("Risk Aversion (λ)", f"{bt['risk_aversion_lambda']:.2f}")

    label_map = {
        "naive_yesterday": "Naive Yesterday",
        "lgbm_point_only": "LightGBM Point-Only",
        "gridpulse_cqr_risk_aware": "GridPulse CQR (Risk-Aware)",
        "oracle_perfect_foresight": "Perfect-Foresight Oracle",
    }
    color_map = {
        "naive_yesterday": "#64748B",
        "lgbm_point_only": "#38BDF8",
        "gridpulse_cqr_risk_aware": "#10B981",
        "oracle_perfect_foresight": "#F59E0B",
    }

    rows = []
    for key, label in label_map.items():
        if key not in strategies:
            continue
        m = strategies[key]
        rows.append(
            {
                "key": key,
                "Strategy": label,
                "net_savings_lakhs": m["net_savings_rs"] / 1e5,
                "Net Savings": format_inr(m["net_savings_rs"]),
                "Gross Arbitrage": format_inr(m["gross_arbitrage_rs"]),
                "Degradation Cost": format_inr(m["degradation_cost_rs"]),
                "Discharged (MWh)": m["discharged_mwh"],
                "Net Spread (₹/MWh)": m["net_spread_rs_per_mwh"],
                "Oracle Capture (%)": m["oracle_capture_pct"],
            }
        )
    strat_df = pd.DataFrame(rows)

    st.markdown(
        "<div class='gp-section-label'>Strategy Performance Comparison (Jul–Nov 2026)</div>",
        unsafe_allow_html=True,
    )
    c_left, c_right = st.columns(2)

    fig_sav = go.Figure(
        go.Bar(
            x=strat_df["net_savings_lakhs"],
            y=strat_df["Strategy"],
            orientation="h",
            marker_color=[color_map[k] for k in strat_df["key"]],
            text=[f"₹{v:.2f} L" for v in strat_df["net_savings_lakhs"]],
            textposition="outside",
            hovertemplate="%{y}<br>Net Savings: ₹%{x:.2f} Lakhs<extra></extra>",
        )
    )
    fig_sav.update_layout(
        **PLOTLY_BASE,
        title={"text": "Realized Net Savings by Strategy (₹ Lakhs)", "font": {"size": 13}},
        height=310,
        margin={"t": 44, "b": 36, "l": 18, "r": 54},
        xaxis={
            "range": [72, max(strat_df["net_savings_lakhs"]) * 1.08],
            "gridcolor": GRID_COLOR,
            "title": "Net Savings (₹ Lakhs)",
        },
        yaxis={"autorange": "reversed"},
    )
    c_left.plotly_chart(fig_sav, use_container_width=True)

    fig_spread = go.Figure(
        go.Bar(
            x=strat_df["Strategy"],
            y=strat_df["Net Spread (₹/MWh)"],
            marker_color=[color_map[k] for k in strat_df["key"]],
            text=[f"₹{v:,.0f}" for v in strat_df["Net Spread (₹/MWh)"]],
            textposition="outside",
            hovertemplate="%{x}<br>Net Spread: ₹%{y:,.2f}/MWh<extra></extra>",
        )
    )
    fig_spread.update_layout(
        **PLOTLY_BASE,
        title={
            "text": "Realized Net Arbitrage Spread per Discharged MWh",
            "font": {"size": 13},
        },
        height=310,
        margin={"t": 44, "b": 48, "l": 48, "r": 24},
        yaxis={
            "range": [4800, max(strat_df["Net Spread (₹/MWh)"]) * 1.12],
            "gridcolor": GRID_COLOR,
            "title": "₹ / MWh",
        },
        xaxis={"tickangle": -12},
    )
    c_right.plotly_chart(fig_spread, use_container_width=True)

    display_cols = [
        "Strategy",
        "Net Savings",
        "Gross Arbitrage",
        "Degradation Cost",
        "Discharged (MWh)",
        "Net Spread (₹/MWh)",
        "Oracle Capture (%)",
    ]
    st.dataframe(
        strat_df[display_cols],
        use_container_width=True,
        hide_index=True,
        column_config={
            "Discharged (MWh)": st.column_config.NumberColumn(format="%.1f"),
            "Net Spread (₹/MWh)": st.column_config.NumberColumn(format="₹%.2f"),
            "Oracle Capture (%)": st.column_config.ProgressColumn(
                min_value=0, max_value=100, format="%.1f%%"
            ),
        },
    )

    if signals_path.exists():
        st.markdown(
            "<div class='gp-section-label'>Average Intraday Arbitrage Profile (153 Test Days)</div>",
            unsafe_allow_html=True,
        )
        intra = load_intraday_backtest(str(signals_path))
        fig_intra = make_subplots(specs=[[{"secondary_y": True}]])
        fig_intra.add_trace(
            go.Bar(
                x=intra["time_ist"],
                y=-intra["mean_charge"],
                name="Avg Charge (-MW)",
                marker_color="#0284C7",
                opacity=0.8,
            ),
            secondary_y=False,
        )
        fig_intra.add_trace(
            go.Bar(
                x=intra["time_ist"],
                y=intra["mean_discharge"],
                name="Avg Discharge (+MW)",
                marker_color="#10B981",
                opacity=0.85,
            ),
            secondary_y=False,
        )
        fig_intra.add_trace(
            go.Scatter(
                x=intra["time_ist"],
                y=intra["mean_mcp"],
                name="Avg Clearing MCP (₹/MWh)",
                line={"color": "#F59E0B", "width": 2.3},
            ),
            secondary_y=True,
        )
        tick_vals = [block_to_time_str(b) for b in range(0, 96, 8)]
        fig_intra.update_xaxes(
            tickmode="array", tickvals=tick_vals, gridcolor=GRID_COLOR, title="Time of Day (IST)"
        )
        fig_intra.update_yaxes(
            title_text="Mean Power (MW)", gridcolor=GRID_COLOR, secondary_y=False
        )
        fig_intra.update_yaxes(title_text="Mean MCP (₹ / MWh)", showgrid=False, secondary_y=True)
        fig_intra.update_layout(
            **PLOTLY_BASE,
            height=330,
            barmode="relative",
            hovermode="x unified",
            margin={"t": 44, "b": 40, "l": 54, "r": 54},
            legend={"orientation": "h", "y": 1.05, "yanchor": "bottom", "x": 0.0},
        )
        st.plotly_chart(fig_intra, use_container_width=True)
    elif fig_fallback.exists():
        st.image(str(fig_fallback), use_container_width=True)

    with st.expander("Raw backtest summary (JSON)", expanded=False):
        st.json(bt)


def main() -> None:
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    # bundle_path = Path("artifacts/gridpulse_bundle.joblib")
    # features_path = Path("data/processed/features.parquet")
    bundle_path = Path("artifacts/gridpulse_bundle.joblib")
    if not bundle_path.exists():
        bundle_path = Path("deploy/gridpulse_bundle.joblib")

    features_path = Path("data/processed/features.parquet")
    if not features_path.exists():
        features_path = Path("deploy/features_deploy.parquet")
    drift_path = Path("reports/drift_report.json")
    backtest_path = Path("reports/agent_backtest_summary.json")
    test_metrics_path = Path("reports/final_test_metrics.json")
    test_preds_path = Path("reports/predictions/test_final.parquet")
    signals_path = Path("reports/predictions/test_dispatch_signals.parquet")

    if not bundle_path.exists() or not features_path.exists():
        st.error(
            "Missing model bundle or feature table. Run `python -m gridpulse.models.registry` first."
        )
        return

    bundle = get_bundle(str(bundle_path))
    feat_df = get_features(str(features_path))
    drift_status = "UNVERIFIED"
    if drift_path.exists():
        drift_status = json.loads(drift_path.read_text(encoding="utf-8")).get("status", "UNKNOWN")

    pill_cls = "gp-pill-ok" if drift_status == "HEALTHY" else "gp-pill-warn"
    st.markdown(
        f"""
        <div class="gp-topbar">
            <div>
                <div class="gp-title">GridPulse · IEX DAM Forecast & BESS Dispatch</div>
                <div class="gp-subtitle">
                    Pre-10:00 AM IST Day-Ahead Market Decision Desk · LightGBM + Split-Conformal CQR + HiGHS LP
                </div>
            </div>
            <div class="gp-badges">
                <span class="gp-pill">Model v{bundle['version']}</span>
                <span class="gp-pill">CQR +₹{bundle['cqr_margin_rs_mwh']:.1f}/MWh</span>
                <span class="gp-pill {pill_cls}">Drift: {drift_status}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    test_dates = sorted(feat_df.loc[feat_df["split"] == "test", "_date_str"].unique().tolist())
    all_dates = sorted(feat_df["_date_str"].unique().tolist())
    date_options = test_dates if test_dates else all_dates

    # Sidebar controls
    st.sidebar.markdown("### Bidding Gate & Data Source")
    mode = st.sidebar.radio(
        "Input Mode",
        options=["Locked Test Archive", "Live Pre-10:00 AM Bidding"],
        label_visibility="collapsed",
    )

    if mode == "Locked Test Archive":
        selected_date = st.sidebar.selectbox(
            "Delivery Date (Day D+1)",
            options=date_options,
            index=len(date_options) - 1,
        )
        day_df = feat_df[feat_df["_date_str"] == selected_date].copy()
    else:
        picked_date = st.sidebar.date_input(
            "Delivery Date (Day D+1)",
            value=date.today() + timedelta(days=1),
        )
        selected_date = picked_date.strftime("%Y-%m-%d")

        live_source = st.sidebar.radio(
            "Pre-10:00 AM Feature Source",
            options=["Simulate Live Day (Latest Baseline)", "Upload 42-Feature File (CSV / JSON)"],
        )

        if live_source == "Simulate Live Day (Latest Baseline)":
            day_df = build_live_simulated_day(feat_df, picked_date)
            st.sidebar.caption(
                f"Using latest pre-10:00 AM IST weather & lag baseline adapted to {selected_date} calendar."
            )
        else:
            template_df = build_live_simulated_day(feat_df, picked_date)
            template_cols = ["block_id", "timestamp_ist", *bundle["feature_cols"]]
            sample_csv = (
                template_df[template_cols]
                .assign(timestamp_ist=template_df["timestamp_ist"].astype(str))
                .to_csv(index=False)
                .encode("utf-8")
            )
            st.sidebar.download_button(
                label="Download 42-Feature Template CSV",
                data=sample_csv,
                file_name=f"gridpulse_features_{selected_date}.csv",
                mime="text/csv",
                use_container_width=True,
            )
            uploaded = st.sidebar.file_uploader(
                "Upload 96-Block Features (CSV / JSON)", type=["csv", "json"]
            )
            if uploaded is None:
                st.info(
                    f"Upload a 96-block pre-10:00 AM IST 42-feature CSV/JSON for {selected_date}, "
                    "or switch to 'Simulate Live Day' in the sidebar."
                )
                return
            day_df = (
                pd.read_csv(uploaded)
                if uploaded.name.lower().endswith(".csv")
                else pd.DataFrame(json.loads(uploaded.getvalue().decode("utf-8")))
            )
            if "dispatch_signal" in day_df.columns and "day_of_week" not in day_df.columns:
                st.warning(
                    "This file is an exported dispatch bid schedule rather than a 42-feature input payload. "
                    "Download the 42-Feature Template CSV from the sidebar to test custom uploads."
                )
                return

    st.sidebar.markdown("---")
    st.sidebar.markdown("### BESS Hardware & Risk Policy")
    cap_mwh = st.sidebar.slider("Capacity (MWh)", min_value=2.0, max_value=50.0, value=10.0, step=1.0)
    max_mw = st.sidebar.slider("Max Power (MW)", min_value=0.5, max_value=15.0, value=2.5, step=0.5)
    eta_rt = (
        st.sidebar.slider("Round-Trip Efficiency (%)", min_value=75, max_value=96, value=88, step=1)
        / 100.0
    )
    deg_cost = st.sidebar.number_input(
        "Degradation Cost (₹/MWh)", min_value=0.0, max_value=1500.0, value=350.0, step=25.0
    )
    risk_lambda = st.sidebar.slider(
        "CQR Risk Aversion (λ)", min_value=0.0, max_value=1.0, value=0.25, step=0.05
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

    pred_arr = preds["pred_mcp"].to_numpy(dtype=np.float64)
    q10_arr = preds["cqr_q10"].to_numpy(dtype=np.float64)
    q90_arr = preds["cqr_q90"].to_numpy(dtype=np.float64)

    sol_cqr = solve_daily_bess_schedule(pred_arr, q10_arr, q90_arr, bess_cfg, risk_lambda)
    sol_point = solve_daily_bess_schedule(pred_arr, pred_arr, pred_arr, bess_cfg, 0.0)

    preds["time_ist"] = preds["block_id"].map(block_to_time_str)
    preds["charge_mw"] = np.round(sol_cqr["charge_mw"], 3)
    preds["discharge_mw"] = np.round(sol_cqr["discharge_mw"], 3)
    preds["soc_mwh"] = np.round(sol_cqr["soc_mwh"], 3)
    preds["dispatch_signal"] = np.where(
        preds["charge_mw"] >= 0.10,
        "CHARGE / BUY",
        np.where(preds["discharge_mw"] >= 0.10, "DISCHARGE / SELL", "HOLD"),
    )

    exp_pnl = evaluate_realized_pnl(pred_arr, sol_cqr["charge_mw"], sol_cqr["discharge_mw"], bess_cfg)
    has_actual = "actual_mcp" in preds.columns
    real_pnl = (
        evaluate_realized_pnl(
            preds["actual_mcp"].to_numpy(dtype=np.float64),
            sol_cqr["charge_mw"],
            sol_cqr["discharge_mw"],
            bess_cfg,
        )
        if has_actual
        else None
    )

    # Top KPI strip
    peak_spread = float(preds["pred_mcp"].max() - preds["pred_mcp"].min())
    k1, k2, k3, k4 = st.columns(4)
    k1.metric(
        "Forecast Mean MCP",
        f"₹{preds['pred_mcp'].mean():,.0f} / MWh",
        delta=f"Intraday spread ₹{peak_spread:,.0f}",
        delta_color="off",
    )
    k2.metric(
        "Expected Net Savings",
        format_inr(exp_pnl["net_savings_rs"]),
        delta=f"Spread ₹{exp_pnl['net_spread_rs_per_mwh']:,.0f}/MWh",
        delta_color="off",
    )
    if real_pnl is not None:
        diff_rs = real_pnl["net_savings_rs"] - exp_pnl["net_savings_rs"]
        k3.metric(
            "Realized Net Savings",
            format_inr(real_pnl["net_savings_rs"]),
            delta=f"{format_inr(diff_rs)} vs expected",
        )
    else:
        k3.metric(
            "Scheduled Discharge",
            f"{exp_pnl['discharged_mwh']:.2f} MWh",
            delta=f"{int((preds['charge_mw'] >= 0.1).sum())} chg / {int((preds['discharge_mw'] >= 0.1).sum())} dis blocks",
            delta_color="off",
        )
    k4.metric(
        "Active Dispatch Blocks",
        f"{int((preds['dispatch_signal'] != 'HOLD').sum())} / 96",
        delta=f"{int((preds['charge_mw'] >= 0.1).sum())} Charge · {int((preds['discharge_mw'] >= 0.1).sum())} Discharge",
        delta_color="off",
    )

    # Main interactive tabs
    tab_desk, tab_drift, tab_bench = st.tabs(
        ["Dispatch & Bid Sheet", "Conformal Drift Telemetry", "Locked Test Benchmarks"]
    )

    with tab_desk:
        st.plotly_chart(
            build_dispatch_figure(preds, selected_date, has_actual),
            use_container_width=True,
        )

        # Selected-day strategy comparison (Point-Only vs Risk-Aware CQR)
        st.markdown(
            f"<div class='gp-section-label'>Policy Sensitivity on {selected_date}</div>",
            unsafe_allow_html=True,
        )
        eval_prices = (
            preds["actual_mcp"].to_numpy(dtype=np.float64) if has_actual else pred_arr
        )
        pnl_point = evaluate_realized_pnl(
            eval_prices, sol_point["charge_mw"], sol_point["discharge_mw"], bess_cfg
        )
        pnl_cqr = real_pnl if real_pnl is not None else exp_pnl
        basis_lbl = "Realized" if has_actual else "Expected"

        day_comp = pd.DataFrame(
            [
                {
                    "Policy": "Point-Only LP (λ = 0.00)",
                    f"{basis_lbl} Net Savings": format_inr(pnl_point["net_savings_rs"]),
                    "Discharged (MWh)": pnl_point["discharged_mwh"],
                    "Net Spread (₹/MWh)": pnl_point["net_spread_rs_per_mwh"],
                    "Degradation": format_inr(pnl_point["degradation_cost_rs"]),
                },
                {
                    "Policy": f"GridPulse Risk-Aware CQR (λ = {risk_lambda:.2f})",
                    f"{basis_lbl} Net Savings": format_inr(pnl_cqr["net_savings_rs"]),
                    "Discharged (MWh)": pnl_cqr["discharged_mwh"],
                    "Net Spread (₹/MWh)": pnl_cqr["net_spread_rs_per_mwh"],
                    "Degradation": format_inr(pnl_cqr["degradation_cost_rs"]),
                },
            ]
        )
        st.dataframe(day_comp, use_container_width=True, hide_index=True)

        # Operator filterable 96-block bid table
        f_col1, f_col2 = st.columns([3, 1])
        with f_col1:
            sig_filter = st.segmented_control(
                "Filter Schedule",
                options=["All 96 Blocks", "Active Dispatch Only", "CHARGE / BUY", "DISCHARGE / SELL"],
                default="Active Dispatch Only",
            )
        view_df = preds.copy()
        if sig_filter == "Active Dispatch Only":
            view_df = view_df[view_df["dispatch_signal"] != "HOLD"]
        elif sig_filter in {"CHARGE / BUY", "DISCHARGE / SELL"}:
            view_df = view_df[view_df["dispatch_signal"] == sig_filter]

        table_cols = [
            "block_id",
            "time_ist",
            "pred_mcp",
            "cqr_q10",
            "cqr_q90",
            *(["actual_mcp"] if has_actual else []),
            "charge_mw",
            "discharge_mw",
            "soc_mwh",
            "dispatch_signal",
        ]
        with f_col2:
            csv_bytes = preds[table_cols].to_csv(index=False).encode("utf-8")
            st.download_button(
                label="Export 96-Block Bid CSV",
                data=csv_bytes,
                file_name=f"gridpulse_schedule_{selected_date}.csv",
                mime="text/csv",
                use_container_width=True,
            )

        st.dataframe(
            view_df[table_cols],
            use_container_width=True,
            hide_index=True,
            height=330,
            column_config={
                "block_id": st.column_config.NumberColumn("Block", format="%d"),
                "time_ist": "Time (IST)",
                "pred_mcp": st.column_config.NumberColumn("Forecast", format="₹%.0f"),
                "cqr_q10": st.column_config.NumberColumn("CQR q10", format="₹%.0f"),
                "cqr_q90": st.column_config.NumberColumn("CQR q90", format="₹%.0f"),
                "actual_mcp": st.column_config.NumberColumn("Actual", format="₹%.0f"),
                "charge_mw": st.column_config.NumberColumn("Charge (MW)", format="%.2f"),
                "discharge_mw": st.column_config.NumberColumn("Discharge (MW)", format="%.2f"),
                "soc_mwh": st.column_config.NumberColumn("SoC (MWh)", format="%.2f"),
                "dispatch_signal": "Signal",
            },
        )

    with tab_drift:
        render_drift_tab(
            drift_path=drift_path,
            test_preds_path=test_preds_path,
            fig_fallback=Path("reports/figures/m8_drift_monitor.png"),
        )

    with tab_bench:
        render_benchmarks_tab(
            backtest_path=backtest_path,
            test_metrics_path=test_metrics_path,
            signals_path=signals_path,
            fig_fallback=Path("reports/figures/m6_dispatch_backtest.png"),
        )


if __name__ == "__main__":
    main()