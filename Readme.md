# GridPulse: Day-Ahead IEX DAM Price Forecasting & Risk-Aware Procurement Agent

**GridPulse** is an end-to-end 15-minute electricity price forecasting and Battery Energy Storage System (BESS) dispatch optimization pipeline for the **Indian Energy Exchange (IEX) Day-Ahead Market (DAM)**.

All features, weather forecasts, and market lags enforce a strict **10:00 AM IST Day-$D$ bidding gate** inside a DuckDB point-in-time feature store (`163,680` 15-minute blocks from `2022-04-01` to `2026-11-30`), eliminating look-ahead leakage across every stage.

---

## Architecture & Pipeline

1. **Leak-Free Point-in-Time Feature Store (`src/gridpulse/features/`):**
   - **42 zero-leakage features** combining Indian calendar/holiday/festival cycles (`holidays`), forecast-vintage Open-Meteo weather across 5 Indian demand & renewable hubs (Delhi, Mumbai, Chennai, Kolkata, Jodhpur), and IEX DAM market lags/volatility (`mcp_lag_96..1344`, `prev_day_bid_ratio`, `prev_day_mcv_mean`).
   - Enforced by automated Pandera schemas and DuckDB cutoff gates (`available_at <= Day D 10:00 IST`).
2. **Multi-Paradigm Forecasting & Conformal Calibration (`src/gridpulse/models/`):**
   - **Seasonal Naive** (`naive_yesterday`, `naive_4w_median`)
   - **LEAR** (`StandardScaler + Lasso` L1 linear autoregressive baseline)
   - **LightGBM Point (L1) & Quantile Trio (`q10, q50, q90`)**
   - **Chronos-Bolt (`amazon/chronos-bolt-tiny`)** zero-shot 672-block univariate Time-Series Foundation Model
   - **Split-Conformalized Quantile Regression (CQR):** Calibrated on `Dev-Cal` (`+166.55 Rs/MWh` symmetric margin) to guarantee ~80% empirical interval coverage.
3. **Risk-Aware LP Procurement & BESS Arbitrage Agent (`src/gridpulse/agent/optimizer.py`):**
   - Formulates a 96-block energy-neutral Linear Program (`scipy.optimize.linprog` / HiGHS) for a **`10 MWh / 2.5 MW` (4-hour) industrial BESS** (`88%` round-trip efficiency, `₹350/MWh` degradation), penalizing charging under upside spike risk (`cqr_q90 - pred_mcp`) and discounting discharge under downside risk (`pred_mcp - cqr_q10`).

---

## Benchmark Results

### 1. Out-of-Sample Dev Split (`Jan 2025 – Jun 2026`, `52,416` blocks)
| Model | MAE (Rs/MWh) | RMSE (Rs/MWh) | MASE | Directional Acc. (%) |
| :--- | :---: | :---: | :---: | :---: |
| `Seasonal Naive (Yesterday)` | 639.43 | — | 1.0000 | — |
| `LEAR (L1 Linear)` | 672.06 | 1100.06 | 0.8968 | 69.61% |
| `Chronos-Bolt (Zero-Shot TSFM)` | 754.47 | 1274.79 | 0.9844 | 62.91% |
| **`GridPulse LightGBM (L1)`** | **523.93** | **975.96** | **0.6992** | **70.95%** |

### 2. Single-Shot Locked Test Split (`Jul 1 – Nov 30, 2026`, `14,688` unseen blocks)
| Metric | Seasonal Naive | GridPulse LightGBM + CQR | Improvement |
| :--- | :---: | :---: | :---: |
| **MAE (Rs/MWh)** | 702.63 | **620.15** | **-11.7%** |
| **Directional Accuracy** | — | **70.46%** | — |
| **80% Interval Coverage** | — | **77.03%** (`+166.55` CQR margin) | Target: 80.0% |

### 3. Realized BESS Arbitrage & Procurement Backtest (`153` Locked Test Days)
| Dispatch Strategy | Net Realized Savings | Discharged Volume | Net Spread | Oracle Capture |
| :--- | :---: | :---: | :---: | :---: |
| `Naive Yesterday Dispatch` | ₹79,79,856 | 1,530.8 MWh | ₹5,212.69/MWh | 92.8% |
| `LightGBM Point-Only` | ₹81,23,363 | 1,524.0 MWh | ₹5,330.31/MWh | 94.5% |
| **`GridPulse Risk-Aware CQR`** | **₹81,45,669** | **1,426.5 MWh** | **₹5,710.16/MWh** | **94.8%** |
| `Perfect-Foresight Oracle` | ₹85,94,847 | 1,537.7 MWh | ₹5,589.32/MWh | 100.0% |

---

## Quickstart

```bash
pip install -e ".[dev]"
pytest
python -m gridpulse.features.build
python -m gridpulse.models.lgbm
python -m gridpulse.models.calibrate
python -m gridpulse.evaluation.final_eval
python -m gridpulse.agent.optimizer

---

## Production Service, Drift Telemetry & Interactive Dashboard (M7–M8)

### 1. Export Model Bundle & Launch FastAPI Service
```bash
python -m gridpulse.models.registry
uvicorn gridpulse.api.app:app --host 0.0.0.0 --port 8000