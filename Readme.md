# GridPulse: IEX Day-Ahead Electricity Price Forecasting & Procurement Signal Agent

An end-to-end applied-ML forecasting and decision-support system for the **Indian Energy Exchange (IEX) Day-Ahead Market (DAM)**. GridPulse predicts all **96 fifteen-minute Market Clearing Prices (MCP in Rs/MWh)** for delivery day $D+1$ prior to the 10:00 AM IST bidding window under strict point-in-time leakage controls, and converts probabilistic forecasts into uncertainty-aware procurement signals (`RISE`, `FALL`, `NO_STRONG_SIGNAL`, `HIGH_UNCERTAINTY`).

> **Disclaimer:** GridPulse is an educational and decision-support project. It does not provide investment, trading, or procurement advice.

---

## Intraday Market Shape (Train + Dev: Apr 2022 – Jun 2026)

![IEX DAM Duck Curve](reports/figures/01_duck_curve.png)

---

## Benchmark Ladder (Dev Split: `2025-01-01` to `2026-06-30`, 52,416 blocks)

*Locked test split (`2026-07-01` to `2026-11-30`) remains untouched until final Week 5 evaluation.*

| Model | MAE (Rs/MWh) | RMSE (Rs/MWh) | MASE | SMAPE (%) | MAPE (%) | DirAcc (%) | Active Calls (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `naive_yesterday` (lag 96) | **639.43** | **1308.04** | **1.0000** | **18.94** | **27.65** | 0.00 | 44.64 |
| `naive_4w_median` (same weekday) | 976.31 | 1691.02 | 1.5268 | 25.32 | 38.24 | **71.66** | 44.64 |
| `naive_last_week` (lag 672) | 1007.80 | 1838.95 | 1.5761 | 27.21 | 40.46 | 68.67 | 44.64 |

---

## Quick Start

```bash
python -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
ruff check . && pytest
python -m gridpulse.ingest.iex --input data/sample/iex_sample.csv