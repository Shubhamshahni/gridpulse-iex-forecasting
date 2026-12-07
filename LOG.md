# GridPulse Engineering Log

### Project Guardrails & Verified Checks (Nov 2026)
- **Forecast origin locked at 10:00 AM IST:** IEX DAM bidding runs 10:00–12:00 IST for next-day delivery; zero data published after 10:00 IST on Day D can enter features.
- **Market coupling status:** Verified as not yet live in India (CERC draft regulations still under process; IEX confirmed no 2026 go-live). Set `coupling_regime = 0` across historical data while keeping the flag ready in code.
- **Data & model licensing:** IEX terms prohibit automated scraping and redistribution of raw exports—kept `data/raw/` and `data/processed/` strictly git-ignored, committing only a 14-day sample (`data/sample/iex_sample.csv`) for CI/tests. TimesFM 3.0 weights are non-commercial only, so public serving will use TimesFM 2.5 (Apache-2.0), LightGBM (MIT), and Kronos (MIT).

### IEX DAM Dataset Ingestion
- Collected 15-minute DAM market snapshot data from **2022-04-01 to 2026-11-30**.
- Verified **163,680 rows × 8 columns** (1,705 complete days × 96 blocks) with **zero NaN values** and zero missing blocks.
- Marked `final_scheduled_vol_mw` as excluded from predictive features due to T+2 curtailment revisions; unconstrained `mcv_mw` will be used instead.



### Week 1 EDA & Seasonal-Naive Baseline (Dev: 2025-01-01 to 2026-06-30)
- **Cap-hit frequency:** 31,255 of 163,680 total blocks (~19.1%) cleared at or above Rs 9,500/MWh, heavily concentrated during evening peak hours (18:00–22:00 IST) alongside a deep midday solar trough (10:00–15:00 IST).
- **Dev baseline results (52,416 blocks):**
  - `naive_yesterday` (lag 96): **MAE 639.43 Rs/MWh**, RMSE 1,308.04, MASE 1.0000, SMAPE 18.94%, MAPE 27.65%.
  - `naive_4w_median`: **MAE 976.31 Rs/MWh**, MASE 1.5268, **Directional Accuracy 71.66%** (on 44.64% active move blocks)—showing strong mean reversion after price spikes.
  - `naive_last_week` (lag 672): **MAE 1,007.80 Rs/MWh**, MASE 1.5761, Directional Accuracy 68.67%.



  ### Week 2 Point-in-Time Feature Store & Leakage Gates (Milestone M2)
- **Feature matrix (`data/processed/features.parquet` & `gridpulse.duckdb`):** **162,336 rows x 49 columns** (`0` NaNs after dropping the 14-day warmup window), split chronologically into `train` (2022–2024), `dev` (Jan 2025–Jun 2026), and locked `test` (Jul–Nov 2026).
- **Predictors (42 features):**
  - **Calendar & Regimes (18):** Cyclical `sin`/`cos` encodings (block, day-of-week, day-of-year), Indian national holidays, `days_to_next_holiday`, `is_festival_window`, solar-hour indicator (10:00–15:00 IST), 4 Indian seasons, and `coupling_regime`.
  - **Forecast-Vintage Weather (8):** Load-weighted national temperature, humidity, and cloud cover across Delhi, Mumbai, Chennai, and Kolkata; South-West coastal wind speed; Jodhpur utility-solar irradiance; `cdh_24`; and `hdh_18`.
  - **Market Lags & Regimes (16):** Same-block lags (`96`, `192`, `672`, `1344`), 1-day/7-day momentum diffs, 7-day & 28-day block rolling stats, and prior-day auction summaries (`prev_day_cap_share`, `prev_day_bid_ratio`, `prev_day_mcv_mean`), excluding $T+2$ `final_scheduled_volume_mw`.
- **Verification:** `pytest` (`13 passed`) enforces future-price perturbation invariance and blocks any feature timestamped after the **10:00 AM IST** Day-$D$ bidding cutoff.



### Week 3 Classical & Tabular ML Benchmarks (Milestone M3)
- **Dev Evaluation (`Jan 2025–Jun 2026`, `52,416` blocks, clipped to `[₹0, ₹10,000]/MWh`):**
  - `naive_yesterday` (Week 1 floor): **639.43 Rs/MWh MAE** (`MASE = 1.0000`)
  - `LEAR` (`StandardScaler + Lasso`, `alpha=15.0`, `24/42` active features): **672.06 Rs/MWh MAE**, `1100.06 RMSE`, `MASE = 0.8968`, `SMAPE = 18.90%`, `Directional Acc. = 69.61%`
  - `LightGBM Point (L1)` (`700` trees, `num_leaves=63`): **523.93 Rs/MWh MAE** (**-18.1%** vs. naive), `975.96 RMSE`, `MASE = 0.6992`, `SMAPE = 15.85%`, `Directional Acc. = 70.95%`
- **LightGBM Probabilistic Quantiles (`q10, q50, q90`):** Raw 80% empirical coverage = `62.96%`, mean interval width = `1256.40 Rs/MWh`, mean pinball loss = `182.46` (to be calibrated via Conformal Prediction in Week 5).
- **Top Split Drivers:** `prev_day_mcv_mean`, `prev_day_bid_ratio`, `prev_day_mcp_std`, `prev_day_mcp_mean`, `doy_sin`, `day_of_week`, `days_to_next_holiday`, and `wind_south_west_ms`.
- **Verification:** `pytest` (`14 passed`) validates `[₹0, ₹10,000]` price bounds and non-crossing quantiles (`q10 <= q50 <= q90`).



### Week 4 Zero-Shot Time-Series Foundation Model Benchmark (Milestone M4)
- **Model (`amazon/chronos-bolt-tiny`):** Zero-shot univariate sequence inference using a trailing **7-day (`672` blocks)** price context ending at Day $D$ (`23:45 IST`, cleared at `15:00 IST` on Day $D-1$ prior to the `10:00 AM IST` bidding cutoff) to forecast all **96 blocks** of Day $D+1$ (`546` Dev days = `52,416` blocks).
- **Dev Evaluation (`Jan 2025–Jun 2026`, clipped to `[₹0, ₹10,000]/MWh`):**
  - `Chronos-Bolt (tiny)`: **754.47 Rs/MWh MAE**, `1274.79 RMSE`, `MASE = 0.9844`, `SMAPE = 20.67%`, `Directional Acc. = 62.91%`
  - **Native Probabilistic Quantiles (`q10, q50, q90`):** Raw 80% empirical coverage = `65.90%`, mean interval width = `1423.39 Rs/MWh`, mean pinball loss = `266.04` (higher baseline uncertainty coverage than uncalibrated LightGBM's `62.96%`).
- **Verification:** `pytest` (`15 passed`) validates rolling 672-block window alignment, `[₹0, ₹10,000]` price bounds, and non-crossing quantiles via dependency-injected batch inference.



### Week 5 Ensembling, Conformal Calibration & Locked Test Evaluation (Milestone M5)
- **Out-of-Fold Calibration (`Dev-Cal`: `Jan–Sep 2025` $\rightarrow$ `Dev-Val`: `Oct 2025–Jun 2026`, `26,208` blocks each):**
  - **Simplex L1 Ensemble Weights:** `LightGBM = 1.00`, `LEAR = 0.00`, `Chronos-Bolt = 0.00` (`Dev-Val` MAE = **512.20 Rs/MWh**, `RMSE = 967.19`, `MASE = 0.6835`, `Directional Acc. = 69.28%`).
  - **Split-Conformalized Quantile Regression (CQR):** Learned symmetric margin of **`+166.55 Rs/MWh`** on `Dev-Cal`, lifting `Dev-Val` empirical coverage from **`60.99%` $\rightarrow$ `77.36%`** (target `80%`) and improving Winkler interval score from **`2865.47` $\rightarrow$ `2678.47`**.
- **Intraday Regime Diagnostics (`reports/figures/m5_error_diagnostics.png`):** Solar Midday (`10:00–15:00 IST`) achieved the lowest MAE (`357.38 Rs/MWh`) with a `+228.69 Rs/MWh` structural positive bias driven by rapid 2025–2026 solar additions, while Night (`83.32%`) and Evening Peak (`81.78%`) met or exceeded the 80% coverage target.
- **Single-Shot Locked Test Evaluation (`Jul 1 – Nov 30, 2026`, `14,688` unseen blocks):**
  - `naive_yesterday` floor: **702.63 Rs/MWh MAE**
  - `GridPulse LightGBM`: **620.15 Rs/MWh MAE** (**-11.7%** vs. naive), `RMSE = 1236.51`, `MASE = 0.8730`, `Directional Acc. = 70.46%`
  - **Conformal `[q10, q90]` Intervals (`+166.55 Rs/MWh` frozen margin):** Empirical coverage = **`77.03%`**, mean interval width = **`1676.56 Rs/MWh`**, Winkler score = **`3381.83`**.
- **Verification:** `pytest` (`17 passed`) validates simplex weight optimization, CQR interval expansion, intraday diagnostics, and end-to-end locked test evaluation.



### Week 6 Risk-Aware Procurement & BESS Arbitrage Agent (Milestone M6 — Complete)
- **LP Dispatch Formulation (`src/gridpulse/agent/optimizer.py`):** 96-block energy-neutral HiGHS Linear Program for a `10 MWh / 2.5 MW` industrial BESS (`88%` round-trip efficiency, `₹350/MWh` degradation) incorporating Conformal `[cqr_q10, cqr_q90]` asymmetric upside/downside risk penalties (`lambda = 0.25`).
- **Locked Test Financial Backtest (`153` days, `Jul 1 – Nov 30, 2026`):**
  - `Naive Yesterday Dispatch`: **₹79,79,855.67** net savings (`92.8%` Oracle capture, `₹5,212.69/MWh` net spread)
  - `LightGBM Point-Only`: **₹81,23,363.14** net savings (`94.5%` Oracle capture, `₹5,330.31/MWh` net spread)
  - `GridPulse Risk-Aware CQR`: **₹81,45,668.67** net savings (**`94.8%` Oracle capture**, **`₹5,710.16/MWh` net spread**, `+2.1%` over naive while reducing battery throughput by `97.5 MWh`)
  - `Perfect-Foresight Oracle`: **₹85,94,847.42** net savings (`100.0%`)
- **Verification:** `pytest` (`19 passed`) and `ruff check .` (`All checks passed!`) validate physical BESS bounds, terminal SoC neutrality, non-simultaneous charge/discharge, risk filtering, and end-to-end backtest artifact generation (`reports/agent_backtest_summary.json`, `reports/figures/m6_dispatch_backtest.png`).



### Week 7 Production Model Registry, FastAPI Service & Containerization (Milestone M7)
- **Model Serialization (`src/gridpulse/models/registry.py`):** Serialized LightGBM point (`L1`) and quantile (`q10, q50, q90`) boosters trained on `147,648` pre-test blocks alongside the frozen `+166.55 Rs/MWh` CQR margin into `artifacts/gridpulse_bundle.joblib` (`v1.0.0`).
- **REST Inference & Optimization Service (`src/gridpulse/api/app.py`):** Built typed FastAPI endpoints (`/healthz`, `/readyz`, `/predict/day-ahead`, `/optimize/schedule`) with Pydantic v2 validation, CERC `[₹0, ₹10,000]/MWh` price clipping, and live HiGHS LP BESS dispatch scheduling.
- **Containerization & Verification:** Added multi-stage slim `Dockerfile` (`python:3.12-slim` + `libgomp1`) and `tests/test_api.py`; `ruff check .` (`All checks passed!`) and `pytest` (`20 passed`).



### Week 8 Conformal Drift Monitor & Interactive Decision Dashboard (Milestone M8 — Complete)
- **Conformal & Regime Drift Telemetry (`src/gridpulse/monitoring/drift.py`, `GET /monitoring/drift`):** Audited rolling 14-day empirical coverage (`80.58%` vs. `72.0%` alert floor), rolling MAE (`437.48 Rs/MWh` vs. `750.0` ceiling), and `Solar Midday (10:00–15:00 IST)` structural bias across all `153` test days (`Status: HEALTHY`, recommended margin `+156.59 Rs/MWh` vs. frozen `+166.55 Rs/MWh`), generating `reports/drift_report.json` and `reports/figures/m8_drift_monitor.png`.
- **Interactive Decision Dashboard (`dashboard/app.py`):** Built a Streamlit + Plotly procurement workbench connected to the serialized LightGBM + CQR bundle and HiGHS LP optimizer, enabling interactive BESS sizing (`MWh / MW`), risk aversion ($\lambda$) sensitivity testing, and downloadable 96-block CSV bid schedules.