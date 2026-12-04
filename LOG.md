# GridPulse Engineering Log

## Week 1: Setup, Data & Baseline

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