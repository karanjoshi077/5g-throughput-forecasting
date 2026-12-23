# Phase-3 benchmark: 5G throughput forecasting for video streaming

Held-out test split; mean ± std over seeds for trained neural models. Throughput in Mbps. OPR = % of forecasts above the true value (over-prediction → stalls). HO-Δ% = MAE increase when a handover falls inside the forecast window.


## Lumos5G
Windows {'train': 47257, 'val': 10114, 'test': 9095}, handovers {'train': 908, 'val': 202, 'test': 188}. Best FM on val: **Chronos-2 (Amazon)**, best DL on val: **GRU**.

### T1. Point-forecast leaderboard (sorted by mean MAE over horizons)

| Model | Family | Params | MAE t+1 | MAE t+3 | MAE t+5 | RMSE | OPR t+1 % | HO-Δ% t+1 | CPU ms (1 sample) | GPU ms/series (batched) |
|---|---|---|---|---|---|---|---|---|---|---|
| LightGBM-Quantile | Classical ML | 232.5k | 103.6 | 168.0 | 203.0 | 252.8 | 50.9 | 58.8 | — | — |
| Quantile-avg hybrid (SwiftWave-v2 ⊕ LightGBM-Q) | Hybrid | — | 104.0 | 168.7 | 202.6 | 253.5 | 51.2 | 74.4 | — | — |
| TempWave-5G-Q (quantile) | Deep learning | 14.4k | 107.3 ± 0.7 | 168.7 ± 1.4 | 205.8 ± 2.1 | 255.3 ± 0.4 | 49.6 ± 3.5 | 76.7 ± 11.7 | 1.72 | — |
| SwiftWave-5G v2 ×3-seed ensemble (ours) — median head | Proposed: SwiftWave-5G (edge) | 30.8k | 105.9 | 172.4 | 207.2 | 258.0 | 50.7 | 89.2 | — | — |
| SwiftWave ablation: no multi-scale stats | Proposed: SwiftWave-5G (edge) | 7.0k | 106.5 ± 0.2 | 172.7 ± 1.0 | 208.3 ± 0.6 | 259.5 ± 0.5 | 50.1 ± 1.5 | 90.4 ± 4.2 | — | — |
| PatchTST-Q (quantile) | Deep learning | 48.0k | 109.3 ± 0.5 | 171.3 ± 0.9 | 207.9 ± 0.8 | 253.0 ± 0.6 | 48.4 ± 6.1 | 71.3 ± 6.5 | 0.32 | — |
| SwiftWave-5G (ours) — median head | Proposed: SwiftWave-5G (edge) | 8.0k | 107.7 ± 1.3 | 173.8 ± 0.8 | 208.2 ± 1.1 | 257.5 ± 1.1 | 45.8 ± 2.7 | 81.9 ± 4.5 | — | — |
| SwiftWave-5G v2 (ours) — median head | Proposed: SwiftWave-5G (edge) | 10.3k | 106.8 ± 0.3 | 173.8 ± 0.7 | 209.3 ± 1.0 | 259.7 ± 0.6 | 50.8 ± 0.9 | 88.1 ± 1.7 | — | — |
| Ensemble (NNLS: Chronos-2 (Amazon) + GRU + LightGBM) | Hybrid | — | 107.0 | 173.4 | 212.0 | 245.5 | 53.5 | 79.9 | — | — |
| SwiftWave ablation: no log-residual | Proposed: SwiftWave-5G (edge) | 8.0k | 111.7 ± 1.8 | 173.5 ± 1.0 | 208.6 ± 1.5 | 257.1 ± 1.8 | 47.9 ± 3.3 | 70.6 ± 7.3 | — | — |
| SwiftWave ablation: no regime gate (K=1) | Proposed: SwiftWave-5G (edge) | 4.3k | 107.6 ± 0.8 | 175.9 ± 0.8 | 211.3 ± 0.6 | 263.1 ± 2.4 | 47.0 ± 1.6 | 85.8 ± 2.4 | — | — |
| LightGBM | Classical ML | 46.5k | 107.6 | 177.2 | 216.7 | 248.7 | 53.2 | 74.4 | — | — |
| ExtraTrees | Classical ML | 3.0M | 108.8 | 177.4 | 216.1 | 248.5 | 52.8 | 82.8 | — | — |
| LSTM | Deep learning | 30.9k | 111.6 ± 0.4 | 178.2 ± 0.5 | 216.4 ± 0.9 | 253.3 ± 1.0 | 47.7 ± 1.5 | 83.0 ± 1.9 | 0.82 | — |
| GRU | Deep learning | 23.2k | 111.2 ± 0.8 | 178.6 ± 0.2 | 216.7 ± 1.5 | 251.9 ± 0.7 | 52.7 ± 3.6 | 87.0 ± 2.1 | 2.06 | — |
| TempWave-5G (MSE) | Deep learning | 14.0k | 112.6 ± 0.8 | 178.3 ± 1.4 | 215.8 ± 2.9 | 251.9 ± 0.4 | 52.2 ± 3.6 | 87.3 ± 4.6 | 1.15 | — |
| Stacked hybrid (FM ⊕ DL ⊕ GBDT → GBDT) | Hybrid | — | 108.8 | 179.8 | 220.9 | 249.8 | 53.5 | 65.7 | — | — |
| TCN | Deep learning | 51.3k | 116.1 ± 2.2 | 184.6 ± 0.1 | 220.6 ± 1.3 | 254.8 ± 1.0 | 50.6 ± 7.1 | 81.8 ± 7.4 | 1.94 | — |
| MLP | Deep learning | 54.7k | 121.0 ± 1.6 | 183.1 ± 2.8 | 219.5 ± 2.3 | 257.4 ± 1.3 | 50.4 ± 3.7 | 73.9 ± 7.2 | 0.31 | — |
| Persistence | Statistical | — | 110.2 | 186.2 | 230.8 | 289.4 | 45.6 | 68.0 | — | — |
| TiRex (NXAI) | Foundation model (zero-shot) | 35.3M | 111.7 | 188.6 | 232.9 | 282.5 | 48.5 | 62.7 | — | 6.24 |
| Ridge | Classical ML | 0.4k | 113.9 | 189.1 | 232.3 | 262.8 | 52.0 | 82.6 | — | — |
| Granite TTM-r2 (IBM) | Foundation model (zero-shot) | 496.3k | 120.7 | 187.7 | 229.3 | 280.0 | 49.3 | 89.3 | — | 0.16 |
| Chronos-2 (Amazon) | Foundation model (zero-shot) | 119.5M | 113.1 | 188.8 | 236.5 | 285.8 | 49.4 | 62.2 | — | 1.16 |
| EWMA(0.5) | Statistical | — | 125.9 | 188.9 | 230.4 | 288.5 | 47.3 | 135.9 | — | — |
| Chronos-2 + radio covariates | Foundation model (zero-shot) | 119.5M | 116.6 | 192.9 | 239.9 | 292.7 | 50.2 | 87.6 | — | 8.95 |
| DLinear | Deep learning | 0.2k | 117.4 ± 1.5 | 193.4 ± 0.9 | 239.1 ± 1.7 | 268.5 ± 0.3 | 53.2 ± 0.9 | 76.5 ± 2.7 | 0.39 | — |
| AR(30) linear | Statistical | 0.1k | 114.6 | 195.3 | 242.5 | 270.9 | 57.3 | 71.3 | — | — |
| TempWave-5G λ=3 | Deep learning | 14.0k | 126.3 ± 3.9 | 199.8 ± 4.9 | 237.0 ± 2.9 | 274.4 ± 2.4 | 33.6 ± 0.7 | 26.6 ± 7.4 | 2.86 | — |
| SwiftWave-5G v2 ×3-seed ensemble (ours) — safe head λ=3 | Proposed: SwiftWave-5G (edge) | 30.8k | 122.9 | 201.2 | 239.5 | 276.3 | 32.8 | 26.5 | — | — |
| SwiftWave-5G v2 (ours) — safe head λ=3 | Proposed: SwiftWave-5G (edge) | 10.3k | 124.1 ± 3.3 | 203.3 ± 2.3 | 241.6 ± 2.4 | 278.9 ± 2.1 | 33.0 ± 0.9 | 25.8 ± 5.2 | — | — |
| SwiftWave-5G (ours) — safe head λ=3 | Proposed: SwiftWave-5G (edge) | 8.0k | 128.6 ± 3.4 | 201.3 ± 1.8 | 239.2 ± 2.3 | 278.6 ± 1.2 | 32.5 ± 1.4 | 16.9 ± 4.6 | — | — |
| TempWave-5G λ=3 [Phase-1, L=10, no HO] | Deep learning | 13.7k | 128.7 ± 2.7 | 208.8 ± 2.5 | 251.2 ± 2.2 | 283.5 ± 3.1 | 30.7 ± 3.2 | 14.6 ± 2.4 | 0.73 | — |
| HarmonicMean | Statistical | — | 162.6 | 218.9 | 256.6 | 335.3 | 39.3 | 66.8 | — | — |
| PatchTST | Deep learning | 43.7k | 189.1 ± 4.0 | 223.6 ± 3.4 | 250.1 ± 2.9 | 304.9 ± 2.5 | 48.3 ± 3.0 | 107.7 ± 2.1 | 0.39 | — |

### T2. Probabilistic forecasts: calibration before/after HO-aware conformal (CQR) — ideal: 0 % error, 80 % coverage

| Model | Calibration | mean |P(y<q_τ)-τ| % | 80% PI coverage % | 80% PI cov. near-HO % | pinball loss | 80% PI width |
|---|---|---|---|---|---|---|
| LightGBM-Quantile | raw | 2.4 | 74.0 | 73.1 | 57.2 | 485 |
| LightGBM-Quantile | HO-CQR | 0.1 | 80.2 | 77.0 | 57.7 | 553 |
| TempWave-5G-Q (quantile) | raw | 2.0 ± 0.3 | 78.8 ± 1.0 | 76.5 ± 0.6 | 58.0 ± 0.4 | 497 ± 14 |
| TempWave-5G-Q (quantile) | HO-CQR | 0.1 ± 0.0 | 80.1 ± 0.0 | 76.7 ± 0.1 | 58.5 ± 0.4 | 547 ± 6 |
| PatchTST-Q (quantile) | raw | 2.4 ± 0.3 | 77.6 ± 0.4 | 74.9 ± 1.0 | 59.0 ± 0.1 | 487 ± 12 |
| PatchTST-Q (quantile) | HO-CQR | 0.1 ± 0.0 | 80.3 ± 0.1 | 77.5 ± 0.3 | 59.1 ± 0.1 | 552 ± 2 |
| SwiftWave-5G (ours) — median head | raw | 2.0 ± 0.8 | 76.9 ± 1.3 | 75.1 ± 1.3 | 59.3 ± 0.4 | 494 ± 15 |
| SwiftWave-5G (ours) — median head | HO-CQR | 0.1 ± 0.0 | 80.2 ± 0.0 | 77.2 ± 0.3 | 59.6 ± 0.3 | 567 ± 9 |
| SwiftWave ablation: no regime gate (K=1) | raw | 2.2 ± 1.1 | 78.0 ± 1.3 | 76.5 ± 0.8 | 59.6 ± 0.2 | 508 ± 10 |
| SwiftWave ablation: no regime gate (K=1) | HO-CQR | 0.1 ± 0.0 | 80.2 ± 0.1 | 76.9 ± 0.4 | 59.9 ± 0.1 | 569 ± 4 |
| SwiftWave ablation: no log-residual | raw | 1.6 ± 0.8 | 78.2 ± 1.2 | 77.0 ± 1.5 | 59.4 ± 0.2 | 506 ± 10 |
| SwiftWave ablation: no log-residual | HO-CQR | 0.2 ± 0.0 | 80.3 ± 0.1 | 77.1 ± 0.5 | 59.7 ± 0.2 | 559 ± 1 |
| SwiftWave ablation: no multi-scale stats | raw | 1.1 ± 0.3 | 76.7 ± 1.0 | 75.8 ± 1.1 | 59.3 ± 0.3 | 495 ± 13 |
| SwiftWave ablation: no multi-scale stats | HO-CQR | 0.1 ± 0.0 | 80.2 ± 0.1 | 77.1 ± 0.1 | 60.0 ± 0.1 | 582 ± 2 |
| SwiftWave-5G v2 (ours) — median head | raw | 1.2 ± 0.2 | 76.7 ± 0.2 | 76.4 ± 0.3 | 59.3 ± 0.1 | 500 ± 8 |
| SwiftWave-5G v2 (ours) — median head | HO-CQR | 0.1 ± 0.0 | 80.2 ± 0.1 | 77.3 ± 0.1 | 60.2 ± 0.3 | 597 ± 13 |
| SwiftWave-5G v2 ×3-seed ensemble (ours) — median head | raw | 0.9 | 77.4 | 77.4 | 58.5 | 500 |
| SwiftWave-5G v2 ×3-seed ensemble (ours) — median head | HO-CQR | 0.1 | 80.2 | 77.3 | 59.3 | 574 |
| Chronos-2 (Amazon) | raw | 2.0 | 74.3 | 70.5 | 65.4 | 515 |
| Chronos-2 (Amazon) | HO-CQR | 0.1 | 80.0 | 78.1 | 65.7 | 650 |
| Chronos-2 + radio covariates | raw | 2.0 | 75.9 | 71.8 | 67.2 | 513 |
| Chronos-2 + radio covariates | HO-CQR | 0.1 | 80.2 | 77.8 | 66.6 | 659 |
| TiRex (NXAI) | raw | 1.9 | 77.6 | 74.6 | 64.5 | 553 |
| TiRex (NXAI) | HO-CQR | 0.1 | 80.2 | 78.4 | 65.0 | 653 |
| Quantile-avg hybrid (SwiftWave-v2 ⊕ LightGBM-Q) | raw | 1.0 | 76.8 | 76.9 | 57.0 | 492 |
| Quantile-avg hybrid (SwiftWave-v2 ⊕ LightGBM-Q) | HO-CQR | 0.1 | 80.0 | 76.7 | 57.6 | 543 |

### T3. Trace-driven video streaming (sorted by QoE)

| ABR scheme | QoE/chunk | bitrate Mbps | rebuffer % | stalls/session | stalls near HO % |
|---|---|---|---|---|---|
| MPC + Oracle point forecast | 347.9 | 414 | 1.93 | 5.50 | 17 |
| τ-MPC + Quantile-avg hybrid (SwiftWave-v2 ⊕ LightGBM-Q) + HO-CQR (τ by val) | 343.1 | 401 | 1.25 | 2.94 | 6 |
| τ-MPC + SwiftWave ablation: no regime gate (K=1) + HO-CQR (τ by val) | 342.2 ± 0.8 | 421 ± 1 | 2.64 ± 0.15 | 5.98 ± 0.46 | 11 ± 4 |
| τ-MPC + SwiftWave ablation: no log-residual + HO-CQR (τ by val) | 340.8 ± 2.0 | 406 ± 1 | 1.64 ± 0.09 | 4.21 ± 0.34 | 7 ± 2 |
| τ-MPC + SwiftWave ablation: no multi-scale stats + HO-CQR (τ by val) | 339.3 ± 0.6 | 408 ± 2 | 1.87 ± 0.09 | 4.94 ± 0.14 | 7 ± 1 |
| τ-MPC + SwiftWave-5G v2 ×3-seed ensemble (ours) — median head + HO-CQR (τ by val) | 338.8 | 410 | 2.02 | 5.81 | 12 |
| τ-MPC + SwiftWave-5G (ours) — median head + HO-CQR (τ by val) | 338.4 ± 2.7 | 420 ± 1 | 2.80 ± 0.20 | 6.67 ± 0.39 | 12 ± 0 |
| τ-MPC + LightGBM-Quantile + HO-CQR (τ by val) | 338.1 | 394 | 0.97 | 2.19 | 6 |
| τ-MPC + PatchTST-Q (quantile) + HO-CQR (τ by val) | 337.1 ± 1.4 | 411 ± 2 | 2.19 ± 0.13 | 5.31 ± 0.42 | 8 ± 2 |
| τ-MPC + SwiftWave-5G v2 (ours) — median head + HO-CQR (τ by val) | 336.6 ± 1.4 | 407 ± 1 | 2.03 ± 0.04 | 5.19 ± 0.23 | 9 ± 1 |
| τ-MPC + TempWave-5G-Q (quantile) + HO-CQR (τ by val) | 336.4 ± 2.6 | 406 ± 1 | 1.80 ± 0.14 | 3.62 ± 0.22 | 9 ± 3 |
| MPC + SwiftWave-5G (ours) — safe head λ=3 | 336.2 ± 4.7 | 430 ± 2 | 3.58 ± 0.45 | 8.69 ± 0.64 | 10 ± 2 |
| MPC + SwiftWave-5G v2 ×3-seed ensemble (ours) — safe head λ=3 | 334.9 | 429 | 3.52 | 9.12 | 12 |
| MPC + TempWave-5G λ=3 [Phase-1, L=10, no HO] | 332.2 ± 6.0 | 429 ± 3 | 3.68 ± 0.70 | 8.62 ± 1.37 | 12 ± 2 |
| MPC + SwiftWave-5G v2 (ours) — safe head λ=3 | 332.0 ± 2.2 | 430 ± 1 | 3.85 ± 0.15 | 9.35 ± 0.45 | 13 ± 3 |
| MPC + TempWave-5G λ=3 | 331.1 ± 1.5 | 429 ± 0 | 3.77 ± 0.10 | 8.71 ± 0.41 | 12 ± 1 |
| BBA (buffer-based) | 326.8 | 386 | 0.76 | 1.25 | 0 |
| MPC + PatchTST-Q (quantile) | 323.3 ± 5.5 | 436 ± 7 | 4.75 ± 0.86 | 11.48 ± 1.98 | 13 ± 2 |
| τ-MPC + TiRex (NXAI) + HO-CQR (τ by val) | 322.8 | 381 | 0.97 | 1.69 | 0 |
| τ-MPC + Chronos-2 + radio covariates + HO-CQR (τ by val) | 320.2 | 405 | 2.49 | 5.31 | 8 |
| MPC + EWMA(0.5) | 320.2 | 434 | 4.95 | 9.81 | 15 |
| τ-MPC + Chronos-2 (Amazon) + HO-CQR (τ by val) | 318.2 | 380 | 1.23 | 2.44 | 8 |
| MPC + SwiftWave ablation: no log-residual | 317.8 ± 6.3 | 442 ± 2 | 5.58 ± 0.40 | 13.79 ± 0.54 | 13 ± 1 |
| MPC + SwiftWave-5G v2 ×3-seed ensemble (ours) — median head | 317.2 | 442 | 5.48 | 13.25 | 13 |
| MPC + SwiftWave-5G (ours) — median head | 316.3 ± 5.5 | 441 ± 3 | 5.51 ± 0.47 | 12.92 ± 0.83 | 14 ± 1 |
| MPC + LSTM | 315.7 ± 5.8 | 445 ± 2 | 6.22 ± 0.48 | 14.94 ± 1.59 | 15 ± 2 |
| MPC + LightGBM-Quantile | 315.7 | 440 | 5.62 | 13.94 | 15 |
| Risk-MPC + LightGBM-Quantile (uncalibrated) | 315.1 | 371 | 0.86 | 2.00 | 0 |
| MPC + Quantile-avg hybrid (SwiftWave-v2 ⊕ LightGBM-Q) | 315.0 | 440 | 5.70 | 14.31 | 14 |
| MPC + TiRex (NXAI) | 314.3 | 434 | 5.04 | 10.12 | 17 |
| Risk-MPC + Quantile-avg hybrid (SwiftWave-v2 ⊕ LightGBM-Q) (uncalibrated) | 313.9 | 367 | 0.82 | 1.81 | 3 |
| MPC + SwiftWave ablation: no multi-scale stats | 312.8 ± 1.3 | 442 ± 0 | 5.77 ± 0.02 | 13.54 ± 0.28 | 14 ± 2 |
| MPC + SwiftWave-5G v2 (ours) — median head | 312.5 ± 2.1 | 441 ± 2 | 5.73 ± 0.34 | 12.52 ± 0.87 | 14 ± 1 |
| MPC + TempWave-5G-Q (quantile) | 311.1 ± 8.0 | 444 ± 4 | 6.20 ± 0.69 | 14.52 ± 2.48 | 15 ± 2 |
| MPC + SwiftWave ablation: no regime gate (K=1) | 311.0 ± 1.4 | 442 ± 2 | 5.78 ± 0.14 | 12.90 ± 0.73 | 15 ± 1 |
| MPC + MLP | 310.0 ± 7.9 | 445 ± 2 | 6.68 ± 0.55 | 16.42 ± 1.16 | 12 ± 3 |
| MPC + TCN | 309.1 ± 6.7 | 446 ± 3 | 6.53 ± 0.74 | 15.88 ± 3.20 | 15 ± 1 |
| MPC + GRU | 308.8 ± 6.2 | 447 ± 2 | 6.77 ± 0.53 | 15.90 ± 1.24 | 16 ± 2 |
| MPC + LightGBM | 308.1 | 448 | 6.68 | 15.94 | 18 |
| MPC + Chronos-2 (Amazon) | 307.9 | 434 | 5.51 | 10.50 | 15 |
| MPC + Granite TTM-r2 (IBM) | 306.8 | 440 | 6.08 | 12.19 | 15 |
| MPC + HarmonicMean | 306.4 | 378 | 1.98 | 4.19 | 15 |
| MPC + Ridge | 305.4 | 448 | 7.09 | 16.75 | 15 |
| MPC + Persistence | 305.3 | 436 | 5.45 | 11.25 | 16 |
| MPC + TempWave-5G (MSE) | 305.1 ± 3.5 | 449 ± 4 | 6.95 ± 0.47 | 16.67 ± 1.09 | 14 ± 0 |
| MPC + Stacked hybrid (FM ⊕ DL ⊕ GBDT → GBDT) | 304.2 | 452 | 7.19 | 18.19 | 16 |
| Risk-MPC + Chronos-2 (Amazon) (uncalibrated) | 303.2 | 363 | 1.15 | 2.06 | 12 |
| MPC + Ensemble (NNLS: Chronos-2 (Amazon) + GRU + LightGBM) | 300.1 | 451 | 7.45 | 16.44 | 16 |
| MPC + Chronos-2 + radio covariates | 300.1 | 432 | 5.74 | 9.50 | 16 |
| MPC + ExtraTrees | 296.3 | 454 | 8.07 | 19.06 | 19 |
| MPC + DLinear | 295.2 ± 6.2 | 446 ± 4 | 6.98 ± 0.57 | 20.31 ± 2.06 | 13 ± 1 |
| MPC + PatchTST | 291.7 ± 1.9 | 436 ± 6 | 7.15 ± 0.50 | 15.73 ± 2.76 | 16 ± 1 |
| Risk-MPC + LightGBM-Quantile + HO-CQR | 291.5 | 340 | 0.41 | 1.00 | 6 |
| Risk-MPC + Quantile-avg hybrid (SwiftWave-v2 ⊕ LightGBM-Q) + HO-CQR | 290.1 | 340 | 0.38 | 0.75 | 0 |
| MPC + AR(30) linear | 288.6 | 453 | 8.04 | 22.00 | 14 |
| Risk-MPC + SwiftWave-5G v2 ×3-seed ensemble (ours) — median head (uncalibrated) | 285.4 | 340 | 0.86 | 1.88 | 7 |
| Risk-MPC + TempWave-5G-Q (quantile) (uncalibrated) | 278.4 ± 3.1 | 342 ± 2 | 0.82 ± 0.08 | 1.38 ± 0.15 | 0 |
| Risk-MPC + SwiftWave-5G v2 ×3-seed ensemble (ours) — median head + HO-CQR | 278.0 | 329 | 0.61 | 1.25 | 0 |
| Risk-MPC + SwiftWave ablation: no multi-scale stats (uncalibrated) | 275.2 ± 3.9 | 334 ± 2 | 0.91 ± 0.11 | 1.83 ± 0.43 | 7 ± 4 |
| Risk-MPC + SwiftWave ablation: no log-residual (uncalibrated) | 274.1 ± 5.8 | 330 ± 5 | 0.72 ± 0.07 | 1.67 ± 0.26 | 2 ± 2 |
| Risk-MPC + SwiftWave ablation: no log-residual + HO-CQR | 271.2 ± 5.3 | 326 ± 6 | 0.55 ± 0.07 | 1.12 ± 0.18 | 2 ± 2 |
| Risk-MPC + SwiftWave-5G v2 (ours) — median head (uncalibrated) | 270.9 ± 3.2 | 331 ± 5 | 0.93 ± 0.10 | 1.79 ± 0.35 | 2 ± 3 |
| Risk-MPC + TiRex (NXAI) + HO-CQR | 270.6 | 321 | 0.65 | 1.19 | 0 |
| Risk-MPC + TiRex (NXAI) (uncalibrated) | 270.2 | 329 | 0.80 | 1.12 | 11 |
| Risk-MPC + SwiftWave-5G v2 (ours) — median head + HO-CQR | 269.4 ± 2.7 | 323 ± 3 | 0.56 ± 0.08 | 1.19 ± 0.20 | 1 ± 2 |
| Risk-MPC + SwiftWave-5G (ours) — median head (uncalibrated) | 269.3 ± 3.5 | 330 ± 5 | 0.88 ± 0.06 | 1.88 ± 0.14 | 3 ± 3 |
| MPC + TempWave-5G λ=3 + safe bound α=0.1 | 268.6 ± 2.0 | 311 ± 1 | 0.41 ± 0.09 | 0.77 ± 0.21 | 0 |
| Risk-MPC + SwiftWave-5G (ours) — median head + HO-CQR | 266.9 ± 3.9 | 322 ± 6 | 0.60 ± 0.17 | 1.25 ± 0.05 | 5 ± 0 |
| Risk-MPC + Chronos-2 (Amazon) + HO-CQR | 266.4 | 316 | 0.53 | 1.00 | 0 |
| Risk-MPC + TempWave-5G-Q (quantile) + HO-CQR | 265.3 ± 5.0 | 324 ± 2 | 0.60 ± 0.15 | 0.96 ± 0.11 | 3 ± 4 |
| Risk-MPC + SwiftWave ablation: no multi-scale stats + HO-CQR | 264.8 ± 3.4 | 319 ± 3 | 0.54 ± 0.09 | 1.10 ± 0.11 | 0 |
| Risk-MPC + PatchTST-Q (quantile) (uncalibrated) | 264.8 ± 17.5 | 329 ± 15 | 0.61 ± 0.09 | 1.12 ± 0.18 | 2 ± 2 |
| Risk-MPC + SwiftWave ablation: no regime gate (K=1) + HO-CQR | 264.8 ± 9.5 | 318 ± 8 | 0.52 ± 0.11 | 1.00 ± 0.10 | 0 |
| MPC + GRU + safe bound α=0.1 | 261.2 ± 1.4 | 300 ± 1 | 0.31 ± 0.01 | 0.56 ± 0.05 | 0 |
| MPC + LightGBM + safe bound α=0.1 | 260.0 | 301 | 0.27 | 0.44 | 0 |
| Risk-MPC + SwiftWave ablation: no regime gate (K=1) (uncalibrated) | 257.9 ± 8.9 | 314 ± 9 | 0.76 ± 0.10 | 1.60 ± 0.29 | 0 |
| Risk-MPC + Chronos-2 + radio covariates (uncalibrated) | 254.5 | 324 | 0.71 | 1.38 | 0 |
| Risk-MPC + PatchTST-Q (quantile) + HO-CQR | 247.7 ± 4.3 | 310 ± 2 | 0.42 ± 0.03 | 0.85 ± 0.03 | 0 |
| Risk-MPC + Chronos-2 + radio covariates + HO-CQR | 246.7 | 307 | 0.67 | 1.06 | 0 |
| MPC + Chronos-2 (Amazon) + safe bound α=0.1 | 235.5 | 280 | 0.39 | 0.69 | 0 |
| RB (rate-based) | 215.5 | 273 | 0.53 | 0.81 | 23 |

### T4. Edge-device benchmark (1 CPU thread, batch 1)

| Model | Params | MFLOPs | fp32 KB | eager p50 ms | eager p95 ms | ONNXRuntime p50 ms | ONNXRuntime p95 ms | TorchScript p50 ms | int8 KB | int8 p50 ms | int8 p95 ms | forecasts/s (batch 256) | fp32 MAE t+1/3/5 | int8 MAE t+1/3/5 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| MLP | 54659 | 0.109 | 216.208 | 0.031 | 0.031 | 0.011 | 0.012 | 0.016 | 58.624 | 0.128 | 0.141 | 907801.421 | — | — |
| LSTM | 30867 | 0.0 | 123.942 | 0.191 | 0.206 | 0.06 | 0.064 | 0.164 | 37.249 | 1.454 | 1.568 | 50849.141 | — | — |
| GRU | 23187 | 1.348 | 93.942 | 0.954 | 1.019 | 0.06 | 0.063 | 0.932 | 29.187 | 1.535 | 2.043 | 30940.482 | — | — |
| TCN | 51267 | 3.042 | 206.726 | 0.712 | 0.772 | 0.065 | 0.07 | 0.659 | 207.032 | 0.789 | 0.878 | 29414.468 | — | — |
| DLinear | 199 | 0.004 | 3.521 | 0.044 | 0.047 | 0.014 | 0.015 | 0.037 | 4.937 | 0.187 | 0.212 | 267894.516 | — | — |
| PatchTST | 43923 | 0.067 | 180.949 | 0.203 | 0.227 | 0.065 | 0.069 | 0.182 | — | — | — | 49991.701 | — | — |
| TempWave (L=10) | 13955 | 0.269 | 58.437 | 0.387 | 0.419 | 0.031 | 0.033 | 0.395 | 23.493 | 0.67 | 0.761 | 136398.753 | — | — |
| TempWave (L=30) | 13955 | 0.807 | 58.437 | 0.959 | 1.026 | 0.05 | 0.052 | 1.024 | 23.493 | 1.567 | 1.765 | 48508.276 | — | — |
| SwiftWave v1 | 8010 | 0.184 | 39.452 | 0.769 | 0.877 | 0.085 | 0.099 | 0.562 | 27.872 | 0.935 | 1.061 | 69999.863 | [109.5999984741211, 175.0, 209.5] | [110.4000015258789, 175.10000610351562, 209.8000030517578] |
| SwiftWave v2 | 10268 | 0.303 | 48.39 | 0.648 | 0.745 | 0.065 | 0.069 | 0.489 | 36.31 | 0.827 | 0.988 | 63451.148 | [107.19999694824219, 174.39999389648438, 210.60000610351562] | [107.5, 174.3000030517578, 210.6999969482422] |
| Chronos-2 (zero-shot FM) | 119477664 | — | 466709.625 | 50.205 | 55.52 | — | — | — | — | — | — | — | — | — |
| Granite TTM-r2 (zero-shot FM) | 496275 | — | 2103.353 | 4.933 | 6.482 | — | — | — | — | — | — | — | — | — |

### T5. τ-MPC: calibrated quantile chosen on validation streaming QoE (no test data used)

| Model | τ* (3-fold cross-fitted on val, pooled over seeds) | val QoE at τ=0.2/0.25/0.3/0.4/0.5 |
|---|---|---|
| LightGBM-Quantile | 0.2 | 316.9 / 316.7 / 310.3 / 304.3 / 283.4 |
| TempWave-5G-Q (quantile) | 0.25 | 311.8 / 316.3 / 316.2 / 302.4 / 284.0 |
| PatchTST-Q (quantile) | 0.3 | 298.3 / 303.3 / 316.5 / 305.9 / 291.2 |
| SwiftWave-5G (ours) — median head | 0.3 | 312.4 / 312.5 / 319.7 / 301.0 / 283.0 |
| SwiftWave ablation: no regime gate (K=1) | 0.3 | 311.7 / 315.8 / 318.0 / 298.6 / 273.6 |
| SwiftWave ablation: no log-residual | 0.25 | 312.8 / 315.8 / 312.8 / 303.1 / 276.5 |
| SwiftWave ablation: no multi-scale stats | 0.25 | 313.5 / 316.8 / 316.7 / 301.6 / 280.2 |
| SwiftWave-5G v2 (ours) — median head | 0.25 | 316.3 / 317.8 / 314.8 / 299.9 / 273.9 |
| SwiftWave-5G v2 ×3-seed ensemble (ours) — median head | 0.25 | 318.4 / 320.2 / 313.2 / 294.8 / 280.2 |
| Chronos-2 (Amazon) | 0.2 | 307.3 / 302.8 / 299.6 / 284.7 / 266.1 |
| Chronos-2 + radio covariates | 0.3 | 289.7 / 288.7 / 290.8 / 282.2 / 269.7 |
| TiRex (NXAI) | 0.2 | 304.6 / 300.2 / 302.9 / 289.8 / 257.4 |
| Quantile-avg hybrid (SwiftWave-v2 ⊕ LightGBM-Q) | 0.2 | 319.7 / 318.8 / 315.3 / 300.1 / 279.1 |


## SIGCOMM22-BNL
Windows {'train': 4878, 'val': 1605, 'test': 1632}, handovers {'train': 127, 'val': 41, 'test': 41}. Best FM on val: **Chronos-2 (Amazon)**, best DL on val: **TCN**.

### T1. Point-forecast leaderboard (sorted by mean MAE over horizons)

| Model | Family | Params | MAE t+1 | MAE t+3 | MAE t+5 | RMSE | OPR t+1 % | HO-Δ% t+1 | CPU ms (1 sample) | GPU ms/series (batched) |
|---|---|---|---|---|---|---|---|---|---|---|
| Quantile-avg hybrid (SwiftWave-v2 ⊕ LightGBM-Q) | Hybrid | — | 163.1 | 236.4 | 292.4 | 409.7 | 47.7 | 77.1 | — | — |
| LightGBM-Quantile | Classical ML | 232.5k | 164.6 | 237.5 | 294.9 | 407.3 | 50.2 | 75.7 | — | — |
| TempWave-5G-Q (quantile) | Deep learning | 13.9k | 170.5 ± 2.7 | 237.6 ± 1.7 | 293.2 ± 0.5 | 410.4 ± 2.4 | 49.1 ± 1.6 | 70.8 ± 3.7 | 2.13 | — |
| SwiftWave-5G v2 ×3-seed ensemble (ours) — median head | Proposed: SwiftWave-5G (edge) | 30.1k | 166.9 | 245.8 | 307.5 | 431.2 | 44.2 | 80.9 | — | — |
| SwiftWave ablation: no regime gate (K=1) | Proposed: SwiftWave-5G (edge) | 4.2k | 166.9 ± 2.3 | 246.1 ± 2.4 | 307.8 ± 0.2 | 429.0 ± 2.5 | 46.0 ± 2.2 | 86.4 ± 8.3 | — | — |
| Ensemble (NNLS: Chronos-2 (Amazon) + TCN + LightGBM) | Hybrid | — | 170.9 | 246.0 | 304.8 | 402.8 | 55.5 | 64.5 | — | — |
| SwiftWave-5G (ours) — median head | Proposed: SwiftWave-5G (edge) | 7.8k | 166.4 ± 2.0 | 249.8 ± 2.7 | 308.0 ± 1.7 | 429.2 ± 3.6 | 50.0 ± 1.6 | 100.6 ± 7.0 | — | — |
| SwiftWave-5G v2 (ours) — median head | Proposed: SwiftWave-5G (edge) | 10.0k | 168.6 ± 1.3 | 247.8 ± 2.3 | 308.8 ± 1.4 | 433.9 ± 5.4 | 44.1 ± 5.4 | 79.3 ± 15.8 | — | — |
| SwiftWave ablation: no multi-scale stats | Proposed: SwiftWave-5G (edge) | 6.8k | 168.1 ± 4.2 | 247.5 ± 1.3 | 310.5 ± 1.8 | 434.0 ± 2.7 | 46.4 ± 2.7 | 74.7 ± 31.8 | — | — |
| ExtraTrees | Classical ML | 297.2k | 173.6 | 246.5 | 309.4 | 402.0 | 51.1 | 81.5 | — | — |
| PatchTST-Q (quantile) | Deep learning | 46.0k | 186.1 ± 2.3 | 247.7 ± 3.4 | 296.1 ± 2.2 | 414.4 ± 1.1 | 51.9 ± 3.6 | 83.5 ± 7.9 | 1.71 | — |
| Ridge | Classical ML | 0.2k | 174.5 | 246.6 | 309.8 | 403.6 | 46.2 | 91.7 | — | — |
| Persistence | Statistical | — | 168.4 | 253.9 | 316.3 | 459.2 | 49.4 | 78.2 | — | — |
| EWMA(0.5) | Statistical | — | 180.5 | 254.3 | 309.7 | 442.3 | 49.9 | 75.0 | — | — |
| Chronos-2 (Amazon) | Foundation model (zero-shot) | 119.5M | 172.0 | 257.0 | 315.7 | 442.9 | 50.8 | 82.7 | — | 1.15 |
| TCN | Deep learning | 50.3k | 181.3 ± 2.4 | 251.9 ± 1.3 | 311.8 ± 2.1 | 404.5 ± 1.4 | 53.6 ± 3.5 | 54.8 ± 0.8 | 0.76 | — |
| SwiftWave ablation: no log-residual | Proposed: SwiftWave-5G (edge) | 7.8k | 183.0 ± 4.4 | 256.6 ± 1.3 | 312.3 ± 0.7 | 416.2 ± 6.1 | 61.4 ± 4.0 | 62.7 ± 4.0 | — | — |
| Granite TTM-r2 (IBM) | Foundation model (zero-shot) | 496.3k | 182.7 | 257.6 | 312.3 | 439.5 | 54.3 | 76.4 | — | 0.16 |
| Chronos-2 + radio covariates | Foundation model (zero-shot) | 119.5M | 176.7 | 261.0 | 319.4 | 456.1 | 50.4 | 82.0 | — | 3.36 |
| LSTM | Deep learning | 29.9k | 187.2 ± 2.8 | 255.9 ± 1.7 | 318.0 ± 5.9 | 409.3 ± 2.6 | 47.9 ± 4.5 | 65.5 ± 2.2 | 0.37 | — |
| GRU | Deep learning | 22.5k | 182.3 ± 1.7 | 257.7 ± 4.9 | 323.2 ± 8.3 | 408.4 ± 0.5 | 53.0 ± 9.6 | 73.5 ± 2.0 | 1.56 | — |
| TempWave-5G (MSE) | Deep learning | 13.5k | 186.9 ± 4.6 | 255.8 ± 2.5 | 321.3 ± 1.5 | 408.3 ± 2.8 | 48.3 ± 1.0 | 63.3 ± 4.6 | 1.86 | — |
| TiRex (NXAI) | Foundation model (zero-shot) | 35.3M | 171.8 | 263.4 | 329.6 | 453.2 | 50.6 | 86.5 | — | 6.37 |
| MLP | Deep learning | 35.5k | 191.2 ± 1.2 | 256.8 ± 1.4 | 319.0 ± 3.9 | 415.4 ± 1.6 | 53.4 ± 2.0 | 64.5 ± 1.6 | 0.30 | — |
| LightGBM | Classical ML | 46.5k | 176.3 | 263.5 | 332.5 | 419.6 | 49.8 | 59.0 | — | — |
| SwiftWave-5G v2 ×3-seed ensemble (ours) — safe head λ=3 | Proposed: SwiftWave-5G (edge) | 30.1k | 188.2 | 270.9 | 330.3 | 448.5 | 35.4 | 23.4 | — | — |
| SwiftWave-5G v2 (ours) — safe head λ=3 | Proposed: SwiftWave-5G (edge) | 10.0k | 190.2 ± 3.5 | 272.3 ± 1.6 | 332.2 ± 1.2 | 450.9 ± 4.2 | 35.1 ± 2.1 | 23.2 ± 1.2 | — | — |
| TempWave-5G λ=3 [Phase-1, L=10, no HO] | Deep learning | 13.2k | 201.9 ± 5.9 | 270.0 ± 1.5 | 328.5 ± 1.0 | 437.7 ± 1.2 | 33.3 ± 7.4 | 44.6 ± 5.1 | 1.00 | — |
| SwiftWave-5G (ours) — safe head λ=3 | Proposed: SwiftWave-5G (edge) | 7.8k | 187.3 ± 1.5 | 279.7 ± 4.2 | 339.1 ± 0.7 | 454.5 ± 1.4 | 40.3 ± 6.0 | 32.0 ± 1.1 | — | — |
| TempWave-5G λ=3 | Deep learning | 13.5k | 204.6 ± 1.4 | 272.6 ± 1.8 | 333.5 ± 4.7 | 438.5 ± 2.6 | 32.7 ± 1.4 | 21.4 ± 7.7 | 1.77 | — |
| AR(30) linear | Statistical | 0.1k | 188.2 | 283.5 | 353.1 | 430.4 | 67.7 | 79.2 | — | — |
| Stacked hybrid (FM ⊕ DL ⊕ GBDT → GBDT) | Hybrid | — | 182.2 | 279.6 | 365.4 | 440.6 | 53.9 | 50.3 | — | — |
| DLinear | Deep learning | 0.2k | 216.4 ± 45.4 | 285.7 ± 44.2 | 346.7 ± 31.8 | 444.3 ± 34.3 | 40.1 ± 2.4 | 73.0 ± 34.6 | 0.08 | — |
| HarmonicMean | Statistical | — | 239.7 | 305.6 | 352.9 | 523.4 | 43.3 | 42.1 | — | — |
| PatchTST | Deep learning | 41.8k | 270.3 ± 5.5 | 319.2 ± 6.0 | 368.0 ± 4.1 | 489.0 ± 5.5 | 51.3 ± 7.9 | 58.5 ± 4.3 | 0.66 | — |

### T2. Probabilistic forecasts: calibration before/after HO-aware conformal (CQR) — ideal: 0 % error, 80 % coverage

| Model | Calibration | mean |P(y<q_τ)-τ| % | 80% PI coverage % | 80% PI cov. near-HO % | pinball loss | 80% PI width |
|---|---|---|---|---|---|---|
| LightGBM-Quantile | raw | 5.6 | 66.0 | 56.8 | 86.5 | 576 |
| LightGBM-Quantile | HO-CQR | 0.2 | 80.5 | 72.7 | 85.5 | 790 |
| TempWave-5G-Q (quantile) | raw | 1.7 ± 0.3 | 77.2 ± 1.3 | 71.0 ± 1.2 | 84.8 ± 0.3 | 656 ± 11 |
| TempWave-5G-Q (quantile) | HO-CQR | 0.2 ± 0.0 | 79.7 ± 0.0 | 72.6 ± 1.2 | 86.0 ± 0.1 | 781 ± 2 |
| PatchTST-Q (quantile) | raw | 2.7 ± 0.8 | 77.9 ± 1.8 | 70.8 ± 1.9 | 89.3 ± 0.6 | 703 ± 22 |
| PatchTST-Q (quantile) | HO-CQR | 0.4 ± 0.0 | 80.7 ± 0.3 | 75.1 ± 1.8 | 90.2 ± 0.2 | 846 ± 17 |
| SwiftWave-5G (ours) — median head | raw | 1.3 ± 0.5 | 77.4 ± 0.1 | 69.4 ± 0.6 | 89.9 ± 1.7 | 658 ± 13 |
| SwiftWave-5G (ours) — median head | HO-CQR | 0.6 ± 0.1 | 79.5 ± 0.2 | 70.8 ± 0.5 | 91.0 ± 2.2 | 815 ± 25 |
| SwiftWave ablation: no regime gate (K=1) | raw | 1.7 ± 0.3 | 78.2 ± 1.2 | 71.1 ± 0.1 | 88.8 ± 0.7 | 680 ± 17 |
| SwiftWave ablation: no regime gate (K=1) | HO-CQR | 0.6 ± 0.1 | 79.8 ± 0.2 | 72.5 ± 0.5 | 89.7 ± 0.7 | 809 ± 11 |
| SwiftWave ablation: no log-residual | raw | 4.1 ± 1.5 | 76.2 ± 1.7 | 65.2 ± 2.0 | 90.2 ± 0.9 | 643 ± 11 |
| SwiftWave ablation: no log-residual | HO-CQR | 0.4 ± 0.2 | 79.9 ± 0.2 | 72.2 ± 0.3 | 89.9 ± 0.6 | 783 ± 7 |
| SwiftWave ablation: no multi-scale stats | raw | 1.6 ± 0.2 | 77.0 ± 0.9 | 68.7 ± 2.1 | 90.3 ± 1.2 | 662 ± 4 |
| SwiftWave ablation: no multi-scale stats | HO-CQR | 0.6 ± 0.1 | 79.4 ± 0.1 | 72.1 ± 0.3 | 96.5 ± 3.2 | 1077 ± 107 |
| SwiftWave-5G v2 (ours) — median head | raw | 2.5 ± 1.3 | 76.7 ± 0.8 | 70.0 ± 1.3 | 90.7 ± 1.2 | 667 ± 14 |
| SwiftWave-5G v2 (ours) — median head | HO-CQR | 0.7 ± 0.1 | 79.5 ± 0.1 | 72.0 ± 0.7 | 100.3 ± 3.5 | 1237 ± 132 |
| SwiftWave-5G v2 ×3-seed ensemble (ours) — median head | raw | 2.1 | 77.5 | 71.5 | 89.6 | 667 |
| SwiftWave-5G v2 ×3-seed ensemble (ours) — median head | HO-CQR | 0.7 | 79.6 | 72.3 | 100.7 | 1291 |
| Chronos-2 (Amazon) | raw | 2.3 | 73.7 | 62.5 | 93.7 | 675 |
| Chronos-2 (Amazon) | HO-CQR | 0.4 | 79.4 | 70.0 | 93.9 | 876 |
| Chronos-2 + radio covariates | raw | 1.9 | 76.7 | 67.0 | 94.9 | 708 |
| Chronos-2 + radio covariates | HO-CQR | 0.7 | 80.3 | 74.1 | 95.3 | 895 |
| TiRex (NXAI) | raw | 1.2 | 76.9 | 67.8 | 94.7 | 744 |
| TiRex (NXAI) | HO-CQR | 0.4 | 79.4 | 71.7 | 95.9 | 904 |
| Quantile-avg hybrid (SwiftWave-v2 ⊕ LightGBM-Q) | raw | 2.2 | 75.3 | 66.9 | 84.9 | 621 |
| Quantile-avg hybrid (SwiftWave-v2 ⊕ LightGBM-Q) | HO-CQR | 0.3 | 80.0 | 71.6 | 85.0 | 758 |

### T3. Trace-driven video streaming (sorted by QoE)

| ABR scheme | QoE/chunk | bitrate Mbps | rebuffer % | stalls/session | stalls near HO % |
|---|---|---|---|---|---|
| τ-MPC + SwiftWave ablation: no log-residual + HO-CQR (τ by val) | 383.1 ± 7.5 | 441 ± 2 | 2.71 ± 0.63 | 17.67 ± 0.94 | 26 ± 2 |
| τ-MPC + TempWave-5G-Q (quantile) + HO-CQR (τ by val) | 382.6 ± 4.0 | 441 ± 1 | 2.61 ± 0.32 | 18.00 ± 2.45 | 20 ± 10 |
| MPC + TempWave-5G-Q (quantile) | 381.0 ± 5.0 | 449 ± 2 | 3.40 ± 0.47 | 21.67 ± 4.99 | 27 ± 19 |
| MPC + Quantile-avg hybrid (SwiftWave-v2 ⊕ LightGBM-Q) | 379.8 | 444 | 3.07 | 27.00 | 19 |
| τ-MPC + LightGBM-Quantile + HO-CQR (τ by val) | 377.5 | 443 | 3.05 | 29.00 | 24 |
| MPC + Stacked hybrid (FM ⊕ DL ⊕ GBDT → GBDT) | 376.8 | 444 | 3.19 | 30.00 | 17 |
| MPC + TempWave-5G λ=3 | 373.4 ± 2.3 | 442 ± 2 | 3.42 ± 0.31 | 16.33 ± 4.99 | 33 ± 15 |
| MPC + ExtraTrees | 372.4 | 450 | 4.11 | 45.00 | 11 |
| τ-MPC + Quantile-avg hybrid (SwiftWave-v2 ⊕ LightGBM-Q) + HO-CQR (τ by val) | 366.7 | 443 | 3.98 | 25.00 | 24 |
| MPC + LightGBM-Quantile | 365.3 | 448 | 4.36 | 26.00 | 27 |
| MPC + TempWave-5G λ=3 [Phase-1, L=10, no HO] | 363.7 ± 10.6 | 443 ± 7 | 4.11 ± 1.15 | 31.33 ± 21.75 | 14 ± 6 |
| BBA (buffer-based) | 361.0 | 408 | 1.46 | 11.00 | 9 |
| MPC + Chronos-2 (Amazon) | 359.8 | 429 | 3.22 | 39.00 | 18 |
| MPC + EWMA(0.5) | 359.7 | 427 | 3.20 | 30.00 | 23 |
| τ-MPC + TiRex (NXAI) + HO-CQR (τ by val) | 359.0 | 417 | 2.52 | 26.00 | 15 |
| MPC + PatchTST-Q (quantile) | 358.3 ± 11.4 | 441 ± 2 | 4.13 ± 0.86 | 28.00 ± 7.79 | 17 ± 4 |
| Risk-MPC + LightGBM-Quantile (uncalibrated) | 357.6 | 410 | 2.26 | 12.00 | 17 |
| MPC + Oracle point forecast | 357.2 | 430 | 3.06 | 9.00 | 0 |
| τ-MPC + Chronos-2 (Amazon) + HO-CQR (τ by val) | 355.9 | 429 | 3.54 | 27.00 | 26 |
| Risk-MPC + TempWave-5G-Q (quantile) (uncalibrated) | 355.6 ± 8.1 | 399 ± 3 | 1.15 ± 0.42 | 11.00 ± 0.82 | 9 ± 1 |
| τ-MPC + PatchTST-Q (quantile) + HO-CQR (τ by val) | 354.9 ± 13.1 | 427 ± 6 | 3.45 ± 0.69 | 15.33 ± 3.30 | 17 ± 4 |
| MPC + SwiftWave-5G (ours) — safe head λ=3 | 354.5 ± 3.0 | 426 ± 7 | 3.25 ± 0.53 | 24.33 ± 7.04 | 21 ± 8 |
| τ-MPC + SwiftWave ablation: no regime gate (K=1) + HO-CQR (τ by val) | 354.1 ± 10.1 | 424 ± 4 | 3.18 ± 0.49 | 30.33 ± 2.05 | 19 ± 3 |
| MPC + SwiftWave ablation: no regime gate (K=1) | 354.0 ± 7.9 | 426 ± 5 | 3.45 ± 0.44 | 29.00 ± 7.79 | 18 ± 6 |
| τ-MPC + SwiftWave-5G (ours) — median head + HO-CQR (τ by val) | 351.6 ± 6.5 | 420 ± 6 | 3.16 ± 0.66 | 21.00 ± 3.74 | 15 ± 5 |
| MPC + Ensemble (NNLS: Chronos-2 (Amazon) + TCN + LightGBM) | 350.4 | 452 | 5.86 | 76.00 | 16 |
| MPC + SwiftWave-5G v2 (ours) — median head | 350.2 ± 3.8 | 415 ± 4 | 2.78 ± 0.06 | 25.33 ± 1.70 | 8 ± 3 |
| Risk-MPC + Quantile-avg hybrid (SwiftWave-v2 ⊕ LightGBM-Q) + HO-CQR | 349.0 | 389 | 1.34 | 11.00 | 9 |
| MPC + LightGBM | 348.8 | 444 | 4.79 | 37.00 | 22 |
| MPC + SwiftWave ablation: no multi-scale stats | 347.3 ± 14.5 | 422 ± 5 | 3.40 ± 0.83 | 24.33 ± 3.30 | 13 ± 3 |
| τ-MPC + SwiftWave ablation: no multi-scale stats + HO-CQR (τ by val) | 347.2 ± 13.6 | 420 ± 3 | 3.35 ± 0.77 | 22.00 ± 4.32 | 15 ± 2 |
| MPC + Ridge | 347.0 | 448 | 5.60 | 33.00 | 18 |
| MPC + LSTM | 345.4 ± 12.3 | 451 ± 4 | 5.97 ± 1.14 | 51.00 ± 24.34 | 23 ± 11 |
| Risk-MPC + SwiftWave ablation: no multi-scale stats + HO-CQR | 344.6 ± 8.7 | 389 ± 6 | 1.43 ± 0.15 | 11.67 ± 0.94 | 12 ± 5 |
| Risk-MPC + SwiftWave ablation: no log-residual + HO-CQR | 344.2 ± 6.7 | 392 ± 5 | 1.74 ± 0.06 | 12.00 | 8 |
| MPC + SwiftWave-5G (ours) — median head | 343.5 ± 8.9 | 426 ± 8 | 4.02 ± 0.21 | 23.33 ± 2.62 | 23 ± 3 |
| MPC + Chronos-2 + radio covariates | 342.9 | 417 | 3.45 | 23.00 | 17 |
| Risk-MPC + TempWave-5G-Q (quantile) + HO-CQR | 342.8 ± 10.4 | 392 ± 2 | 1.61 ± 0.86 | 6.67 ± 2.87 | 19 ± 10 |
| MPC + SwiftWave-5G v2 ×3-seed ensemble (ours) — median head | 342.8 | 421 | 3.91 | 24.00 | 21 |
| τ-MPC + SwiftWave-5G v2 (ours) — median head + HO-CQR (τ by val) | 342.8 ± 4.1 | 415 ± 2 | 3.27 ± 0.37 | 24.33 ± 1.70 | 18 ± 5 |
| MPC + GRU | 342.6 ± 34.6 | 452 ± 6 | 6.26 ± 2.67 | 80.00 ± 35.14 | 11 ± 4 |
| MPC + SwiftWave-5G v2 (ours) — safe head λ=3 | 342.1 ± 7.6 | 414 ± 9 | 3.33 ± 0.28 | 18.33 ± 2.05 | 19 ± 5 |
| τ-MPC + SwiftWave-5G v2 ×3-seed ensemble (ours) — median head + HO-CQR (τ by val) | 341.0 | 410 | 3.11 | 26.00 | 12 |
| Risk-MPC + Chronos-2 (Amazon) (uncalibrated) | 340.4 | 391 | 1.46 | 13.00 | 8 |
| Risk-MPC + LightGBM-Quantile + HO-CQR | 340.3 | 389 | 1.87 | 10.00 | 10 |
| MPC + SwiftWave-5G v2 ×3-seed ensemble (ours) — safe head λ=3 | 339.2 | 418 | 3.71 | 16.00 | 19 |
| Risk-MPC + Chronos-2 (Amazon) + HO-CQR | 339.1 | 386 | 1.52 | 10.00 | 10 |
| MPC + Granite TTM-r2 (IBM) | 338.1 | 434 | 5.35 | 34.00 | 21 |
| MPC + SwiftWave ablation: no log-residual | 337.2 ± 23.0 | 453 ± 5 | 6.85 ± 1.88 | 96.00 ± 25.96 | 15 ± 5 |
| Risk-MPC + SwiftWave ablation: no regime gate (K=1) + HO-CQR | 334.8 ± 1.9 | 386 ± 1 | 1.85 ± 0.13 | 11.00 ± 1.41 | 15 ± 4 |
| MPC + Persistence | 334.3 | 407 | 3.30 | 23.00 | 9 |
| MPC + TCN | 333.8 ± 15.5 | 451 ± 3 | 6.64 ± 1.10 | 64.00 ± 12.19 | 14 ± 3 |
| Risk-MPC + SwiftWave ablation: no log-residual (uncalibrated) | 333.5 ± 14.6 | 371 ± 12 | 1.24 ± 0.42 | 11.00 ± 0.82 | 12 ± 4 |
| MPC + TiRex (NXAI) | 332.3 | 420 | 4.22 | 23.00 | 13 |
| Risk-MPC + SwiftWave ablation: no multi-scale stats (uncalibrated) | 331.8 ± 7.4 | 390 ± 8 | 2.25 ± 0.67 | 9.33 ± 2.49 | 12 ± 4 |
| Risk-MPC + SwiftWave-5G (ours) — median head + HO-CQR | 331.3 ± 10.7 | 386 ± 2 | 2.06 ± 0.82 | 9.00 ± 3.56 | 14 ± 8 |
| τ-MPC + Chronos-2 + radio covariates + HO-CQR (τ by val) | 329.0 | 415 | 4.12 | 27.00 | 19 |
| MPC + MLP | 328.8 ± 12.9 | 451 ± 2 | 6.98 ± 0.91 | 65.00 ± 13.44 | 14 ± 3 |
| Risk-MPC + SwiftWave-5G v2 (ours) — median head + HO-CQR | 328.5 ± 4.9 | 382 ± 4 | 1.72 ± 0.11 | 10.67 ± 0.94 | 13 ± 5 |
| MPC + TempWave-5G (MSE) | 327.7 ± 17.5 | 450 ± 4 | 7.03 ± 0.82 | 60.67 ± 16.21 | 19 ± 8 |
| MPC + DLinear | 325.9 ± 49.8 | 429 ± 21 | 5.40 ± 1.77 | 27.67 ± 3.09 | 22 ± 4 |
| MPC + LightGBM + safe bound α=0.1 | 324.5 | 373 | 1.69 | 12.00 | 8 |
| Risk-MPC + Quantile-avg hybrid (SwiftWave-v2 ⊕ LightGBM-Q) (uncalibrated) | 324.5 | 396 | 3.31 | 6.00 | 17 |
| Risk-MPC + SwiftWave ablation: no regime gate (K=1) (uncalibrated) | 320.2 ± 15.6 | 379 ± 5 | 2.27 ± 0.62 | 8.00 ± 1.41 | 27 ± 13 |
| Risk-MPC + SwiftWave-5G (ours) — median head (uncalibrated) | 316.3 ± 9.3 | 382 ± 3 | 2.73 ± 0.69 | 8.00 ± 1.41 | 22 ± 9 |
| Risk-MPC + PatchTST-Q (quantile) (uncalibrated) | 316.2 ± 13.5 | 369 ± 16 | 1.67 ± 1.01 | 8.00 ± 2.83 | 23 ± 19 |
| Risk-MPC + SwiftWave-5G v2 (ours) — median head (uncalibrated) | 316.0 ± 6.1 | 379 ± 6 | 2.39 ± 0.49 | 9.00 ± 2.16 | 25 ± 14 |
| Risk-MPC + SwiftWave-5G v2 ×3-seed ensemble (ours) — median head + HO-CQR | 315.5 | 379 | 2.64 | 7.00 | 43 |
| Risk-MPC + PatchTST-Q (quantile) + HO-CQR | 312.7 ± 5.7 | 362 ± 12 | 1.28 ± 0.43 | 11.00 ± 0.82 | 9 ± 1 |
| MPC + PatchTST | 309.3 ± 19.3 | 425 ± 2 | 6.38 ± 1.58 | 30.67 ± 11.73 | 20 ± 0 |
| Risk-MPC + SwiftWave-5G v2 ×3-seed ensemble (ours) — median head (uncalibrated) | 307.7 | 379 | 3.17 | 4.00 | 50 |
| MPC + TempWave-5G λ=3 + safe bound α=0.1 | 305.7 ± 10.9 | 358 ± 10 | 1.90 ± 0.08 | 12.33 ± 0.47 | 16 ± 1 |
| Risk-MPC + Chronos-2 + radio covariates + HO-CQR | 302.9 | 354 | 0.76 | 10.00 | 20 |
| Risk-MPC + Chronos-2 + radio covariates (uncalibrated) | 300.9 | 353 | 0.76 | 10.00 | 20 |
| MPC + Chronos-2 (Amazon) + safe bound α=0.1 | 297.2 | 351 | 1.69 | 12.00 | 8 |
| Risk-MPC + TiRex (NXAI) + HO-CQR | 290.0 | 346 | 1.18 | 9.00 | 11 |
| Risk-MPC + TiRex (NXAI) (uncalibrated) | 289.6 | 346 | 0.94 | 13.00 | 8 |
| MPC + TCN + safe bound α=0.1 | 289.3 ± 12.5 | 344 ± 7 | 1.81 ± 0.10 | 11.33 ± 1.70 | 18 ± 3 |
| MPC + AR(30) linear | 278.2 | 445 | 9.92 | 164.00 | 9 |
| MPC + HarmonicMean | 275.1 | 365 | 3.66 | 10.00 | 10 |
| RB (rate-based) | 266.3 | 311 | 0.46 | 11.00 | 9 |

### T5. τ-MPC: calibrated quantile chosen on validation streaming QoE (no test data used)

| Model | τ* (3-fold cross-fitted on val, pooled over seeds) | val QoE at τ=0.2/0.25/0.3/0.4/0.5 |
|---|---|---|
| LightGBM-Quantile | 0.45 | 426.7 / 429.6 / 444.1 / 443.7 / 443.4 |
| TempWave-5G-Q (quantile) | 0.35 | 441.2 / 439.8 / 444.8 / 442.9 / 443.3 |
| PatchTST-Q (quantile) | 0.35 | 414.0 / 420.0 / 431.3 / 432.6 / 432.0 |
| SwiftWave-5G (ours) — median head | 0.4 | 406.3 / 408.3 / 414.3 / 420.0 / 418.4 |
| SwiftWave ablation: no regime gate (K=1) | 0.45 | 401.3 / 408.5 / 411.4 / 421.5 / 417.6 |
| SwiftWave ablation: no log-residual | 0.35 | 442.7 / 443.7 / 444.6 / 441.8 / 438.6 |
| SwiftWave ablation: no multi-scale stats | 0.4 | 415.2 / 415.1 / 415.5 / 422.0 / 416.5 |
| SwiftWave-5G v2 (ours) — median head | 0.45 | 399.3 / 399.8 / 402.5 / 408.8 / 412.5 |
| SwiftWave-5G v2 ×3-seed ensemble (ours) — median head | 0.4 | 398.6 / 403.4 / 400.1 / 416.8 / 407.6 |
| Chronos-2 (Amazon) | 0.45 | 418.4 / 419.5 / 426.5 / 422.0 / 422.9 |
| Chronos-2 + radio covariates | 0.45 | 392.2 / 391.1 / 405.9 / 409.5 / 411.7 |
| TiRex (NXAI) | 0.45 | 395.8 / 392.4 / 413.5 / 414.5 / 409.5 |
| Quantile-avg hybrid (SwiftWave-v2 ⊕ LightGBM-Q) | 0.45 | 422.0 / 430.1 / 436.4 / 439.4 / 439.2 |

## T6. Statistical significance of headline claims

Paired bootstrap (streaming: over test sessions, 10k reps; accuracy: 60-s moving blocks, 2k reps). QoE Δ>0 favours A; MAE Δ<0 favours A. p = two-sided bootstrap p-value.

| dataset | metric | A | B | sessions | delta | ci95 | p | A_wins_sessions | rebuf_delta_pp |
|---|---|---|---|---|---|---|---|---|---|
| Lumos5G | QoE/chunk (A−B) | τ-MPC + Quantile-avg hybrid (SwiftWave-v2 ⊕ LightGBM-Q) + HO-CQR (τ by val) | MPC + TempWave-5G λ=3 | 16 | 12.0 | [-0.7, +25.4] | 0.0648 | 11/16 | -2.52 [-3.31, -1.80] |
| Lumos5G | QoE/chunk (A−B) | τ-MPC + Quantile-avg hybrid (SwiftWave-v2 ⊕ LightGBM-Q) + HO-CQR (τ by val) | MPC + LightGBM-Quantile | 16 | 27.5 | [+10.0, +47.7] | 0.0012 | 11/16 | -4.37 [-5.34, -3.48] |
| Lumos5G | QoE/chunk (A−B) | τ-MPC + Quantile-avg hybrid (SwiftWave-v2 ⊕ LightGBM-Q) + HO-CQR (τ by val) | MPC + Chronos-2 (Amazon) | 16 | 35.2 | [+18.6, +53.6] | 0.0000 | 12/16 | -4.26 [-5.15, -3.39] |
| Lumos5G | QoE/chunk (A−B) | τ-MPC + Quantile-avg hybrid (SwiftWave-v2 ⊕ LightGBM-Q) + HO-CQR (τ by val) | MPC + Oracle point forecast | 16 | -4.8 | [-22.1, +14.6] | 0.5942 | 6/16 | -0.69 [-2.01, +0.47] |
| Lumos5G | QoE/chunk (A−B) | τ-MPC + TempWave-5G-Q (quantile) + HO-CQR (τ by val) | MPC + TempWave-5G-Q (quantile) | 16 | 25.3 | [+8.7, +44.4] | 0.0012 | 10/16 | -4.40 [-5.40, -3.46] |
| Lumos5G | QoE/chunk (A−B) | τ-MPC + SwiftWave-5G v2 ×3-seed ensemble (ours) — median head + HO-CQR (τ by val) | MPC + SwiftWave-5G v2 ×3-seed ensemble (ours) — median head | 16 | 21.6 | [+8.6, +34.8] | 0.0010 | 12/16 | -3.45 [-4.21, -2.72] |
| Lumos5G | QoE/chunk (A−B) | τ-MPC + Chronos-2 (Amazon) + HO-CQR (τ by val) | MPC + Chronos-2 (Amazon) | 16 | 10.4 | [-8.0, +30.5] | 0.2834 | 10/16 | -4.28 [-5.15, -3.46] |
| Lumos5G | QoE/chunk (A−B) | MPC + TempWave-5G λ=3 | MPC + TempWave-5G (MSE) | 16 | 26.0 | [+14.0, +40.3] | 0.0000 | 15/16 | -3.18 [-3.95, -2.41] |
| Lumos5G | MAE t+3 (A−B, Mbps) | Quantile-avg hybrid (SwiftWave-v2 ⊕ LightGBM-Q) | LightGBM-Quantile | 166 blocks | 0.74 | [+0.02, +1.47] | 0.0440 | — | — |
| Lumos5G | MAE t+3 (A−B, Mbps) | SwiftWave-5G v2 ×3-seed ensemble (ours) — median head | Chronos-2 (Amazon) | 166 blocks | -16.459999084472656 | [-20.21, -13.02] | 0.0000 | — | — |
| Lumos5G | MAE t+3 (A−B, Mbps) | TempWave-5G-Q (quantile) | Chronos-2 (Amazon) | 166 blocks | -22.93000030517578 | [-27.36, -18.60] | 0.0000 | — | — |
| Lumos5G | MAE t+3 (A−B, Mbps) | SwiftWave-5G v2 ×3-seed ensemble (ours) — median head | TiRex (NXAI) | 166 blocks | -16.270000457763672 | [-19.57, -13.44] | 0.0000 | — | — |
| Lumos5G | MAE t+3 (A−B, Mbps) | SwiftWave-5G (ours) — median head | SwiftWave ablation: no log-residual | 166 blocks | 0.47999998927116394 | [-0.62, +1.54] | 0.3750 | — | — |
| Lumos5G | MAE t+3 (A−B, Mbps) | SwiftWave-5G (ours) — median head | SwiftWave ablation: no regime gate (K=1) | 166 blocks | -2.1500000953674316 | [-3.70, -0.66] | 0.0020 | — | — |
| SIGCOMM22-BNL | QoE/chunk (A−B) | τ-MPC + Quantile-avg hybrid (SwiftWave-v2 ⊕ LightGBM-Q) + HO-CQR (τ by val) | MPC + TempWave-5G λ=3 | 1 | -6.624291944558138 | n/a (too few test sessions) | n/a | 0/1 | — |
| SIGCOMM22-BNL | QoE/chunk (A−B) | τ-MPC + Quantile-avg hybrid (SwiftWave-v2 ⊕ LightGBM-Q) + HO-CQR (τ by val) | MPC + LightGBM-Quantile | 1 | 1.4032285932908621 | n/a (too few test sessions) | n/a | 1/1 | — |
| SIGCOMM22-BNL | QoE/chunk (A−B) | τ-MPC + Quantile-avg hybrid (SwiftWave-v2 ⊕ LightGBM-Q) + HO-CQR (τ by val) | MPC + Chronos-2 (Amazon) | 1 | 6.981967946589236 | n/a (too few test sessions) | n/a | 1/1 | — |
| SIGCOMM22-BNL | QoE/chunk (A−B) | τ-MPC + Quantile-avg hybrid (SwiftWave-v2 ⊕ LightGBM-Q) + HO-CQR (τ by val) | MPC + Oracle point forecast | 1 | 9.528044076171 | n/a (too few test sessions) | n/a | 1/1 | — |
| SIGCOMM22-BNL | QoE/chunk (A−B) | τ-MPC + TempWave-5G-Q (quantile) + HO-CQR (τ by val) | MPC + TempWave-5G-Q (quantile) | 1 | 1.580284276723205 | n/a (too few test sessions) | n/a | 1/1 | — |
| SIGCOMM22-BNL | QoE/chunk (A−B) | τ-MPC + SwiftWave-5G v2 ×3-seed ensemble (ours) — median head + HO-CQR (τ by val) | MPC + SwiftWave-5G v2 ×3-seed ensemble (ours) — median head | 1 | -1.7821728523231855 | n/a (too few test sessions) | n/a | 0/1 | — |
| SIGCOMM22-BNL | QoE/chunk (A−B) | τ-MPC + Chronos-2 (Amazon) + HO-CQR (τ by val) | MPC + Chronos-2 (Amazon) | 1 | -3.8653546482809134 | n/a (too few test sessions) | n/a | 0/1 | — |
| SIGCOMM22-BNL | QoE/chunk (A−B) | MPC + TempWave-5G λ=3 | MPC + TempWave-5G (MSE) | 1 | 45.66569522738524 | n/a (too few test sessions) | n/a | 1/1 | — |
| SIGCOMM22-BNL | MAE t+3 (A−B, Mbps) | Quantile-avg hybrid (SwiftWave-v2 ⊕ LightGBM-Q) | LightGBM-Quantile | 28 blocks | -1.1 | [-7.04, +4.20] | 0.7290 | — | — |
| SIGCOMM22-BNL | MAE t+3 (A−B, Mbps) | SwiftWave-5G v2 ×3-seed ensemble (ours) — median head | Chronos-2 (Amazon) | 28 blocks | -11.170000076293945 | [-20.59, -3.15] | 0.0010 | — | — |
| SIGCOMM22-BNL | MAE t+3 (A−B, Mbps) | TempWave-5G-Q (quantile) | Chronos-2 (Amazon) | 28 blocks | -20.93000030517578 | [-32.47, -8.68] | 0.0000 | — | — |
| SIGCOMM22-BNL | MAE t+3 (A−B, Mbps) | SwiftWave-5G v2 ×3-seed ensemble (ours) — median head | TiRex (NXAI) | 28 blocks | -17.6299991607666 | [-29.19, -7.48] | 0.0000 | — | — |
| SIGCOMM22-BNL | MAE t+3 (A−B, Mbps) | SwiftWave-5G (ours) — median head | SwiftWave ablation: no log-residual | 28 blocks | -1.7400000095367432 | [-9.10, +5.23] | 0.6410 | — | — |
| SIGCOMM22-BNL | MAE t+3 (A−B, Mbps) | SwiftWave-5G (ours) — median head | SwiftWave ablation: no regime gate (K=1) | 28 blocks | 3.309999942779541 | [+0.17, +6.71] | 0.0430 | — | — |

## T7. Head-to-head with Prognos on the paper's protocol (16K VoD, 60×2-s chunks, 240-s sessions)

Prognos-style uses **ground-truth** future handovers (the paper's best case). Ours uses no oracle.

| dataset | ABR | variant | sessions | stall_pct | base_stall_pct | stall_reduction_pct | norm_bitrate | base_norm_bitrate | qoe | base_qoe |
|---|---|---|---|---|---|---|---|---|---|---|
| Lumos5G | RB | +PR-GT (Prognos-style, oracle HO) | 53 | 1.459 | 1.459 | 0.0 | 0.461 | 0.461 | 228.6 | 228.7 |
| Lumos5G | RB | +PR-GT harsh (ho_score=0.5, oracle HO) | 53 | 1.364 | 1.459 | 6.5 | 0.459 | 0.461 | 229.3 | 228.7 |
| Lumos5G | RB | +Ours (τ-MPC, HO-CQR) | 53 | 0.843 | 1.459 | 42.2 | 0.474 | 0.461 | 231.9 | 228.7 |
| Lumos5G | fastMPC | +PR-GT (Prognos-style, oracle HO) | 53 | 2.1 | 2.107 | 0.3 | 0.604 | 0.604 | 319.6 | 319.8 |
| Lumos5G | fastMPC | +PR-GT harsh (ho_score=0.5, oracle HO) | 53 | 2.013 | 2.107 | 4.5 | 0.602 | 0.604 | 319.7 | 319.8 |
| Lumos5G | fastMPC | +Ours (τ-MPC, HO-CQR) | 53 | 1.729 | 2.107 | 18.0 | 0.651 | 0.604 | 354.2 | 319.8 |
| Lumos5G | robustMPC | +PR-GT (Prognos-style, oracle HO) | 53 | 1.53 | 1.53 | 0.0 | 0.541 | 0.541 | 283.5 | 283.4 |
| Lumos5G | robustMPC | +PR-GT harsh (ho_score=0.5, oracle HO) | 53 | 1.474 | 1.53 | 3.7 | 0.538 | 0.541 | 283.9 | 283.4 |
| Lumos5G | robustMPC | +Ours (τ-MPC, HO-CQR) | 53 | 0.908 | 1.53 | 40.7 | 0.573 | 0.541 | 315.0 | 283.4 |
| SIGCOMM22-BNL | RB | +PR-GT (Prognos-style, oracle HO) | 12 | 0.844 | 0.844 | 0.0 | 0.414 | 0.415 | 218.5 | 219.0 |
| SIGCOMM22-BNL | RB | +PR-GT harsh (ho_score=0.5, oracle HO) | 12 | 0.844 | 0.844 | 0.0 | 0.412 | 0.415 | 216.9 | 219.0 |
| SIGCOMM22-BNL | RB | +Ours (τ-MPC, HO-CQR) | 12 | 0.683 | 0.844 | 19.1 | 0.495 | 0.415 | 266.5 | 219.0 |
| SIGCOMM22-BNL | fastMPC | +PR-GT (Prognos-style, oracle HO) | 12 | 3.387 | 3.387 | 0.0 | 0.512 | 0.512 | 232.9 | 233.0 |
| SIGCOMM22-BNL | fastMPC | +PR-GT harsh (ho_score=0.5, oracle HO) | 12 | 3.439 | 3.387 | -1.5 | 0.508 | 0.512 | 230.4 | 233.0 |
| SIGCOMM22-BNL | fastMPC | +Ours (τ-MPC, HO-CQR) | 12 | 3.433 | 3.387 | -1.3 | 0.628 | 0.512 | 325.8 | 233.0 |
| SIGCOMM22-BNL | robustMPC | +PR-GT (Prognos-style, oracle HO) | 12 | 1.289 | 1.289 | 0.0 | 0.469 | 0.469 | 247.4 | 248.2 |
| SIGCOMM22-BNL | robustMPC | +PR-GT harsh (ho_score=0.5, oracle HO) | 12 | 1.247 | 1.289 | 3.2 | 0.465 | 0.469 | 246.1 | 248.2 |
| SIGCOMM22-BNL | robustMPC | +Ours (τ-MPC, HO-CQR) | 12 | 1.405 | 1.289 | -9.1 | 0.583 | 0.469 | 324.2 | 248.2 |

Paper-reported (fig14/summary.json, Prognos on its own traces):

| ABR | paper_base_stall | paper_prognos_stall | paper_stall_reduction_pct | paper_base_norm_bitrate | paper_prognos_norm_bitrate |
|---|---|---|---|---|---|
| RB | 0.583 | 0.299 | 48.7 | 0.471 | 0.49 |
| fastMPC | 0.625 | 0.327 | 47.7 | 0.831 | 0.844 |
| robustMPC | 0.723 | 0.473 | 34.6 | 0.745 | 0.742 |

Paired bootstrap, Ours vs Prognos-style (oracle HO), per 240-s session:

| dataset | ABR | metric | comparison | sessions | delta | ci95 | p |
|---|---|---|---|---|---|---|---|
| Lumos5G | RB | qoe | Ours − PR-GT (Prognos-style, oracle HO) | 53 | 3.288 | [-7.986, +15.427] | 0.5962 |
| Lumos5G | RB | stall_pct | Ours − PR-GT (Prognos-style, oracle HO) | 53 | -0.616 | [-1.176, -0.161] | 0.0038 |
| Lumos5G | RB | qoe | Ours − PR-GT harsh (ho_score=0.5, oracle HO) | 53 | 2.581 | [-8.681, +14.911] | 0.6828 |
| Lumos5G | RB | stall_pct | Ours − PR-GT harsh (ho_score=0.5, oracle HO) | 53 | -0.522 | [-1.009, -0.111] | 0.0078 |
| Lumos5G | fastMPC | qoe | Ours − PR-GT (Prognos-style, oracle HO) | 53 | 34.632 | [+19.038, +51.032] | 0.0 |
| Lumos5G | fastMPC | stall_pct | Ours − PR-GT (Prognos-style, oracle HO) | 53 | -0.371 | [-1.236, +0.489] | 0.4062 |
| Lumos5G | fastMPC | qoe | Ours − PR-GT harsh (ho_score=0.5, oracle HO) | 53 | 34.495 | [+18.467, +50.938] | 0.0 |
| Lumos5G | fastMPC | stall_pct | Ours − PR-GT harsh (ho_score=0.5, oracle HO) | 53 | -0.285 | [-1.167, +0.593] | 0.51 |
| Lumos5G | robustMPC | qoe | Ours − PR-GT (Prognos-style, oracle HO) | 53 | 31.47 | [+19.811, +44.412] | 0.0 |
| Lumos5G | robustMPC | stall_pct | Ours − PR-GT (Prognos-style, oracle HO) | 53 | -0.623 | [-1.298, -0.110] | 0.0082 |
| Lumos5G | robustMPC | qoe | Ours − PR-GT harsh (ho_score=0.5, oracle HO) | 53 | 31.064 | [+19.092, +44.004] | 0.0 |
| Lumos5G | robustMPC | stall_pct | Ours − PR-GT harsh (ho_score=0.5, oracle HO) | 53 | -0.567 | [-1.237, -0.085] | 0.011 |
| SIGCOMM22-BNL | RB | qoe | Ours − PR-GT (Prognos-style, oracle HO) | 12 | 48.064 | [+28.724, +67.271] | 0.0 |
| SIGCOMM22-BNL | RB | stall_pct | Ours − PR-GT (Prognos-style, oracle HO) | 12 | -0.161 | [-0.457, +0.004] | 0.2188 |
| SIGCOMM22-BNL | RB | qoe | Ours − PR-GT harsh (ho_score=0.5, oracle HO) | 12 | 49.592 | [+29.700, +69.797] | 0.0 |
| SIGCOMM22-BNL | RB | stall_pct | Ours − PR-GT harsh (ho_score=0.5, oracle HO) | 12 | -0.161 | [-0.471, +0.004] | 0.217 |
| SIGCOMM22-BNL | fastMPC | qoe | Ours − PR-GT (Prognos-style, oracle HO) | 12 | 92.886 | [+59.488, +129.192] | 0.0 |
| SIGCOMM22-BNL | fastMPC | stall_pct | Ours − PR-GT (Prognos-style, oracle HO) | 12 | 0.046 | [-2.083, +1.771] | 0.8862 |
| SIGCOMM22-BNL | fastMPC | qoe | Ours − PR-GT harsh (ho_score=0.5, oracle HO) | 12 | 95.398 | [+61.015, +133.429] | 0.0 |
| SIGCOMM22-BNL | fastMPC | stall_pct | Ours − PR-GT harsh (ho_score=0.5, oracle HO) | 12 | -0.006 | [-2.072, +1.688] | 0.9464 |
| SIGCOMM22-BNL | robustMPC | qoe | Ours − PR-GT (Prognos-style, oracle HO) | 12 | 76.783 | [+52.254, +99.078] | 0.0 |
| SIGCOMM22-BNL | robustMPC | stall_pct | Ours − PR-GT (Prognos-style, oracle HO) | 12 | 0.117 | [-0.642, +0.899] | 0.7986 |
| SIGCOMM22-BNL | robustMPC | qoe | Ours − PR-GT harsh (ho_score=0.5, oracle HO) | 12 | 78.116 | [+53.930, +100.488] | 0.0 |
| SIGCOMM22-BNL | robustMPC | stall_pct | Ours − PR-GT harsh (ho_score=0.5, oracle HO) | 12 | 0.158 | [-0.586, +0.941] | 0.6768 |

## T8. Handover stress test (Lumos5G, extra HOs injected from the paper's 43k measured HO durations)

| ho_rate | scheme | stall_pct | norm_bitrate | qoe |
|---|---|---|---|---|
| 1x | fastMPC +Ours (τ-MPC, HO-CQR) | 3.437 | 0.678 | 345.143 |
| 1x | fastMPC +PR-GT (Prognos-style, oracle HO) | 2.1 | 0.604 | 319.607 |
| 1x | fastMPC +PR-GT harsh (ho_score=0.5, oracle HO) | 2.013 | 0.602 | 319.745 |
| 1x | fastMPC base | 2.107 | 0.604 | 319.834 |
| 1x | robustMPC +Ours (τ-MPC, HO-CQR) | 1.202 | 0.602 | 327.989 |
| 1x | robustMPC +PR-GT (Prognos-style, oracle HO) | 1.53 | 0.541 | 283.495 |
| 1x | robustMPC +PR-GT harsh (ho_score=0.5, oracle HO) | 1.474 | 0.538 | 283.9 |
| 1x | robustMPC base | 1.53 | 0.541 | 283.447 |
| 2x | fastMPC +Ours (τ-MPC, HO-CQR) | 3.235 | 0.678 | 346.241 |
| 2x | fastMPC +PR-GT (Prognos-style, oracle HO) | 2.317 | 0.599 | 312.175 |
| 2x | fastMPC +PR-GT harsh (ho_score=0.5, oracle HO) | 1.95 | 0.594 | 313.664 |
| 2x | fastMPC base | 2.307 | 0.6 | 312.481 |
| 2x | robustMPC +Ours (τ-MPC, HO-CQR) | 1.136 | 0.604 | 329.067 |
| 2x | robustMPC +PR-GT (Prognos-style, oracle HO) | 1.485 | 0.534 | 279.999 |
| 2x | robustMPC +PR-GT harsh (ho_score=0.5, oracle HO) | 1.274 | 0.526 | 278.785 |
| 2x | robustMPC base | 1.492 | 0.534 | 279.014 |
| 4x | fastMPC +Ours (τ-MPC, HO-CQR) | 3.653 | 0.66 | 323.383 |
| 4x | fastMPC +PR-GT (Prognos-style, oracle HO) | 1.988 | 0.569 | 292.715 |
| 4x | fastMPC +PR-GT harsh (ho_score=0.5, oracle HO) | 1.842 | 0.562 | 292.226 |
| 4x | fastMPC base | 2.0 | 0.572 | 294.793 |
| 4x | robustMPC +Ours (τ-MPC, HO-CQR) | 1.436 | 0.587 | 305.575 |
| 4x | robustMPC +PR-GT (Prognos-style, oracle HO) | 1.344 | 0.505 | 258.444 |
| 4x | robustMPC +PR-GT harsh (ho_score=0.5, oracle HO) | 1.263 | 0.494 | 254.54 |
| 4x | robustMPC base | 1.344 | 0.508 | 261.286 |

## T9. Cross-dataset / cross-country generalisation (throughput + HO inputs only; mean of 3 seeds)

nMAE = MAE / mean target throughput (%). HO-CQR recalibration uses only the target's validation split.

| source | model | target | nMAE_t1 | nMAE_t3 | nMAE_t3_sd | nMAE_t5 | calib_err_raw | calib_err_HOCQR | cov80_raw | cov80_HOCQR |
|---|---|---|---|---|---|---|---|---|---|---|
| — | Persistence | Lumos5G (US) | 20.850000381469727 | 35.209999084472656 | — | 43.61000061035156 | — | — | — | — |
| — | Persistence | BNL (US) | 22.760000228881836 | 34.16999816894531 | — | 42.45000076293945 | — | — | — | — |
| — | Persistence | Irish-5G (IE) | 33.15999984741211 | 66.44999694824219 | — | 78.6500015258789 | — | — | — | — |
| Lumos5G (US) | SwiftWave-v2 | Lumos5G (US) | 20.3700008392334 | 34.040000915527344 | 0.029999999329447746 | 41.54999923706055 | 1.18 | 0.06 | 77.54 | 80.12 |
| Lumos5G (US) | SwiftWave-v2 | BNL (US) | 22.799999237060547 | 34.099998474121094 | 0.30000001192092896 | 42.34000015258789 | 2.48 | 0.32 | 73.52 | 79.49 |
| Lumos5G (US) | SwiftWave-v2 | Irish-5G (IE) | 34.66999816894531 | 68.23999786376953 | 1.9199999570846558 | 77.87999725341797 | 7.72 | 0.47 | 70.51 | 79.75 |
| Lumos5G (US) | SwiftWave-v2 w/o log-residual | Lumos5G (US) | 21.200000762939453 | 34.369998931884766 | 0.09000000357627869 | 42.08000183105469 | 2.22 | 0.1 | 76.05 | 80.18 |
| Lumos5G (US) | SwiftWave-v2 w/o log-residual | BNL (US) | 25.780000686645508 | 36.52000045776367 | 0.5899999737739563 | 43.959999084472656 | 4.99 | 0.37 | 68.42 | 79.95 |
| Lumos5G (US) | SwiftWave-v2 w/o log-residual | Irish-5G (IE) | 44.93000030517578 | 82.01000213623047 | 4.269999980926514 | 98.11000061035156 | 21.49 | 1.09 | 65.77 | 79.59 |
| BNL (US) | SwiftWave-v2 | Lumos5G (US) | 21.020000457763672 | 34.959999084472656 | 0.12999999523162842 | 43.41999816894531 | 4.04 | 0.08 | 71.61 | 80.17 |
| BNL (US) | SwiftWave-v2 | BNL (US) | 22.790000915527344 | 33.20000076293945 | 0.3499999940395355 | 41.56999969482422 | 2.56 | 0.6 | 76.64 | 79.57 |
| BNL (US) | SwiftWave-v2 | Irish-5G (IE) | 33.52000045776367 | 66.55000305175781 | 1.159999966621399 | 82.1500015258789 | 4.99 | 1.1 | 64.89 | 79.69 |
| BNL (US) | SwiftWave-v2 w/o log-residual | Lumos5G (US) | 25.93000030517578 | 37.29999923706055 | 0.49000000953674316 | 44.75 | 3.97 | 0.08 | 70.26 | 80.11 |
| BNL (US) | SwiftWave-v2 w/o log-residual | BNL (US) | 25.479999542236328 | 34.470001220703125 | 0.18000000715255737 | 42.599998474121094 | 2.93 | 0.53 | 77.53 | 79.75 |
| BNL (US) | SwiftWave-v2 w/o log-residual | Irish-5G (IE) | 88.55999755859375 | 115.83000183105469 | 16.889999389648438 | 132.9600067138672 | 26.13 | 1.72 | 50.61 | 79.33 |
| Irish-5G (IE) | SwiftWave-v2 | Lumos5G (US) | 27.15999984741211 | 53.06999969482422 | 3.549999952316284 | 65.62000274658203 | 19.61 | 0.15 | 44.16 | 80.26 |
| Irish-5G (IE) | SwiftWave-v2 | BNL (US) | 28.709999084472656 | 50.25 | 2.390000104904175 | 63.439998626708984 | 19.14 | 0.8 | 51.74 | 79.87 |
| Irish-5G (IE) | SwiftWave-v2 | Irish-5G (IE) | 28.18000030517578 | 44.41999816894531 | 0.28999999165534973 | 53.34000015258789 | 3.27 | 0.57 | 80.7 | 79.89 |
| Irish-5G (IE) | SwiftWave-v2 w/o log-residual | Lumos5G (US) | 72.97000122070312 | 82.94999694824219 | 0.75 | 84.97000122070312 | 30.55 | 0.26 | 29.98 | 80.56 |
| Irish-5G (IE) | SwiftWave-v2 w/o log-residual | BNL (US) | 84.25 | 89.38999938964844 | 0.3100000023841858 | 90.26000213623047 | 33.96 | 0.73 | 31.91 | 80.06 |
| Irish-5G (IE) | SwiftWave-v2 w/o log-residual | Irish-5G (IE) | 28.950000762939453 | 45.20000076293945 | 1.350000023841858 | 53.36000061035156 | 1.84 | 0.58 | 80.3 | 79.89 |
| — (zero-shot) | Chronos-2 | Lumos5G (US) | 21.40999984741211 | 35.70000076293945 | — | 44.70000076293945 | 2.02 | 0.08 | 74.26 | 80.04 |
| — (zero-shot) | Chronos-2 | BNL (US) | 23.229999542236328 | 34.59000015258789 | — | 42.36000061035156 | 2.34 | 0.39 | 73.67 | 79.39 |
| — (zero-shot) | Chronos-2 | Irish-5G (IE) | 31.530000686645508 | 53.20000076293945 | — | 59.040000915527344 | 1.88 | 0.32 | 75.08 | 80.2 |
