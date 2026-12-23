# Calibrated, Handover-Aware 5G Throughput Forecasting for Adaptive Video Streaming

Course project for Advanced Computer Networks, IIT Delhi, by **Hemant Kumar** and **Karan Joshi**.

Base paper: *Vivisecting Mobility Management in 5G Cellular Networks* (ACM SIGCOMM 2022).
What we did: benchmarked 25+ forecasters (incl. 4 foundation models), built **SwiftWave-5G** (small forecaster), a
handover-aware calibration layer (**HO-CQR**) and a data-chosen caution level for the video player (**τ-MPC**), and compared it
with a Prognos-style correction on the paper's own protocol, with a stress test and a cross-dataset study.
Full write-up: [`report/Final_Report.pdf`](report/Final_Report.pdf) · Slides: [`slides/Final_Presentation.pdf`](slides/Final_Presentation.pdf)

![Accuracy of all models on Lumos5G](results/figs/F1_leaderboard_Lumos5G.png)

---

## 1. See the results right now (no training, no GPU, seconds)

```
python show_results.py                  # everything
python show_results.py accuracy         # or: calibration | streaming | prognos | stress | transfer | edge | stats | figures
```
It reads our final numbers from `results/` (needs only `pandas`). Full tables for all models: `results/REPORT.md`; charts: `results/figs/`.

## 2. Folder map

| Path | What it is |
|---|---|
| `show_results.py` | prints our final results instantly |
| `00_…` to `08_…` | **one script per step** of the work (see table below) |
| `run_all.py` | runs the steps in order (`--smoke` = 5-minute sanity run) |
| `report/`, `slides/` | final report and presentation (PDF and LaTeX) |
| `src/` | the code (models, data windows, calibration, streaming simulator, experiments) |
| `data/` | empty; download the public datasets into it (see [`data/README.md`](data/README.md)) |
| `results/` | **our final reported results** (reference copy; the scripts never overwrite it) |
| `outputs/` | what *you* generate by running the scripts (created on first run) |
| `cache/` | intermediate files (windows, trained models) — generated, safe to delete |
| `precomputed/` | zero-shot foundation-model outputs, so step 02 (GPU + internet) can be skipped |
| `extension/` | deployment experiment: what if handover information is late or missing (`deploy_info_ablation.py`) |
| `final_figs/` | script that draws the figures used in the final report and slides, and the experiment's output table |

## 3. Setup (once)

Python 3.11 or 3.12.
```
python -m venv .venv
.venv\Scripts\activate                                  (Linux/macOS: source .venv/bin/activate)
pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu126     # GPU; for CPU use .../whl/cpu
pip install -r requirements.txt
python 00_check_setup.py                                # must end with: SETUP OK
```
The reported results were produced on Windows 11, Python 3.12, an RTX 4050 laptop GPU (6 GB), 16 CPU threads.
Without a GPU everything still runs, but step 03 and 08 take much longer.

## 4. The steps (run the one you need; each can be run alone once its inputs exist)

| Script | What it does | Needs | Time* | Output |
|---|---|---|---|---|
| `python 01_prepare_data.py` | builds the sliding windows (same windows for every model) | `data/` | 1–2 min | `cache/` |
| `python 02_zero_shot_foundation_models.py` | *optional*: Chronos-2, Chronos-2+covariates, TiRex, Granite TTM-r2 (zero-shot) | GPU, internet | 10 min | `cache/fm_*.npz` |
| `python 03_train_models.py` | trains all statistical / ML / deep models (3 seeds), SwiftWave-5G v1/v2 + ablations | step 01 | 15 min | `cache/trained_*.pkl` |
| `python 04_edge_latency.py` | params, FLOPs, CPU latency (PyTorch / TorchScript / ONNX Runtime / int8) | step 03 | 3 min | `outputs/T4_edge_*.csv` |
| `python 05_benchmark_and_report.py` | foundation models + hybrids + **HO-CQR** + **τ-MPC** + streaming replay; tables and figures | steps 01, 03 | 10 min | `outputs/REPORT.md`, `T1–T5`, `figs/` |
| `python 06_significance_tests.py` | paired-bootstrap tests of the headline claims | step 05 | 1 min | `outputs/T6_*.csv` |
| `python 07_paper_protocol_and_stress.py` | comparison with a Prognos-style correction on the paper's protocol + handover stress test | steps 03, 05 | 5 min | `outputs/T7*.csv`, `T8_*.csv` |
| `python 08_cross_dataset_transfer.py` | train on one dataset, test on all three (US, US, Ireland) | internet (Chronos-2) | 6 min | `outputs/T9_*.csv`, `figs/F10` |

\*approximate, on the GPU machine above. Order for a full run: 01 → (02) → 03 → 04 → 05 → 06 → 07 → 08.

```
python run_all.py                  # steps 1,3,4,5,6,7,8 in order (~45 min); results in outputs/
python run_all.py --steps 5,6      # only some steps
python run_all.py --smoke          # ~5 min end-to-end sanity check on the small BNL dataset (1 seed) -> outputs_smoke/
python show_results.py --from outputs     # print the numbers you just regenerated
```
Reruns match `results/` closely but not bit-for-bit (GPU non-determinism, bootstrap sampling): expect headline numbers within a few percent.

## 5. Which script/output backs which claim

| Claim | Script → file |
|---|---|
| 25+ model benchmark; small models vs foundation models | 05 → `T1_leaderboard_*.csv`; 04 → `T4_edge_*.csv` |
| SwiftWave-5G and ablations | 03 (`src/train_edge.py`, model in `src/models_zoo.py`) → `T1` rows "SwiftWave …" |
| HO-CQR calibration | 05 → `T2_probabilistic_*.csv`; code `HOConformal` in `src/tempwave.py`, `cqr` in `src/run_benchmark.py` |
| τ-MPC and streaming | 05 → `T3_abr_*.csv` |
| vs Prognos-style on the paper's protocol | 07 → `T7_paper_protocol.csv`, `T7b_*.csv`, `T7c_paper_reported.csv` |
| Handover stress test | 07 → `T8_ho_stress.csv` |
| Cross-dataset generalisation | 08 → `T9_cross_dataset.csv` |
| p-values / confidence intervals | 06 → `T6_significance.csv`, 07 → `T7b_*.csv` |

## 6. Data and credits

The datasets are public releases by their authors and are **not included here**. [`data/README.md`](data/README.md) says
where to get them and which files the code reads:

* **Lumos5G** — A. Narayanan et al., ACM IMC 2020 (`data/Lumos5G-v1.0/`, CC BY 4.0).
* **SIGCOMM'22 artifact** (BNL throughput trace with logged handovers; measured handover durations; Prognos' published
  results) — A. Hassan et al., ACM SIGCOMM 2022 (`data/artifact-master/`).
* **Irish 5G production dataset** — D. Raca, D. Leahy, C. J. Sreenan, J. J. Quinlan, ACM MMSys 2020 (`data/5G-production-dataset/`).

The full reference list is at the end of the report.

## 7. Notes and limitations

* To keep the repository small, `results/raw.pkl` (48 MB, the raw per-window predictions) is not included. It is rebuilt by
  `python 05_benchmark_and_report.py`; steps 06 and 07 and `final_figs/make_figs.py` read it from `outputs/` (or `results/`) after that.
  `show_results.py` and all CSV tables in `results/` work without it.

* **Prognos was not rerun.** The paper's raw D1/D2 logs are Git-LFS pointer files in the public artifact. "Prognos-style" is our
  re-implementation of its correction (throughput estimate × empirical `ho_score`) given the *true* handover times; we also
  print the numbers the paper itself reports (not directly comparable: different traces).
* Foundation models are used **zero-shot**; TimesFM 2.5 (too slow here) and the H2O.ai models (gated on Hugging Face) are not in the results.
* Lumos5G "handovers" are serving-tower changes (a proxy); BNL's are logged handovers; Irish: cell / 5G↔LTE changes.
* BNL is small (41 test handovers), so BNL streaming numbers are indicative; the 12-session paper-protocol view is more reliable.
* Our hybrid is **not** a new accuracy record: LightGBM-Quantile is equal or slightly better at some horizons.
* Every reported number is produced by the scripts above.

## 8. Reproducibility checks

* End-to-end smoke run through the numbered scripts (BNL only, 1 seed, 1.2 min): hybrid MAE 164.4 / 238.7 / 292.7 vs reported 163.1 / 236.4 / 292.4 (within 1 %).
* Step 07 rerun: stall reductions identical to the reported ones (42.2 / 18.0 / 40.7 % on Lumos5G).
* Step 08 rerun: calibration gaps within 0.01 points, errors within 0.24 points of the reported values.

## 9. Troubleshooting

* Anything missing → `python 00_check_setup.py` names it.  * `show_results.py` says "missing …csv" → that step has not been run; it names the script.
* No GPU → steps 03 and 08 are slow; show `results/` and run `--smoke`.  * No internet / Hugging Face → skip step 02 (precomputed files are used); step 08 needs internet only for Chronos-2.
* Numbers differ slightly after a rerun (GPU non-determinism, bootstrap) → quote `results/` as the reported values.
