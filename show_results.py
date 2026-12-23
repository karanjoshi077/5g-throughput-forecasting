"""Print our final results instantly (reads the saved tables; no training, no GPU).

usage: python show_results.py                 all sections
       python show_results.py accuracy        one section:
           accuracy | calibration | streaming | prognos | stress | transfer | edge | stats | figures
       python show_results.py --from outputs  read what you regenerated with the numbered scripts instead of results/
"""
import sys
from pathlib import Path

import pandas as pd

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass
ROOT = Path(__file__).resolve().parent
args = sys.argv[1:]
SRC = ROOT / (args[args.index("--from") + 1] if "--from" in args else "results")
args = [a for i, a in enumerate(args) if a != "--from" and (i == 0 or args[i - 1] != "--from")]
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 30)
pd.set_option("display.max_colwidth", 62)


def load(name):
    f = SRC / name
    if not f.exists():
        print(f"  (missing {f.relative_to(ROOT)} - run the corresponding numbered script first)")
        return None
    return pd.read_csv(f)


def head(title, note=""):
    print("\n" + "=" * 110 + f"\n{title}\n" + (note + "\n" if note else "") + "=" * 110)


def accuracy():
    head("1. FORECASTING ACCURACY  (MAE in Mbps at t+1 / t+3 / t+5 s, lower is better; top 12 of 35 variants)",
         "Foundation models are zero-shot. Small trained models match or beat them at a fraction of the cost.")
    for ds in ["Lumos5G", "SIGCOMM22-BNL"]:
        d = load(f"T1_leaderboard_{ds}.csv")
        if d is not None:
            print(f"\n-- {ds}")
            print(d[["Model", "Family", "Params", "MAE t+1", "MAE t+3", "MAE t+5"]].head(12).to_string(index=False))
            fm = d[d.Family.str.contains("Foundation")][["Model", "Params", "MAE t+1", "MAE t+3", "MAE t+5"]]
            print("\n   zero-shot foundation models:\n" + fm.to_string(index=False))


def calibration():
    head("2. CALIBRATION OF PREDICTED RANGES  (HO-CQR = our handover-aware calibration)",
         "'mean |P(y<q)-tau| %' = gap between promised and observed range level (0 is perfect); 80% PI coverage should be 80.")
    d = load("T2_probabilistic_Lumos5G.csv")
    if d is not None:
        print(d.to_string(index=False))


def streaming():
    head("3. VIDEO STREAMING (Lumos5G)  QoE = bitrate - stall penalty - switching, higher is better; top 14 systems",
         "tau-MPC = the player's caution tau is chosen on validation data. Oracle = true capacity fed to MPC (reference).")
    d = load("T3_abr_Lumos5G.csv")
    if d is not None:
        print(d.head(14).to_string(index=False))
        keep = d[d["ABR scheme"].str.match(r"^(MPC \+ (TempWave-5G λ=3|Chronos-2 \(Amazon\)|LightGBM-Quantile|TempWave-5G \(MSE\))$|BBA|RB|MPC \+ Oracle)")]
        print("\n   reference systems:\n" + keep.to_string(index=False))


def prognos():
    head("4. COMPARISON WITH A PROGNOS-STYLE CORRECTION ON THE PAPER'S PROTOCOL (16K VoD, 60 x 2 s chunks, 240 s sessions)",
         "Prognos-style = our re-implementation, given the TRUE handover times. 'Ours' uses no oracle.")
    d = load("T7_paper_protocol.csv")
    if d is not None:
        print(d[["dataset", "ABR", "variant", "sessions", "stall_pct", "base_stall_pct", "stall_reduction_pct", "norm_bitrate", "qoe", "base_qoe"]].to_string(index=False))
    s = load("T7b_vs_prognos_significance.csv")
    if s is not None:
        print("\n   Ours minus Prognos-style (oracle HO), paired bootstrap over sessions:")
        print(s[s.comparison.str.contains("Prognos-style")][["dataset", "ABR", "metric", "sessions", "delta", "ci95", "p"]].to_string(index=False))
    p = load("T7c_paper_reported.csv")
    if p is not None:
        print("\n   what the paper itself reports for real Prognos on its own traces (different data, not directly comparable):")
        print(p.to_string(index=False))


def stress():
    head("5. HANDOVER STRESS TEST (Lumos5G): extra handovers injected at 1x / 2x / 4x native density")
    d = load("T8_ho_stress.csv")
    if d is not None:
        print(d.to_string(index=False))


def transfer():
    head("6. GENERALISATION: Lumos5G (US) / BNL (US) / Irish 5G (IE)  -  train on 'source', test on 'target'",
         "calib_err_raw -> calib_err_HOCQR shows recalibration on the target's validation split; nMAE = error as % of mean throughput.")
    d = load("T9_cross_dataset.csv")
    if d is not None:
        print(d[["source", "model", "target", "nMAE_t3", "calib_err_raw", "calib_err_HOCQR", "cov80_raw", "cov80_HOCQR"]].to_string(index=False))


def edge():
    head("7. EDGE-DEVICE COST (1 CPU thread, batch 1; Lumos5G models)")
    d = load("T4_edge_Lumos5G.csv")
    if d is not None:
        cols = [c for c in ["Model", "Params", "MFLOPs", "fp32 KB", "eager p50 ms", "ONNXRuntime p50 ms", "int8 p50 ms"] if c in d]
        print(d[cols].round(3).to_string(index=False))


def stats():
    head("8. STATISTICAL SIGNIFICANCE (paired bootstrap, 95% CI)")
    d = load("T6_significance.csv")
    if d is not None:
        cols = [c for c in ["dataset", "metric", "A", "B", "sessions", "delta", "ci95", "p"] if c in d]
        print(d[cols].to_string(index=False))


def figures():
    head("9. FIGURES", f"open these in an image viewer:  {SRC / 'figs'}")
    for f in sorted((SRC / "figs").glob("*.png")):
        print("  ", f.relative_to(ROOT))
    print(f"\n  full tables with all models: {SRC / 'REPORT.md'}")


SECTIONS = dict(accuracy=accuracy, calibration=calibration, streaming=streaming, prognos=prognos, stress=stress,
                transfer=transfer, edge=edge, stats=stats, figures=figures)
want = [a for a in args if a in SECTIONS] or list(SECTIONS)
print(f"Reading results from: {SRC}")
for w in want:
    SECTIONS[w]()
