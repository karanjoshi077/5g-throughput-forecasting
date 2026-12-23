"""STEP 5 - assemble the full benchmark: foundation models + hybrids + handover-aware calibration (HO-CQR) +
tau-MPC + video-streaming replay, then write the tables and figures.   usage: python 05_benchmark_and_report.py [--seeds 3]
(~10 min)

Needs steps 1 and 3 (and 4 if you want the edge table in the report).
Output: outputs/raw.pkl, outputs/T1..T5 *.csv, outputs/REPORT.md, outputs/figs/F1..F8
"""
import argparse

from _launch import run

ap = argparse.ArgumentParser()
ap.add_argument("--seeds", type=int, default=3)
a = ap.parse_args()
run("run_benchmark.py", "--seeds", a.seeds)
run("make_report.py")
