"""STEP 3 - train every statistical / ML / deep-learning forecaster (3 seeds) and SwiftWave-5G + ablations.

usage: python 03_train_models.py [--seeds 3]        (~12-15 min with a GPU, much longer on CPU)
Input : cache/<dataset>.pkl (step 1)      Output: cache/trained_*.pkl, cache/swiftwave*.pt
"""
import argparse

from _launch import run

ap = argparse.ArgumentParser()
ap.add_argument("--seeds", type=int, default=3)
a = ap.parse_args()
run("run_benchmark.py", "--seeds", a.seeds, "--train-only")      # baselines, TempWave variants, quantile models
run("train_edge.py", "--seeds", a.seeds)                         # SwiftWave-5G v1/v2, ablations, seed ensemble
