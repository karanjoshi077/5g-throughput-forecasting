"""STEP 1 - build the sliding-window dataset (same windows for every model) and stage the precomputed
foundation-model outputs.            usage: python 01_prepare_data.py            (~1-2 min)

Input : data/            Output: cache/<dataset>.pkl, cache/fm_*.npz
"""
import shutil

from _launch import ROOT, run

(ROOT / "cache").mkdir(exist_ok=True)
for f in (ROOT / "precomputed").glob("fm_*.npz"):          # lets you skip step 02 (needs GPU + internet)
    dst = ROOT / "cache" / f.name
    if not dst.exists():
        shutil.copy2(f, dst)
run("bench_data.py")
