"""STEP 8 - generalisation across 3 datasets in 2 countries (Lumos5G US, BNL US, Irish 5G): train on one, test on all,
with and without recalibration; includes the "predict the change" ablation and zero-shot Chronos-2.
usage: python 08_cross_dataset_transfer.py   (~6 min with GPU; needs `chronos-forecasting` and internet for Chronos-2)

Needs step 5 (for the report file).  Output: outputs/T9_cross_dataset.csv, outputs/figs/F10, section T9 in outputs/REPORT.md
"""
from _launch import run

run("cross_dataset.py")
