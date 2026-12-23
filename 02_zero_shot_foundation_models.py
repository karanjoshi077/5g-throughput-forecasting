"""STEP 2 (OPTIONAL) - run the zero-shot foundation models on the benchmark windows.

Needs: GPU (recommended), internet (downloads Chronos-2, TiRex, Granite TTM-r2 from Hugging Face), the
`chronos-forecasting`, `tirex-ts`, `granite-tsfm` packages.  ~10 min on an RTX-class GPU.
You can SKIP this step: step 01 already copies our precomputed outputs (precomputed/fm_*.npz).

usage: python 02_zero_shot_foundation_models.py [model ...]
       models: chronos2 chronos2_cov ttm_r2 tirex      (default: all four)
"""
import sys

from _launch import run

models = sys.argv[1:] or ["chronos2", "chronos2_cov", "ttm_r2", "tirex"]
run("fm_forecast.py", *models)
