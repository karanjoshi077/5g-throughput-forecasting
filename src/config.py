"""Single place for all paths. Everything is relative to the project folder, so the package runs from any location.

data/        input datasets (copied from the public releases, see README)
cache/       intermediate files (windows, trained forecasts)       -> generated, safe to delete
outputs/     what the scripts generate (tables, figures, pickles)   -> generated, safe to delete
results/     our FINAL reported numbers (reference copy, never touched by the scripts)
precomputed/ zero-shot foundation-model outputs (GPU + Hugging Face step), used to skip step 02

Override with environment variables ACN_DATA_DIR, ACN_CACHE_DIR, ACN_OUTPUT_DIR if needed.
"""
import os
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
DATA = Path(os.environ.get("ACN_DATA_DIR", PROJECT / "data"))
CACHE = Path(os.environ.get("ACN_CACHE_DIR", PROJECT / "cache"))
OUTPUTS = Path(os.environ.get("ACN_OUTPUT_DIR", PROJECT / "outputs"))
REFERENCE = PROJECT / "results"
PRECOMPUTED = PROJECT / "precomputed"

for _d in (CACHE, OUTPUTS, OUTPUTS / "figs"):
    _d.mkdir(parents=True, exist_ok=True)
