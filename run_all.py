"""Run the whole pipeline in the right order.

usage: python run_all.py                       steps 1,3,4,5,6,7,8   (~45-60 min with a GPU)
       python run_all.py --steps 5,6           only these steps
       python run_all.py --with-foundation     also re-run step 2 (needs GPU + internet)
       python run_all.py --smoke               ~5 min sanity run on the small BNL dataset only, 1 seed,
                                               written to outputs_smoke/ (does not touch results/)
Results go to outputs/ ; our final reported numbers stay untouched in results/.
"""
import argparse
import os
import sys
import time

ap = argparse.ArgumentParser()
ap.add_argument("--steps", default="")
ap.add_argument("--with-foundation", action="store_true")
ap.add_argument("--smoke", action="store_true")
a = ap.parse_args()

from _launch import ROOT, run  # noqa: E402

STEPS = {1: "01_prepare_data.py", 2: "02_zero_shot_foundation_models.py", 3: "03_train_models.py", 4: "04_edge_latency.py",
         5: "05_benchmark_and_report.py", 6: "06_significance_tests.py", 7: "07_paper_protocol_and_stress.py",
         8: "08_cross_dataset_transfer.py"}
if a.smoke:
    os.environ.update(ACN_DATASETS="SIGCOMM22-BNL", ACN_OUTPUT_DIR=str(ROOT / "outputs_smoke"), ACN_CACHE_DIR=str(ROOT / "cache_smoke"))
    steps, extra = [1, 3, 4, 5, 6], ["--seeds", "1"]
else:
    steps = [int(x) for x in a.steps.split(",")] if a.steps else [1, 3, 4, 5, 6, 7, 8]
    if a.with_foundation and 2 not in steps:
        steps.insert(1, 2)
    extra = []

t0 = time.time()
for n in steps:
    script = ROOT / STEPS[n]
    argv = extra if n in (3, 5) else []
    sys.argv = [str(script), *argv]
    import runpy

    print(f"\n{'#' * 100}\n# STEP {n}: {STEPS[n]}\n{'#' * 100}", flush=True)
    runpy.run_path(str(script), run_name="__main__")
print(f"\nAll requested steps finished in {(time.time() - t0) / 60:.1f} min.  Results: "
      f"{os.environ.get('ACN_OUTPUT_DIR', ROOT / 'outputs')}")
