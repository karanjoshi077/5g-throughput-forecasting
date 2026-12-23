"""STEP 0 - check that the environment and data are in place.   usage: python 00_check_setup.py"""
import importlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ok = True


def line(flag, msg):
    global ok
    ok &= flag
    print(("  [ok]   " if flag else "  [FAIL] ") + msg)


print(f"Python {sys.version.split()[0]} ({sys.executable})")
print("\nRequired packages")
for pkg in ["numpy", "pandas", "scipy", "sklearn", "lightgbm", "matplotlib", "torch"]:
    try:
        m = importlib.import_module(pkg)
        line(True, f"{pkg} {getattr(m, '__version__', '')}")
    except Exception as e:
        line(False, f"{pkg}: {e}")
print("\nOptional packages (only for specific steps)")
for pkg, step in [("onnxruntime", "04 edge latency (ONNX Runtime)"), ("onnx", "04 edge latency"), ("chronos", "02 foundation models + 08 transfer"),
                  ("tirex", "02 foundation models"), ("tsfm_public", "02 foundation models (Granite TTM)"), ("pymupdf", "slide preview only")]:
    try:
        importlib.import_module(pkg)
        print(f"  [ok]   {pkg}  ({step})")
    except Exception:
        print(f"  [--]   {pkg} not installed  ({step})")
try:
    import torch
    print(f"\nGPU: {'available - ' + torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'not available (CPU only: steps 03/08 will be slower)'}")
except Exception:
    pass

print("\nData files")
need = ["data/Lumos5G-v1.0/Lumos5G-v1.0.csv",
        "data/artifact-master/data/figure12-scg_mod_bwd_impact/BNL-WLOOP-IPERF.csv",
        "data/artifact-master/data/figure8-ho_prep_duration/HO-Duration_Combined.csv"]
for f in need:
    line((ROOT / f).exists(), f)
n_irish = len(list((ROOT / "data/5G-production-dataset/Download").rglob("*.csv"))) if (ROOT / "data/5G-production-dataset").exists() else 0
line(n_irish == 21, f"data/5G-production-dataset/Download: {n_irish}/21 session files")
n_fm = len(list((ROOT / "precomputed").glob("fm_*.npz")))
line(n_fm == 8, f"precomputed foundation-model outputs: {n_fm}/8 files")
line((ROOT / "results/REPORT.md").exists(), "results/REPORT.md (our final reported results)")
print("\nSETUP OK" if ok else "\nSETUP INCOMPLETE - see README.md, section 'Setup'")
sys.exit(0 if ok else 1)
