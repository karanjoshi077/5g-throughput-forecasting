"""benchmark data layer: identical windows for every model family, cached to cache/<dataset>.pkl.

Each split holds
  X    (N, LF, F)  multivariate feature window (front-padded with the first row for early t)
  ctx  (N, CTX)    univariate throughput history for foundation models (NaN-padded on the left)
  Y    (N, 3)      targets at t+1, t+3, t+5  (NaN past the end of a run, only in the 'abr' split)
  meta DataFrame   run, t, since_ho, until_ho
Windows start at t = 9 for every model, so all families are scored on exactly the same samples.
"""
import os
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

import tempwave as tw

from config import CACHE
LF = 64          # longest feature window any learned model may use
CTX = 256        # foundation-model context
T0 = 9           # first issue time (same as the Phase-2 L=10 setup)

DATASETS = {
    "Lumos5G": (tw.load_lumos, tw.BASE_FEATS_LUMOS),
    "SIGCOMM22-BNL": (tw.load_bnl, tw.BASE_FEATS_BNL),
}
_sel = os.environ.get("ACN_DATASETS")            # e.g. ACN_DATASETS=SIGCOMM22-BNL for a quick smoke test
if _sel:
    DATASETS = {k: v for k, v in DATASETS.items() if k in _sel.split(",")}


def _windows(runs, feats, all_t):
    X, C, Y, meta = [], [], [], []
    for ri, r in enumerate(runs):
        F = r["df"][feats].values.astype(np.float32)
        y = r["df"]["tput"].values.astype(np.float32)
        T = len(y)
        Fp = np.concatenate([np.repeat(F[:1], LF - 1, 0), F])           # front pad
        yp = np.concatenate([np.full(CTX - 1, np.nan, np.float32), y])
        hi = np.where(r["ho"])[0]
        for t in range(T0, T if all_t else T - tw.HMAX):
            X.append(Fp[t:t + LF])
            C.append(yp[t:t + CTX])
            Y.append([y[t + h] if t + h < T else np.nan for h in tw.HORIZONS])
            prev, nxt = hi[hi <= t], hi[hi > t]
            meta.append((ri, t, t - prev[-1] if len(prev) else 999, nxt[0] - t if len(nxt) else 999))
    return dict(X=np.stack(X), ctx=np.stack(C), Y=np.array(Y, np.float32),
                meta=pd.DataFrame(meta, columns=["run", "t", "since_ho", "until_ho"]))


def build(name):
    loader, base = DATASETS[name]
    runs = loader()
    feats = base + tw.HO_FEATS
    by = {s: [r for r in runs if r["split"] == s] for s in ["train", "val", "test"]}
    d = dict(name=name, feats=feats, n_base=len(base),
             splits={s: _windows(by[s], feats, False) for s in ["train", "val", "test"]},
             test_runs=[dict(name=r["name"], tput=r["df"]["tput"].values, ho=r["ho"]) for r in by["test"]],
             n_ho={s: int(sum(r["ho"].sum() for r in by[s])) for s in by})
    d["splits"]["abr"] = _windows(by["test"], feats, True)
    return d


def load(name):
    CACHE.mkdir(exist_ok=True)
    p = CACHE / f"{name}.pkl"
    if not p.exists():
        with open(p, "wb") as f:
            pickle.dump(build(name), f, protocol=4)
    with open(p, "rb") as f:
        d = pickle.load(f)
    if "val_runs" not in d:                       # added later for validation-side ABR (τ selection); windows unchanged
        runs = DATASETS[name][0]()
        d["val_runs"] = [dict(name=r["name"], tput=r["df"]["tput"].values, ho=r["ho"]) for r in runs if r["split"] == "val"]
        with open(p, "wb") as f:
            pickle.dump(d, f, protocol=4)
    return d


if __name__ == "__main__":
    for n in DATASETS:
        d = load(n)
        print(n, {s: v["X"].shape for s, v in d["splits"].items()}, d["n_ho"])
