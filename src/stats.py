"""Significance of the headline claims (outputs/raw.pkl -> outputs/T6_significance.csv + REPORT.md section).

Streaming : paired bootstrap over test sessions (per-session QoE, averaged over seeds), 10k resamples.
Accuracy  : paired moving-block bootstrap over forecast windows (60-s blocks within runs), 2k resamples,
            on the per-window |error| difference at t+3. p = two-sided bootstrap p-value of Δ = 0.
"""
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from config import OUTPUTS as R
rng = np.random.default_rng(0)
res = pickle.load(open(R / "raw.pkl", "rb"))

HYB = "Quantile-avg hybrid (SwiftWave-v2 ⊕ LightGBM-Q)"
SWE = "SwiftWave-5G v2 ×3-seed ensemble (ours) — median head"
ABR_PAIRS = [  # (A, B): claim "A beats B"
    (f"τ-MPC + {HYB} + HO-CQR (τ by val)", "MPC + TempWave-5G λ=3"),
    (f"τ-MPC + {HYB} + HO-CQR (τ by val)", "MPC + LightGBM-Quantile"),
    (f"τ-MPC + {HYB} + HO-CQR (τ by val)", "MPC + Chronos-2 (Amazon)"),
    (f"τ-MPC + {HYB} + HO-CQR (τ by val)", "MPC + Oracle point forecast"),
    ("τ-MPC + TempWave-5G-Q (quantile) + HO-CQR (τ by val)", "MPC + TempWave-5G-Q (quantile)"),
    (f"τ-MPC + {SWE} + HO-CQR (τ by val)", f"MPC + {SWE}"),
    ("τ-MPC + Chronos-2 (Amazon) + HO-CQR (τ by val)", "MPC + Chronos-2 (Amazon)"),
    ("MPC + TempWave-5G λ=3", "MPC + TempWave-5G (MSE)"),
]
ACC_PAIRS = [
    (HYB, "LightGBM-Quantile"),
    (SWE, "Chronos-2 (Amazon)"),
    ("TempWave-5G-Q (quantile)", "Chronos-2 (Amazon)"),
    (SWE, "TiRex (NXAI)"),
    ("SwiftWave-5G (ours) — median head", "SwiftWave ablation: no log-residual"),
    ("SwiftWave-5G (ours) — median head", "SwiftWave ablation: no regime gate (K=1)"),
]


def boot_ci(diff_fn, n_units, reps):
    stats = np.array([diff_fn(rng.integers(0, n_units, n_units)) for _ in range(reps)])
    return np.percentile(stats, [2.5, 97.5]), stats


rows = []
for ds, d in res.items():
    A = d["abr"]
    for a, b in ABR_PAIRS:
        if a not in A or b not in A:
            continue
        qa = np.mean([df.qoe_per_chunk.values for df in A[a]], 0)          # per-session, seed-averaged
        qb = np.mean([df.qoe_per_chunk.values for df in A[b]], 0)
        ra = np.mean([df.rebuf_ratio.values for df in A[a]], 0)
        rb = np.mean([df.rebuf_ratio.values for df in A[b]], 0)
        dq = qa - qb
        n = len(dq)
        if n < 3:
            rows.append(dict(dataset=ds, metric="QoE/chunk (A−B)", A=a, B=b, sessions=n, delta=dq.mean(),
                             ci95="n/a (too few test sessions)", p="n/a", A_wins_sessions=f"{(dq > 0).sum()}/{n}"))
            continue
        (lo, hi), bs = boot_ci(lambda i: dq[i].mean(), n, 10000)
        p = min(1.0, 2 * min((bs <= 0).mean(), (bs >= 0).mean()))
        (rlo, rhi), _ = boot_ci(lambda i: (ra - rb)[i].mean(), n, 10000)
        rows.append(dict(dataset=ds, metric="QoE/chunk (A−B)", A=a, B=b, sessions=n, delta=round(dq.mean(), 1),
                         ci95=f"[{lo:+.1f}, {hi:+.1f}]", p=f"{p:.4f}", A_wins_sessions=f"{(dq > 0).sum()}/{n}",
                         rebuf_delta_pp=f"{(ra - rb).mean():+.2f} [{rlo:+.2f}, {rhi:+.2f}]"))

    Y, M = d["Y"], d["M"]
    blocks = (M.run.astype(str) + "_" + (M.t // 60).astype(str)).values
    ub, inv = np.unique(blocks, return_inverse=True)
    for a, b in ACC_PAIRS:
        if a not in d["P"] or b not in d["P"]:
            continue
        pa = np.mean([p["test"][:, 1] for p in d["P"][a]], 0)
        pb = np.mean([p["test"][:, 1] for p in d["P"][b]], 0)
        e = np.abs(pa - Y[:, 1]) - np.abs(pb - Y[:, 1])                    # <0  -> A more accurate
        bsum = np.bincount(inv, e, len(ub))
        bcnt = np.bincount(inv, None, len(ub))
        (lo, hi), bs = boot_ci(lambda i: bsum[i].sum() / bcnt[i].sum(), len(ub), 2000)
        p = min(1.0, 2 * min((bs <= 0).mean(), (bs >= 0).mean()))
        rows.append(dict(dataset=ds, metric="MAE t+3 (A−B, Mbps)", A=a, B=b, sessions=f"{len(ub)} blocks",
                         delta=round(e.mean(), 2), ci95=f"[{lo:+.2f}, {hi:+.2f}]", p=f"{p:.4f}"))

t6 = pd.DataFrame(rows)
t6.to_csv(R / "T6_significance.csv", index=False)
cols = [c for c in ["dataset", "metric", "A", "B", "sessions", "delta", "ci95", "p", "A_wins_sessions", "rebuf_delta_pp"]
        if c in t6]
sh = t6[cols].fillna("—")
md = ["\n## T6. Statistical significance of headline claims\n",
      "Paired bootstrap (streaming: over test sessions, 10k reps; accuracy: 60-s moving blocks, 2k reps). "
      "QoE Δ>0 favours A; MAE Δ<0 favours A. p = two-sided bootstrap p-value.\n",
      "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
md += ["| " + " | ".join(map(str, r)) + " |" for r in sh.values]
rep = (R / "REPORT.md").read_text(encoding="utf-8")
rep = rep.split("\n## T6.")[0] + "\n".join(md) + "\n"
(R / "REPORT.md").write_text(rep, encoding="utf-8")
print(sh.to_string())
