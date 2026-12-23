"""(F) Cross-dataset / cross-country generalisation: Lumos5G (US, mmWave), SIGCOMM'22 BNL (US), Irish 5G (Cork, IE).

Common inputs only (throughput + handover features). Every source -> every target, 3 seeds.
Reports normalised MAE (MAE / mean throughput of the target), quantile calibration error before/after
HO-CQR recalibration on the *target's validation split only*, plus Persistence and zero-shot Chronos-2.
Ablation: SwiftWave without log-residual (tests the scale-free design claim).
usage: python cross_dataset.py   -> outputs/T9_cross_dataset.csv, REPORT.md section, figs/F10
"""
import glob
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import bench_data as bd
import models_zoo as mz
import tempwave as tw
from run_benchmark import Scaler, cqr

from config import OUTPUTS as OUT
FE = ["tput"] + tw.HO_FEATS
SEEDS = [0, 1, 2]


def load_irish(seed=0):
    runs = []
    for f in sorted(glob.glob(str(tw.ROOT / "5G-production-dataset/Download/*/*.csv"))):
        d = pd.read_csv(f)
        g = d.groupby("Timestamp", sort=True)
        s = pd.DataFrame({"tput": g.DL_bitrate.mean() / 1000.0, "cell": g.CellID.last(), "mode": g.NetworkMode.last()})
        ho = np.array((s.cell != s.cell.shift()) | (s["mode"] != s["mode"].shift()))
        ho[0] = False                                           # horizontal (cell) + vertical (5G<->LTE) handovers
        df = tw._add_ho_feats(pd.DataFrame({"tput": s.tput.values.astype(float)}), ho)
        runs.append(dict(name=Path(f).stem, df=df, ho=ho, mode="Driving" if "Driving" in f else "Static"))
    r = np.random.default_rng(seed)
    for mode in ["Driving", "Static"]:
        idx = [i for i, x in enumerate(runs) if x["mode"] == mode]
        r.shuffle(idx)
        for k, i in enumerate(idx):
            runs[i]["split"] = "train" if k < 0.6 * len(idx) else ("val" if k < 0.8 * len(idx) else "test")
    return runs


LOADERS = {"Lumos5G (US)": tw.load_lumos, "BNL (US)": tw.load_bnl, "Irish-5G (IE)": load_irish}


def calib_err(q, y):
    ok = ~np.isnan(y)
    return 100 * np.mean([abs((y[..., None] < q)[..., k][ok].mean() - t) for k, t in enumerate(mz.QLEVELS)])


def cover80(q, y):
    ok = ~np.isnan(y)
    return 100 * ((y >= q[..., 0]) & (y <= q[..., -1]))[ok].mean()


def main():
    W, nho = {}, {}
    for n, f in LOADERS.items():
        runs = f()
        W[n] = {s: bd._windows([r for r in runs if r["split"] == s], FE, False) for s in ["train", "val", "test"]}
        nho[n] = {s: int(sum(r["ho"].sum() for r in runs if r["split"] == s)) for s in ["train", "val", "test"]}
        print(n, {s: len(v["Y"]) for s, v in W[n].items()}, "HOs", nho[n], flush=True)
    rows = []
    norm = {n: np.nanmean(W[n]["test"]["Y"], 0) for n in W}

    def score(src, model, tgt, seed, q_test, q_val):
        Y, M = W[tgt]["test"]["Y"], W[tgt]["test"]["meta"]
        cq = cqr(q_val, W[tgt]["val"]["Y"], W[tgt]["val"]["meta"], q_test, Y, M)
        nmae = 100 * np.nanmean(np.abs(q_test[..., 2] - Y), 0) / norm[tgt]
        rows.append(dict(source=src, model=model, target=tgt, seed=seed, nMAE_t1=nmae[0], nMAE_t3=nmae[1], nMAE_t5=nmae[2],
                         calib_err_raw=calib_err(q_test, Y), calib_err_HOCQR=calib_err(cq, Y),
                         cov80_raw=cover80(q_test, Y), cov80_HOCQR=cover80(cq, Y)))

    for tgt in W:                                                       # persistence (no model, no source)
        Y = W[tgt]["test"]["Y"]
        last = W[tgt]["test"]["ctx"][:, -1]
        nm = 100 * np.nanmean(np.abs(last[:, None] - Y), 0) / norm[tgt]
        rows.append(dict(source="—", model="Persistence", target=tgt, seed=0, nMAE_t1=nm[0], nMAE_t3=nm[1], nMAE_t5=nm[2]))

    for src in W:
        sc = Scaler().fit(W[src]["train"]["X"])
        for model, lr_ in [("SwiftWave-v2", True), ("SwiftWave-v2 w/o log-residual", False)]:
            for sd in SEEDS:
                net = mz.train("SwiftWave", sc(W[src]["train"]["X"]), W[src]["train"]["Y"], sc(W[src]["val"]["X"]),
                               W[src]["val"]["Y"], 30, loss="swift", seed=sd,
                               arch_kw=dict(mu0=sc.mu[0], sd0=sc.sd[0], stats=False, ch=32, log_residual=lr_))
                for tgt in W:
                    _, qt = mz.predict(net, sc(W[tgt]["test"]["X"]))
                    _, qv = mz.predict(net, sc(W[tgt]["val"]["X"]))
                    score(src, model, tgt, sd, qt, qv)
            print(f"  trained on {src}: {model}", flush=True)

    from chronos import Chronos2Pipeline                               # zero-shot foundation model reference
    pipe = Chronos2Pipeline.from_pretrained("amazon/chronos-2", device_map=mz.DEV)

    def chronos_q(split):
        ctx = [c[~np.isnan(c)][None] for c in split["ctx"]]
        qs, _ = pipe.predict_quantiles(ctx, prediction_length=5, quantile_levels=mz.QLEVELS.tolist(), batch_size=256)
        return np.clip(np.stack([x.squeeze(0).float().cpu().numpy() for x in qs])[:, [0, 2, 4]], 0, None)

    for tgt in W:
        score("— (zero-shot)", "Chronos-2", tgt, 0, chronos_q(W[tgt]["test"]), chronos_q(W[tgt]["val"]))
    print("  chronos-2 done", flush=True)

    df = pd.DataFrame(rows)
    agg = df.groupby(["source", "model", "target"], sort=False).agg(
        nMAE_t1=("nMAE_t1", "mean"), nMAE_t3=("nMAE_t3", "mean"), nMAE_t3_sd=("nMAE_t3", "std"),
        nMAE_t5=("nMAE_t5", "mean"), calib_err_raw=("calib_err_raw", "mean"), calib_err_HOCQR=("calib_err_HOCQR", "mean"),
        cov80_raw=("cov80_raw", "mean"), cov80_HOCQR=("cov80_HOCQR", "mean")).round(2).reset_index()
    agg.to_csv(OUT / "T9_cross_dataset.csv", index=False)
    pickle.dump(dict(rows=df, agg=agg, nho=nho), open(OUT / "cross_dataset.pkl", "wb"))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    tg = list(W)
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))
    for ax, model in zip(axs, ["SwiftWave-v2", "SwiftWave-v2 w/o log-residual"]):
        mat = np.array([[agg[(agg.source == s) & (agg.model == model) & (agg.target == t)].nMAE_t3.values[0]
                         for t in tg] for s in tg])
        im = ax.imshow(mat, cmap="RdYlGn_r", vmin=np.nanmin(mat), vmax=np.nanmax(mat))
        for i in range(3):
            for j in range(3):
                ax.text(j, i, f"{mat[i, j]:.1f}", ha="center", va="center", fontsize=9)
        ax.set_xticks(range(3), [t.replace(" ", "\n") for t in tg], fontsize=7)
        ax.set_yticks(range(3), tg, fontsize=7)
        ax.set_xlabel("test on")
        ax.set_ylabel("train on")
        ax.set_title(f"{model}: t+3 nMAE (%)", fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "figs" / "F10_cross_dataset.png")

    md = ["\n## T9. Cross-dataset / cross-country generalisation (throughput + HO inputs only; mean of 3 seeds)\n",
          "nMAE = MAE / mean target throughput (%). HO-CQR recalibration uses only the target's validation split.\n",
          "| " + " | ".join(agg.columns) + " |", "|" + "---|" * len(agg.columns)]
    md += ["| " + " | ".join(map(str, r)) + " |" for r in agg.fillna("—").values]
    rep = (OUT / "REPORT.md").read_text(encoding="utf-8").split("\n## T9.")[0]
    (OUT / "REPORT.md").write_text(rep + "\n".join(md) + "\n", encoding="utf-8")
    print(agg.to_string())


if __name__ == "__main__":
    main()
