"""Deployment-readiness experiment (new, final phase).

Question: a stock phone app usually cannot read handover (HO) events from the modem.  How much of the gain
survives when the forecaster / calibrator / player only get (a) HO flags that arrive late, or (b) no HO flags?

Regimes (LightGBM-Quantile forecaster + HO-CQR calibration + tau-MPC, tau chosen on validation runs):
  full      HO features available instantly (what the paper's modem log gives)  -- reference
  delay2    HO flags reach the player 2 s late
  delay5    HO flags reach the player 5 s late
  blind     no HO features, calibration has no HO bins (what a stock app can see: throughput + radio signal)
Baselines: MPC + median forecast (no calibration), BBA (buffer based), RB (rate based).
Run from phase2_final/:  python extension/deploy_info_ablation.py
"""
import sys, pickle, time
from pathlib import Path
import numpy as np, pandas as pd, lightgbm as lgb
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import bench_data as bd, models_zoo as mz, tempwave as tw
import run_benchmark as rb

OUT = ROOT / "extension" / "out"; OUT.mkdir(exist_ok=True, parents=True)
GB = dict(n_estimators=250, learning_rate=0.05, num_leaves=31, subsample=0.8, subsample_freq=1,
          colsample_bytree=0.7, min_child_samples=40, verbose=-1, random_state=0, n_jobs=16)
NHO = len(tw.HO_FEATS)


def regime_data(S, regime):
    """returns per-split X (window features) and meta, with HO info degraded."""
    out = {}
    for s, v in S.items():
        X = v["X"].copy(); M = v["meta"].copy()
        if regime == "blind":
            X = X[..., :-NHO]
            M["since_ho"] = 999; M["until_ho"] = 999
        elif regime.startswith("delay"):
            dly = int(regime[5:])
            ho = X[..., -NHO:]
            sh = np.concatenate([np.repeat(ho[:, :1], dly, 1), ho[:, :-dly]], 1)   # flags arrive dly s late
            X = np.concatenate([X[..., :-NHO], sh], -1)
            M["since_ho"] = np.where(M.since_ho < 999, M.since_ho + dly, 999)
            # a handover that happened < dly s ago is not yet visible
            M["since_ho"] = np.where(v["meta"].since_ho < dly, 999, M["since_ho"])
        out[s] = (X, M)
    return out


def feats(X, ctx):
    return np.concatenate([X[:, -10:].reshape(len(X), -1), rb.summary_feats(ctx)], 1)


def run(name):
    d = bd.load(name); S = d["splits"]; Y = {s: S[s]["Y"] for s in S}
    rows = []; t0 = time.time()
    # baselines that do not depend on regime
    res = {}
    for regime in ["full", "delay2", "delay5", "blind"]:
        R = regime_data(S, regime)
        F = {s: feats(R[s][0], S[s]["ctx"]) for s in S}
        gq = [[lgb.LGBMRegressor(objective="quantile", alpha=float(a), **GB).fit(F["train"], Y["train"][:, j])
               for a in mz.QLEVELS] for j in range(3)]
        q = {s: np.clip(np.sort(np.stack([np.stack([m.predict(F[s]) for m in gq[j]], -1) for j in range(3)], 1), -1), 0, None)
             for s in ["val", "test", "abr"]}
        M = {s: R[s][1] for s in S}
        med = q["test"][..., 2]
        mae = np.nanmean(np.abs(med - Y["test"]), 0)
        # coverage of the calibrated 80% range [q10, q90]
        cq_test = rb.cqr(q["val"], Y["val"], M["val"], q["test"], Y["test"], M["test"])
        cov = np.nanmean((Y["test"] >= cq_test[..., 0]) & (Y["test"] <= cq_test[..., 4]), 0)
        raw_cov = np.nanmean((Y["test"] >= q["test"][..., 0]) & (Y["test"] <= q["test"][..., 4]), 0)
        near = (S["test"]["meta"].since_ho.values <= 5)           # TRUE handover proximity (evaluation only)
        cov_near = np.nanmean(((Y["test"] >= cq_test[..., 0]) & (Y["test"] <= cq_test[..., 4]))[near], 0)
        # tau selection on val (3-fold cross-fit, as in the main benchmark)
        vr, Mv = d["val_runs"], M["val"]; K = min(3, len(vr))
        folds = [set(range(k, len(vr), K)) for k in range(K)]
        qv = np.zeros_like(q["val"])
        for held in folds:
            mh = Mv.run.isin(held).values
            qv[mh] = rb.cqr(q["val"][~mh], Y["val"][~mh], Mv[~mh], q["val"][mh], Y["val"][mh], Mv[mh])
        sc = {t: rb.abr_eval(d, rb.q_at(qv, t), split="val", runs=vr).qoe_per_chunk.mean() for t in rb.TAUS}
        tau = max(sc, key=sc.get)
        cq_abr = rb.cqr(q["val"], Y["val"], M["val"], q["abr"], Y["abr"], M["abr"])
        a_tau = rb.abr_eval(d, rb.q_at(cq_abr, tau))
        a_med = rb.abr_eval(d, q["abr"][..., 2])
        rows.append(dict(dataset=name, regime=regime, tau=tau, mae1=mae[0], mae3=mae[1], mae5=mae[2],
                         cov_raw=100 * raw_cov.mean(), cov_cal=100 * cov.mean(), cov_cal_near_ho=100 * cov_near.mean(),
                         qoe=a_tau.qoe_per_chunk.mean(), bitrate=a_tau.avg_bitrate.mean(), stall=a_tau.rebuf_ratio.mean(),
                         base_qoe=a_med.qoe_per_chunk.mean(), base_stall=a_med.rebuf_ratio.mean()))
        print(name, regime, f"tau={tau} qoe={rows[-1]['qoe']:.1f} stall={rows[-1]['stall']:.2f}% "
              f"(median-MPC {rows[-1]['base_qoe']:.1f}/{rows[-1]['base_stall']:.2f}%)  {time.time()-t0:.0f}s", flush=True)
    for sch in ["BBA", "RB"]:
        a = rb.abr_eval(d, scheme=sch)
        rows.append(dict(dataset=name, regime=sch, qoe=a.qoe_per_chunk.mean(), bitrate=a.avg_bitrate.mean(), stall=a.rebuf_ratio.mean()))
    orc = np.where(np.isnan(Y["abr"]), np.nan_to_num(Y["abr"][:, :1], nan=1.0), Y["abr"])
    a = rb.abr_eval(d, orc)
    rows.append(dict(dataset=name, regime="oracle", qoe=a.qoe_per_chunk.mean(), bitrate=a.avg_bitrate.mean(), stall=a.rebuf_ratio.mean()))
    return rows


if __name__ == "__main__":
    allr = []
    for n in bd.DATASETS:
        allr += run(n)
    df = pd.DataFrame(allr); df.to_csv(OUT / "D1_info_ablation.csv", index=False)
    print(df.round(2).to_string())
