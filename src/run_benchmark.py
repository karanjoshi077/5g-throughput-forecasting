"""benchmark: statistical / ML / DL / foundation-model / hybrid forecasters + risk layer + ABR.

usage: python run_benchmark.py [--seeds 3] [--quick]      (run fm_forecast.py first for the FM rows)
output: outputs/raw.pkl   (tables & figures: make_report.py)
"""
import argparse
import json
import pickle
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from scipy.optimize import nnls

import bench_data as bd
import models_zoo as mz
import tempwave as tw

from config import OUTPUTS as OUT
OUT.mkdir(exist_ok=True)
FM_NAMES = {"chronos2": "Chronos-2 (Amazon)", "chronos2_cov": "Chronos-2 + radio covariates",
            "chronos_bolt_small": "Chronos-Bolt-S (Amazon)", "timesfm25": "TimesFM-2.5 (Google)",
            "timesfm3": "TimesFM-3 (Google)", "ttm_r2": "Granite TTM-r2 (IBM)", "tirex": "TiRex (NXAI)",
            "timeh2o_tiny": "TimeH2O-tiny (H2O.ai)", "timeh2o_small": "TimeH2O-small (H2O.ai)",
            "timeh2o_base": "TimeH2O-base (H2O.ai)", "tabh2o": "TabH2O tabular FM (H2O.ai, in-context)",
            "toto": "Toto (Datadog)", "moirai2": "Moirai-2 (Salesforce)"}
SPLITS = ["val", "test", "abr"]


class Scaler:
    def fit(self, X):
        f = X.reshape(-1, X.shape[-1])
        self.mu, self.sd = f.mean(0), f.std(0) + 1e-6
        return self

    def __call__(self, X):
        return ((X - self.mu) / self.sd).astype(np.float32)


def summary_feats(ctx):
    """Hand-crafted throughput statistics for tree models (last 30 s)."""
    c = ctx[:, -30:]
    c = np.where(np.isnan(c), np.nanmean(c, 1, keepdims=True), c)
    slope = np.polyfit(np.arange(10), c[:, -10:].T, 1)[0]
    return np.stack([c.mean(1), c.std(1), c.min(1), c.max(1), np.median(c, 1), c[:, -5:].mean(1), slope,
                     (c[:, -1] - c[:, -2]), c[:, -10:].std(1)], 1)


# ------------------------------------------------------------------- ABR with scenario (risk-aware) MPC
def _mpc(buf, last, caps, w):
    """caps: (S, 3) capacity scenarios for the next 3 chunks, w: (S,) weights. Maximises expected QoE."""
    r = tw.LADDER[tw._COMBOS]                                     # (216, 3)
    caps = np.maximum(caps, 0.5)[:, None, :]                      # (S, 1, 3)
    S = caps.shape[0]
    b = np.full((S, len(r)), buf)
    prev = np.full((S, len(r)), tw.LADDER[last])
    qoe = np.zeros((S, len(r)))
    for k in range(3):
        dl = r[None, :, k] * tw.CHUNK / caps[:, :, k]
        rb = np.maximum(dl - b, 0)
        b = np.maximum(b - dl, 0) + tw.CHUNK
        qoe += r[None, :, k] - tw.MU * rb - np.abs(r[None, :, k] - prev)
        prev = np.broadcast_to(r[None, :, k], qoe.shape)
    return int(tw._COMBOS[np.argmax(w @ qoe), 0])


def simulate(trace, scheme, preds=None, w=None):
    """preds: (T, 3) point or (T, 3, S) scenarios with weights w."""
    T = len(trace)
    n_chunks = int((T - tw.L) // tw.CHUNK)
    t, buf, last = float(tw.L), 0.0, 0
    br, rebuf, stalls, sw, stall_t = [], 0.0, 0, 0, []
    for c in range(n_chunks):
        i_abs = int(np.floor(t)) - 1
        i = i_abs % T
        hist = np.clip(trace[np.arange(max(0, i_abs - 4), i_abs + 1) % T], 1.0, None)
        hm = len(hist) / (1.0 / hist).sum()
        if c == 0:
            q = 0
        elif scheme == "BBA":
            q = int(np.clip((buf - 5.0) / 10.0 * (len(tw.LADDER) - 1), 0, len(tw.LADDER) - 1))
        elif scheme == "RB":
            q = int(max(np.searchsorted(tw.LADDER, hm, side="right") - 1, 0))
        else:
            p = preds[i]
            q = _mpc(buf, last, p[None] if p.ndim == 1 else p.T, np.ones(1) if p.ndim == 1 else w)
        dl = tw._download(trace, t, tw.LADDER[q] * tw.CHUNK) - t
        rb = max(dl - buf, 0.0)
        if c > 0 and rb > 0:
            stalls += 1
            stall_t.append(t + buf)
            rebuf += rb
        buf = max(buf - dl, 0.0) + tw.CHUNK
        t += dl
        if buf > tw.BUF_MAX:
            t += buf - tw.BUF_MAX
            buf = tw.BUF_MAX
        sw += int(c > 0 and q != last)
        br.append(tw.LADDER[q])
        last = q
    br = np.array(br)
    play = n_chunks * tw.CHUNK
    return dict(avg_bitrate=br.mean(), rebuf_ratio=100 * rebuf / (play + rebuf), stalls=stalls, switches=sw,
                qoe_per_chunk=(br.sum() - tw.MU * rebuf - np.abs(np.diff(br)).sum()) / n_chunks, stall_times=stall_t)


TAUS = [0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5]


def q_at(q, tau):
    """Linear interpolation of an (N, 3, Q) quantile forecast at level tau -> (N, 3)."""
    x = np.interp(tau, mz.QLEVELS, np.arange(len(mz.QLEVELS)))
    lo = int(np.floor(x))
    hi = min(lo + 1, len(mz.QLEVELS) - 1)
    f = x - lo
    return (1 - f) * q[..., lo] + f * q[..., hi]


def abr_eval(d, pab=None, scheme="MPC", w=None, split="abr", runs=None, only=None):
    """Replay every run of a split. `only`: subset of run indices (e.g. the τ-selection half of val)."""
    S = d["splits"][split]
    runs = d["test_runs"] if runs is None else runs
    rows = []
    for ri, r in enumerate(runs):
        if only is not None and ri not in only:
            continue
        tput, T = r["tput"], len(r["tput"])
        arr = None
        if pab is not None:
            shape = (T,) + pab.shape[1:]
            arr = np.empty(shape)
            for i in range(T):
                h = np.clip(tput[max(0, i - 4):i + 1], 1, None)
                arr[i] = len(h) / (1 / h).sum()
            m = S["meta"].run.values == ri
            arr[S["meta"].t.values[m]] = pab[m]
        res = simulate(tput, scheme, arr, w)
        hos = np.where(r["ho"])[0]
        res["stalls_near_ho"] = sum(any(-2 <= st - h <= 5 for h in hos) for st in res.pop("stall_times"))
        rows.append(res)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------- calibration (CQR)
def cqr(qv, Yv, Mv, qx, Yx, Mx, gamma=0.01):
    """Calibrate every quantile level with HO-Mondrian + ACI conformal (each level τ -> P(y<q̃_τ)≈τ)."""
    out = np.empty_like(qx)
    for k, tau in enumerate(mz.QLEVELS):
        cf = tw.HOConformal(alpha=tau, mondrian=True, aci_gamma=gamma).fit(qv[..., k], Yv, Mv)
        out[..., k] = cf.transform(qx[..., k], Mx, Yx)
    return np.sort(out, -1)


def run_dataset(name, seeds, quick, train_only=False):
    t_start = time.time()
    d = bd.load(name)
    S = d["splits"]
    sc = Scaler().fit(S["train"]["X"])
    Xs = {s: sc(S[s]["X"]) for s in S}
    nb = d["n_base"]
    base_idx = list(range(nb))
    Y = {s: S[s]["Y"] for s in S}
    M = {s: S[s]["meta"] for s in S}
    P = {}           # name -> list over seeds of {split: (N,3)} ; plus 'q' for quantile models
    info = {}

    def add(nm, fam, preds, **kw):
        P.setdefault(nm, []).append(preds)
        info.setdefault(nm, dict(family=fam)).update(kw)

    trained = bd.CACHE / f"trained_{name}_{len(seeds)}{'q' if quick else ''}.pkl"
    if trained.exists():
        with open(trained, "rb") as f:
            P, info, F = pickle.load(f)
        print(f"[{name}] reusing trained statistical/ML/DL forecasts from {trained.name}", flush=True)
    else:
        P, info, F = train_all(name, S, Xs, Y, base_idx, add, P, info, seeds, quick, t_start)
        with open(trained, "wb") as f:
            pickle.dump((P, info, F), f)
    if train_only:
        return None
    return finish(name, d, Y, M, P, info, F, add, t_start)


def train_all(name, S, Xs, Y, base_idx, add, P, info, seeds, quick, t_start):
    # ---- statistical
    for s_ in [None]:
        st = {s: mz.stat_forecasts(S[s]["ctx"]) for s in SPLITS}
        for nm in st["test"]:
            add(nm, "Statistical", {s: st[s][nm] for s in SPLITS}, params=0)
    lag = lambda s: np.nan_to_num(S[s]["ctx"][:, -30:], nan=np.nanmean(S["train"]["ctx"][:, -1]))
    ar = Ridge(alpha=1.0).fit(lag("train"), np.nan_to_num(Y["train"]))
    add("AR(30) linear", "Statistical", {s: np.clip(ar.predict(lag(s)), 0, None) for s in SPLITS}, params=30 * 3 + 3)
    print(f"[{name}] statistical done", flush=True)

    # ---- classical ML (flattened 10 s multivariate window + 30 s summary statistics)
    flat = lambda s: np.concatenate([Xs[s][:, -10:].reshape(len(Xs[s]), -1), summary_feats(S[s]["ctx"])], 1)
    F = {s: flat(s) for s in S}
    rid = Ridge(alpha=10.0).fit(F["train"], Y["train"])
    add("Ridge", "Classical ML", {s: np.clip(rid.predict(F[s]), 0, None) for s in SPLITS}, params=F["train"].size // len(F["train"]) * 3)
    t0 = time.time()
    et = ExtraTreesRegressor(n_estimators=100 if quick else 200, min_samples_leaf=5, max_features=0.5, n_jobs=-1,
                             random_state=0).fit(F["train"], Y["train"])
    add("ExtraTrees", "Classical ML", {s: et.predict(F[s]) for s in SPLITS}, train_s=time.time() - t0,
        params=sum(e.tree_.node_count for e in et.estimators_))
    gb_kw = dict(n_estimators=200 if quick else 500, learning_rate=0.04, num_leaves=31, subsample=0.8, subsample_freq=1,
                 colsample_bytree=0.7, min_child_samples=40, verbose=-1, random_state=0)
    t0 = time.time()
    gbm = [lgb.LGBMRegressor(**gb_kw).fit(F["train"], Y["train"][:, j]) for j in range(3)]
    add("LightGBM", "Classical ML", {s: np.clip(np.stack([m.predict(F[s]) for m in gbm], 1), 0, None) for s in SPLITS},
        train_s=time.time() - t0, params=sum(m.booster_.num_trees() for m in gbm) * 31)
    t0 = time.time()
    gq = [[lgb.LGBMRegressor(objective="quantile", alpha=float(a), **gb_kw).fit(F["train"], Y["train"][:, j])
           for a in mz.QLEVELS] for j in range(3)]
    qd = {s: np.sort(np.stack([np.stack([m.predict(F[s]) for m in gq[j]], -1) for j in range(3)], 1), -1) for s in SPLITS}
    add("LightGBM-Quantile", "Classical ML", {**{s: np.clip(qd[s][..., 2], 0, None) for s in SPLITS},
                                              **{"q_" + s: np.clip(qd[s], 0, None) for s in SPLITS}},
        train_s=time.time() - t0, params=15 * gb_kw["n_estimators"] * 31)
    print(f"[{name}] classical ML done ({time.time() - t_start:.0f}s)", flush=True)

    # ---- deep learning
    dl_cfg = [(a, a, 30, "mse", None) for a in ["MLP", "LSTM", "GRU", "TCN", "DLinear", "PatchTST"]]
    dl_cfg += [("TempWave-5G (MSE)", "TempWave", 30, "mse", None),
               ("TempWave-5G λ=3 [Phase-1, L=10, no HO]", "TempWave", 10, "asym", base_idx),
               ("TempWave-5G λ=3", "TempWave", 30, "asym", None),
               ("TempWave-5G-Q (quantile)", "TempWave", 30, "quantile", None),
               ("PatchTST-Q (quantile)", "PatchTST", 32, "quantile", None)]
    nets = {}
    for nm, arch, L, loss, fidx in dl_cfg:
        for sd in seeds:
            sel = (lambda X: X[..., fidx]) if fidx else (lambda X: X)
            net = mz.train(arch, sel(Xs["train"]), Y["train"], sel(Xs["val"]), Y["val"], L, loss=loss, seed=sd,
                           epochs=15 if quick else 60)
            pr = {}
            for s in SPLITS:
                p, q = mz.predict(net, sel(Xs[s]))
                pr[s] = p
                if q is not None:
                    pr["q_" + s] = q
            add(nm, "Deep learning", pr, params=mz.n_params(net), train_s=net.train_time,
                latency_ms=mz.latency_ms(net, sel(Xs["test"])))
            nets[nm, sd] = net
        print(f"  DL {nm:42s} params={info[nm]['params']:7d}  ({time.time() - t_start:.0f}s)", flush=True)
    return P, info, F


def finish(name, d, Y, M, P, info, F, add, t_start):
    gb_kw = dict(learning_rate=0.04, subsample=0.8, subsample_freq=1, colsample_bytree=0.7, verbose=-1, random_state=0)
    # ---- foundation models (zero-shot, produced by fm_forecast.py)
    for key, nm in FM_NAMES.items():
        f = bd.CACHE / f"fm_{key}_{name}.npz"
        if not f.exists():
            continue
        z = np.load(f, allow_pickle=True)
        fi = json.loads(str(z["info"]))
        pr = {s: z[f"p_{s}"] for s in SPLITS}
        if not np.allclose(z["q_test"][..., 0], z["q_test"][..., -1]):
            pr.update({"q_" + s: z[f"q_{s}"] for s in SPLITS})
        add(nm, "Foundation model (zero-shot)", pr, params=fi["params"], gpu_ms_per_series=fi["ms_per_series_test"])
    print(f"[{name}] FMs loaded: {[k for k in P if info[k]['family'].startswith('Foundation')]}", flush=True)

    # ---- hybrids (meta-learners fitted on the validation split only)
    def mean_pred(nm, s):
        return np.mean([p[s] for p in P[nm]], 0)

    fm_rows = [k for k in P if info[k]["family"].startswith("Foundation")]
    best_fm = min(fm_rows, key=lambda k: np.nanmean(np.abs(mean_pred(k, "val") - Y["val"]))) if fm_rows else None
    dl_rows = [k for k in P if info[k]["family"] == "Deep learning" and "quantile" not in k]
    best_dl = min(dl_rows, key=lambda k: np.nanmean(np.abs(mean_pred(k, "val") - Y["val"])))
    info["_best"] = dict(fm=best_fm, dl=best_dl)
    members = [m for m in [best_fm, best_dl, "LightGBM"] if m]

    # H1: non-negative least-squares ensemble per horizon
    wts = []
    for j in range(3):
        A = np.stack([mean_pred(m, "val")[:, j] for m in members], 1)
        w, _ = nnls(A, Y["val"][:, j])
        wts.append(w)
    add("Ensemble (NNLS: " + " + ".join(members) + ")", "Hybrid",
        {s: np.stack([np.stack([mean_pred(m, s)[:, j] for m in members], 1) @ wts[j] for j in range(3)], 1)
         for s in SPLITS}, weights=[w.tolist() for w in wts])

    # H2: stacked GBDT on window features + every member forecast (+ FM quantiles), fit on val, 2-fold for val preds
    def stack_X(s):
        cols = [F[s]] + [mean_pred(m, s) for m in members]
        if best_fm and "q_" + s in P[best_fm][0]:
            cols.append(P[best_fm][0]["q_" + s].reshape(len(F[s]), -1))
        return np.concatenate(cols, 1)

    stk_kw = dict(gb_kw, n_estimators=300, num_leaves=15, min_child_samples=30)
    stk = [lgb.LGBMRegressor(**stk_kw).fit(stack_X("val"), Y["val"][:, j]) for j in range(3)]
    add("Stacked hybrid (FM ⊕ DL ⊕ GBDT → GBDT)", "Hybrid",
        {s: np.clip(np.stack([m.predict(stack_X(s)) for m in stk], 1), 0, None) for s in ["test", "abr"]})
    # H3: quantile averaging (Vincentization) of two *diverse* distributional models: conv-net + boosted trees
    sw = "SwiftWave-5G v2 ×3-seed ensemble (ours) — median head"
    if sw in P and "LightGBM-Quantile" in P:
        a, b = P[sw][0], P["LightGBM-Quantile"][0]
        pr = {}
        for s in SPLITS:
            pr["q_" + s] = np.sort(0.5 * (a["q_" + s] + b["q_" + s]), -1)
            pr[s] = pr["q_" + s][..., 2]
        add("Quantile-avg hybrid (SwiftWave-v2 ⊕ LightGBM-Q)", "Hybrid", pr)
    print(f"[{name}] hybrids done; best FM={best_fm}, best DL={best_dl} ({time.time() - t_start:.0f}s)", flush=True)

    # ---- risk layer: CQR (HO-Mondrian + ACI) on every distributional model; Phase-2 safe bound on point models
    for nm in [k for k in list(P) if "q_test" in P[k][0]]:
        for sd_i, pr in enumerate(P[nm]):
            pr["cq_test"] = cqr(pr["q_val"], Y["val"], M["val"], pr["q_test"], Y["test"], M["test"])
            pr["cq_abr"] = cqr(pr["q_val"], Y["val"], M["val"], pr["q_abr"], Y["abr"], M["abr"])
    for nm in ["TempWave-5G λ=3", best_dl, best_fm, "LightGBM"]:
        if nm is None:
            continue
        for pr in P[nm]:
            cf = tw.HOConformal(alpha=0.1, mondrian=True, aci_gamma=0.01).fit(pr["val"], Y["val"], M["val"])
            pr["safe_test"] = cf.transform(pr["test"], M["test"], Y["test"])
            pr["safe_abr"] = cf.transform(pr["abr"], M["abr"], Y["abr"])
    print(f"[{name}] risk layer done ({time.time() - t_start:.0f}s)", flush=True)

    # ---- τ-MPC: stream on the calibrated τ-quantile, τ chosen on *validation* streaming QoE (no test peeking).
    # 3-fold cross-fitting over val runs: calibrate HO-CQR on 2/3 of runs, replay ABR on the held-out 1/3, rotate,
    # so every val run is scored once. Scores are pooled over seeds -> one stable τ per model (BNL has only 3 val runs).
    vr, Mv = d["val_runs"], M["val"]
    K = min(3, len(vr))
    folds = [set(range(k, len(vr), K)) for k in range(K)]
    tau_res = {}
    for nm in [k for k in P if "q_test" in P[k][0]]:
        score = {t: [] for t in TAUS}
        for pr in P[nm]:
            qv = np.zeros_like(pr["q_val"])
            for held in folds:
                mh = Mv.run.isin(held).values
                qv[mh] = cqr(pr["q_val"][~mh], Y["val"][~mh], Mv[~mh], pr["q_val"][mh], Y["val"][mh], Mv[mh])
            for t in TAUS:
                score[t].append(abr_eval(d, q_at(qv, t), split="val", runs=vr).qoe_per_chunk.values)
        mean_score = {t: np.mean(v) for t, v in score.items()}
        best = max(mean_score, key=mean_score.get)
        tau_res[nm] = [best] * len(P[nm])
        info[nm]["tau_star"] = best
        info[nm]["tau_val_qoe"] = {t: round(float(v), 1) for t, v in mean_score.items()}
    sw_tau = {}
    if sw in P:                                       # full τ frontier on test for the figure (not used for selection)
        sw_tau = {t: abr_eval(d, q_at(P[sw][0]["cq_abr"], t)) for t in TAUS}
    print(f"[{name}] τ-selection done: " + ", ".join(f"{k[:22]}={v}" for k, v in tau_res.items())
          + f" ({time.time() - t_start:.0f}s)", flush=True)

    # ---- ABR
    A = {"BBA (buffer-based)": [abr_eval(d, scheme="BBA")], "RB (rate-based)": [abr_eval(d, scheme="RB")]}
    orc = np.where(np.isnan(Y["abr"]), np.nan_to_num(Y["abr"][:, :1], nan=1.0), Y["abr"])
    A["MPC + Oracle point forecast"] = [abr_eval(d, orc)]
    wq = np.full(len(mz.QLEVELS), 1 / len(mz.QLEVELS))
    for nm in [k for k in P if not k.startswith("_")]:
        A["MPC + " + nm] = [abr_eval(d, pr["abr"]) for pr in P[nm]]
        if "safe_abr" in P[nm][0]:
            A["MPC + " + nm + " + safe bound α=0.1"] = [abr_eval(d, pr["safe_abr"]) for pr in P[nm]]
        if "cq_abr" in P[nm][0]:
            A["Risk-MPC + " + nm + " + HO-CQR"] = [abr_eval(d, pr["cq_abr"], w=wq) for pr in P[nm]]
            A["Risk-MPC + " + nm + " (uncalibrated)"] = [abr_eval(d, pr["q_abr"], w=wq) for pr in P[nm]]
            A["τ-MPC + " + nm + " + HO-CQR (τ by val)"] = [abr_eval(d, q_at(pr["cq_abr"], t))
                                                           for pr, t in zip(P[nm], tau_res[nm])]
    print(f"[{name}] ABR done ({time.time() - t_start:.0f}s)", flush=True)

    # drop bulky splits not needed for reporting
    for nm in P:
        for pr in P[nm]:
            for k in [k for k in pr if k.endswith("abr") or k in ("val", "q_val")]:
                pr.pop(k, None)
    return dict(name=name, P=P, info=info, abr=A, tau_sweep=sw_tau, Y=Y["test"], M=M["test"], n_ho=d["n_ho"],
                n_windows={s: len(Y[s]) for s in ["train", "val", "test"]}, test_runs=d["test_runs"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--datasets", nargs="*", default=list(bd.DATASETS))
    ap.add_argument("--train-only", action="store_true", help="only train & cache stat/ML/DL forecasts")
    a = ap.parse_args()
    res = {n: run_dataset(n, list(range(a.seeds)), a.quick, a.train_only) for n in a.datasets}
    if a.train_only:
        raise SystemExit("trained forecasts cached")
    with open(OUT / ("raw_quick.pkl" if a.quick else "raw.pkl"), "wb") as f:
        pickle.dump(res, f)
    print("saved", OUT)
