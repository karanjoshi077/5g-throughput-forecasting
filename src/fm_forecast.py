"""Zero-shot time-series foundation models on the benchmark windows (run inside .venv-fm, GPU).

usage: python fm_forecast.py <model> [<model> ...]      models: see ADAPTERS
writes cache/fm_<model>_<dataset>.npz with, per split (val/test/abr):
  q_<split>  (N, 3, 5) forecasts at QLEVELS for t+1/3/5   (point-only models repeat the point forecast)
  p_<split>  (N, 3)    point forecast (median or mean)
and json-ish metadata: params, seconds, per-series ms.
"""
import json
import sys
import time

import numpy as np
import torch

import bench_data as bd
from models_zoo import QLEVELS

HIDX = np.array([0, 2, 4])          # t+1, t+3, t+5 from a 5-step forecast
PRED_LEN = 5
DEV = "cuda" if torch.cuda.is_available() else "cpu"


def _trim(ctx):
    """Left-NaN-padded rows -> list of 1-D float32 arrays (variable length)."""
    return [r[~np.isnan(r)].astype(np.float32) for r in ctx]


def _ffill_left(ctx):
    c = ctx.copy()
    first = np.array([r[~np.isnan(r)][0] for r in c])
    m = np.isnan(c)
    c[m] = np.repeat(first[:, None], c.shape[1], 1)[m]
    return c.astype(np.float32)


def _nparams(m):
    try:
        return int(sum(p.numel() for p in m.parameters()))
    except Exception:
        return -1


# --------------------------------------------------------------------------------------- adapters
def chronos2(covariates=False):
    from chronos import Chronos2Pipeline
    pipe = Chronos2Pipeline.from_pretrained("amazon/chronos-2", device_map=DEV)

    def run(split):
        if covariates:
            X, ctx = split["X"], split["ctx"][:, -bd.LF:]
            feats = split["_feats"]
            inputs = [{"target": ctx[i], "past_covariates": {f: X[i, :, k] for k, f in enumerate(feats) if f != "tput"}}
                      for i in range(len(ctx))]
        else:
            inputs = [c[None] for c in _trim(split["ctx"])]
        qs, mean = pipe.predict_quantiles(inputs, prediction_length=PRED_LEN, quantile_levels=QLEVELS.tolist(),
                                          batch_size=256)
        q = np.stack([x.squeeze(0).float().cpu().numpy() for x in qs])     # (N, H, Q)
        return q[:, HIDX], q[:, HIDX, 2]
    return run, _nparams(pipe.model)


def chronos_bolt(size="small"):
    from chronos import BaseChronosPipeline
    pipe = BaseChronosPipeline.from_pretrained(f"amazon/chronos-bolt-{size}", device_map=DEV)

    def run(split):
        ctx = [torch.tensor(c) for c in _trim(split["ctx"])]
        out = []
        for i in range(0, len(ctx), 512):
            q, _ = pipe.predict_quantiles(ctx[i:i + 512], prediction_length=PRED_LEN, quantile_levels=QLEVELS.tolist())
            out.append(q.float().cpu().numpy())
        q = np.concatenate(out)
        return q[:, HIDX], q[:, HIDX, 2]
    return run, _nparams(pipe.model)


def timesfm25():
    import timesfm
    m = timesfm.TimesFM_2p5_200M_torch.from_pretrained("google/timesfm-2.5-200m-pytorch")
    m.compile(timesfm.ForecastConfig(max_context=bd.CTX, max_horizon=128, normalize_inputs=True,
                                     use_continuous_quantile_head=True, fix_quantile_crossing=True,
                                     infer_is_positive=True))

    def run(split):
        pts, qs = [], []
        ctx = _trim(split["ctx"])
        for i in range(0, len(ctx), 1024):
            p, q = m.forecast(horizon=PRED_LEN, inputs=ctx[i:i + 1024])
            pts.append(p)
            qs.append(q)
        p, q = np.concatenate(pts), np.concatenate(qs)                    # q[..., 0]=mean, 1..9 = q0.1..q0.9
        qi = [1, 2, 5, 7, 9]                                               # 0.1, ~0.2(→0.25 approx), 0.5, ~0.7, 0.9
        qq = q[:, :, qi]
        qq[..., 1] = 0.5 * (q[:, :, 2] + q[:, :, 3])                       # 0.25 = mean(q0.2, q0.3)
        qq[..., 3] = 0.5 * (q[:, :, 7] + q[:, :, 8])                       # 0.75 = mean(q0.7, q0.8)
        return qq[:, HIDX], q[:, HIDX, 5]
    return run, _nparams(getattr(m, "model", m))


def ttm_r2():
    from tsfm_public.toolkit.get_model import get_model
    CL = 180
    m = get_model("ibm-granite/granite-timeseries-ttm-r2", context_length=CL, prediction_length=PRED_LEN).to(DEV).eval()

    def run(split):
        c = _ffill_left(split["ctx"][:, -CL:])
        out = []
        with torch.no_grad():
            for i in range(0, len(c), 2048):
                x = torch.from_numpy(c[i:i + 2048, :, None]).to(DEV)
                ft = torch.zeros(len(x), dtype=torch.long, device=DEV)     # 1 Hz is not in TTM's table -> "oov"
                out.append(m(past_values=x, freq_token=ft).prediction_outputs[:, :PRED_LEN, 0].float().cpu().numpy())
        p = np.concatenate(out)[:, HIDX]
        return np.repeat(p[..., None], len(QLEVELS), -1), p
    return run, _nparams(m)


def tirex():
    from tirex import load_model
    m = load_model("NX-AI/TiRex", device=DEV)

    def run(split):
        c = torch.from_numpy(split["ctx"][:, -128:].astype(np.float32))   # recurrent xLSTM: cost ∝ context
        qs = []
        for i in range(0, len(c), 1024):
            q, _ = m.forecast(context=c[i:i + 1024], prediction_length=PRED_LEN)
            qs.append(q.float().cpu().numpy())                             # (B, H, 9) q0.1..q0.9
        q = np.concatenate(qs)
        qq = np.stack([q[..., 0], 0.5 * (q[..., 1] + q[..., 2]), q[..., 4], 0.5 * (q[..., 6] + q[..., 7]), q[..., 8]], -1)
        return qq[:, HIDX], q[:, HIDX, 4]
    return run, _nparams(m)


def timesfm3():
    from timesfm3 import TimesFM3Forecaster
    m = TimesFM3Forecaster.from_pretrained("google/timesfm-3.0-pytorch", device=DEV)
    levels = np.array(m.config.quantiles, float)

    def run(split):
        ctx = _trim(split["ctx"])
        pts, qs = [], []
        for i in range(0, len(ctx), 512):
            for o in m.predict_batch(contexts=ctx[i:i + 512], horizon=PRED_LEN, return_quantiles=True,
                                     make_positive=True):
                pts.append(np.ravel(o.forecast)[:PRED_LEN])
                q = np.asarray(o.quantiles).reshape(-1, len(levels))[:PRED_LEN] if o.quantiles is not None else None
                qs.append(q)
        p = np.stack(pts)
        q = np.stack(qs)                                                   # (N, H, |levels|)
        qq = np.stack([np.array([np.interp(QLEVELS, levels, row) for row in r]) for r in q])
        return qq[:, HIDX], p[:, HIDX]
    return run, _nparams(m.model)


def timeh2o(size):
    from h2ofm import TimeH2O
    m = TimeH2O.from_pretrained(f"h2oai/timeh2o-v1-{size}", device=DEV, batch_size=1024)

    def run(split):
        fc = m.forecast_many(_trim(split["ctx"]), PRED_LEN, quantile_levels=QLEVELS.tolist(), clip_nonnegative=True)
        q = np.stack([f.quantiles for f in fc])                             # (N, H, Q)
        p = np.stack([f.point for f in fc])
        return q[:, HIDX], p[:, HIDX]
    return run, _nparams(m._pipeline.model)


def tabh2o():
    """Tabular foundation model (in-context learning, no training): rows = engineered window features."""
    from h2ofm import TabH2O
    m = TabH2O.from_pretrained("h2oai/tabh2o-v1.1", device=DEV)
    cache = {}

    def feats(split):
        X, c = split["X"], split["ctx"]
        last = X[:, -1, :]                                                  # current radio / HO features
        cc = np.where(np.isnan(c[:, -30:]), np.nanmean(c[:, -30:], 1, keepdims=True), c[:, -30:])
        stats = np.stack([cc.mean(1), cc.std(1), cc.min(1), cc.max(1), cc[:, -5:].mean(1)], 1)
        return np.concatenate([last, X[:, -5:, 0], stats], 1).astype(np.float32)

    def run(split):
        if "ctx" not in cache:                                              # in-context rows: 6k from train
            d = bd.load(split["_ds"])["splits"]["train"]
            idx = np.random.default_rng(0).choice(len(d["Y"]), 6000, replace=False)
            cache["ctx"] = (feats(d)[idx], d["Y"][idx])
        Xc, Yc = cache["ctx"]
        Xt = feats(split)
        q = np.zeros((len(Xt), 3, len(QLEVELS)))
        for j in range(3):
            for i in range(0, len(Xt), 4096):
                r = m.regress(Xc, Yc[:, j], Xt[i:i + 4096], quantile_levels=QLEVELS.tolist(), n_estimators=4)
                q[i:i + 4096, j] = r.quantiles
        return np.sort(q, -1), q[..., 2]
    return run, _nparams(m._model)


ADAPTERS = {
    "timesfm3": timesfm3,
    "timeh2o_tiny": lambda: timeh2o("tiny"),
    "timeh2o_small": lambda: timeh2o("small"),
    "timeh2o_base": lambda: timeh2o("base"),
    "tabh2o": tabh2o,
    "chronos2": lambda: chronos2(False),
    "chronos2_cov": lambda: chronos2(True),
    "chronos_bolt_small": lambda: chronos_bolt("small"),
    "timesfm25": timesfm25,
    "ttm_r2": ttm_r2,
    "tirex": tirex,
}


if __name__ == "__main__":
    for name in sys.argv[1:]:
        run, npar = ADAPTERS[name]()
        for ds in bd.DATASETS:
            d = bd.load(ds)
            out, info = {}, {"params": npar}
            for s in ["val", "test", "abr"]:
                sp = dict(d["splits"][s], _feats=d["feats"], _ds=ds)
                torch.cuda.synchronize() if DEV == "cuda" else None
                t0 = time.time()
                q, p = run(sp)
                dt = time.time() - t0
                out[f"q_{s}"], out[f"p_{s}"] = np.clip(q, 0, None), np.clip(p, 0, None)
                info[f"sec_{s}"] = dt
                info[f"ms_per_series_{s}"] = 1000 * dt / len(p)
            np.savez_compressed(bd.CACHE / f"fm_{name}_{ds}.npz", **out, info=json.dumps(info))
            yt = d["splits"]["test"]["Y"]
            mae = np.nanmean(np.abs(out["p_test"] - yt), 0)
            print(f"{name:20s} {ds:14s} params={npar/1e6:7.2f}M  MAE t+1/3/5 = {np.round(mae, 1)}  "
                  f"({info['ms_per_series_test']:.2f} ms/series batched)", flush=True)
