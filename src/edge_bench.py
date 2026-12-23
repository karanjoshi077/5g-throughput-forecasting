"""Edge-device benchmark: 1 CPU thread, batch = 1 (one forecast per second on a phone-class core).

Reports per architecture: params, FLOPs, fp32/int8 size, p50/p95 latency for eager, TorchScript and
dynamic-int8, plus SwiftWave int8 accuracy and foundation-model CPU latency for contrast.
writes outputs/T4_edge_<dataset>.csv
"""
import io
import pickle
import time

import numpy as np
import pandas as pd
import torch
from torch.utils.flop_counter import FlopCounterMode

import bench_data as bd
import models_zoo as mz
from run_benchmark import Scaler

torch.set_num_threads(1)
from config import OUTPUTS as OUT
REPS = 300


def lat(fn, x, reps=REPS):
    with torch.no_grad():
        for _ in range(20):
            fn(x)
        ts = []
        for _ in range(reps):
            t0 = time.perf_counter()
            fn(x)
            ts.append((time.perf_counter() - t0) * 1000)
    return np.percentile(ts, 50), np.percentile(ts, 95)


def size_kb(m):
    b = io.BytesIO()
    torch.save(m.state_dict(), b)
    return b.tell() / 1024


def flops(m, x):
    with FlopCounterMode(display=False) as fc, torch.no_grad():
        m(x)
    return fc.get_total_flops()


def ort_lat(m, x):
    """ONNX Runtime (the usual on-device engine), 1 intra-op thread, full graph optimisation."""
    import onnxruntime as ort
    f = io.BytesIO()
    torch.onnx.export(m, x, f, opset_version=17, dynamo=False, input_names=["x"])
    so = ort.SessionOptions()
    so.intra_op_num_threads = so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    s = ort.InferenceSession(f.getvalue(), so, providers=["CPUExecutionProvider"])
    xn = x.numpy()
    return lat(lambda v: s.run(None, {"x": v}), xn)


def quant(m):
    return torch.ao.quantization.quantize_dynamic(m, {torch.nn.Linear, torch.nn.LSTM, torch.nn.GRU}, dtype=torch.qint8)


def main(name="Lumos5G"):
    d = bd.load(name)
    S = d["splits"]
    sc = Scaler().fit(S["train"]["X"])
    nf = S["train"]["X"].shape[-1]
    rows = []
    sw = dict(mu0=sc.mu[0], sd0=sc.sd[0])
    archs = [("MLP", "MLP", 30, {}, None), ("LSTM", "LSTM", 30, {}, None), ("GRU", "GRU", 30, {}, None),
             ("TCN", "TCN", 30, {}, None), ("DLinear", "DLinear", 30, {}, None), ("PatchTST", "PatchTST", 32, {}, None),
             ("TempWave (L=10)", "TempWave", 10, {}, None), ("TempWave (L=30)", "TempWave", 30, {}, None),
             ("SwiftWave v1", "SwiftWave", 30, sw, f"swiftwave_{name}.pt"),
             ("SwiftWave v2", "SwiftWave", 30, dict(sw, stats=False, ch=32), f"swiftwave_v2_{name}.pt")]
    for label, arch, L, kw, ckpt in archs:
        m = mz.ARCHS[arch](nf, L, 3, **kw).eval()
        if ckpt:
            m.load_state_dict(torch.load(bd.CACHE / ckpt, map_location="cpu"))
        x = torch.from_numpy(sc(S["test"]["X"][:1, -L:]))
        fl = flops(m, x) / 1e6
        r = {"Model": label, "Params": mz.n_params(m), "MFLOPs": fl if fl > 0 else np.nan,   # 0 = RNN not counted
             "fp32 KB": size_kb(m)}
        r["eager p50 ms"], r["eager p95 ms"] = lat(m, x)
        try:
            r["ONNXRuntime p50 ms"], r["ONNXRuntime p95 ms"] = ort_lat(m, x)
        except Exception as e:
            r["ONNXRuntime p50 ms"] = r["ONNXRuntime p95 ms"] = np.nan
            print("  onnx failed", label, type(e).__name__, str(e)[:120])
        try:
            ts = torch.jit.trace(m, x, check_trace=False)
            ts = torch.jit.optimize_for_inference(torch.jit.freeze(ts.eval()))
            r["TorchScript p50 ms"], _ = lat(ts, x)
        except Exception as e:
            r["TorchScript p50 ms"] = np.nan
            print("  jit failed", arch, type(e).__name__)
        qm = quant(m)
        try:
            r["int8 KB"] = size_kb(qm)
            r["int8 p50 ms"], r["int8 p95 ms"] = lat(qm, x)
        except Exception as e:                                   # e.g. nn.Transformer fast path + quantized Linear
            r["int8 KB"] = r["int8 p50 ms"] = r["int8 p95 ms"] = np.nan
            print("  int8 failed", arch, type(e).__name__)
        xb = torch.from_numpy(sc(S["test"]["X"][:256, -L:]))
        p50, _ = lat(m, xb, reps=30)
        r["forecasts/s (batch 256)"] = 256 / p50 * 1000
        rows.append(r)
        print(f"  {r['Model']:20s} params={r['Params']:6d} MFLOPs={r['MFLOPs']:7.3f} eager={r['eager p50 ms']:.3f}ms "
              f"jit={r['TorchScript p50 ms']:.3f}ms ort={r['ONNXRuntime p50 ms']:.3f}ms int8={r['int8 p50 ms']:.3f}ms",
              flush=True)

        if arch == "SwiftWave":                                   # int8 accuracy check on the full test set
            X = torch.from_numpy(sc(S["test"]["X"][:, -L:]))
            Y = S["test"]["Y"]
            with torch.no_grad():
                for tag, mm in [("fp32", m), ("int8", qm)]:
                    o = mm(X).numpy() * 1000
                    med = o[:, 3:].reshape(-1, 3, 5)[..., 2]
                    r[f"{tag} MAE t+1/3/5"] = np.round(np.nanmean(np.abs(med - Y), 0), 1).tolist()
            print("   SwiftWave accuracy fp32 vs int8:", r["fp32 MAE t+1/3/5"], r["int8 MAE t+1/3/5"], flush=True)

    # foundation models on the same 1-thread CPU, single series (context 256)
    ctx = S["test"]["ctx"][0]
    ctx = ctx[~np.isnan(ctx)]
    try:
        from chronos import Chronos2Pipeline
        pipe = Chronos2Pipeline.from_pretrained("amazon/chronos-2", device_map="cpu")
        f = lambda c: pipe.predict_quantiles([c[None]], prediction_length=5, quantile_levels=[0.1, 0.5, 0.9])
        p50, p95 = lat(f, ctx, reps=20)
        rows.append({"Model": "Chronos-2 (zero-shot FM)", "Params": mz.n_params(pipe.model), "eager p50 ms": p50,
                     "eager p95 ms": p95, "fp32 KB": mz.n_params(pipe.model) * 4 / 1024})
        print(f"  Chronos-2 CPU p50={p50:.1f} ms", flush=True)
    except Exception as e:
        print("  chronos-2 cpu failed", e)
    try:
        from tsfm_public.toolkit.get_model import get_model
        m = get_model("ibm-granite/granite-timeseries-ttm-r2", context_length=180, prediction_length=5).eval()
        x = torch.from_numpy(np.resize(ctx, 180).astype(np.float32))[None, :, None]
        ft = torch.zeros(1, dtype=torch.long)
        p50, p95 = lat(lambda v: m(past_values=v, freq_token=ft), x, reps=100)
        rows.append({"Model": "Granite TTM-r2 (zero-shot FM)", "Params": mz.n_params(m), "eager p50 ms": p50,
                     "eager p95 ms": p95, "fp32 KB": size_kb(m)})
        print(f"  TTM-r2 CPU p50={p50:.2f} ms", flush=True)
    except Exception as e:
        print("  ttm cpu failed", e)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / f"T4_edge_{name}.csv", index=False)
    with open(OUT / f"edge_{name}.pkl", "wb") as f:
        pickle.dump(df, f)
    print(df.round(3).to_string())


if __name__ == "__main__":
    main(next(iter(bd.DATASETS)))
