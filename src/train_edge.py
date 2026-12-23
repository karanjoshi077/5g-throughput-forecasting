"""Train SwiftWave-5G (+ ablations) and merge them into the cached Phase-3 benchmark forecasts.

usage: python train_edge.py [--seeds 3]      then: python run_benchmark.py && python make_report.py
"""
import argparse
import pickle

import numpy as np
import torch

import bench_data as bd
import models_zoo as mz
from run_benchmark import SPLITS, Scaler

FAMILY = "Proposed: SwiftWave-5G (edge)"
CONFIGS = {  # name: SwiftWave kwargs
    "SwiftWave-5G (ours)": dict(),
    "SwiftWave ablation: no regime gate (K=1)": dict(K=1),
    "SwiftWave ablation: no log-residual": dict(log_residual=False),
    "SwiftWave ablation: no multi-scale stats": dict(stats=False),
    # v2 = ablation-driven: drop the (useless) stats branch, spend the budget on wider conv channels
    "SwiftWave-5G v2 (ours)": dict(stats=False, ch=32),
}
ENSEMBLE = "SwiftWave-5G v2 (ours)"


def heads(cname):
    """Row names: '(ours)' configs get a median head and a λ=3 safe head; ablations only the median head."""
    if "(ours)" not in cname:
        return cname, None
    return cname.replace(" (ours)", " (ours) — median head"), cname.replace(" (ours)", " (ours) — safe head λ=3")


def main(seeds, force):
    for name in bd.DATASETS:
        d = bd.load(name)
        S = d["splits"]
        sc = Scaler().fit(S["train"]["X"])
        Xs = {s: sc(S[s]["X"]) for s in S}
        Y = {s: S[s]["Y"] for s in S}
        path = bd.CACHE / f"trained_{name}_{len(seeds)}.pkl"
        P, info, F = pickle.load(open(path, "rb"))
        if force:
            for k in [k for k in P if k.startswith("SwiftWave")]:
                P.pop(k)
                info.pop(k, None)
        for cname, kw in CONFIGS.items():
            med_name, safe_name = heads(cname)
            if med_name in P:
                print(f"[{name}] {cname}: cached, skipping", flush=True)
                continue
            for sd in seeds:
                net = mz.train("SwiftWave", Xs["train"], Y["train"], Xs["val"], Y["val"], 30, loss="swift", lam=3.0,
                               seed=sd, arch_kw=dict(mu0=sc.mu[0], sd0=sc.sd[0], **kw))
                med, safe = {}, {}
                for s in SPLITS:
                    p, q = mz.predict(net, Xs[s])
                    med[s], med["q_" + s] = q[..., 2], q
                    safe[s] = p
                meta = dict(params=mz.n_params(net), train_s=net.train_time)
                rows = [(med_name, med)]
                if safe_name:
                    rows.append((safe_name, safe))
                    if sd == seeds[0]:
                        with torch.no_grad():
                            net(torch.from_numpy(Xs["test"][:, -30:]).to(mz.DEV))
                        meta["gate_test"] = net.last_gate.cpu().numpy()
                        tag = "_v2" if "v2" in cname else ""
                        torch.save(net.state_dict(), bd.CACHE / f"swiftwave{tag}_{name}.pt")
                for nm, pr in rows:
                    P.setdefault(nm, []).append(pr)
                    info.setdefault(nm, dict(family=FAMILY)).update(meta)
            mae = np.nanmean(np.abs(np.mean([p["test"] for p in P[rows[0][0]]], 0) - Y["test"]), 0)
            print(f"[{name}] {cname:45s} params={meta['params']:6d}  MAE t+1/3/5 = {np.round(mae, 1)}", flush=True)

        # seed ensemble of v2: average forecasts (and quantiles) of the 3 seeds -> one deployable 3×8k model
        for src in heads(ENSEMBLE):
            dst = src.replace("v2 (ours)", "v2 ×3-seed ensemble (ours)")
            keys = P[src][0].keys()
            P[dst] = [{k: np.mean([p[k] for p in P[src]], 0) for k in keys}]
            info[dst] = dict(family=FAMILY, params=info[src]["params"] * len(seeds))
        with open(path, "wb") as f:
            pickle.dump((P, info, F), f)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--force", action="store_true", help="retrain every SwiftWave config")
    a = ap.parse_args()
    main(list(range(a.seeds)), a.force)
