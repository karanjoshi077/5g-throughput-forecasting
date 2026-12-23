"""tables and figures from outputs/raw.pkl -> outputs/REPORT.md, outputs/*.csv, outputs/figs/*.png"""
import pickle
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import models_zoo as mz
import tempwave as tw

from config import OUTPUTS as R
FIG = R / "figs"
FIG.mkdir(exist_ok=True)
res = pickle.load(open(R / (sys.argv[1] if len(sys.argv) > 1 else "raw.pkl"), "rb"))
plt.rcParams.update({"figure.dpi": 150, "font.size": 8.5, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.25})
FAM_C = {"Statistical": "#9e9e9e", "Classical ML": "#8d6e63", "Deep learning": "#1e88e5",
         "Foundation model (zero-shot)": "#8e24aa", "Hybrid": "#2e7d32", "Proposed: SwiftWave-5G (edge)": "#e53935"}


def ms(v, f="{:.1f}"):
    v = np.asarray(v, float)
    return f.format(v.mean()) + (" ± " + f.format(v.std()) if len(v) > 1 and v.std() > 0 else "")


def tmd(df):
    c = list(df.columns)
    return "\n".join(["| " + " | ".join(map(str, c)) + " |", "|" + "---|" * len(c)] +
                     ["| " + " | ".join(map(str, r)) + " |" for r in df.values]) + "\n"


md = ["# Benchmark: 5G throughput forecasting for video streaming\n",
      "Held-out test split; mean ± std over seeds for trained neural models. Throughput in Mbps. "
      "OPR = % of forecasts above the true value (over-prediction → stalls). "
      "HO-Δ% = MAE increase when a handover falls inside the forecast window.\n"]

for ds, d in res.items():
    Y, M, P, I = d["Y"], d["M"], d["P"], d["info"]
    md.append(f"\n## {ds}\nWindows {d['n_windows']}, handovers {d['n_ho']}. "
              f"Best FM on val: **{I['_best']['fm']}**, best DL on val: **{I['_best']['dl']}**.\n")

    # ------------------------------------------------------------- T1 leaderboard
    rows = []
    for nm, lst in P.items():
        mae = np.array([[np.nanmean(np.abs(p["test"][:, j] - Y[:, j])) for j in range(3)] for p in lst])
        rmse = np.array([np.sqrt(np.nanmean((p["test"] - Y) ** 2)) for p in lst])
        opr = np.array([np.mean(p["test"][:, 0] > Y[:, 0]) * 100 for p in lst])
        near = M.until_ho.values <= 1
        hod = np.array([100 * (np.abs(p["test"][near, 0] - Y[near, 0]).mean() /
                               np.abs(p["test"][~near, 0] - Y[~near, 0]).mean() - 1) for p in lst])
        inf = I[nm]
        rows.append({"Model": nm, "Family": inf["family"], "Params": inf.get("params", np.nan),
                     "MAE t+1": mae[:, 0], "MAE t+3": mae[:, 1], "MAE t+5": mae[:, 2], "RMSE": rmse,
                     "OPR t+1 %": opr, "HO-Δ% t+1": hod,
                     "CPU ms (1 sample)": inf.get("latency_ms", np.nan), "GPU ms/series (batched)": inf.get("gpu_ms_per_series", np.nan)})
    lb = pd.DataFrame(rows)
    lb["_avg"] = lb[["MAE t+1", "MAE t+3", "MAE t+5"]].apply(lambda r: np.mean([x.mean() for x in r]), axis=1)
    lb = lb.sort_values("_avg").reset_index(drop=True)
    show = lb.copy()
    for c in ["MAE t+1", "MAE t+3", "MAE t+5", "RMSE", "OPR t+1 %", "HO-Δ% t+1"]:
        show[c] = show[c].map(ms)
    show["Params"] = show["Params"].map(lambda v: "—" if pd.isna(v) or v <= 0 else (f"{v/1e6:.1f}M" if v >= 1e6 else f"{v/1e3:.1f}k"))
    for c in ["CPU ms (1 sample)", "GPU ms/series (batched)"]:
        show[c] = show[c].map(lambda v: "—" if pd.isna(v) else f"{v:.2f}")
    show.drop(columns="_avg").to_csv(R / f"T1_leaderboard_{ds}.csv", index=False)
    md.append("### T1. Point-forecast leaderboard (sorted by mean MAE over horizons)\n")
    md.append(tmd(show.drop(columns="_avg")))

    # ------------------------------------------------------------- T2 probabilistic
    rows = []
    near = (M.until_ho.values <= 5) | (M.since_ho.values <= tw.HO_RECENT)
    for nm, lst in P.items():
        if "q_test" not in lst[0]:
            continue
        for tag, key in [("raw", "q_test"), ("HO-CQR", "cq_test")]:
            cal, cov, covh, pin, wid = [], [], [], [], []
            for p in lst:
                q = p[key]
                ok = ~np.isnan(Y)
                below = (Y[..., None] < q)
                cal.append(np.mean([abs(below[..., k][ok].mean() - t) for k, t in enumerate(mz.QLEVELS)]) * 100)
                inside = (Y >= q[..., 0]) & (Y <= q[..., -1])
                cov.append(inside[ok].mean() * 100)
                covh.append(inside[near][ok[near]].mean() * 100)
                e = Y[..., None] - q
                pin.append(np.nanmean(np.maximum(mz.QLEVELS * e, (mz.QLEVELS - 1) * e)))
                wid.append(np.nanmean(q[..., -1] - q[..., 0]))
            rows.append({"Model": nm, "Calibration": tag, "mean |P(y<q_τ)-τ| %": ms(cal),
                         "80% PI coverage %": ms(cov), "80% PI cov. near-HO %": ms(covh),
                         "pinball loss": ms(pin), "80% PI width": ms(wid, "{:.0f}")})
    t2 = pd.DataFrame(rows)
    t2.to_csv(R / f"T2_probabilistic_{ds}.csv", index=False)
    md.append("### T2. Probabilistic forecasts: calibration before/after HO-aware conformal (CQR) — ideal: 0 % error, 80 % coverage\n")
    md.append(tmd(t2))

    # ------------------------------------------------------------- T3 ABR
    rows = []
    for sch, lst in d["abr"].items():
        g = lambda f: [f(df) for df in lst]
        rows.append({"ABR scheme": sch, "QoE/chunk": g(lambda x: x.qoe_per_chunk.mean()),
                     "bitrate Mbps": g(lambda x: x.avg_bitrate.mean()), "rebuffer %": g(lambda x: x.rebuf_ratio.mean()),
                     "stalls/session": g(lambda x: x.stalls.mean()),
                     "stalls near HO %": g(lambda x: 100 * x.stalls_near_ho.sum() / max(x.stalls.sum(), 1))})
    ab = pd.DataFrame(rows)
    ab["_q"] = ab["QoE/chunk"].map(np.mean)
    ab = ab.sort_values("_q", ascending=False).reset_index(drop=True)
    sh = ab.drop(columns="_q").copy()
    for c, f in [("QoE/chunk", "{:.1f}"), ("bitrate Mbps", "{:.0f}"), ("rebuffer %", "{:.2f}"),
                 ("stalls/session", "{:.2f}"), ("stalls near HO %", "{:.0f}")]:
        sh[c] = sh[c].map(lambda v: ms(v, f))
    sh.to_csv(R / f"T3_abr_{ds}.csv", index=False)
    md.append("### T3. Trace-driven video streaming (sorted by QoE)\n")
    md.append(tmd(sh))

    # ============================================================= figures
    # F1 leaderboard
    fig, ax = plt.subplots(figsize=(8, 0.22 * len(lb) + 1))
    y = np.arange(len(lb))
    for j, (h, a) in enumerate(zip([1, 3, 5], [1.0, 0.6, 0.3])):
        v = lb[f"MAE t+{h}"].map(np.mean)
        ax.barh(y + (j - 1) * 0.27, v, 0.27, color=[FAM_C[f] for f in lb.Family], alpha=a,
                label=f"t+{h}s")
    ax.set_yticks(y, lb.Model, fontsize=7)
    ax.invert_yaxis()
    ax.set_xlabel("MAE (Mbps)  ← better")
    for f, c in FAM_C.items():
        ax.barh([], [], color=c, label=f)
    ax.legend(fontsize=6.5, loc="lower right")
    ax.set_title(f"{ds}: forecasting leaderboard (dark→light = t+1, t+3, t+5)")
    fig.tight_layout()
    fig.savefig(FIG / f"F1_leaderboard_{ds}.png")
    plt.close(fig)

    # F2 accuracy vs size
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for _, r in lb.iterrows():
        if pd.isna(r.Params) or r.Params <= 0:
            continue
        ax.scatter(r.Params, np.mean(r["MAE t+1"]), color=FAM_C[r.Family], s=30, zorder=3)
        ax.annotate(r.Model.split(" [")[0].replace(" (zero-shot)", "")[:28], (r.Params, np.mean(r["MAE t+1"])),
                    fontsize=6, xytext=(3, 2), textcoords="offset points")
    ax.set_xscale("log")
    ax.set_xlabel("model size (parameters / tree nodes, log)")
    ax.set_ylabel("t+1 s MAE (Mbps)  ← better")
    ax.set_title(f"{ds}: accuracy vs model size (on-device feasibility)")
    for f, c in FAM_C.items():
        ax.scatter([], [], color=c, label=f)
    ax.legend(fontsize=6.5)
    fig.tight_layout()
    fig.savefig(FIG / f"F2_size_vs_accuracy_{ds}.png")
    plt.close(fig)

    # F3 calibration reliability
    qm = [nm for nm in P if "q_test" in P[nm][0]]
    if qm:
        fig, axs = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
        cols = plt.cm.tab10(np.linspace(0, 1, 10))
        for ax, key, ttl in [(axs[0], "q_test", "raw quantiles"), (axs[1], "cq_test", "after HO-CQR (ours)")]:
            for i, nm in enumerate(qm):
                q = P[nm][0][key]
                ok = ~np.isnan(Y)
                emp = [(Y[..., None] < q)[..., k][ok].mean() for k in range(len(mz.QLEVELS))]
                ax.plot(mz.QLEVELS, emp, "o-", color=cols[i % 10], label=nm, ms=3)
            ax.plot([0, 1], [0, 1], "k:", lw=0.8)
            ax.set_title(ttl)
            ax.set_xlabel("nominal quantile τ")
        axs[0].set_ylabel("empirical P(y < q_τ)")
        axs[1].legend(fontsize=6)
        fig.suptitle(f"{ds}: reliability of probabilistic throughput forecasts")
        fig.tight_layout()
        fig.savefig(FIG / f"F3_calibration_{ds}.png")
        plt.close(fig)

    # F4 ABR trade-off
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    for _, r in ab.iterrows():
        s = r["ABR scheme"]
        c = ("#d81b60" if "HO-CQR" in s else "#ff8f00" if "safe bound" in s else "#7b1fa2" if "uncalibrated" in s
             else "k" if "Oracle" in s else "#9e9e9e" if s.startswith(("BBA", "RB")) else "#1e88e5")
        x, yv = np.mean(r["rebuffer %"]), np.mean(r["bitrate Mbps"])
        ax.scatter(x, yv, color=c, s=18, zorder=3)
        if r.name < 8 or "Oracle" in s or s.startswith(("BBA", "RB")):
            ax.annotate(s.replace("MPC + ", "").replace("Risk-MPC + ", "R-MPC: ")[:38], (x, yv), fontsize=5.5,
                        xytext=(3, 2), textcoords="offset points")
    for lab, c in [("MPC + point forecast", "#1e88e5"), ("MPC + safe bound (Phase 2)", "#ff8f00"),
                   ("Risk-MPC + raw quantiles", "#7b1fa2"), ("Risk-MPC + HO-CQR (ours)", "#d81b60"),
                   ("BBA / RB", "#9e9e9e"), ("oracle point", "k")]:
        ax.scatter([], [], color=c, label=lab)
    ax.set_xscale("symlog", linthresh=1)
    ax.set_xlabel("rebuffer ratio % (symlog)  → worse")
    ax.set_ylabel("average bitrate (Mbps)  → better")
    ax.set_title(f"{ds}: streaming quality vs stalls (top-8 QoE labelled)")
    ax.legend(fontsize=6.5, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG / f"F4_abr_tradeoff_{ds}.png")
    plt.close(fig)

    # F5 handover robustness by family (best model per family)
    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    xs = np.arange(-6, 11)
    for fam, c in FAM_C.items():
        cand = lb[lb.Family == fam]
        if cand.empty:
            continue
        nm = cand.iloc[0].Model
        e = np.abs(P[nm][0]["test"][:, 0] - Y[:, 0])
        ys = [e[(M.until_ho.values == -x + 1) if x < 0 else (M.since_ho.values == x)].mean() for x in xs]
        ax.plot(xs, ys, "o-", ms=3, color=c, label=f"{fam}: {nm[:30]}")
    ax.axvline(0, color="#e53935", ls="--", lw=0.8)
    ax.set_xlabel("seconds relative to handover")
    ax.set_ylabel("t+1 s MAE (Mbps)")
    ax.set_title(f"{ds}: best model of each family around handovers")
    ax.legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(FIG / f"F5_handover_{ds}.png")
    plt.close(fig)

    # F6 SwiftWave regime gate: which expert is active around handovers / at which throughput level
    sw = next((k for k in ["SwiftWave-5G v2 (ours) — median head", "SwiftWave-5G (ours) — median head"]
               if k in I and "gate_test" in I[k]), None)
    if sw:
        g = I[sw]["gate_test"]
        fig, axs = plt.subplots(1, 2, figsize=(10, 3.3))
        xs = np.arange(-6, 11)
        for k in range(g.shape[1]):
            ys = [g[(M.until_ho.values == -x) if x < 0 else (M.since_ho.values == x), k].mean() for x in xs]
            axs[0].plot(xs, ys, "o-", ms=3, label=f"expert {k + 1}")
        axs[0].axvline(0, color="#e53935", ls="--", lw=0.8)
        axs[0].set_xlabel("seconds relative to handover")
        axs[0].set_ylabel("mean gate weight")
        axs[0].set_title("regime gate around handovers")
        cur = d["P"]["Persistence"][0]["test"][:, 0]
        bins = np.quantile(cur, np.linspace(0, 1, 11))
        idx = np.clip(np.digitize(cur, bins[1:-1]), 0, 9)
        for k in range(g.shape[1]):
            axs[1].plot([np.median(cur[idx == b]) for b in range(10)], [g[idx == b, k].mean() for b in range(10)],
                        "o-", ms=3, label=f"expert {k + 1}")
        axs[1].set_xlabel("current throughput (Mbps, decile medians)")
        axs[1].set_title("regime gate vs. link state")
        axs[1].legend(fontsize=7)
        fig.suptitle(f"{ds}: what SwiftWave-5G's mixture-of-experts gate learned (test set, seed 0)")
        fig.tight_layout()
        fig.savefig(FIG / f"F6_swiftwave_gate_{ds}.png")
        plt.close(fig)

    # F7 edge latency vs accuracy
    ep = R / f"edge_{ds}.pkl"
    if ep.exists():
        ed = pickle.load(open(ep, "rb"))
        amap = {"MLP": "MLP", "LSTM": "LSTM", "GRU": "GRU", "TCN": "TCN", "DLinear": "DLinear", "PatchTST": "PatchTST",
                "TempWave (L=10)": "TempWave-5G λ=3 [Phase-1, L=10, no HO]", "TempWave (L=30)": "TempWave-5G (MSE)",
                "SwiftWave v2": "SwiftWave-5G v2 (ours) — median head", "SwiftWave v1": "SwiftWave-5G (ours) — median head",
                "Chronos-2": "Chronos-2 (Amazon)", "Granite TTM-r2": "Granite TTM-r2 (IBM)"}
        fig, ax = plt.subplots(figsize=(6.8, 4))
        for _, r in ed.iterrows():
            key = next((v for k, v in amap.items() if r.Model.startswith(k)), None)
            if key is None or key not in lb.Model.values:
                continue
            row = lb[lb.Model == key].iloc[0]
            mae3 = np.mean(row["MAE t+3"])
            c = FAM_C[row.Family]
            ms_ = r.get("ONNXRuntime p50 ms", np.nan)
            ms_ = r["eager p50 ms"] if pd.isna(ms_) else ms_                # FMs: PyTorch eager
            ax.scatter(ms_, mae3, color=c, s=60 if "SwiftWave" in r.Model else 35, zorder=3,
                       marker="*" if "SwiftWave" in r.Model else "o")
            ax.annotate(r.Model.replace(" (zero-shot FM)", ""), (ms_, mae3), fontsize=6.5, xytext=(3, 3),
                        textcoords="offset points")
        ax.set_xscale("log")
        ax.set_xlabel("CPU latency per forecast, 1 thread, batch 1, ONNX Runtime (FMs: PyTorch) — ms, log  ← faster")
        ax.set_ylabel("t+3 s MAE (Mbps)  ← better")
        ax.set_title(f"{ds}: edge deployability — accuracy vs on-device latency")
        fig.tight_layout()
        fig.savefig(FIG / f"F7_edge_latency_{ds}.png")
        plt.close(fig)
        md.append("### T4. Edge-device benchmark (1 CPU thread, batch 1)\n")
        md.append(tmd(ed.round(3).fillna("—")))

    # F8 + T5: τ-MPC — which calibrated quantile to stream on
    if d.get("tau_sweep"):
        ts = d["tau_sweep"]
        fig, ax = plt.subplots(figsize=(5.8, 3.8))
        xs_ = [ts[t].rebuf_ratio.mean() for t in ts]
        ys_ = [ts[t].avg_bitrate.mean() for t in ts]
        ax.plot(xs_, ys_, "s-", color="#e53935", label="SwiftWave-v2 ens. + HO-CQR, τ-quantile")
        for t, x_, y_ in zip(ts, xs_, ys_):
            ax.annotate(f"τ={t:g}", (x_, y_), fontsize=6.5, xytext=(3, -8), textcoords="offset points")
        for s_, mk, c in [("MPC + Oracle point forecast", "*", "k"), ("BBA (buffer-based)", "o", "#9e9e9e"),
                          ("MPC + TempWave-5G λ=3", "o", "#1565c0"), ("MPC + Chronos-2 (Amazon)", "o", "#8e24aa")]:
            if s_ in d["abr"]:
                df_ = d["abr"][s_]
                ax.scatter(np.mean([x.rebuf_ratio.mean() for x in df_]), np.mean([x.avg_bitrate.mean() for x in df_]),
                           marker=mk, color=c, s=50, label=s_.replace("MPC + ", ""), zorder=3)
        ax.set_xlabel("rebuffer ratio (%)  → worse")
        ax.set_ylabel("avg bitrate (Mbps)  → better")
        ax.set_title(f"{ds}: one dial (τ) spans the stall/quality trade-off")
        ax.legend(fontsize=6.5)
        fig.tight_layout()
        fig.savefig(FIG / f"F8_tau_frontier_{ds}.png")
        plt.close(fig)
    tau_rows = [{"Model": k, "τ* (3-fold cross-fitted on val, pooled over seeds)": v["tau_star"],
                 "val QoE at τ=0.2/0.25/0.3/0.4/0.5": " / ".join(str(v.get("tau_val_qoe", {}).get(t, "—"))
                                                                for t in [0.2, 0.25, 0.3, 0.4, 0.5])}
                for k, v in I.items() if isinstance(v, dict) and "tau_star" in v]
    if tau_rows:
        md.append("### T5. τ-MPC: calibrated quantile chosen on validation streaming QoE (no test data used)\n")
        md.append(tmd(pd.DataFrame(tau_rows)))

(R / "REPORT.md").write_text("\n".join(md), encoding="utf-8")
print("wrote", R / "REPORT.md")
