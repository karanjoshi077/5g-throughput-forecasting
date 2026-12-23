"""All figures for the final report and slides, drawn from the saved result files only.

Inputs : ../results/  (raw.pkl, T*.csv, cross_dataset.pkl)  and  D1_info_ablation.csv
Output : figs/*.pdf (+ .png previews)
Run    : python make_figs.py
"""
import pickle
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

H = Path(__file__).resolve().parent
R = H.parent / "results"
import sys
SLIDES = "--slides" in sys.argv
OUT = H / ("figs_slides" if SLIDES else "figs")
OUT.mkdir(exist_ok=True)

GRAY, BLUE, RED, AMBER, INK = "#8f8f8f", "#3b6ea5", "#b03a2e", "#d4932a", "#222222"
plt.rcParams.update({
    "font.family": "sans-serif" if SLIDES else "serif", "font.serif": ["DejaVu Serif"], "font.sans-serif": ["DejaVu Sans"],
    "mathtext.fontset": "dejavusans" if SLIDES else "dejavuserif",
    "font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "legend.fontsize": 7.8, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#e3e3e3", "grid.linewidth": 0.6, "axes.axisbelow": True,
    "axes.titleweight": "normal", "savefig.bbox": "tight", "savefig.pad_inches": 0.03, "figure.dpi": 200,
    "legend.frameon": False,
})

raw = pickle.load(open(R / "raw.pkl", "rb"))
L, B = raw["Lumos5G"], raw["SIGCOMM22-BNL"]
HYB = "Quantile-avg hybrid (SwiftWave-v2 ⊕ LightGBM-Q)"
SWE = "SwiftWave-5G v2 ×3-seed ensemble (ours) — median head"
SW2 = "SwiftWave-5G v2 (ours) — median head"
num = lambda v: float(str(v).split("±")[0])


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png", dpi=170)
    plt.close(fig)


def mae(d, nm, j):
    return float(np.mean([np.nanmean(np.abs(p["test"][:, j] - d["Y"][:, j])) for p in d["P"][nm]]))


# 1 ---------------------------------------------------------------- accuracy leaderboard (t+3)
def leaderboard():
    rows = [("Repeat last value", "Persistence", GRAY), ("Harmonic mean (ABR default)", "HarmonicMean", GRAY),
            ("Chronos-2 (zero-shot)", "Chronos-2 (Amazon)", AMBER), ("TiRex (zero-shot)", "TiRex (NXAI)", AMBER),
            ("Granite TTM-r2 (zero-shot)", "Granite TTM-r2 (IBM)", AMBER), ("GRU", "GRU", BLUE),
            ("LightGBM", "LightGBM", BLUE), ("TempWave-5G-Q", "TempWave-5G-Q (quantile)", BLUE),
            ("SwiftWave-v2 (ours)", SWE, RED), ("Hybrid (ours)", HYB, RED), ("LightGBM-Quantile", "LightGBM-Quantile", BLUE)]
    fig, axs = plt.subplots(1, 2, figsize=(6.4, 2.9), sharey=False)
    for ax, (d, ttl) in zip(axs, [(L, "Lumos5G"), (B, "BNL (SIGCOMM'22 data)")]):
        v = np.array([mae(d, k, 1) for _, k, _ in rows])
        o = np.argsort(-v)
        y = np.arange(len(rows))
        ax.barh(y, v[o], color=[rows[i][2] for i in o], height=0.62)
        for yy, i in zip(y, o):
            ax.text(v[i] + 2, yy, f"{v[i]:.0f}", va="center", fontsize=7.3)
        ax.set_yticks(y, [rows[i][0] for i in o])
        ax.set_xlim(0, v.max() * 1.13)
        ax.set_xticks(np.arange(0, v.max() * 1.1, 100))
        ax.set_xlabel("MAE at t+3 s (Mbps), lower is better")
        ax.set_title(ttl)
        ax.grid(axis="y", visible=False)
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color=GRAY, label="simple baseline"), Patch(color=BLUE, label="trained model"),
                        Patch(color=AMBER, label="foundation model (zero-shot)"), Patch(color=RED, label="ours")],
               ncol=4, loc="lower center", bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    save(fig, "f_leaderboard")


# 2 ---------------------------------------------------------------- error around handovers
def handover():
    M = L["M"]
    s, u = M.since_ho.values, M.until_ho.values
    # time of the forecast TARGET (t+1) relative to the nearest handover
    rel = np.where(u - 1 < s + 1, 1 - u, 1 + s)
    xs = np.arange(-5, 9)
    fig, ax = plt.subplots(figsize=(6.4, 3.4) if SLIDES else (6.4, 2.4))
    for lab, nm, col, ls in [("Repeat last value", "Persistence", GRAY, "--"), ("Chronos-2 (zero-shot)", "Chronos-2 (Amazon)", AMBER, "-"),
                             ("LightGBM-Quantile", "LightGBM-Quantile", BLUE, "-"), ("SwiftWave-v2 (ours)", SWE, RED, "-")]:
        e = np.mean([np.abs(p["test"][:, 0] - L["Y"][:, 0]) for p in L["P"][nm]], 0)
        ax.plot(xs, [np.nanmean(e[rel == x]) for x in xs], ls=ls, marker="o", ms=2.8, lw=1.4, color=col, label=lab)
    far = np.abs(rel) > 10
    ax.axhline(np.nanmean(np.abs(L["P"]["LightGBM-Quantile"][0]["test"][far, 0] - L["Y"][far, 0])), color=BLUE, lw=0.8, ls=":")
    ax.axvline(0, color=INK, lw=0.8, ls=":")
    ax.text(0.12, 232, "handover\n(tower-ID change)", fontsize=7, va="bottom")
    ax.set_xlabel("seconds between the forecast target and the nearest handover")
    ax.set_ylabel("MAE at t+1 s (Mbps)")
    ax.set_xticks(xs)
    fig.legend(*ax.get_legend_handles_labels(), ncol=2 if SLIDES else 4, loc="lower center", bbox_to_anchor=(0.5, -0.05))
    fig.tight_layout(rect=(0, 0.13 if SLIDES else 0.08, 1, 1))
    save(fig, "f_handover")
    n = int((rel == 0).sum())
    print(f"  handover fig: {n} windows at x=0; dotted line = LightGBM-Q MAE far from HOs")


# 3 ---------------------------------------------------------------- calibration (coverage of 80% ranges)
def calibration():
    sel = [("LightGBM-Q", "LightGBM-Quantile"), ("TempWave-5G-Q", "TempWave-5G-Q (quantile)"), ("PatchTST-Q", "PatchTST-Q (quantile)"),
           ("SwiftWave-v2", SW2), ("Hybrid", HYB), ("Chronos-2", "Chronos-2 (Amazon)"), ("TiRex", "TiRex (NXAI)")]
    fig, axs = plt.subplots(1, 2, figsize=(6.4, 2.6), sharey=True)
    for ax, ds, ttl in [(axs[0], "Lumos5G", "Lumos5G"), (axs[1], "SIGCOMM22-BNL", "BNL")]:
        t = pd.read_csv(R / f"T2_probabilistic_{ds}.csv")
        y = np.arange(len(sel))[::-1]
        for yy, (lab, nm) in zip(y, sel):
            g = t[t.Model == nm]
            if g.empty:
                continue
            rw = num(g[g.Calibration == "raw"]["80% PI coverage %"].iloc[0])
            cq = num(g[g.Calibration == "HO-CQR"]["80% PI coverage %"].iloc[0])
            nh = num(g[g.Calibration == "HO-CQR"]["80% PI cov. near-HO %"].iloc[0])
            ax.plot([rw, cq], [yy, yy], color="#c9c9c9", lw=2, zorder=1)
            ax.scatter(rw, yy, color=GRAY, s=22, zorder=2)
            ax.scatter(cq, yy, color=RED, s=26, zorder=3)
            ax.scatter(nh, yy, color=RED, s=26, marker="x", zorder=3, lw=1.2)
        ax.axvline(80, color=INK, lw=0.8, ls=":")
        ax.set_yticks(y, [s[0] for s in sel])
        ax.set_xlabel("coverage of the nominal 80% range (%)")
        ax.set_title(ttl)
        ax.set_xlim(60, 84)
        ax.grid(axis="y", visible=False)
    axs[0].scatter([], [], color=GRAY, s=22, label="raw model")
    axs[0].scatter([], [], color=RED, s=26, label="after HO-CQR, all samples")
    axs[0].scatter([], [], color=RED, s=26, marker="x", label="after HO-CQR, within 5 s of a handover")
    fig.legend(*axs[0].get_legend_handles_labels(), ncol=3, loc="lower center", bbox_to_anchor=(0.5, -0.05))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    save(fig, "f_calibration")


# 4 ---------------------------------------------------------------- tau frontier
def tau():
    ts = L["tau_sweep"]
    t = sorted(ts)
    q = [ts[k].qoe_per_chunk.mean() for k in t]
    rb = [ts[k].rebuf_ratio.mean() for k in t]
    br = [ts[k].avg_bitrate.mean() for k in t]
    fig, axs = plt.subplots(1, 3, figsize=(6.4, 2.1))
    for ax, v, yl in [(axs[0], q, "QoE per chunk"), (axs[1], br, "avg. bitrate (Mbps)"), (axs[2], rb, "stall time (%)")]:
        ax.plot(t, v, "o-", color=RED, ms=3, lw=1.4)
        ax.axvspan(0.2, 0.3, color="#f1dcd9", zorder=0)
        ax.set_xlabel("quantile level τ")
        ax.set_ylabel(yl)
        ax.set_xticks([0.1, 0.2, 0.3, 0.4, 0.5])
    axs[0].text(0.25, min(q) + 0.05 * (max(q) - min(q)), "τ chosen\non validation", ha="center", fontsize=7)
    fig.tight_layout()
    save(fig, "f_tau")


# 5 ---------------------------------------------------------------- streaming summary (Lumos5G)
def streaming():
    A = L["abr"]
    f = lambda k, c: float(np.mean([x[c].mean() for x in A[k]]))
    rows = [("Rate-based player", "RB (rate-based)", GRAY), ("MPC + Chronos-2 (zero-shot)", "MPC + Chronos-2 (Amazon)", AMBER),
            ("MPC + LightGBM-Quantile", "MPC + LightGBM-Quantile", BLUE), ("Buffer-based player (BBA)", "BBA (buffer-based)", GRAY),
            ("MPC + TempWave-5G λ=3 (Phase 1)", "MPC + TempWave-5G λ=3", BLUE),
            ("τ-MPC + hybrid + HO-CQR (ours)", f"τ-MPC + {HYB} + HO-CQR (τ by val)", RED),
            ("MPC + perfect future (oracle)", "MPC + Oracle point forecast", INK)]
    fig, axs = plt.subplots(1, 2, figsize=(6.4, 2.5), sharey=True, gridspec_kw=dict(width_ratios=[1.25, 1]))
    y = np.arange(len(rows))
    for ax, c, xl in [(axs[0], "qoe_per_chunk", "QoE per chunk (higher is better)"), (axs[1], "rebuf_ratio", "stall time, % (lower is better)")]:
        v = [f(k, c) for _, k, _ in rows]
        ax.barh(y, v, color=[r[2] for r in rows], height=0.6)
        for yy, vv in zip(y, v):
            ax.text(vv + (3 if c == "qoe_per_chunk" else 0.08), yy, f"{vv:.1f}" if c == "qoe_per_chunk" else f"{vv:.2f}", va="center", fontsize=7.3)
        ax.set_xlabel(xl)
        ax.grid(axis="y", visible=False)
        ax.set_xlim(0, max(v) * 1.18)
    axs[0].set_yticks(y, [r[0] for r in rows])
    fig.tight_layout()
    save(fig, "f_streaming")


# 6 ---------------------------------------------------------------- paper protocol vs Prognos-style
def protocol():
    t = pd.read_csv(R / "T7_paper_protocol.csv")
    fig, axs = plt.subplots(1, 2, figsize=(6.4, 2.4), sharey=True)
    algos = ["RB", "fastMPC", "robustMPC"]
    for ax, ds, ttl in [(axs[0], "Lumos5G", "Lumos5G (53 sessions)"), (axs[1], "SIGCOMM22-BNL", "BNL (12 sessions)")]:
        s = t[t.dataset == ds]
        x = np.arange(3)
        w = 0.26
        for k, (tag, col, lab) in enumerate([("+PR-GT (", AMBER, "Prognos-style, true HO times given"),
                                             ("+PR-GT harsh", "#ecc27e", "Prognos-style, harsh multiplier"),
                                             ("+Ours", RED, "ours (no oracle)")]):
            v = [s[(s.ABR == a) & s.variant.str.startswith(tag)].stall_reduction_pct.iloc[0] for a in algos]
            ax.bar(x + (k - 1) * w, v, w, color=col, label=lab)
            for xx, vv in zip(x + (k - 1) * w, v):
                ax.text(xx, vv + 1 if vv >= 0 else vv - 1, f"{vv:.0f}", ha="center", va="bottom" if vv >= 0 else "top", fontsize=6.8)
        ax.axhline(0, color=INK, lw=0.7)
        ax.set_ylim(-16, 48)
        ax.set_xticks(x, algos)
        ax.set_title(ttl)
        ax.grid(axis="x", visible=False)
    axs[0].set_ylabel("stall time reduction vs. player alone (%)")
    fig.legend(*axs[0].get_legend_handles_labels(), ncol=3, loc="lower center", bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    save(fig, "f_protocol")


# 7 ---------------------------------------------------------------- handover stress test
def stress():
    t = pd.read_csv(R / "T8_ho_stress.csv")
    fig, axs = plt.subplots(1, 2, figsize=(6.4, 2.3))
    sty = [("base", GRAY, "o", "player alone"), ("+PR-GT (Prognos-style, oracle HO)", AMBER, "s", "+ Prognos-style (true HO times)"),
           ("+Ours (τ-MPC, HO-CQR)", RED, "D", "+ ours")]
    x = [1, 2, 4]
    for ax, algo in zip(axs, ["robustMPC", "fastMPC"]):
        for tag, col, mk, lab in sty:
            g = t[t.scheme == f"{algo} {tag}"].set_index("ho_rate").loc[["1x", "2x", "4x"]]
            ax.plot(x, g.qoe, marker=mk, color=col, ms=4, lw=1.4, label=lab)
        ax.set_xticks(x, ["1×", "2×", "4×"])
        ax.set_xlabel("handover density (× natural rate)")
        ax.set_title(algo)
    axs[0].set_ylabel("QoE per chunk")
    fig.legend(*axs[0].get_legend_handles_labels(), ncol=3, loc="lower center", bbox_to_anchor=(0.5, -0.07))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    save(fig, "f_stress")


# 8 ---------------------------------------------------------------- cross-dataset transfer
def cross():
    a = pd.read_csv(R / "T9_cross_dataset.csv")
    tg = ["Lumos5G (US)", "BNL (US)", "Irish-5G (IE)"]
    short = ["Lumos5G", "BNL", "Irish"]
    fig, axs = plt.subplots(1, 3, figsize=(6.4, 2.25))
    specs = [("nMAE_t3", "error at t+3 s (% of mean)", "Greys", 0, 90),
             ("calib_err_raw", "calibration error, raw (%)", "Reds", 0, 20),
             ("calib_err_HOCQR", "after HO-CQR (%)", "Reds", 0, 20)]
    for ax, (col, ttl, cm, lo, hi) in zip(axs, specs):
        m = np.array([[a[(a.source == s) & (a.model == "SwiftWave-v2") & (a.target == t_)][col].values[0] for t_ in tg] for s in tg])
        ax.imshow(m, cmap=cm, vmin=lo, vmax=hi * 1.6)
        for i in range(3):
            for j in range(3):
                ax.text(j, i, f"{m[i, j]:.1f}", ha="center", va="center", fontsize=8, color="black")
        ax.set_xticks(range(3), short)
        ax.set_yticks(range(3), short)
        ax.set_xlabel("tested on")
        ax.set_title(ttl, fontsize=8.3)
        ax.grid(False)
        for sp in ax.spines.values():
            sp.set_visible(False)
    axs[0].set_ylabel("trained on")
    fig.tight_layout()
    save(fig, "f_cross")


# 9 ---------------------------------------------------------------- edge latency
def edge():
    e = pd.read_csv(R / "T4_edge_Lumos5G.csv").set_index("Model")
    pts = [("MLP", "MLP", BLUE), ("LSTM", "LSTM", BLUE), ("GRU", "GRU", BLUE), ("TCN", "TCN", BLUE), ("DLinear", "DLinear", BLUE),
           ("PatchTST", "PatchTST", BLUE), ("TempWave (L=30)", "TempWave-5G (MSE)", BLUE), ("SwiftWave v2", SW2, RED),
           ("Granite TTM-r2 (zero-shot FM)", "Granite TTM-r2 (IBM)", AMBER), ("Chronos-2 (zero-shot FM)", "Chronos-2 (Amazon)", AMBER)]
    fig, ax = plt.subplots(figsize=(6.4, 2.5))
    lab = {"MLP": "MLP", "DLinear": "DLinear", "TCN": "TCN", "PatchTST": "PatchTST", "SwiftWave v2": "SwiftWave-v2 (ours)",
           "Granite TTM-r2 (zero-shot FM)": "Granite TTM-r2", "Chronos-2 (zero-shot FM)": "Chronos-2",
           "TempWave (L=30)": "TempWave-5G", "GRU": "GRU", "LSTM": "LSTM"}
    off = {"MLP": (-6, 2), "DLinear": (6, 2), "TCN": (6, 2), "PatchTST": (6, -3), "SwiftWave v2": (7, -3), "Granite TTM-r2 (zero-shot FM)": (0, -12),
           "Chronos-2 (zero-shot FM)": (0, 7), "TempWave (L=30)": (-6, -8), "GRU": (7, 1), "LSTM": (-6, 2)}
    for em, nm, col in pts:
        ms_ = e.loc[em, "ONNXRuntime p50 ms"]
        ms_ = e.loc[em, "eager p50 ms"] if pd.isna(ms_) else ms_
        yv = mae(L, nm, 1)
        ax.scatter(ms_, yv, s=34, color=col, zorder=3)
        dx, dy = off[em]
        ax.annotate(lab[em], (ms_, yv), xytext=(dx, dy), textcoords="offset points", fontsize=7.2, ha="left" if dx > 0 else ("right" if dx < 0 else "center"))
    ax.set_xscale("log")
    ax.set_xlim(0.004, 200)
    ax.set_ylim(168, 228)
    ax.set_xlabel("CPU time per forecast, one thread (ms, log scale)")
    ax.set_ylabel("MAE at t+3 s (Mbps)")
    fig.tight_layout()
    save(fig, "f_edge")


# 10 --------------------------------------------------------------- regime gate
def gate():
    g = L["info"][SW2]["gate_test"]
    M = L["M"]
    xs = np.arange(-5, 9)
    fig, ax = plt.subplots(figsize=(3.6, 2.3))
    cols = [BLUE, RED, GRAY, AMBER]
    for k in range(g.shape[1]):
        ys = [g[(M.until_ho.values == -x) if x < 0 else (M.since_ho.values == x), k].mean() for x in xs]
        ax.plot(xs, ys, "o-", ms=2.4, lw=1.3, color=cols[k], label=f"head {k + 1}")
    ax.axvline(0, color=INK, lw=0.8, ls=":")
    ax.set_xlabel("seconds relative to handover")
    ax.set_ylabel("mean gate weight")
    ax.legend(ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.0), handlelength=1.2, columnspacing=0.8)
    fig.tight_layout()
    save(fig, "f_gate")


# 11 --------------------------------------------------------------- deployment experiment D1
def d1():
    df = pd.read_csv(H / "D1_info_ablation.csv")
    labs = [("blind", "no handover flags"), ("delay5", "flags 5 s late"), ("delay2", "flags 2 s late"), ("full", "flags on time")]
    fig, axs = plt.subplots(1, 2, figsize=(6.4, 2.35), sharey=True)
    for ax, ds, ttl in [(axs[0], "Lumos5G", "Lumos5G (16 test runs)"), (axs[1], "SIGCOMM22-BNL", "BNL (1 test session, noisy)")]:
        d = df[df.dataset == ds].set_index("regime")
        y = np.arange(len(labs))
        for yy, (k, _) in zip(y, labs):
            ax.plot([d.loc[k, "base_qoe"], d.loc[k, "qoe"]], [yy, yy], color="#cfcfcf", lw=2, zorder=1)
            ax.scatter(d.loc[k, "base_qoe"], yy, color=GRAY, s=24, zorder=2)
            ax.scatter(d.loc[k, "qoe"], yy, color=RED, s=28, zorder=3)
            ax.text(max(d.loc[k, "qoe"], d.loc[k, "base_qoe"]) + 2, yy, f"{d.loc[k, 'qoe']:.0f}  ({d.loc[k, 'stall']:.1f}% stall)", fontsize=6.8, va="center")
        for k, ls, nm in [("BBA", "--", "buffer-based player"), ("oracle", ":", "perfect-future player")]:
            ax.axvline(d.loc[k, "qoe"], color=INK, lw=0.9, ls=ls, label=nm)
        ax.set_yticks(y, [l for _, l in labs])
        ax.set_xlabel("QoE per chunk")
        ax.set_title(ttl)
        ax.grid(axis="y", visible=False)
        ax.set_ylim(-0.6, len(labs) - 0.1)
        reg = d.loc[[k for k, _ in labs]]
        lo = min(reg.base_qoe.min(), reg.qoe.min(), d.loc["BBA", "qoe"], d.loc["oracle", "qoe"]) - 6
        ax.set_xlim(lo, max(reg.qoe.max(), d.loc["oracle", "qoe"]) + 30)
    axs[0].scatter([], [], color=GRAY, s=24, label="median forecast, no calibration")
    axs[0].scatter([], [], color=RED, s=28, label="HO-CQR + τ-MPC")
    fig.legend(*axs[0].get_legend_handles_labels(), ncol=4, loc="lower center", bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    save(fig, "f_d1")


if __name__ == "__main__":
    for fn in [leaderboard, handover, calibration, tau, streaming, protocol, stress, cross, edge, gate, d1]:
        fn()
        print("ok", fn.__name__, flush=True)
