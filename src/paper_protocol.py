"""(A) Head-to-head with Prognos on the SIGCOMM'22 evaluation protocol, and (C) handover stress test.

Protocol (paper §7.4): 16K VoD, 6 quality levels, 60 chunks x 2 s, traces = 240-s windows cut from drives,
ABR = RB / fastMPC / robustMPC.  Each ABR is run three ways:
  base     : its own harmonic-mean throughput estimate (robustMPC: discounted by max recent error)
  +PR-GT   : Prognos-style correction (estimate × empirical ho_score) with *ground-truth* future HOs
             -- the paper's best case (its "GT" variants); real Prognos can only be worse.
  +Ours    : calibrated τ-quantile forecast (SwiftWave-v2 ⊕ LightGBM-Q hybrid, HO-CQR, τ from validation)
Metrics as in the paper: stall time %, normalised bitrate; plus QoE. Windows are non-overlapping
(stride 120 s) so the paired bootstrap over sessions is valid.

Stress test (C): inject extra handovers drawn from the paper's 43k measured HO durations (Fig. 8/9) and
the empirical post-HO throughput ratio, at 1x/2x/4x the native HO rate, then re-forecast and replay.
usage: python paper_protocol.py
"""
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import bench_data as bd
import models_zoo as mz
import tempwave as tw
from run_benchmark import Scaler, cqr, q_at

from config import OUTPUTS as OUT
FIGS = OUT / "figs"
LADDER = tw.LADDER                                   # 6 levels (720p ... 16K), Mbps
N_CHUNKS, CH, WIN, STRIDE = 60, 2.0, 240, 120
SW, LQ = "SwiftWave-5G v2 ×3-seed ensemble (ours) — median head", "LightGBM-Quantile"
HYB = "Quantile-avg hybrid (SwiftWave-v2 ⊕ LightGBM-Q)"
rng = np.random.default_rng(0)


# ------------------------------------------------------------------------------------- ABR on a window
def run_abr(trace, ho, est, algo):
    """trace: per-second capacity (Mbps), est(i, hm)-> (3,) capacity estimates for next 3 chunks."""
    T = len(trace)
    t, buf, last = float(tw.L), 0.0, 0
    br, rebuf, stalls, errs, prev_pred = [], 0.0, 0, [], None
    for c in range(N_CHUNKS):
        i = min(int(t) - 1, T - 1)
        h = np.clip(trace[max(0, i - 4):i + 1], 1.0, None)
        hm = len(h) / (1.0 / h).sum()
        caps = np.maximum(np.asarray(est(i, hm), float), 0.5)
        if algo == "robustMPC":                                   # Pensieve robustMPC error discount
            caps = caps / (1.0 + (max(errs[-5:]) if errs else 0.0))
        if c == 0:
            q = 0
        elif algo == "RB":
            q = int(max(np.searchsorted(LADDER, caps[0], side="right") - 1, 0))
        else:
            r = LADDER[tw._COMBOS]
            b = np.full(len(r), buf)
            prev = np.full(len(r), LADDER[last])
            qoe = np.zeros(len(r))
            for k in range(3):
                dl = r[:, k] * CH / caps[k]
                rb = np.maximum(dl - b, 0)
                b = np.maximum(b - dl, 0) + CH
                qoe += r[:, k] - tw.MU * rb - np.abs(r[:, k] - prev)
                prev = r[:, k]
            q = int(tw._COMBOS[np.argmax(qoe), 0])
        size = LADDER[q] * CH
        t_end = tw._download(trace, t, size)
        dl = t_end - t
        actual = size / max(dl, 1e-3)
        errs.append(abs(caps[0] - actual) / actual)
        rb = max(dl - buf, 0.0)
        if c > 0 and rb > 0:
            rebuf += rb
            stalls += 1
        buf = max(buf - dl, 0.0) + CH
        t = t_end
        if buf > tw.BUF_MAX:
            t += buf - tw.BUF_MAX
            buf = tw.BUF_MAX
        br.append(LADDER[q])
        last = q
    br = np.array(br)
    play = N_CHUNKS * CH
    return dict(stall_pct=100 * rebuf / (play + rebuf), norm_bitrate=br.mean() / LADDER.max(), stalls=stalls,
                qoe=(br.sum() - tw.MU * rebuf - np.abs(np.diff(br)).sum()) / N_CHUNKS)


def windows(n):
    return [(s, s + WIN) for s in range(0, n - WIN + 1, STRIDE)]


def evaluate(trace, ho, fq, ho_score):
    """All 9 (algo × estimator) combos on one window. fq: (T,3) our calibrated τ-quantile forecasts."""
    out = {}
    hoi = np.where(ho)[0]
    for algo in ["RB", "fastMPC", "robustMPC"]:
        base = lambda i, hm: np.full(3, hm)

        def prgt(i, hm):                                          # oracle HO in the next 1/3/5 s -> × ho_score
            e = np.full(3, hm)
            for j, hz in enumerate(tw.HORIZONS):
                if ((hoi > i) & (hoi <= i + hz)).any():
                    e[j] *= ho_score[j]
            return e

        def prgt_harsh(i, hm):                                    # paper-style harsh score (0.5 = 50% drop)
            e = np.full(3, hm)
            for j, hz in enumerate(tw.HORIZONS):
                if ((hoi > i) & (hoi <= i + hz)).any():
                    e[j] *= 0.5
            return e

        ours = lambda i, hm: fq[i]
        for tag, fn in [("base", base), ("+PR-GT (Prognos-style, oracle HO)", prgt),
                        ("+PR-GT harsh (ho_score=0.5, oracle HO)", prgt_harsh), ("+Ours (τ-MPC, HO-CQR)", ours)]:
            out[f"{algo} {tag}"] = run_abr(trace, ho, fn, algo)
    return out


# ---------------------------------------------------------------------------------------- forecasts
def calibrated_forecasts(name, d, raw_info):
    """Hybrid quantiles for every second of each test run (and val for calibration), HO-CQR, τ from validation."""
    P = pickle.load(open(bd.CACHE / f"trained_{name}_3.pkl", "rb"))[0]
    S = d["splits"]
    a, b = P[SW][0], P[LQ][0]
    qv = np.sort(0.5 * (a["q_val"] + b["q_val"]), -1)
    qa = np.sort(0.5 * (a["q_abr"] + b["q_abr"]), -1)
    cq = cqr(qv, S["val"]["Y"], S["val"]["meta"], qa, S["abr"]["Y"], S["abr"]["meta"])
    tau = raw_info[HYB]["tau_star"]
    f = q_at(cq, tau)
    per_run = []
    for ri, r in enumerate(d["test_runs"]):
        T = len(r["tput"])
        arr = np.repeat(np.clip(r["tput"], 1, None)[:, None], 3, 1).astype(float)
        m = S["abr"]["meta"].run.values == ri
        arr[S["abr"]["meta"].t.values[m]] = f[m]
        per_run.append(arr)
    return per_run, tau


def ho_score(d):
    S = d["splits"]["train"]
    cur = np.clip(S["ctx"][:, -1], 1, None)
    sc = []
    for j, h in enumerate(tw.HORIZONS):
        m = S["meta"].until_ho.values <= h
        sc.append(min(1.0, np.median(np.clip(S["Y"][m, j], 0, None) / cur[m])) if m.any() else 1.0)
    return np.array(sc)


def boot(diff, reps=10000):
    n = len(diff)
    bs = np.array([diff[rng.integers(0, n, n)].mean() for _ in range(reps)])
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return lo, hi, min(1.0, 2 * min((bs <= 0).mean(), (bs >= 0).mean()))


# --------------------------------------------------------------------------------------------- (A)
def part_a(raw):
    rows, sig = [], []
    for name in bd.DATASETS:
        d = bd.load(name)
        fq, tau = calibrated_forecasts(name, d, raw[name]["info"])
        hs = ho_score(d)
        per = []
        for ri, r in enumerate(d["test_runs"]):
            for s, e in windows(len(r["tput"])):
                res = evaluate(r["tput"][s:e], r["ho"][s:e], fq[ri][s:e], hs)
                for k, v in res.items():
                    per.append(dict(dataset=name, window=f"{ri}:{s}", scheme=k, **v))
        df = pd.DataFrame(per)
        nwin = df.window.nunique()
        print(f"[A] {name}: {nwin} non-overlapping 240-s sessions, τ*={tau}, ho_score={np.round(hs, 3)}", flush=True)
        for algo in ["RB", "fastMPC", "robustMPC"]:
            b = df[df.scheme == f"{algo} base"].set_index("window")
            for tag in ["+PR-GT (Prognos-style, oracle HO)", "+PR-GT harsh (ho_score=0.5, oracle HO)",
                        "+Ours (τ-MPC, HO-CQR)"]:
                x = df[df.scheme == f"{algo} {tag}"].set_index("window").loc[b.index]
                red = 100 * (1 - x.stall_pct.mean() / max(b.stall_pct.mean(), 1e-9))
                rows.append(dict(dataset=name, ABR=algo, variant=tag, sessions=nwin,
                                 stall_pct=round(x.stall_pct.mean(), 3), base_stall_pct=round(b.stall_pct.mean(), 3),
                                 stall_reduction_pct=round(red, 1), norm_bitrate=round(x.norm_bitrate.mean(), 3),
                                 base_norm_bitrate=round(b.norm_bitrate.mean(), 3), qoe=round(x.qoe.mean(), 1),
                                 base_qoe=round(b.qoe.mean(), 1)))
            o = df[df.scheme == f"{algo} +Ours (τ-MPC, HO-CQR)"].set_index("window")
            for ptag in ["+PR-GT (Prognos-style, oracle HO)", "+PR-GT harsh (ho_score=0.5, oracle HO)"]:
                p = df[df.scheme == f"{algo} {ptag}"].set_index("window").loc[o.index]
                for met in ["qoe", "stall_pct"]:
                    dlt = (o[met] - p[met]).values
                    lo, hi, pv = boot(dlt)
                    sig.append(dict(dataset=name, ABR=algo, metric=met, comparison=f"Ours − {ptag[1:]}",
                                    sessions=nwin, delta=round(dlt.mean(), 3), ci95=f"[{lo:+.3f}, {hi:+.3f}]",
                                    p=round(pv, 4)))
    ta, sa = pd.DataFrame(rows), pd.DataFrame(sig)
    # paper-reported Prognos numbers (fig14 summary.json: stall %, normalised bitrate) for the same 3 ABRs
    paper = {"RB": (0.583, 0.299, 0.471, 0.490), "fastMPC": (0.625, 0.327, 0.831, 0.844),
             "robustMPC": (0.723, 0.473, 0.745, 0.742)}
    tp = pd.DataFrame([dict(ABR=k, paper_base_stall=v[0], paper_prognos_stall=v[1],
                            paper_stall_reduction_pct=round(100 * (1 - v[1] / v[0]), 1),
                            paper_base_norm_bitrate=v[2], paper_prognos_norm_bitrate=v[3]) for k, v in paper.items()])
    return ta, sa, tp


# --------------------------------------------------------------------------------------------- (C)
def part_c(raw):
    """Inject paper-measured HOs into Lumos5G test traces, re-forecast with SwiftWave-v2 (seed 0), replay."""
    name = "Lumos5G"
    d = bd.load(name)
    S = d["splits"]
    hod = pd.read_csv(tw.ROOT / "artifact-master/data/figure8-ho_prep_duration/HO-Duration_Combined.csv")
    dur = (hod.HO + hod.MR).values                                          # prep + exec interruption (s)
    dur = dur[np.isfinite(dur) & (dur > 0) & (dur < 2)]
    bnl = bd.load("SIGCOMM22-BNL")["splits"]["train"]                       # post-HO capacity ratio (real HOs)
    m = bnl["meta"].until_ho.values == 1
    ratio = np.clip(bnl["Y"][m, 0] / np.clip(bnl["ctx"][m, -1], 1, None), 0.05, 1.5)
    sc = Scaler().fit(S["train"]["X"])
    net = mz.ARCHS["SwiftWave"](S["train"]["X"].shape[-1], 30, 3, mu0=sc.mu[0], sd0=sc.sd[0], stats=False, ch=32)
    net.load_state_dict(torch.load(bd.CACHE / f"swiftwave_v2_{name}.pt", map_location="cpu"))
    net.eval()
    runs_all = tw.load_lumos()
    test_runs = [r for r in runs_all if r["split"] == "test"]
    feats = tw.BASE_FEATS_LUMOS + tw.HO_FEATS
    # calibration of seed-0 v2 quantiles on clean val
    Xv = torch.from_numpy(sc(S["val"]["X"])[:, -30:])
    with torch.no_grad():
        qv = net(Xv).numpy()[:, 3:].reshape(-1, 3, 5) * 1000
    tau = raw[name]["info"]["SwiftWave-5G v2 (ours) — median head"]["tau_star"]
    hs = ho_score(d)
    rows = []
    native_rate = np.mean([r["ho"].mean() for r in test_runs])
    for mult in [1, 2, 4]:
        for r in test_runs:
            df = r["df"].copy()
            ho = r["ho"].copy()
            tput = df["tput"].values.astype(float).copy()
            if mult > 1:                                                     # Poisson extra HOs at (mult-1)x rate
                extra = rng.random(len(tput)) < native_rate * (mult - 1)
                for i in np.where(extra)[0]:
                    tput[i] *= max(0.0, 1 - rng.choice(dur))                 # interruption inside second i
                    if i + 1 < len(tput):
                        tput[i + 1:i + 4] *= rng.choice(ratio)               # post-HO capacity change (3 s)
                ho = ho | extra
            df["tput"] = tput
            tw._add_ho_feats(df, ho)
            rr = dict(name=r["name"], df=df, ho=ho, split="test")
            Wd = bd._windows([rr], feats, True)
            with torch.no_grad():
                q = net(torch.from_numpy(sc(Wd["X"])[:, -30:])).numpy()[:, 3:].reshape(-1, 3, 5) * 1000
            cq = cqr(qv, S["val"]["Y"], S["val"]["meta"], q, Wd["Y"], Wd["meta"])
            fq = np.repeat(np.clip(tput, 1, None)[:, None], 3, 1)
            fq[Wd["meta"].t.values] = q_at(cq, tau)
            for s, e in windows(len(tput)):
                res = evaluate(tput[s:e], ho[s:e], fq[s:e], hs)
                for k, v in res.items():
                    if k.startswith(("fastMPC", "robustMPC")):
                        rows.append(dict(ho_rate=f"{mult}x", window=f"{r['name']}:{s}", scheme=k, **v))
        print(f"[C] HO rate {mult}x done", flush=True)
    return pd.DataFrame(rows)


def main():
    raw = pickle.load(open(OUT / "raw.pkl", "rb"))
    ta, sa, tp = part_a(raw)
    tc = part_c(raw)
    agg = tc.groupby(["ho_rate", "scheme"])[["stall_pct", "norm_bitrate", "qoe"]].mean().round(3).reset_index()
    ta.to_csv(OUT / "T7_paper_protocol.csv", index=False)
    sa.to_csv(OUT / "T7b_vs_prognos_significance.csv", index=False)
    tp.to_csv(OUT / "T7c_paper_reported.csv", index=False)
    agg.to_csv(OUT / "T8_ho_stress.csv", index=False)
    pickle.dump(dict(ta=ta, sa=sa, tp=tp, tc=tc), open(OUT / "paper_protocol.pkl", "wb"))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.6))
    for ax, met, yl in [(axs[0], "stall_pct", "stall time (%)  ↓"), (axs[1], "qoe", "QoE per chunk  ↑")]:
        for sch, c, mk in [("fastMPC base", "#9e9e9e", "o"), ("fastMPC +PR-GT (Prognos-style, oracle HO)", "#ffb300", "s"),
                           ("fastMPC +Ours (τ-MPC, HO-CQR)", "#e53935", "*"), ("robustMPC base", "#616161", "o"),
                           ("robustMPC +PR-GT (Prognos-style, oracle HO)", "#ff6f00", "s"),
                           ("robustMPC +Ours (τ-MPC, HO-CQR)", "#b71c1c", "*")]:
            g = agg[agg.scheme == sch]
            ax.plot(g.ho_rate, g[met], marker=mk, color=c, label=sch.replace(" (Prognos-style, oracle HO)", " (oracle)")
                    .replace(" (τ-MPC, HO-CQR)", ""), ms=7 if mk == "*" else 4)
        ax.set_xlabel("handover rate (× native; injected from paper's measured HO durations)")
        ax.set_ylabel(yl)
    axs[1].legend(fontsize=6.5)
    fig.suptitle("Lumos5G: robustness to denser handovers (future dense-mmWave what-if)")
    fig.tight_layout()
    fig.savefig(FIGS / "F9_ho_stress_Lumos5G.png")

    md = ["\n## T7. Head-to-head with Prognos on the paper's protocol (16K VoD, 60×2-s chunks, 240-s sessions)\n",
          "Prognos-style uses **ground-truth** future handovers (the paper's best case). Ours uses no oracle.\n",
          "| " + " | ".join(ta.columns) + " |", "|" + "---|" * len(ta.columns)]
    md += ["| " + " | ".join(map(str, r)) + " |" for r in ta.values]
    md += ["\nPaper-reported (fig14/summary.json, Prognos on its own traces):\n",
           "| " + " | ".join(tp.columns) + " |", "|" + "---|" * len(tp.columns)]
    md += ["| " + " | ".join(map(str, r)) + " |" for r in tp.values]
    md += ["\nPaired bootstrap, Ours vs Prognos-style (oracle HO), per 240-s session:\n",
           "| " + " | ".join(sa.columns) + " |", "|" + "---|" * len(sa.columns)]
    md += ["| " + " | ".join(map(str, r)) + " |" for r in sa.values]
    md += ["\n## T8. Handover stress test (Lumos5G, extra HOs injected from the paper's 43k measured HO durations)\n",
           "| " + " | ".join(agg.columns) + " |", "|" + "---|" * len(agg.columns)]
    md += ["| " + " | ".join(map(str, r)) + " |" for r in agg.values]
    full = (OUT / "REPORT.md").read_text(encoding="utf-8")
    rep = full.split("\n## T7.")[0]
    tail = "\n## T9." + full.split("\n## T9.", 1)[1] if "\n## T9." in full else ""
    (OUT / "REPORT.md").write_text(rep + "\n".join(md) + "\n" + tail, encoding="utf-8")
    print(ta.to_string())
    print(sa.to_string())
    print(agg.to_string())


if __name__ == "__main__":
    main()
