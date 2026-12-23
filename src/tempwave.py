"""TempWave-5G / TempWave-5G+ : data loading, models, conformal calibration, ABR simulator.

Datasets (all from data/):
  * Lumos5G (IMC'20)           : 1 Hz mmWave walking/driving traces, tower_id change used as HO proxy
  * SIGCOMM'22 BNL iperf trace : 1 Hz PHY throughput with real XCAL-logged 4G/5G handover events
"""
from pathlib import Path
import re

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from config import DATA as ROOT
L = 10                      # lookback window (s)
HORIZONS = np.array([1, 3, 5])
HMAX = int(HORIZONS.max())
SCALE = 1000.0              # Mbps -> model units
HO_RECENT = 5               # "recent HO" regime = HO within last 5 s

BASE_FEATS_LUMOS = ["tput", "nr_rsrp", "nr_sinr", "lte_rsrp", "lte_rsrq", "nr_conn", "speed", "hd_sin", "hd_cos"]
BASE_FEATS_BNL = ["tput", "nr_share", "is_nr", "n_ca"]
HO_FEATS = ["ho", "ho_tsince", "ho_cnt10"]


# ----------------------------------------------------------------------------------------- data
def _add_ho_feats(f, ho):
    ho = ho.astype(bool)
    tsince = np.empty(len(ho))
    last = -30
    for i, h in enumerate(ho):
        if h:
            last = i
        tsince[i] = min(i - last, 30)
    f["ho"] = ho.astype(float)
    f["ho_tsince"] = tsince / 30.0
    f["ho_cnt10"] = pd.Series(ho.astype(float)).rolling(10, min_periods=1).sum().values
    return f


def load_lumos(seed=0):
    df = pd.read_csv(ROOT / "Lumos5G-v1.0/Lumos5G-v1.0.csv").sort_values(["run_num", "seq_num"])
    runs = []
    for rid, g in df.groupby("run_num"):
        g = g.reset_index(drop=True)
        hd = np.deg2rad(g.compassDirection.astype(float))
        f = pd.DataFrame({
            "tput": g.Throughput.astype(float),
            "nr_rsrp": g.nr_ssRsrp.fillna(-140.0),
            "nr_sinr": g.nr_ssSinr.fillna(-20.0),
            "lte_rsrp": g.lte_rsrp.astype(float),
            "lte_rsrq": g.lte_rsrq.fillna(-20.0),
            "nr_conn": (g.nrStatus == "CONNECTED").astype(float),
            "speed": g.movingSpeed.astype(float),
            "hd_sin": np.sin(hd), "hd_cos": np.cos(hd),
        })
        ho = (g.tower_id.diff().fillna(0) != 0).values
        runs.append(dict(name=f"lumos_{rid}", df=_add_ho_feats(f, ho), ho=ho, mode=g.mobility_mode.iloc[0]))
    # run-level split, stratified by mobility mode (no temporal leakage across runs)
    rng = np.random.default_rng(seed)
    for mode in ["walking", "driving"]:
        idx = [i for i, r in enumerate(runs) if r["mode"] == mode]
        rng.shuffle(idx)
        n = len(idx)
        for k, i in enumerate(idx):
            runs[i]["split"] = "train" if k < 0.7 * n else ("val" if k < 0.85 * n else "test")
    return runs


def load_bnl():
    b = pd.read_csv(ROOT / "artifact-master/data/figure12-scg_mod_bwd_impact/BNL-WLOOP-IPERF.csv", low_memory=False)
    b.columns = ["ts", "tech", "lteband", "nrband", "tput", "lteho", "scgadd", "scgmod", "scgtype",
                 "tput_nr", "tput_lte", "scgrel"]
    b["sec"] = pd.to_datetime(b.ts).dt.floor("1s")
    g = b.groupby("sec")
    s = pd.DataFrame({
        "tput": g.tput.max(), "tput_nr": g.tput_nr.max(), "tech": g.tech.last(),
        "ho_lte": g.lteho.count() > 0, "ho_scg": g.scgtype.count() > 0, "ho_rel": g.scgrel.count() > 0,
    })
    s = s.reindex(pd.date_range(s.index.min(), s.index.max(), freq="1s"))
    s["tech"] = s.tech.ffill()
    for c in ["ho_lte", "ho_scg", "ho_rel"]:
        s[c] = s[c].fillna(False).astype(bool)
    s["seg"] = s.tput.isna().cumsum()
    s = s[s.tput.notna()]
    ca = s.tech.fillna("LTE").map(lambda t: int(m.group(1)) if (m := re.search(r"\((\d)CA\)", t)) else 1)
    s = s.assign(
        nr_share=(s.tput_nr.fillna(0) / s.tput.clip(lower=1e-3)).clip(0, 1),
        is_nr=s.tech.fillna("").str.startswith("5G").astype(float),
        n_ca=ca.astype(float),
    )
    s["ho"] = s.ho_lte | s.ho_scg | s.ho_rel
    # chronological 60/20/20 split; each contiguous (segment, split) piece is one run
    n = len(s)
    s["split"] = np.where(np.arange(n) < 0.6 * n, "train", np.where(np.arange(n) < 0.8 * n, "val", "test"))
    runs = []
    for (seg, sp), g in s.groupby(["seg", "split"], sort=False):
        if len(g) < 60:
            continue
        f = g[["tput", "nr_share", "is_nr", "n_ca"]].reset_index(drop=True).astype(float)
        ho = g.ho.values
        runs.append(dict(name=f"bnl_{seg}_{sp}", df=_add_ho_feats(f, ho), ho=ho, split=sp, mode="walk-loop",
                         ho_type=np.where(g.ho_rel, "SCG-Release(5G->4G)", np.where(
                             g.ho_scg, "SCG-Add/Mod", np.where(g.ho_lte, "LTE-HO", ""))).tolist()))
    return runs


def make_windows(runs, feats, all_t=False):
    """Sliding windows. all_t=True also emits trailing steps without targets (used by the ABR replay)."""
    X, Y, meta = [], [], []
    for ri, r in enumerate(runs):
        F = r["df"][feats].values.astype(np.float32)
        y = r["df"]["tput"].values.astype(np.float32)
        ho = r["ho"]
        T = len(y)
        hi = np.where(ho)[0]
        last_t = T if all_t else T - HMAX
        for t in range(L - 1, last_t):
            X.append(F[t - L + 1:t + 1])
            Y.append([y[t + h] if t + h < T else np.nan for h in HORIZONS])
            prev = hi[hi <= t]
            nxt = hi[hi > t]
            meta.append((ri, t, t - prev[-1] if len(prev) else 999, nxt[0] - t if len(nxt) else 999))
    meta = pd.DataFrame(meta, columns=["run", "t", "since_ho", "until_ho"])
    return np.stack(X), np.array(Y, dtype=np.float32), meta


class Scaler:
    def fit(self, X):
        flat = X.reshape(-1, X.shape[-1])
        self.mu, self.sd = flat.mean(0), flat.std(0) + 1e-6
        return self

    def __call__(self, X):
        return ((X - self.mu) / self.sd).astype(np.float32)


# --------------------------------------------------------------------------------------- models
class TempWave(nn.Module):
    """1D-CNN (local noise filtering / gradients) -> 2-layer GRU (trend) -> joint multi-horizon head."""

    def __init__(self, nf, hid=32, nh=len(HORIZONS)):
        super().__init__()
        self.conv = nn.Conv1d(nf, 32, kernel_size=3, padding=1)
        self.gru = nn.GRU(32, hid, num_layers=2, batch_first=True, dropout=0.1)
        self.head = nn.Linear(hid, nh)

    def forward(self, x):
        z = torch.relu(self.conv(x.transpose(1, 2))).transpose(1, 2)
        o, _ = self.gru(z)
        return self.head(o[:, -1])


class LSTMNet(nn.Module):
    def __init__(self, nf, hid=32, nh=len(HORIZONS)):
        super().__init__()
        self.lstm = nn.LSTM(nf, hid, num_layers=2, batch_first=True, dropout=0.1)
        self.head = nn.Linear(hid, nh)

    def forward(self, x):
        o, _ = self.lstm(x)
        return self.head(o[:, -1])


def asym_loss(pred, y, lam):
    e = pred - y                       # e > 0  <=> over-prediction (buffer-draining)
    w = torch.where(e > 0, torch.full_like(e, lam), torch.ones_like(e))
    return (w * e * e).mean()


def train_net(arch, Xtr, Ytr, Xva, Yva, lam=1.0, seed=0, epochs=40, patience=5, lr=2e-3, bs=512):
    torch.manual_seed(seed)
    np.random.seed(seed)
    net = arch(Xtr.shape[-1])
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    Xtr_t, Ytr_t = torch.from_numpy(Xtr), torch.from_numpy(Ytr / SCALE)
    Xva_t, Yva_t = torch.from_numpy(Xva), torch.from_numpy(Yva / SCALE)
    best, best_state, bad = np.inf, None, 0
    g = torch.Generator().manual_seed(seed)
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(len(Xtr_t), generator=g)
        for i in range(0, len(perm), bs):
            b = perm[i:i + bs]
            opt.zero_grad()
            loss = asym_loss(net(Xtr_t[b]), Ytr_t[b], lam)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        net.eval()
        with torch.no_grad():
            v = asym_loss(net(Xva_t), Yva_t, lam).item()
        if v < best - 1e-6:
            best, bad = v, 0
            best_state = {k: t.clone() for k, t in net.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    net.load_state_dict(best_state)
    net.eval()
    return net


def predict_net(net, X):
    with torch.no_grad():
        out = torch.cat([net(torch.from_numpy(X[i:i + 8192])) for i in range(0, len(X), 8192)])
    return np.clip(out.numpy() * SCALE, 0, None)


def n_params(net):
    return sum(p.numel() for p in net.parameters())


def harmonic_mean_pred(X_raw, k=5):
    tp = np.clip(X_raw[:, -k:, 0], 1.0, None)          # feature 0 is always raw throughput
    hm = k / (1.0 / tp).sum(1)
    return np.repeat(hm[:, None], len(HORIZONS), 1)


# ------------------------------------------------------------------------------------- metrics
def metrics(pred, y):
    ok = ~np.isnan(y)
    out = {}
    for j, h in enumerate(HORIZONS):
        p, t = pred[ok[:, j], j], y[ok[:, j], j]
        e = p - t
        out[h] = dict(MAE=np.abs(e).mean(), RMSE=np.sqrt((e ** 2).mean()), OPR=(e > 0).mean() * 100,
                      MeanOver=np.clip(e, 0, None).mean(), P95=np.percentile(np.abs(e), 95))
    return out


# ------------------------------------------------------------------- HO-aware conformal (novel)
def conf_bins(pred, meta, edges):
    """Mondrian bins = (recent-HO regime) x (predicted-throughput tercile). Client-observable only."""
    recent = (meta.since_ho.values <= HO_RECENT).astype(int)
    lvl = np.digitize(pred, edges)                       # level bin (0..2) of this horizon's forecast
    return recent * 3 + lvl                               # (N,) bin id in 0..5


def score(pred, y):
    """Log-ratio nonconformity: negative when the forecast over-predicts."""
    return np.log1p(y) - np.log1p(pred)


class HOConformal:
    """Split-conformal lower bound  ŷ_safe = (1+ŷ)·exp(q_alpha(bin)) - 1  with P(y < ŷ_safe) ≈ alpha.

    mondrian=False -> single global quantile (classic split conformal).
    aci_gamma>0    -> Adaptive Conformal Inference (Gibbs & Candes'21): alpha_t tracks realised
                      over-prediction online per bin, robust to the distribution shift between routes.
    """

    def __init__(self, alpha=0.1, mondrian=True, aci_gamma=0.0):
        self.alpha, self.mondrian, self.gamma = alpha, mondrian, aci_gamma

    def fit(self, pred, y, meta):
        self.edges = [np.quantile(pred[:, j], [1 / 3, 2 / 3]) for j in range(len(HORIZONS))]
        b = self._bins(pred, meta)
        s = score(pred, y)
        self.cal = {}
        for j in range(len(HORIZONS)):
            for k in range(6):
                m = (b[:, j] == k) if self.mondrian else np.ones(len(b), bool)
                ss = s[m, j]
                self.cal[j, k] = np.sort(ss if len(ss) >= 30 else s[:, j])
        return self

    def _bins(self, pred, meta):
        return np.stack([conf_bins(pred[:, j], meta, self.edges[j]) for j in range(len(HORIZONS))], 1)

    @staticmethod
    def _q(cal, a):
        a = float(np.clip(a, 1e-4, 0.999))
        return np.quantile(cal, a, method="lower")

    def transform(self, pred, meta, y=None):
        b = self._bins(pred, meta)
        out = np.empty_like(pred)
        if self.gamma <= 0 or y is None:
            for j in range(len(HORIZONS)):
                for k in range(6):
                    m = b[:, j] == k
                    out[m, j] = np.expm1(np.log1p(pred[m, j]) + self._q(self.cal[j, k], self.alpha))
            return np.clip(out, 0, None)
        # online ACI: process samples in time order; feedback for horizon h arrives h steps later
        order = np.lexsort((meta.t.values, meta.run.values))
        a_t = {(j, k): self.alpha for j in range(len(HORIZONS)) for k in range(6)}
        pending = []
        for n, i in enumerate(order):
            for j, h in enumerate(HORIZONS):
                k = b[i, j]
                out[i, j] = np.expm1(np.log1p(pred[i, j]) + self._q(self.cal[j, k], a_t[j, k]))
                pending.append((n + h, i, j, k))
            while pending and pending[0][0] <= n:
                _, ii, jj, kk = pending.pop(0)
                if np.isnan(y[ii, jj]):
                    continue
                err = float(y[ii, jj] < out[ii, jj])
                a_t[jj, kk] += self.gamma * (self.alpha - err)
            pending.sort()
        return np.clip(out, 0, None)


# ---------------------------------------------------------------------------------- ABR replay
LADDER = np.array([20, 50, 100, 200, 400, 650], dtype=float)   # Mbps, 6 levels (720p ... 16K, cf. Prognos)
CHUNK = 2.0      # s
BUF_MAX = 20.0   # s
MU = LADDER.max()  # rebuffer penalty per second (Pensieve linear QoE convention: = max bitrate)


def _download(trace, t, size_mb):
    """Download size_mb starting at time t over a cyclic 1 Hz capacity trace; returns finish time."""
    T = len(trace)
    while size_mb > 1e-9:
        sec = int(np.floor(t))
        cap = max(trace[sec % T], 0.0)
        rem = sec + 1 - t
        if cap * rem >= size_mb:
            return t + size_mb / cap
        size_mb -= cap * rem
        t = sec + 1
    return t


_COMBOS = np.array(np.meshgrid(*[np.arange(len(LADDER))] * 3, indexing="ij")).reshape(3, -1).T


def _mpc(buf, last, caps):
    r = LADDER[_COMBOS]                                  # (216, 3)
    caps = np.maximum(caps, 0.5)
    b = np.full(len(r), buf)
    rebuf = np.zeros(len(r))
    prev = np.full(len(r), LADDER[last])
    qoe = np.zeros(len(r))
    for k in range(3):
        dl = r[:, k] * CHUNK / caps[k]
        rb = np.maximum(dl - b, 0)
        b = np.maximum(b - dl, 0) + CHUNK
        qoe += r[:, k] - MU * rb - np.abs(r[:, k] - prev)
        prev = r[:, k]
    return int(_COMBOS[np.argmax(qoe), 0])


def simulate_abr(trace, scheme, preds=None, n_chunks=None):
    """trace: 1 Hz capacity (Mbps). preds: (T, 3) forecasts made at each second i for i+1, i+3, i+5."""
    T = len(trace)
    n_chunks = n_chunks or int((T - L) // CHUNK)
    t, buf, last = float(L), 0.0, 0
    bitrates, rebuf_tot, stalls, switches, stall_times = [], 0.0, 0, 0, []
    for c in range(n_chunks):
        i_abs = int(np.floor(t)) - 1
        i = i_abs % T
        hist = np.clip(trace[np.arange(max(0, i_abs - 4), i_abs + 1) % T], 1.0, None)
        hm = len(hist) / (1.0 / hist).sum()
        if c == 0:
            q = 0
        elif scheme == "BBA":
            res, cush = 5.0, 10.0
            q = int(np.clip((buf - res) / cush * (len(LADDER) - 1), 0, len(LADDER) - 1))
        elif scheme == "RB":
            q = int(max(np.searchsorted(LADDER, hm, side="right") - 1, 0))
        else:                                            # MPC with a forecaster
            caps = np.full(3, hm) if preds is None else preds[i]
            q = _mpc(buf, last, caps)
        size = LADDER[q] * CHUNK
        t_end = _download(trace, t, size)
        dl = t_end - t
        rb = max(dl - buf, 0.0)
        if rb > 0 and c > 0:
            stalls += 1
            stall_times.append(t + buf)
        if c > 0:
            rebuf_tot += rb
        buf = max(buf - dl, 0.0) + CHUNK
        t = t_end
        if buf > BUF_MAX:                                # wait for buffer to drain
            t += buf - BUF_MAX
            buf = BUF_MAX
        switches += int(c > 0 and q != last)
        bitrates.append(LADDER[q])
        last = q
    br = np.array(bitrates)
    play = n_chunks * CHUNK
    qoe = br.sum() - MU * rebuf_tot - np.abs(np.diff(br)).sum()
    return dict(avg_bitrate=br.mean(), rebuf_s=rebuf_tot, rebuf_ratio=100 * rebuf_tot / (play + rebuf_tot),
                stalls=stalls, switches=switches, qoe_per_chunk=qoe / n_chunks, stall_times=stall_times)
